"""판독 보류 규칙, BMP 입출력, 한 장 분석 전체 흐름 시험."""
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from scopetau import estimate, synth
from scopetau.analysis import AnalysisConfig, SegmentSpec, analyze
from scopetau.bmp_io import read_bmp24, write_bmp24
from scopetau.reliability import DEFAULT_RULES, hold_reasons, select_tau, settle_check
from scopetau.report import draw_overlay, segment_line, write_result_json

TAU = 1e-3


class SettleRuleTest(unittest.TestCase):
    def check(self, n_tau):
        t = np.linspace(0, n_tau * TAU, 400)
        v = estimate.exp_response(t, 0.0, 0.0, 5.0, TAU)
        return settle_check(t, v, 0.0, 0.0, DEFAULT_RULES.settle_tail_fraction)

    def test_six_tau_window_is_settled(self):
        self.assertLess(self.check(6.0).rel_diff, DEFAULT_RULES.settle_max_rel_diff)

    def test_one_tau_window_is_not_settled(self):
        settle = self.check(1.0)
        self.assertGreater(settle.rel_diff, DEFAULT_RULES.settle_max_rel_diff)
        reasons = hold_reasons(DEFAULT_RULES, valid_ratio=1.0, baseline_samples=50, settle=settle,
                               change_div=3.0, crossing_found=True, crossing_gap=1)
        self.assertTrue(any("미정착" in r for r in reasons))

    def test_small_change_and_gaps_are_reported(self):
        reasons = hold_reasons(DEFAULT_RULES, valid_ratio=0.5, baseline_samples=0,
                               settle=self.check(6.0), change_div=0.2, crossing_found=True,
                               crossing_gap=5)
        self.assertEqual(len(reasons), 4)

    def test_short_or_unstable_free_fit_cannot_be_selected(self):
        t = np.linspace(0, 2 * TAU, 400)
        v = estimate.exp_response(t, 0.0, 0.0, 5.0, TAU)
        short = select_tau(DEFAULT_RULES, t, v, 0.0, 0.9 * TAU, TAU)
        self.assertIn("관측 길이", short.reason)
        self.assertTrue(math.isnan(short.value))

        # 진단 적합값은 서로 다르고, 앞부분 곡선은 주어진 전체 자유 적합값을 지지하지 않는다.
        t = np.linspace(0, 4 * TAU, 400)
        v = estimate.exp_response(t, 0.0, 5.0, 1.0, 1.25 * TAU)
        unstable = select_tau(DEFAULT_RULES, t, v, 0.0, 0.9 * TAU, TAU)
        self.assertIn("자유 적합 차이", unstable.reason)
        self.assertAlmostEqual(unstable.prefix_tau / TAU, 1.25, places=5)
        self.assertIsNone(unstable.method)


class BmpTest(unittest.TestCase):
    def test_roundtrip_with_row_padding(self):
        """너비 5픽셀 × 3바이트 = 15바이트 → 한 행을 16바이트로 채워 저장해야 한다."""
        rgb = np.random.default_rng(0).integers(0, 256, size=(7, 5, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.bmp"
            write_bmp24(path, rgb)
            self.assertEqual(path.stat().st_size, 54 + 16 * 7)
            np.testing.assert_array_equal(read_bmp24(path), rgb)
            # 다른 프로그램(Pillow)도 같은 픽셀로 읽는지 확인
            np.testing.assert_array_equal(np.asarray(Image.open(path).convert("RGB")), rgb)


class PipelineTest(unittest.TestCase):
    @staticmethod
    def config(spec, width):
        return AnalysisConfig.from_dict({
            "image": "unused.png",
            "grid": {"divisions": [10, 8],
                     "control_points": synth.grid_control_points(spec, width)},
            "scale": {"time_per_div": spec.time_per_div, "volt_per_div": spec.volt_per_div,
                      "time_at_left": 0.0, "volt_at_bottom": spec.volt_at_bottom},
            "trace": {"color": list(spec.trace_rgb)},
            "segments": [{"label": "스텝", "mode": "step", "start_div": spec.step_div}],
        }, Path("."))

    def test_synthetic_screen_is_read_within_one_percent(self):
        spec = synth.make_screen_specs("P", 1, seed=21)[0]
        image = synth.render_screen(spec, synth.truth_waveform(spec))
        segment = analyze(np.asarray(image), self.config(spec, image.width)).segments[0]
        self.assertTrue(segment.is_read)
        self.assertAlmostEqual(segment.tau_632 / spec.tau, 1.0, delta=0.01)
        self.assertAlmostEqual(segment.tau_fit / spec.tau, 1.0, delta=0.01)
        self.assertEqual(segment.reported_method, "tail_fit")
        self.assertEqual(segment.reported_tau, segment.tau_fit)

    def test_partial_plateau_reports_verified_fit_instead_of_biased_tail_fit(self):
        spec = synth.make_screen_specs("P", 1, seed=21)[0]
        image = synth.render_screen(spec, synth.truth_waveform(spec))
        legacy = replace(DEFAULT_RULES, tau_agreement_limit=None)
        for window in (3.0, 4.0):
            with self.subTest(window=window):
                cut, _ = synth.truncate_screen(image, spec, window)
                cfg = self.config(spec, cut.width)
                old = analyze(np.asarray(cut), cfg, legacy).segments[0]
                self.assertTrue(old.is_read)
                self.assertLess(old.reported_tau / spec.tau, 0.95)
                seg = analyze(np.asarray(cut), cfg).segments[0]
                self.assertEqual(seg.reported_method, "free_fit")
                self.assertEqual(seg.reported_tau, seg.tau_free)
                self.assertAlmostEqual(seg.reported_tau / spec.tau, 1.0, delta=0.05)
                self.assertAlmostEqual(seg.tau_prefix / seg.reported_tau, 1.0, delta=0.05)
                self.assertIn("최종 전압 자유 적합", segment_line(seg))

    def test_missing_segments_are_held_without_losing_good_segment_or_outputs(self):
        spec = synth.make_screen_specs("P", 1, seed=21)[0]
        image = synth.render_screen(spec, synth.truth_waveform(spec))
        config = self.config(spec, image.width)
        config.segments += [SegmentSpec("창 끝", "step", 10.0), SegmentSpec("급변 없음", "jump", 0.4)]
        result = analyze(np.asarray(image), config)
        self.assertTrue(result.segments[0].is_read)
        for seg in result.segments[1:]:
            self.assertFalse(seg.is_read)
            self.assertTrue(seg.reasons)
            self.assertTrue(math.isnan(seg.reported_tau))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result.json"
            write_result_json(result, output)
            rows = json.loads(output.read_text(encoding="utf-8"))["segments"]
            self.assertIsNotNone(rows[0]["reported_tau"])
            self.assertIsNone(rows[1]["reported_tau"])
            self.assertIsNone(rows[2]["reported_tau"])
            draw_overlay(np.asarray(image), result, Path(tmp) / "overlay.png")
            self.assertTrue((Path(tmp) / "overlay.png").is_file())


if __name__ == "__main__":
    unittest.main()
