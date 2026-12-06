"""판독 보류 규칙, BMP 입출력, 한 장 분석 전체 흐름 시험."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scopetau import estimate, synth
from scopetau.analysis import AnalysisConfig, analyze
from scopetau.bmp_io import read_bmp24, write_bmp24
from scopetau.reliability import DEFAULT_RULES, hold_reasons, settle_check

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
    def test_synthetic_screen_is_read_within_one_percent(self):
        spec = synth.make_screen_specs("P", 1, seed=21)[0]
        image = synth.render_screen(spec, synth.truth_waveform(spec))
        config = AnalysisConfig.from_dict({
            "image": "unused.png",
            "grid": {"divisions": [10, 8],
                     "control_points": synth.grid_control_points(spec, image.width)},
            "scale": {"time_per_div": spec.time_per_div, "volt_per_div": spec.volt_per_div,
                      "time_at_left": 0.0, "volt_at_bottom": spec.volt_at_bottom},
            "trace": {"color": list(spec.trace_rgb)},
            "segments": [{"label": "스텝", "mode": "step", "start_div": spec.step_div}],
        }, Path("."))
        segment = analyze(np.asarray(image), config).segments[0]
        self.assertTrue(segment.is_read)
        self.assertAlmostEqual(segment.tau_632 / spec.tau, 1.0, delta=0.01)
        self.assertAlmostEqual(segment.tau_fit / spec.tau, 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
