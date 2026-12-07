"""실측 사진용 기능 시험: 과노출 파형 색, 0 V 기준점, 격자 교차점 찾기, 급변·커서 검사, 기준 범위,
몬테카를로의 시행별 채택 방법 기록."""
import math
import unittest
import warnings
from pathlib import Path

import numpy as np

from scopetau import estimate, synth
from scopetau.analysis import AnalysisConfig, SegmentSpec, _jump_start_column, calibrate_config
from scopetau.calibrate import apply_homography, fit_homography
from scopetau.gridfind import refine_grid
from scopetau.lab import (LabReference, MonteCarloResult, check_cursors, edge_periods, find_edges,
                          monte_carlo)
from scopetau.trace import Trace, TraceColor, dominant_channel_mask, trace_mask

DIVISIONS = (10, 8)
CORNER_DIV = np.array([[0, 8], [10, 8], [10, 0], [0, 0]], dtype=float)  # 왼쪽 위부터 시계 방향


class DominantColorTest(unittest.TestCase):
    """휴대폰 사진에서 실제로 읽은 픽셀 값으로 확인한다."""

    def test_overexposed_trace_kept_but_cursor_trigger_grid_dropped(self):
        pixels = np.array([[253, 255, 250],    # 과노출된 초록 파형 가운데
                           [190, 255, 190],    # 파형 가장자리
                           [255, 249, 252],    # 주황 커서 가운데(빨강이 가장 큼)
                           [253, 237, 185],    # 노란 트리거 선(빨강 ≥ 초록)
                           [150, 160, 185]])   # 푸른 회색 격자선
        kept = dominant_channel_mask(pixels.astype(float), (190, 255, 190))
        self.assertEqual(kept.tolist(), [True, True, False, False, False])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            trace_mask(np.zeros((2, 2, 3)), TraceColor(rgb=(0, 255, 0), mode="hsv"))


def front_view_points(px_per_div=50.0, left=40.0, bottom=436.0) -> list[dict]:
    """정면에서 찍은 격자: 교차점 99개의 픽셀 위치(픽셀 중심 좌표)."""
    return [{"px": [left + px_per_div * gx, bottom - px_per_div * gy], "div": [gx, gy]}
            for gx in range(DIVISIONS[0] + 1) for gy in range(DIVISIONS[1] + 1)]


class ZeroVoltMarkerTest(unittest.TestCase):
    def test_marker_sets_zero_volt_line(self):
        """0 V 표시를 맨 아래에서 3칸 위(픽셀 중심 v = 286)에 찍으면 gy = 3이 0 V가 된다."""
        config = AnalysisConfig(
            image_path=None, control_points=front_view_points(), divisions=DIVISIONS,
            time_per_div=1e-3, volt_per_div=2.0, time_at_left=0.0, volt_at_bottom=0.0,
            trace=TraceColor(rgb=(0, 255, 0)), segments=[], zero_volt_px=(39.5, 285.5))
        calib = calibrate_config(config)
        self.assertAlmostEqual(float(calib.volt_of(3.0)), 0.0, places=6)
        self.assertAlmostEqual(float(calib.volt_of(0.0)), -6.0, places=6)


def perspective_grid_image(true_corners_px: np.ndarray, size=(500, 680)) -> tuple:
    """비스듬히 찍은 격자를 흉내 낸 그림. 반환: (그림, 칸 → 픽셀 호모그래피)."""
    div_to_px = fit_homography(CORNER_DIV, true_corners_px)
    px_to_div = fit_homography(true_corners_px, CORNER_DIV)
    height, width = size
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    div = apply_homography(px_to_div, np.column_stack([u.ravel(), v.ravel()]))
    gx, gy = div[:, 0].reshape(size), div[:, 1].reshape(size)
    line_half_width_div = 1.0 / 55  # 약 1 px
    inside = (gx > -0.05) & (gx < 10.05) & (gy > -0.05) & (gy < 8.05)
    on_line = (np.abs(gx - np.round(gx)) < line_half_width_div) | \
              (np.abs(gy - np.round(gy)) < line_half_width_div)
    image = np.full((height, width, 3), (18, 20, 26), dtype=np.uint8)  # 어두운 화면
    image[inside & on_line] = (140, 150, 172)                          # 푸른 회색 격자선
    return image, div_to_px


class GridFindTest(unittest.TestCase):
    def test_refines_rough_corners_to_true_intersections(self):
        true_corners = np.array([[52.0, 38.0], [612.0, 26.0], [598.0, 470.0], [62.0, 452.0]])
        image, div_to_px = perspective_grid_image(true_corners)
        rough = true_corners - 0.5 + np.array([[4, -3], [-5, 4], [3, 5], [-4, -4]])  # ±5 px 어긋남
        grid = refine_grid(image, rough, DIVISIONS)

        found = np.array([p["px"] for p in grid.control_points])
        div = np.array([p["div"] for p in grid.control_points], dtype=float)
        error = np.linalg.norm(found - apply_homography(div_to_px, div), axis=1)
        self.assertEqual(len(found), 99)
        self.assertLess(error.max(), 0.6)
        self.assertLess(grid.homography_rms_px, 0.5)


def square_wave_trace() -> Trace:
    """1칸에 50열, 2.5칸마다 오르내리는 사각파. 급변 열에는 세로선 위 아무 높이나 읽힌다."""
    gx = np.arange(0, 501) / 50.0
    gy = np.where((gx // 2.5) % 2 == 0, 6.0, 2.0)
    for edge in (2.5, 5.0, 7.5):
        k = int(round(edge * 50))
        gy[k:k + 4] = [2.6, 4.3, 4.1, 3.0]   # 세로선 위: 4.3과 4.1은 우연히 가깝다
    return Trace(gx=gx, gy=gy, in_view=np.ones_like(gx, dtype=bool), px_per_div=50)


class EdgeTest(unittest.TestCase):
    def test_edges_and_period(self):
        edges = find_edges(square_wave_trace())
        self.assertEqual([e.rising for e in edges], [False, True, False])
        np.testing.assert_allclose([e.gx for e in edges], [2.53, 5.03, 7.53], atol=0.05)
        np.testing.assert_allclose(edge_periods(edges), [5.0], atol=1e-9)

    def test_jump_start_skips_whole_vertical_line(self):
        """세로선 위 표본(2.6, 4.3, 4.1, 3.0)을 모두 건너뛰고 아래 수준(2.0)의 첫 열에서 시작한다.

        이웃 차만 보면 4.3 → 4.1(0.2칸)에서 멈춰 세로선 위 점을 시작점으로 잘못 고른다.
        """
        trace = square_wave_trace()
        first = _jump_start_column(trace, SegmentSpec("하강", "jump", start_div=2.5))
        self.assertAlmostEqual(trace.gx[first], 2.58)
        self.assertEqual(trace.gy[first], 2.0)


class LabCheckTest(unittest.TestCase):
    def test_cursor_delta_error(self):
        check = check_cursors([5.0, 1.0], lambda gy: 2.0 * (gy - 4.0), [-6.0, 2.1])
        self.assertEqual(check.readout_v, [2.1, -6.0])            # 위에서부터 Y1, Y2
        self.assertAlmostEqual(check.delta_measured_v, -8.0)
        self.assertAlmostEqual(check.delta_error_pct, 100 * (-8.0 + 8.1) / 8.1)

    def test_reference_band(self):
        ref = LabReference(source="", capacitance_f=1e-6, capacitance_tolerance=0.1,
                           source_ohm_range=(0.0, 50.0), frequency_hz=1e3, theory_final_v=0.0,
                           photos={"p": {"r_ohm": 100.0}})
        band = ref.band("p")
        self.assertAlmostEqual(band.nominal, 100e-6)
        self.assertAlmostEqual(band.low, 90e-6)
        self.assertAlmostEqual(band.high, 165e-6)
        self.assertTrue(band.contains(120e-6))
        self.assertFalse(band.contains(math.nan))

    def test_flat_segment_gives_nan_without_warnings(self):
        t = np.linspace(1e-4, 1e-3, 50)
        v = np.full_like(t, -7.8)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # 0으로 나누기 경고가 나면 시험 실패
            crossing = estimate.tau_by_632(t, v, np.arange(50), 0.0, -7.8, -7.8)
            loglin = estimate.tau_by_log_linear(t, v, 0.0, -7.8, -7.8)
        self.assertTrue(math.isnan(crossing.tau))
        self.assertTrue(math.isnan(loglin))


class MonteCarloTest(unittest.TestCase):
    def test_adopted_splits_reported_tau_by_method(self):
        mc = MonteCarloResult(tau={"reported_tau": np.array([1.0, np.nan, 2.0, 3.0])},
                              v_start=np.zeros(4), chosen=["tail_fit", None, "free_fit", "free_fit"],
                              read_runs=3, n_runs=4)
        np.testing.assert_array_equal(mc.adopted("tail_fit"), [1.0])
        np.testing.assert_array_equal(mc.adopted("free_fit"), [2.0, 3.0])

    def test_records_adopted_method_of_every_run(self):
        spec = synth.make_screen_specs("P", 1, seed=21)[0]
        image = synth.render_screen(spec, synth.truth_waveform(spec))
        config = AnalysisConfig.from_dict({
            "image": "unused.png",
            "grid": {"divisions": list(DIVISIONS),
                     "control_points": synth.grid_control_points(spec, image.width)},
            "scale": {"time_per_div": spec.time_per_div, "volt_per_div": spec.volt_per_div,
                      "time_at_left": 0.0, "volt_at_bottom": spec.volt_at_bottom},
            "trace": {"color": list(spec.trace_rgb)},
            "segments": [{"label": "스텝", "mode": "step", "start_div": spec.step_div}],
        }, Path("."))
        result = monte_carlo(np.asarray(image), config, sigma_px=0.5, n_runs=2, seed=7)["스텝"]
        self.assertEqual(len(result.chosen), 2)
        self.assertEqual(result.read_runs, sum(method is not None for method in result.chosen))
        self.assertEqual(len(result.adopted("tail_fit")) + len(result.adopted("free_fit")),
                         result.read_runs)


if __name__ == "__main__":
    unittest.main()
