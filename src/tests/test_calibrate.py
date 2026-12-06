"""축 보정 시험: 정규방정식, 호모그래피, 화면 펴기."""
import unittest

import numpy as np

from scopetau import synth
from scopetau.calibrate import (apply_homography, calibrate, fit_homography, rectify,
                                solve_normal_equations)


class NormalEquationTest(unittest.TestCase):
    def test_matches_numpy_least_squares(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(50, 3))
        y = x @ np.array([1.5, -2.0, 0.3]) + rng.normal(scale=0.01, size=50)
        expected = np.linalg.lstsq(x, y, rcond=None)[0]
        np.testing.assert_allclose(solve_normal_equations(x, y), expected, rtol=1e-10)

    def test_line_fit_example_from_lecture(self):
        """4-2강 y = ax + b: (0,1), (1,3), (2,5) → a = 2, b = 1."""
        x = np.array([0.0, 1.0, 2.0])
        a, b = solve_normal_equations(np.column_stack([x, np.ones(3)]), 2 * x + 1)
        self.assertAlmostEqual(a, 2.0)
        self.assertAlmostEqual(b, 1.0)


class HomographyTest(unittest.TestCase):
    def setUp(self):
        # 원근이 들어간 가상의 촬영: 격자 11 × 9개 교차점의 픽셀 위치
        self.true_h = np.array([[80.0, 4.0, 60.0], [-3.0, -75.0, 700.0], [0.004, -0.002, 1.0]])
        gx, gy = np.meshgrid(np.arange(11), np.arange(9))
        self.div = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
        self.px = apply_homography(self.true_h, self.div)

    def test_recovers_perspective_from_four_corners(self):
        corners = [0, 10, 88, 98]
        h = fit_homography(self.div[corners], self.px[corners])
        np.testing.assert_allclose(apply_homography(h, self.div), self.px, atol=1e-6)

    def test_inverse_direction(self):
        h_inv = fit_homography(self.px, self.div)
        np.testing.assert_allclose(apply_homography(h_inv, self.px), self.div, atol=1e-8)

    def test_rectify_copies_pixels_of_front_view(self):
        """정면 합성 화면을 펴면 격자 안의 원래 픽셀이 그대로 옮겨져야 한다."""
        spec = synth.make_screen_specs("C", 1, seed=4)[0]
        image = np.asarray(synth.render_screen(spec, synth.truth_waveform(spec)))
        points = synth.grid_control_points(spec, image.shape[1])
        calib = calibrate(points, (10, 8), spec.time_per_div, spec.volt_per_div, 0.0,
                          spec.volt_at_bottom)
        self.assertLess(calib.fit_rms_px, 1e-6)

        screen = rectify(image, calib)
        self.assertEqual(screen.px_per_div, spec.px_per_div)
        rows, cols = screen.rgb.shape[:2]
        top, left = synth.MARGIN_TOP, synth.MARGIN_LEFT
        np.testing.assert_allclose(screen.rgb, image[top:top + rows, left:left + cols], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
