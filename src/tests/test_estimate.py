"""τ 추정 시험: 정확한 곡선, 손계산 대조, 황금분할 탐색."""
import math
import unittest

import numpy as np

from scopetau import estimate

TAU = 2e-3


def samples(v_start=1.0, v_final=6.0, n_tau=6.0, n=600):
    """잡음 없는 지수 응답 표본(t = 0은 빼고)과 열 번호."""
    t = np.linspace(0.0, n_tau * TAU, n)[1:]
    return t, estimate.exp_response(t, 0.0, v_start, v_final, TAU), np.arange(1, n)


class ExactCurveTest(unittest.TestCase):
    def test_all_methods_recover_tau_from_exact_curve(self):
        t, v, cols = samples()
        crossing = estimate.tau_by_632(t, v, cols, 0.0, 1.0, 6.0)
        self.assertAlmostEqual(crossing.tau / TAU, 1.0, delta=1e-3)
        self.assertEqual(crossing.gap_columns, 1)

        loglin = estimate.tau_by_log_linear(t, v, 0.0, 1.0, 6.0)
        self.assertAlmostEqual(loglin / TAU, 1.0, delta=1e-9)

        fit = estimate.tau_by_curve_fit(t, v, 0.0, 1.0, 6.0, tau_init=TAU * 3)
        self.assertAlmostEqual(fit.tau / TAU, 1.0, delta=1e-6)

        free = estimate.fit_free_final(t, v, 0.0, tau_init=TAU / 2)
        self.assertAlmostEqual(free.tau / TAU, 1.0, delta=1e-6)
        self.assertAlmostEqual(free.v_final, 6.0, delta=1e-6)

    def test_falling_curve_is_handled_the_same_way(self):
        t, v, cols = samples(v_start=4.0, v_final=-2.0)
        crossing = estimate.tau_by_632(t, v, cols, 0.0, 4.0, -2.0)
        fit = estimate.tau_by_curve_fit(t, v, 0.0, 4.0, -2.0, TAU)
        self.assertAlmostEqual(crossing.tau / TAU, 1.0, delta=1e-3)
        self.assertAlmostEqual(fit.tau / TAU, 1.0, delta=1e-6)


class HandCalculationTest(unittest.TestCase):
    def test_cut_at_one_tau_gives_051_tau(self):
        """1τ에서 잘린 파형의 마지막 값을 최종 전압으로 오인하면 63.2%법은 −ln[1 − (1 − e⁻¹)²]·τ."""
        t, v, cols = samples(n_tau=1.0, n=20001)
        wrong_final = v[-1]
        crossing = estimate.tau_by_632(t, v, cols, 0.0, 1.0, wrong_final)
        expected = -math.log(1 - (1 - math.exp(-1)) ** 2)
        # 손계산: (1 − e⁻¹)² = 0.39958, −ln(1 − 0.39958) = 0.5101
        self.assertAlmostEqual(expected, 0.5101, places=4)
        self.assertAlmostEqual(crossing.tau / TAU, expected, delta=1e-3)

    def test_no_crossing_returns_nan(self):
        t, v, cols = samples(n_tau=0.5)
        self.assertTrue(math.isnan(estimate.tau_by_632(t, v, cols, 0.0, 1.0, 6.0).tau))


class GoldenSectionTest(unittest.TestCase):
    def test_finds_parabola_minimum(self):
        minimum = estimate.golden_section_minimize(lambda x: (x - 1.3) ** 2, -5, 5)
        self.assertAlmostEqual(minimum, 1.3, places=6)


if __name__ == "__main__":
    unittest.main()
