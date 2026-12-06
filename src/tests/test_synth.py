"""정답 파형 생성기와 합성 화면 시험."""
import unittest

import numpy as np

from scopetau import synth


class Rk4GeneratorTest(unittest.TestCase):
    def test_rk4_matches_analytic_solution(self):
        tau = 1e-3
        t, v = synth.rk4_rc_response(0.0, 5.0, tau, 6 * tau, tau / 50)
        exact = synth.analytic_rc_response(t, 0.0, 5.0, tau)
        self.assertLess(np.max(np.abs(v - exact)), 1e-7)

    def test_euler_error_is_first_order(self):
        """3강: dt를 반으로 줄이면 오일러 합의 오차도 약 반으로 줄어든다."""
        tau = 1e-3
        errors = []
        for step in (tau / 20, tau / 40):
            t, v = synth.euler_rc_response(0.0, 1.0, tau, 3 * tau, step)
            errors.append(np.max(np.abs(v - synth.analytic_rc_response(t, 0.0, 1.0, tau))))
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.15)

    def test_truth_waveform_starts_flat_and_settles(self):
        spec = synth.make_screen_specs("U", 1, seed=3)[0]
        truth = synth.truth_waveform(spec)
        t_step = spec.step_div * spec.time_per_div
        swing = abs(spec.v_final - spec.v_start)
        self.assertTrue(np.all(truth.v[truth.t < t_step] == spec.v_start))
        self.assertAlmostEqual(truth.v[-1], spec.v_final, delta=0.01 * swing)
        self.assertLess(truth.max_abs_error_vs_analytic, 1e-9)


class ScreenSpecTest(unittest.TestCase):
    def test_specs_show_at_least_six_tau_after_step(self):
        for spec in synth.make_screen_specs("U", 12, seed=11):
            post_window = (synth.GRID_DIVISIONS[0] - spec.step_div) * spec.time_per_div
            self.assertGreaterEqual(post_window / spec.tau, 6.0 - 1e-9)
            self.assertTrue(1e-4 <= spec.tau < 1e-2)

    def test_excluded_pairs_are_not_reused(self):
        first = synth.make_screen_specs("A", 6, seed=1)
        used = {(s.r_ohm, s.c_farad) for s in first}
        second = synth.make_screen_specs("B", 12, seed=2, exclude_pairs=used)
        self.assertFalse(used & {(s.r_ohm, s.c_farad) for s in second})

    def test_rendered_trace_is_three_pixels_on_flat_part(self):
        spec = synth.make_screen_specs("U", 1, seed=5)[0]
        image = np.asarray(synth.render_screen(spec, synth.truth_waveform(spec)))
        u, v = spec.div_to_px(0.3, spec.volt_to_div(spec.v_start))
        column = image[:, int(u)]
        rows = np.flatnonzero(np.all(column == spec.trace_rgb, axis=1))
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(rows.mean() + 0.5, float(v), delta=0.5)


if __name__ == "__main__":
    unittest.main()
