"""계단 응답 V(t) = Vf + (Vs − Vf)·exp(−(t − ts)/τ)에서 τ를 구하는 방법들.

63.2% 판독법은 사람이 화면에서 읽는 방식이다. 로그 직선(4-2강 Drill 2)과 전체 곡선 최소제곱은
63.2%법과 같은 Vs, Vf, ts를 써서 공정하게 비교한다. fit_free_final은 확장으로 Vs, Vf까지 함께 맞춘다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .calibrate import solve_normal_equations

E_FOLD_FRACTION = 1.0 - math.exp(-1.0)   # 0.6321…: 1τ가 지났을 때의 진행률
LOG_FIT_PROGRESS_RANGE = (0.05, 0.90)    # 로그를 취하면 잡음이 커지는 양 끝은 뺀다
SEARCH_HALF_WIDTH = math.log(10.0)       # 황금분할 탐색 구간: 시작값의 1/10 ~ 10배
SEARCH_WIDEN_FACTOR = 3                  # 최소점이 구간 끝이면 구간을 3배로 넓혀 한 번 더 찾는다
EDGE_MARGIN = 1e-3                       # ln τ 기준으로 이만큼 안쪽이면 '구간 끝이 아님'
GOLDEN_TOLERANCE = 1e-7
GOLDEN_MAX_ITER = 300
FALLBACK_TAU_DIVISOR = 3.0               # 시작값이 없으면 (관측 구간 길이 / 3)을 τ로 가정


def normalized_progress(v: np.ndarray, v_start: float, v_final: float) -> np.ndarray:
    """시작 전압 0 → 최종 전압 1. 충전과 방전을 같은 식으로 다룬다."""
    change = v_final - v_start
    if change == 0:  # 변화가 없으면 진행률을 정할 수 없다
        return np.full(np.shape(v), np.nan)
    return (np.asarray(v, dtype=float) - v_start) / change


def exp_response(t: np.ndarray, t_start: float, v_start: float, v_final: float,
                 tau: float) -> np.ndarray:
    return v_final + (v_start - v_final) * np.exp(-(np.asarray(t, dtype=float) - t_start) / tau)


@dataclass
class Crossing:
    tau: float
    time: float
    gap_columns: int  # 교차를 보간한 두 표본의 열 간격(1이면 이웃한 열)


def tau_by_632(t: np.ndarray, v: np.ndarray, columns: np.ndarray, t_start: float,
               v_start: float, v_final: float) -> Crossing:
    progress = normalized_progress(v, v_start, v_final)
    above = np.flatnonzero(progress >= E_FOLD_FRACTION)
    if len(above) == 0:
        return Crossing(math.nan, math.nan, 0)

    k = int(above[0])
    if k == 0:  # 첫 표본이 이미 63.2%를 넘었다면 시작점 (ts, 0)과 잇는다
        t_prev, p_prev, gap = t_start, 0.0, 1
    else:
        t_prev, p_prev, gap = t[k - 1], progress[k - 1], int(columns[k] - columns[k - 1])
    t_cross = t_prev + (E_FOLD_FRACTION - p_prev) * (t[k] - t_prev) / (progress[k] - p_prev)
    return Crossing(tau=float(t_cross - t_start), time=float(t_cross), gap_columns=gap)


def tau_by_log_linear(t: np.ndarray, v: np.ndarray, t_start: float, v_start: float,
                      v_final: float) -> float:
    """ln((Vf − V)/(Vf − Vs)) = ln b + a (t − ts)를 정규방정식으로 맞추고 τ = −1/a."""
    progress = normalized_progress(v, v_start, v_final)
    low, high = LOG_FIT_PROGRESS_RANGE
    use = (progress > low) & (progress < high)
    if np.count_nonzero(use) < 3:
        return math.nan
    x = np.asarray(t, dtype=float)[use] - t_start
    z = np.log(1.0 - progress[use])
    slope, _intercept = solve_normal_equations(np.column_stack([x, np.ones_like(x)]), z)
    return float(-1.0 / slope) if slope < 0 else math.nan


def golden_section_minimize(func, lo: float, hi: float, tol: float = GOLDEN_TOLERANCE,
                            max_iter: int = GOLDEN_MAX_ITER) -> float:
    """단봉 함수의 최소점. 황금비로 점을 놓으면 구간을 줄인 뒤에도 안쪽 점 하나를 다시 쓸 수 있다."""
    ratio = (math.sqrt(5.0) - 1.0) / 2.0  # 0.618…
    a, b = lo, hi
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = func(c), func(d)
    for _ in range(max_iter):
        if b - a < tol:
            break
        if fc < fd:      # 최소점은 [a, d] 안에 있다
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = func(c)
        else:            # 최소점은 [c, b] 안에 있다
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = func(d)
    return 0.5 * (a + b)


def _minimize_over_log_tau(sse, tau_init: float) -> float:
    """ln τ 축에서 찾으면 0.1배와 10배가 같은 거리가 되어 τ의 크기와 관계없이 같은 방식으로 찾는다."""
    center = math.log(tau_init)
    for half_width in (SEARCH_HALF_WIDTH, SEARCH_WIDEN_FACTOR * SEARCH_HALF_WIDTH):
        lo, hi = center - half_width, center + half_width
        best = golden_section_minimize(lambda u: sse(math.exp(u)), lo, hi)
        if lo + EDGE_MARGIN < best < hi - EDGE_MARGIN:
            return math.exp(best)
        center = best
    return math.exp(best)


def _starting_tau(t: np.ndarray, t_start: float, tau_init: float) -> float:
    if math.isfinite(tau_init) and tau_init > 0:
        return tau_init
    return max((float(np.max(t)) - t_start) / FALLBACK_TAU_DIVISOR, 1e-12)


@dataclass
class CurveFit:
    tau: float
    rmse: float  # 전압 잔차의 RMS(V)


def tau_by_curve_fit(t: np.ndarray, v: np.ndarray, t_start: float, v_start: float,
                     v_final: float, tau_init: float) -> CurveFit:
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    def sse(tau: float) -> float:
        return float(np.sum((v - exp_response(t, t_start, v_start, v_final, tau)) ** 2))

    tau = _minimize_over_log_tau(sse, _starting_tau(t, t_start, tau_init))
    return CurveFit(tau=tau, rmse=math.sqrt(sse(tau) / len(t)))


@dataclass
class FreeFinalFit:
    tau: float
    v_start: float
    v_final: float
    rmse: float


def fit_free_final(t: np.ndarray, v: np.ndarray, t_start: float, tau_init: float) -> FreeFinalFit:
    """τ를 정하면 V = Vf + A·exp(−(t − ts)/τ)는 (Vf, A)에 대한 1차식이므로 정규방정식으로 풀고,
    그 잔차제곱합을 다시 τ에 대해 최소화한다(변수 분리 최소제곱).

    최종 전압이 화면에 다 보이지 않아도 곡선이 휘는 모양으로 Vf를 추정하지만, 짧은 구간에서는 잡음에 민감하다.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    def linear_part(tau: float):
        design = np.column_stack([np.ones_like(t), np.exp(-(t - t_start) / tau)])
        coef = solve_normal_equations(design, v)
        return coef, float(np.sum((design @ coef - v) ** 2))

    def sse(tau: float) -> float:
        try:
            return linear_part(tau)[1]
        except np.linalg.LinAlgError:  # τ가 너무 작거나 커서 두 열이 거의 같아진 경우
            return math.inf

    tau = _minimize_over_log_tau(sse, _starting_tau(t, t_start, tau_init))
    try:
        (v_final, amplitude), total = linear_part(tau)
    except np.linalg.LinAlgError:  # 거의 평평한 구간에서 탐색이 풀 수 없는 τ에 멈춘 경우
        return FreeFinalFit(tau=math.nan, v_start=math.nan, v_final=math.nan, rmse=math.nan)
    return FreeFinalFit(tau=tau, v_start=float(v_final + amplitude), v_final=float(v_final),
                        rmse=math.sqrt(total / len(t)))
