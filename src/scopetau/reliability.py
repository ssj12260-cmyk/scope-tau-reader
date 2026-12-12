"""판독 보류 규칙. 정답 τ 없이 사진에서 계산할 수 있는 값만 쓴다.

hold_reasons의 임계값은 개발용 합성 자료(dev)로 정하고 최종 자료를 평가하기 전에 고정했다.
select_tau는 기존 최종 원본을 3τ·4τ로 자른 화면에서 오판독을 발견한 뒤 추가했고,
새 R·C 조합으로 따로 검증했다(src/run_boundary.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import estimate

SETTLE_FALLBACK_SAMPLES = 3  # 끝부분을 둘로 나눌 수 없을 때 최종 전압으로 쓸 마지막 표본 수
MIN_PREFIX_SAMPLES = 4       # 자유 적합의 매개변수 3개보다 많은 관측값이 필요하다


@dataclass(frozen=True)
class ReliabilityRules:
    min_valid_ratio: float = 0.90        # 구간 안에서 파형을 찾은 열의 비율
    settle_tail_fraction: float = 0.20   # 정착 여부를 볼 끝부분의 길이(구간 대비)
    settle_max_rel_diff: float = 0.03    # 끝부분을 반으로 나눈 두 중앙값의 차이 / 관측 전압 변화폭
    min_change_div: float = 0.5          # 관측 전압 변화가 이 칸 수보다 작으면 판독하지 않는다
    min_baseline_samples: int = 5        # 스텝 전 기준선 표본 수
    max_crossing_gap_columns: int = 2    # 63.2% 교차를 보간한 두 표본의 최대 열 간격
    tau_agreement_limit: float | None = 0.05  # 두 추정의 허용 상대차. None은 이전 규칙과의 비교용이다
    min_model_span: float = math.log(10)     # 1차 RC 모델에서 진행률 90%에 필요한 T/τ
    prefix_fraction: float = 0.80            # 관측 후반 20%를 빼도 자유 적합이 안정적인지 본다


DEFAULT_RULES = ReliabilityRules()


@dataclass
class SettleCheck:
    final_value: float  # 끝부분 뒤쪽 절반의 중앙값(최종 전압 추정)
    first_half_median: float
    rel_diff: float


def settle_check(t: np.ndarray, v: np.ndarray, t_start: float, v_start: float,
                 tail_fraction: float) -> SettleCheck:
    """구간 끝 tail_fraction 부분을 시간으로 반씩 나눠 두 중앙값을 비교한다.

    최종 전압에 도달했다면 두 값이 거의 같다. 중앙값을 써서 추적이 튄 열 몇 개에 끌려가지 않게 한다.
    """
    t_end = float(np.max(t))
    tail_begin = t_end - tail_fraction * (t_end - t_start)
    middle = 0.5 * (tail_begin + t_end)
    first = v[(t >= tail_begin) & (t < middle)]
    second = v[t >= middle]
    if len(first) == 0 or len(second) == 0:
        return SettleCheck(final_value=float(np.median(v[-SETTLE_FALLBACK_SAMPLES:])),
                           first_half_median=float("nan"), rel_diff=float("inf"))

    final_value = float(np.median(second))
    first_median = float(np.median(first))
    change = abs(final_value - v_start)
    rel_diff = abs(final_value - first_median) / change if change > 0 else float("inf")
    return SettleCheck(final_value=final_value, first_half_median=first_median, rel_diff=rel_diff)


def hold_reasons(rules: ReliabilityRules, *, valid_ratio: float, baseline_samples: int | None,
                 settle: SettleCheck, change_div: float, crossing_found: bool,
                 crossing_gap: int) -> list[str]:
    """비어 있으면 판독한다."""
    reasons = []
    if valid_ratio < rules.min_valid_ratio:
        reasons.append(f"추적 가능한 열 비율 {valid_ratio:.0%} < {rules.min_valid_ratio:.0%}")
    if baseline_samples is not None and baseline_samples < rules.min_baseline_samples:
        reasons.append("스텝 전 기준선이 보이지 않음")
    if change_div < rules.min_change_div:
        reasons.append(f"전압 변화가 {change_div:.2f}칸으로 너무 작음")
    if settle.rel_diff > rules.settle_max_rel_diff:
        reasons.append(f"최종 전압 미정착(끝부분 차이 {settle.rel_diff:.1%} > "
                       f"{rules.settle_max_rel_diff:.0%}) — 더 긴 시간 구간으로 다시 캡처")
    if not crossing_found:
        reasons.append("63.2% 지점이 화면에 없음")
    elif crossing_gap > rules.max_crossing_gap_columns:
        reasons.append(f"63.2% 교차점 주변 결측({crossing_gap}열 간격)")
    return reasons


@dataclass
class TauSelection:
    value: float = math.nan
    method: str | None = None
    prefix_tau: float = math.nan
    reason: str | None = None


def select_tau(rules: ReliabilityRules, t: np.ndarray, v: np.ndarray, t_start: float,
               tail_tau: float, free_tau: float) -> TauSelection:
    """끝값 고정 적합과 자유 적합 중 어느 값을 확정할지 정한다.

    두 값이 limit 안에서 맞으면 계획서의 기본 방법(끝값 고정)을 쓴다. 다르면 끝값 가정이 틀렸을 수 있으므로,
    관측 끝을 앞당겨도(앞 80%) 자유 적합이 유지될 때만 자유 적합 값을 쓴다.
    tau_agreement_limit = None은 이전 규칙(끝값 고정 값을 그대로 확정)을 재현할 때만 쓴다.
    """
    if not math.isfinite(tail_tau) or tail_tau <= 0:
        return TauSelection(reason="끝값 고정 적합에서 유효한 시정수를 얻을 수 없음")
    limit = rules.tau_agreement_limit
    if limit is None:
        return TauSelection(tail_tau, "tail_fit")
    if not math.isfinite(free_tau) or free_tau <= 0:
        return TauSelection(reason="최종 전압 자유 적합에서 유효한 시정수를 얻을 수 없음")

    window = float(t[-1] - t_start)
    # 1 - exp(-T/τ)가 90%에 이르는 최소 길이. 이 검사를 통과해도 끝전압 가정의 영향은 남는다.
    span = window / free_tau
    if span < rules.min_model_span:
        return TauSelection(reason=f"자유 적합 기준 관측 길이 {span:.2f}τ < {rules.min_model_span:.2f}τ")
    if abs(tail_tau / free_tau - 1) <= limit:
        return TauSelection(tail_tau, "tail_fit")

    # 같은 사진의 마지막 20%를 제외해도 자유 종점 τ가 유지되는지 본다.
    # 시간 범위를 줄인 민감도 검사이므로 정답 오차나 독립 표본의 신뢰구간을 뜻하지 않는다.
    prefix = t <= t_start + rules.prefix_fraction * window
    if np.count_nonzero(prefix) < MIN_PREFIX_SAMPLES:
        return TauSelection(reason="앞부분 표본이 부족해 자유 적합 안정성을 확인할 수 없음")
    prefix_tau = estimate.fit_free_final(t[prefix], v[prefix], t_start, free_tau).tau
    if not math.isfinite(prefix_tau) or prefix_tau <= 0:
        return TauSelection(reason="앞부분 자유 적합에서 유효한 시정수를 얻을 수 없음")
    difference = abs(prefix_tau / free_tau - 1)
    if difference > limit:
        return TauSelection(prefix_tau=prefix_tau,
                            reason=f"앞 {rules.prefix_fraction:.0%}와 전체의 자유 적합 차이 "
                                   f"{difference:.1%} > {limit:.0%}")
    return TauSelection(free_tau, "free_fit", prefix_tau)
