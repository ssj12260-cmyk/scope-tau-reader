"""판독 보류 규칙. 정답 τ를 몰라도 사진만으로 계산할 수 있는 조건만 쓴다.

1. hold_reasons: 추적률, 기준선, 변화 크기, 끝부분 정착, 63.2% 교차 결측을 검사한다.
   임계값은 개발용 합성 자료(dev)로 정하고 최종 자료를 평가하기 전에 고정했다.
2. select_tau: 1을 통과한 구간에서 끝값을 고정한 적합과 최종 전압을 자유롭게 둔 적합을 비교해
   어느 값을 확정할지 정한다. 기존 최종 원본을 3τ·4τ로 자른 화면에서 오판독을 발견한 뒤 추가했고,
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
    """끝부분 정착 검사 결과. final_value는 끝부분 뒤쪽 절반의 중앙값(최종 전압 추정)이다."""

    final_value: float
    first_half_median: float
    rel_diff: float


def settle_check(t: np.ndarray, v: np.ndarray, t_start: float, v_start: float,
                 tail_fraction: float) -> SettleCheck:
    """구간 끝 tail_fraction 부분을 시간으로 반씩 나눠 두 중앙값을 비교한다.

    파형이 최종 전압에 도달했다면 두 중앙값이 거의 같고, 아직 변하는 중이면 차이가 난다.
    중앙값을 쓰는 이유는 추적이 튄 열 몇 개에 결과가 끌려가지 않게 하기 위해서다.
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
    """보류 사유 목록. 비어 있으면 판독한다."""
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
    """확정한 값·방법과 검증에 쓴 앞부분 적합값. 보류이면 최종값은 없다."""

    value: float = math.nan
    method: str | None = None
    prefix_tau: float = math.nan
    reason: str | None = None


def select_tau(rules: ReliabilityRules, t: np.ndarray, v: np.ndarray, t_start: float,
               tail_tau: float, free_tau: float) -> TauSelection:
    """기본 보류 검사를 통과한 구간에서 어느 종점 가정으로 τ를 확정할지 정한다.

    1. 관측 길이 T가 자유 적합 τ의 ln(10)배(1차 응답의 진행률 90%)보다 짧으면 보류한다.
    2. 끝값 고정 적합과 자유 적합이 limit(5%) 안에서 일치하면 끝값 고정 값(계획서의 기본 방법)을 쓴다.
    3. 다르면 끝값 가정이 틀렸을 수 있으므로 앞 80% 구간만으로 자유 적합을 다시 하고,
       전체 자유 적합과 limit 안에서 일치할 때만 자유 적합 값을 쓴다. 아니면 보류한다.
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
    span = window / free_tau
    if span < rules.min_model_span:
        return TauSelection(reason=f"자유 적합 기준 관측 길이 {span:.2f}τ < {rules.min_model_span:.2f}τ")
    if abs(tail_tau / free_tau - 1) <= limit:
        return TauSelection(tail_tau, "tail_fit")

    # 종점 가정에 민감하면, 관측 끝을 앞당긴 경우에도 자유 적합 τ가 유지되어야 한다.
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
