"""판독 보류 규칙. 정답 τ를 몰라도 사진만으로 계산할 수 있는 조건만 쓴다.

임계값은 개발용 합성 자료(dev)로만 확인하고, 최종 자료를 평가하기 전에 고정했다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SETTLE_FALLBACK_SAMPLES = 3  # 끝부분을 둘로 나눌 수 없을 때 최종 전압으로 쓸 마지막 표본 수


@dataclass(frozen=True)
class ReliabilityRules:
    min_valid_ratio: float = 0.90        # 구간 안에서 파형을 찾은 열의 비율
    settle_tail_fraction: float = 0.20   # 정착 여부를 볼 끝부분의 길이(구간 대비)
    settle_max_rel_diff: float = 0.03    # 끝부분을 반으로 나눈 두 중앙값의 차이 / 관측 전압 변화폭
    min_change_div: float = 0.5          # 관측 전압 변화가 이 칸 수보다 작으면 판독하지 않는다
    min_baseline_samples: int = 5        # 스텝 전 기준선 표본 수
    max_crossing_gap_columns: int = 2    # 63.2% 교차를 보간한 두 표본의 최대 열 간격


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
