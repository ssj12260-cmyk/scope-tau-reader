"""실측 사진 검사: 정답 τ를 모르는 사진에서 결과를 믿을 수 있는지 따로 확인하는 도구.

- find_edges: 사각파의 급변(세로선) 위치를 찾는다. 같은 방향 급변 사이의 간격은 입력 주기이므로
  함수발생기 주파수(1 kHz → 1 ms)와 비교하면 시간축 보정(호모그래피 + 입력 시간 감도)을 검사할 수 있다.
- find_cursor_levels: 화면의 가로 커서선(Y1, Y2) 위치를 찾는다. 오실로스코프가 표시한 커서 전압과
  비교하면 전압축 보정을 검사할 수 있다.
- monte_carlo: 눈금 대응점을 σ 픽셀씩 흔들어 다시 분석해, 눈금을 찍는 오차가 τ에 주는 영향을
  본다(5강 몬테카를로).
- LabReference.band: R(DMM 측정값), C(공칭값 ± 허용오차), 함수발생기 출력 저항 범위로 τ의 기준 범위를 낸다.
- tau_with_final_voltage: 최종 전압을 이론값(클램퍼: 0 V)으로 고정했을 때의 τ(진단용).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import estimate
from .analysis import EDGE_STEP_MIN_DIV, STATUS_READ, AnalysisConfig, SegmentResult, analyze
from .calibrate import RectifiedScreen
from .trace import Trace

MIN_EDGE_JUMP_DIV = 1.5     # 급변 앞뒤 높이 차가 이보다 작으면 급변으로 보지 않는다
EDGE_GROUP_GAP = 3          # 급변 후보 열이 이 간격 안에 붙어 있으면 한 급변으로 묶는다
LEVEL_SAMPLES = 3           # 급변 앞뒤 높이를 잴 때 쓰는 표본 수
CURSOR_MIN_BRIGHTNESS = 150.0
CURSOR_MIN_COVERAGE = 0.08  # 한 행에서 커서 색 픽셀의 비율이 이 이상이면 커서선 후보
N_CURSORS = 2               # 커서 Y1, Y2
METHODS = ("tau_632", "tau_loglin", "tau_fit", "tau_free", "reported_tau")


# =====================================================================================
# 1. 사각파 급변과 주기
# =====================================================================================
@dataclass
class Edge:
    gx: float           # 급변 위치(칸)
    rising: bool        # 위로 뛰는 급변이면 True
    jump_div: float     # 급변 앞뒤 높이 차(칸)


def find_edges(trace: Trace) -> list[Edge]:
    """이웃한 표본 사이 높이가 크게 뛰는 곳(3강 차분)을 묶어 급변 위치와 방향을 찾는다.

    세로선이 지나는 열은 높이가 두 수준의 중간쯤으로 읽히므로 한 급변이 두세 번의 큰 차로 나뉜다.
    붙어 있는 후보를 한 급변으로 묶고, 묶음 앞뒤 표본의 중앙값 차로 급변의 크기를 잰다.
    """
    valid = np.flatnonzero(trace.valid)
    steps = np.abs(np.diff(trace.gy[valid])) >= EDGE_STEP_MIN_DIV
    candidates = valid[1:][steps]  # 큰 차가 난 뒤쪽 열

    edges = []
    for group in _consecutive_groups(candidates, EDGE_GROUP_GAP):
        before = valid[valid < group[0]][-LEVEL_SAMPLES - 1:-1]  # 급변 직전 열(중간값일 수 있음)은 뺀다
        after = valid[valid >= group[-1]][:LEVEL_SAMPLES]
        if len(before) < LEVEL_SAMPLES or len(after) < LEVEL_SAMPLES:
            continue  # 사진 끝(격자 테두리)에 걸친 급변은 앞뒤 높이를 제대로 잴 수 없다
        jump = float(np.median(trace.gy[after]) - np.median(trace.gy[before]))
        if abs(jump) >= MIN_EDGE_JUMP_DIV:
            position = float(np.mean(trace.gx[[group[0] - 1, group[-1]]]))
            edges.append(Edge(gx=position, rising=jump > 0, jump_div=jump))
    return edges


def _consecutive_groups(indices: np.ndarray, max_gap: int = 1) -> list[np.ndarray]:
    """간격이 max_gap 이하로 붙은 번호끼리 묶는다. 예: [3, 4, 5, 9, 10] → [[3, 4, 5], [9, 10]]"""
    if len(indices) == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > max_gap) + 1
    return np.split(indices, breaks)


def edge_periods(edges: list[Edge]) -> list[float]:
    """같은 방향 급변 사이의 간격(칸) 목록."""
    periods = []
    for rising in (False, True):
        positions = [e.gx for e in edges if e.rising == rising]
        periods += [float(p) for p in np.diff(positions)]
    return periods


@dataclass
class PeriodCheck:
    """사진에서 잰 입력 주기와 함수발생기 설정 주기의 비교."""

    periods_s: list[float]
    expected_s: float

    @property
    def errors_pct(self) -> list[float]:
        return [100 * (p - self.expected_s) / self.expected_s for p in self.periods_s]

    @property
    def worst_error_pct(self) -> float:
        return max((abs(e) for e in self.errors_pct), default=math.nan)


def check_period(edges: list[Edge], time_per_div: float, frequency_hz: float) -> PeriodCheck:
    return PeriodCheck(periods_s=[p * time_per_div for p in edge_periods(edges)],
                       expected_s=1.0 / frequency_hz)


# =====================================================================================
# 2. 커서선
# =====================================================================================
def find_cursor_levels(screen: RectifiedScreen, n_cursors: int = N_CURSORS) -> list[float]:
    """펴진 화면에서 가로 커서선의 세로 위치(gy, 칸)를 위에서부터 찾는다.

    커서는 주황 점선이고 가운데가 과노출되어도 빨강 채널이 가장 크다(같아도 됨).
    파형(초록이 가장 큼)은 빠진다. 사진에 따라 격자선 일부도 빨강이 근소하게 클 수 있으므로,
    후보 선 가운데 '행별 비율의 합'이 가장 큰 n_cursors개만 커서로 본다.
    세로 트리거 선은 한 행에서 몇 열만 차지하므로 행별 비율에 거의 영향이 없다.
    """
    rgb = screen.rgb
    red_dominant = (rgb[..., 0] >= rgb[..., 1]) & (rgb[..., 0] >= rgb[..., 2])
    bright = rgb.max(axis=-1) >= CURSOR_MIN_BRIGHTNESS
    mask = red_dominant & bright & screen.inside
    coverage = mask.mean(axis=1)

    groups = _consecutive_groups(np.flatnonzero(coverage >= CURSOR_MIN_COVERAGE))
    strongest = sorted(groups, key=lambda rows: coverage[rows].sum(), reverse=True)[:n_cursors]
    levels = []
    for rows in strongest:
        weights = coverage[rows]
        center_row = float(np.sum(rows * weights) / np.sum(weights))  # 비율로 가중한 가운데 행
        levels.append(float(screen.gy_of_row(center_row)))
    return sorted(levels, reverse=True)


@dataclass
class CursorCheck:
    """사진에서 찾은 커서 전압과 오실로스코프 표시값(위에서부터 Y1, Y2)의 비교."""

    measured_v: list[float]
    readout_v: list[float]

    @property
    def level_errors_v(self) -> list[float]:
        return [m - r for m, r in zip(self.measured_v, self.readout_v)]

    @property
    def delta_measured_v(self) -> float:
        return self.measured_v[1] - self.measured_v[0]

    @property
    def delta_readout_v(self) -> float:
        return self.readout_v[1] - self.readout_v[0]

    @property
    def delta_error_pct(self) -> float:
        """ΔY = Y2 − Y1의 상대오차. 0 V 기준점과 무관하므로 전압 감도 검사에 알맞다."""
        return 100 * (self.delta_measured_v - self.delta_readout_v) / abs(self.delta_readout_v)


def check_cursors(levels_gy: list[float], volt_of, readout_v: list[float]) -> CursorCheck:
    """커서 높이(칸)를 전압으로 바꿔 표시값과 비교한다. 커서를 두 개 찾지 못하면 ValueError."""
    if len(levels_gy) != len(readout_v):
        raise ValueError(f"커서를 {len(readout_v)}개 찾아야 하는데 {len(levels_gy)}개를 찾았습니다")
    return CursorCheck(measured_v=[float(volt_of(g)) for g in levels_gy],
                       readout_v=sorted(readout_v, reverse=True))


# =====================================================================================
# 3. 기준 τ 범위
# =====================================================================================
@dataclass
class ReferenceBand:
    nominal: float   # 보고서 방식 τ = R·C(공칭)
    low: float       # R·C·(1 − 허용오차), 함수발생기 출력 저항 0 Ω
    high: float      # (R + 출력 저항 최댓값)·C·(1 + 허용오차)

    def contains(self, tau: float) -> bool:
        return math.isfinite(tau) and self.low <= tau <= self.high


@dataclass
class LabReference:
    """실측 사진의 기준 정보(data/lab/reference.json). 사진마다 R(DMM)과 커서 표시값이 있다."""

    source: str                      # 자료 출처
    capacitance_f: float
    capacitance_tolerance: float
    source_ohm_range: tuple[float, float]
    frequency_hz: float
    theory_final_v: float            # 다이오드가 꺼진 동안 출력이 다가가는 전압(이론값)
    photos: dict[str, dict]

    @classmethod
    def load(cls, path: str | Path) -> "LabReference":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(source=str(data["source"]),
                   capacitance_f=float(data["capacitor"]["nominal_f"]),
                   capacitance_tolerance=float(data["capacitor"]["tolerance"]),
                   source_ohm_range=tuple(data["source_resistance_ohm"]),
                   frequency_hz=float(data["input"]["frequency_hz"]),
                   theory_final_v=float(data["theory_final_v"]),
                   photos=data["photos"])

    def band(self, photo: str) -> ReferenceBand:
        """방전 경로의 저항은 R + 함수발생기 출력 저항이므로 τ = (R + Rs)·C 의 가능한 범위를 낸다."""
        r_ohm, c = float(self.photos[photo]["r_ohm"]), self.capacitance_f
        low = (r_ohm + self.source_ohm_range[0]) * c * (1 - self.capacitance_tolerance)
        high = (r_ohm + self.source_ohm_range[1]) * c * (1 + self.capacitance_tolerance)
        return ReferenceBand(nominal=r_ohm * c, low=low, high=high)

    def cursor_readouts(self, photo: str) -> list[float]:
        info = self.photos[photo]
        return [float(info["cursor_y1_v"]), float(info["cursor_y2_v"])]


def tau_with_final_voltage(seg: SegmentResult, v_final: float) -> float:
    """같은 표본·시작점에서 최종 전압만 v_final로 고정하고 전체 곡선 최소제곱 τ를 다시 구한다.

    클램퍼는 다이오드가 꺼진 동안 출력이 0 V를 향해 지수적으로 변하므로(이론), v_final = 0을 넣으면
    '이론 가정 τ'가 된다. 사진으로 확인한 최종 전압이 아니므로 진단값으로만 쓴다.
    """
    if not len(seg.samples_t):
        return math.nan
    initial = estimate.tau_by_log_linear(seg.samples_t, seg.samples_v, seg.t_start, seg.v_start,
                                         v_final)
    fit = estimate.tau_by_curve_fit(seg.samples_t, seg.samples_v, seg.t_start, seg.v_start,
                                    v_final, initial)
    return fit.tau


# =====================================================================================
# 4. 눈금 대응점 몬테카를로
# =====================================================================================
def _corner_points(points: list[dict], divisions: tuple[int, int]) -> list[dict]:
    corners = {(0, 0), (divisions[0], 0), (0, divisions[1]), (divisions[0], divisions[1])}
    return [p for p in points if tuple(p["div"]) in corners]


def perturbed_config(config: AnalysisConfig, sigma_px: float, rng: np.random.Generator,
                     corners_only: bool = False) -> AnalysisConfig:
    """대응점 픽셀 위치에 표준편차 sigma_px의 가우시안 오차를 더한 설정.

    corners_only=True이면 사람이 네 모서리만 찍은 경우를 흉내 낸다(대응점 4개).
    """
    points = config.control_points
    if corners_only:
        points = _corner_points(points, config.divisions)
    noisy = [{"px": [p["px"][0] + rng.normal(0, sigma_px), p["px"][1] + rng.normal(0, sigma_px)],
              "div": p["div"]} for p in points]
    return replace(config, control_points=noisy)


@dataclass
class MonteCarloResult:
    """구간 하나의 몬테카를로 결과."""

    tau: dict[str, np.ndarray]   # 방법 이름(METHODS) → 실행마다의 τ
    v_start: np.ndarray          # 실행마다의 시작 전압(τ가 무엇에 민감한지 볼 때 쓴다)
    chosen: list[str | None]     # 실행마다 확정에 쓴 방법(tail_fit·free_fit, 보류는 None)
    read_runs: int               # '판독'으로 판정된 실행 수
    n_runs: int

    def adopted(self, method: str) -> np.ndarray:
        """그 방법으로 값을 확정한 실행들의 τ."""
        mask = np.array([chosen == method for chosen in self.chosen], dtype=bool)
        return self.tau["reported_tau"][mask]


def monte_carlo(image: np.ndarray, config: AnalysisConfig, sigma_px: float, n_runs: int,
                seed: int, corners_only: bool = False) -> dict[str, MonteCarloResult]:
    """구간 이름 → 몬테카를로 결과. 시드를 정해 두어 같은 결과를 다시 얻을 수 있다."""
    rng = np.random.default_rng(seed)
    taus = {seg.label: {m: [] for m in METHODS} for seg in config.segments}
    starts = {seg.label: [] for seg in config.segments}
    chosen = {seg.label: [] for seg in config.segments}
    reads = {seg.label: 0 for seg in config.segments}
    for _ in range(n_runs):
        result = analyze(image, perturbed_config(config, sigma_px, rng, corners_only))
        for seg in result.segments:
            reads[seg.label] += seg.status == STATUS_READ
            starts[seg.label].append(seg.v_start)
            chosen[seg.label].append(seg.reported_method)
            for method in METHODS:
                taus[seg.label][method].append(getattr(seg, method))
    return {label: MonteCarloResult(tau={m: np.array(v) for m, v in methods.items()},
                                    v_start=np.array(starts[label]), chosen=chosen[label],
                                    read_runs=reads[label], n_runs=n_runs)
            for label, methods in taus.items()}
