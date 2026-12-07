"""한 장 분석: 설정 읽기 → 축 보정 → 화면 펴기 → 파형 추적 → 구간마다 τ 추정과 판독 판정.

이 모듈은 정답(τ, 생성 전압)을 전혀 읽지 않는다. 입력은 사진과 사용자가 정한 설정뿐이다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import estimate
from .bmp_io import read_bmp24
from .calibrate import RectifiedScreen, ScreenCalibration, apply_homography, calibrate, rectify
from .reliability import DEFAULT_RULES, ReliabilityRules, TauSelection, hold_reasons, select_tau, settle_check
from .trace import Trace, TraceColor, extract_trace

STEP_GUARD_COLUMNS = 1      # 스텝 바로 옆 열은 세로선이 지나므로 쓰지 않는다
EDGE_SEARCH_HALF_DIV = 0.3  # 급변 지점을 찾는 범위: 설정한 시작 위치 ± 0.3칸
EDGE_STEP_MIN_DIV = 0.3     # 이웃한 두 표본의 높이 차가 이 이상이면 급변(세로선) 위로 본다
                            # (지수 곡선은 보통 한 열에 0.1칸 미만으로 변한다)
SMOOTH_STEPS = 3            # 그 뒤로 이만큼 연속해서 매끄럽게 이어져야 곡선 위의 첫 표본으로 본다
MIN_SEGMENT_SAMPLES = 3     # 구간 하나에 필요한 최소 표본 수
STATUS_READ, STATUS_HOLD = "판독", "보류"


# =====================================================================================
# 1. 설정
# =====================================================================================
@dataclass(frozen=True)
class SegmentSpec:
    """분석할 구간.

    mode = 'step': start_div에서 스텝이 일어난다. 그 앞 baseline_div칸 기준선의 중앙값이 시작 전압이다.
    mode = 'jump': start_div 근처의 급변(세로선)을 찾아 그 직후 첫 표본을 시작점으로 쓴다.
                   지수함수는 시작 시각을 옮겨도 τ가 같으므로 급변 직후부터 맞춰도 된다.
    """

    label: str
    mode: str
    start_div: float
    end_div: float | None = None  # None이면 사진 오른쪽 끝까지
    baseline_div: float = 1.0


@dataclass
class AnalysisConfig:
    """분석 설정 JSON의 내용. 사용자가 사진을 보고 정하는 값만 들어 있다."""

    image_path: Path
    control_points: list[dict]       # [{"px": [u, v], "div": [gx, gy]}, …]
    divisions: tuple[int, int]
    time_per_div: float
    volt_per_div: float
    time_at_left: float
    volt_at_bottom: float
    trace: TraceColor
    segments: list[SegmentSpec]
    rectified_px_per_div: int | None = None
    zero_volt_px: tuple[float, float] | None = None  # 사진 속 0 V 표시(채널 접지 기호)의 위치

    @classmethod
    def from_dict(cls, data: dict, base_dir: Path) -> "AnalysisConfig":
        scale = data["scale"]
        return cls(
            image_path=(base_dir / data["image"]).resolve(),
            control_points=data["grid"]["control_points"],
            divisions=tuple(data["grid"].get("divisions", (10, 8))),
            time_per_div=float(scale["time_per_div"]),
            volt_per_div=float(scale["volt_per_div"]),
            time_at_left=float(scale.get("time_at_left", 0.0)),
            volt_at_bottom=float(scale.get("volt_at_bottom", 0.0)),
            trace=_trace_color(data["trace"]),
            segments=[SegmentSpec(**seg) for seg in data["segments"]],
            rectified_px_per_div=data.get("rectified_px_per_div"),
            zero_volt_px=tuple(scale["zero_volt_px"]) if "zero_volt_px" in scale else None,
        )

    @classmethod
    def load(cls, path: str | Path) -> "AnalysisConfig":
        """설정 JSON을 읽는다. 사진 경로는 JSON 파일이 있는 폴더 기준이다."""
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)


def _trace_color(trace: dict) -> TraceColor:
    """설정의 "trace" 항목. 색 외의 값은 생략하면 TraceColor의 기본값을 쓴다."""
    return TraceColor(
        rgb=tuple(trace["color"]),
        max_chroma_distance=float(trace.get("max_chroma_distance",
                                            TraceColor.max_chroma_distance)),
        min_brightness=float(trace.get("min_brightness", TraceColor.min_brightness)),
        min_run_px=int(trace.get("min_run_px", TraceColor.min_run_px)),
        mode=str(trace.get("mode", TraceColor.mode)),
    )


def load_image(path: str | Path) -> np.ndarray:
    """BMP는 직접 구현한 읽기 함수로, 그 밖의 형식(PNG, JPEG)은 Pillow로 읽는다."""
    path = Path(path)
    if path.suffix.lower() == ".bmp":
        return read_bmp24(path)
    return np.asarray(Image.open(path).convert("RGB"))


# =====================================================================================
# 2. 결과
# =====================================================================================
@dataclass
class SegmentResult:
    """구간 하나의 분석 결과. 시간은 s, 전압은 V 단위다."""

    label: str
    mode: str
    status: str                  # "판독" 또는 "보류"
    reasons: list[str]           # 보류 사유(판독이면 빈 목록)
    t_start: float = math.nan
    v_start: float = math.nan
    v_final: float = math.nan    # 끝부분 중앙값으로 정한 최종 전압
    tau_632: float = math.nan
    tau_fit: float = math.nan    # 관측 끝값 고정 적합(진단값)
    tau_loglin: float = math.nan
    tau_free: float = math.nan
    v_final_free: float = math.nan          # 자유 적합이 추정한 최종 전압
    v_start_free: float = math.nan
    crossing_time: float = math.nan
    crossing_gap: int = 0
    valid_ratio: float = 0.0
    n_samples: int = 0
    settle_rel_diff: float = math.nan
    change_div: float = math.nan
    fit_rmse_v: float = math.nan
    window_s: float = math.nan   # 시작점부터 마지막 표본까지의 시간
    reported_tau: float = math.nan          # 최종값(보류는 nan, JSON은 null)
    reported_method: str | None = None     # tail_fit 또는 free_fit
    tau_prefix: float = math.nan            # 앞부분 재적합을 수행했을 때만 채운다
    samples_t: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))
    samples_v: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    @property
    def is_read(self) -> bool:
        return self.status == STATUS_READ

    def summary(self) -> dict:
        """CSV·JSON에 쓸 값(표본 배열은 뺀다)."""
        keys = ["label", "mode", "status", "reported_tau", "reported_method", "tau_prefix",
                "t_start", "v_start", "v_final", "tau_632", "tau_fit",
                "tau_loglin", "tau_free", "v_start_free", "v_final_free", "crossing_time", "crossing_gap",
                "valid_ratio", "n_samples", "settle_rel_diff", "change_div", "fit_rmse_v",
                "window_s"]
        row = {k: getattr(self, k) for k in keys}
        row["reasons"] = " / ".join(self.reasons)
        return row


@dataclass
class AnalysisResult:
    config: AnalysisConfig
    calibration: ScreenCalibration
    screen: RectifiedScreen
    trace: Trace
    segments: list[SegmentResult]


# =====================================================================================
# 3. 구간 시작점 찾기
# =====================================================================================
@dataclass
class _SegmentStart:
    columns: np.ndarray            # 구간에 속하는 '사진 안' 열(파형을 못 찾은 열 포함)
    t_start: float
    v_start: float                 # step 모드에서 기준선이 없으면 nan
    baseline_samples: int | None   # step 모드의 기준선 표본 수. jump 모드는 None


def _segment_columns(trace: Trace, start_div: float, end_div: float | None,
                     guard: int) -> np.ndarray:
    """start_div 뒤 guard열부터 end_div(없으면 사진 끝)까지의 '사진 안' 열."""
    view = np.flatnonzero(trace.in_view)
    last_gx = trace.gx[view[-1]] if len(view) else -math.inf
    end = last_gx if end_div is None else min(end_div, last_gx)
    after_start = trace.gx > start_div + guard / trace.px_per_div - 1e-9
    before_end = trace.gx <= end + 1e-9
    return np.flatnonzero(trace.in_view & after_start & before_end)


def _start_after_step(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec) -> _SegmentStart:
    """스텝 시각은 설정값을 쓰고, 시작 전압은 스텝 앞 기준선의 중앙값으로 정한다."""
    columns = _segment_columns(trace, spec.start_div, spec.end_div, STEP_GUARD_COLUMNS)
    guard_div = STEP_GUARD_COLUMNS / trace.px_per_div
    in_baseline = ((trace.gx >= spec.start_div - spec.baseline_div)
                   & (trace.gx < spec.start_div - guard_div))
    base = np.flatnonzero(trace.valid & in_baseline)
    v_start = float(np.median(calib.volt_of(trace.gy[base]))) if len(base) else math.nan
    return _SegmentStart(columns, float(calib.time_of(spec.start_div)), v_start, len(base))


def _jump_start_column(trace: Trace, spec: SegmentSpec) -> int | None:
    """급변 직후 첫 열(3강 차분).

    설정 위치 ± 0.3칸에서 이웃 표본의 높이 차가 가장 큰 곳을 급변으로 본다. 세로선이 지나는 몇 열은
    두 수준 사이 아무 높이로나 읽히고, 그중 이웃한 두 열이 우연히 비슷한 높이일 수도 있다.
    그래서 뒤따르는 SMOOTH_STEPS번의 차가 모두 EDGE_STEP_MIN_DIV보다 작은(곡선이 매끄럽게
    이어지는) 첫 표본을 시작점으로 쓴다.
    """
    valid = np.flatnonzero(trace.valid)
    steps = np.abs(np.diff(trace.gy[valid]))  # steps[p]: p번째와 p+1번째 표본의 높이 차
    near = np.flatnonzero((np.abs(trace.gx[valid[:-1]] - spec.start_div) <= EDGE_SEARCH_HALF_DIV)
                          & (np.diff(valid) == 1) & (steps >= EDGE_STEP_MIN_DIV))
    if len(near) == 0:
        return None
    pos = int(near[np.argmax(steps[near])]) + 1  # 가장 큰 차 바로 뒤 표본
    while pos < len(steps) and np.any(steps[pos:pos + SMOOTH_STEPS] >= EDGE_STEP_MIN_DIV):
        pos += 1  # 아직 세로선 위: 다음 표본으로
    return int(valid[pos])


def _start_after_jump(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec) -> _SegmentStart | None:
    """급변 직후 첫 표본을 시작점(시각·전압)으로 쓴다."""
    columns = _segment_columns(trace, spec.start_div - EDGE_SEARCH_HALF_DIV, spec.end_div, 0)
    first = _jump_start_column(trace, spec)
    if first is None:
        return None
    t_start = float(calib.time_of(trace.gx[first]))
    v_start = float(calib.volt_of(trace.gy[first]))
    return _SegmentStart(columns[columns >= first], t_start, v_start, None)


def _find_start(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec) -> _SegmentStart | None:
    if spec.mode == "step":
        return _start_after_step(trace, calib, spec)
    if spec.mode == "jump":
        return _start_after_jump(trace, calib, spec)
    raise ValueError(f"알 수 없는 구간 종류: {spec.mode}")


# =====================================================================================
# 4. τ 추정과 판독 판정
# =====================================================================================
@dataclass
class _TauEstimates:
    crossing: estimate.Crossing
    loglin: float
    fit: estimate.CurveFit
    free: estimate.FreeFinalFit


def _estimate_tau(t: np.ndarray, v: np.ndarray, columns: np.ndarray, t_start: float,
                  v_start: float, v_final: float) -> _TauEstimates:
    """같은 표본·시작점·최종 전압으로 네 가지 τ를 계산한다."""
    crossing = estimate.tau_by_632(t, v, columns, t_start, v_start, v_final)
    loglin = estimate.tau_by_log_linear(t, v, t_start, v_start, v_final)
    initial = loglin if math.isfinite(loglin) else crossing.tau  # 전체 곡선 탐색의 시작값
    fit = estimate.tau_by_curve_fit(t, v, t_start, v_start, v_final, initial)
    free = estimate.fit_free_final(t, v, t_start, fit.tau)
    return _TauEstimates(crossing, loglin, fit, free)


def analyze_segment(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec,
                    rules: ReliabilityRules = DEFAULT_RULES) -> SegmentResult:
    """구간 하나: 시작점 → 표본 → 최종 전압과 정착 검사 → τ 네 가지 → 판독/보류."""
    start = _find_start(trace, calib, spec)
    if start is None:
        return SegmentResult(spec.label, spec.mode, STATUS_HOLD, ["급변 지점을 찾을 수 없음"])
    used = start.columns[trace.valid[start.columns]]
    valid_ratio = len(used) / len(start.columns) if len(start.columns) else 0.0
    if len(used) < MIN_SEGMENT_SAMPLES:
        return SegmentResult(spec.label, spec.mode, STATUS_HOLD,
                             [f"추적 가능한 파형 표본 {len(used)}개 < {MIN_SEGMENT_SAMPLES}개"],
                             t_start=start.t_start, v_start=start.v_start, valid_ratio=valid_ratio,
                             n_samples=len(used))
    t = calib.time_of(trace.gx[used])
    v = calib.volt_of(trace.gy[used])
    # 기준선이 없으면 첫 표본으로 대신 계산한다(이 경우 아래 규칙에서 보류된다)
    v_start = start.v_start if math.isfinite(start.v_start) else float(v[0])

    settle = settle_check(t, v, start.t_start, v_start, rules.settle_tail_fraction)
    v_final = settle.final_value
    change_div = abs(v_final - v_start) / calib.volt_per_div
    tau = _estimate_tau(t, v, used, start.t_start, v_start, v_final)

    reasons = hold_reasons(rules, valid_ratio=valid_ratio, baseline_samples=start.baseline_samples,
                           settle=settle, change_div=change_div,
                           crossing_found=math.isfinite(tau.crossing.tau),
                           crossing_gap=tau.crossing.gap_columns)
    selected = TauSelection()
    if not reasons:
        selected = select_tau(rules, t, v, start.t_start, tau.fit.tau, tau.free.tau)
        if selected.reason:
            reasons.append(selected.reason)
    return SegmentResult(
        label=spec.label, mode=spec.mode, status=STATUS_HOLD if reasons else STATUS_READ,
        reported_tau=selected.value, reported_method=selected.method, tau_prefix=selected.prefix_tau,
        reasons=reasons, t_start=start.t_start, v_start=v_start, v_final=v_final,
        tau_632=tau.crossing.tau, tau_fit=tau.fit.tau, tau_loglin=tau.loglin,
        tau_free=tau.free.tau, v_final_free=tau.free.v_final, v_start_free=tau.free.v_start,
        crossing_time=tau.crossing.time, crossing_gap=tau.crossing.gap_columns,
        valid_ratio=valid_ratio, n_samples=len(used), settle_rel_diff=settle.rel_diff,
        change_div=change_div, fit_rmse_v=tau.fit.rmse, window_s=float(t[-1] - start.t_start),
        samples_t=t, samples_v=v,
    )


# =====================================================================================
# 5. 전체 흐름
# =====================================================================================
def calibrate_config(config: AnalysisConfig) -> ScreenCalibration:
    """설정의 대응점과 감도로 축 보정을 만든다.

    zero_volt_px가 있으면 그 점(0 V)의 세로 칸 위치로 맨 아래 격자선의 전압을 정한다.
    실측 사진에서는 '맨 아래 격자선이 몇 V인지'보다 접지 기호를 찍는 편이 쉽기 때문이다.
    """
    calib = calibrate(config.control_points, config.divisions, config.time_per_div,
                      config.volt_per_div, config.time_at_left, config.volt_at_bottom)
    if config.zero_volt_px is None:
        return calib
    zero_px = np.array([config.zero_volt_px], dtype=float) + 0.5  # 픽셀 번호 → 픽셀 중심 좌표
    gy_zero = float(apply_homography(calib.px_to_div, zero_px)[0, 1])
    return replace(calib, volt_at_bottom=-gy_zero * config.volt_per_div)


def analyze(image: np.ndarray, config: AnalysisConfig,
            rules: ReliabilityRules = DEFAULT_RULES) -> AnalysisResult:
    """사진 배열과 설정으로 전체 분석을 실행한다."""
    calib = calibrate_config(config)
    screen = rectify(image, calib, config.rectified_px_per_div)
    trace = extract_trace(screen, config.trace)
    segments = [analyze_segment(trace, calib, spec, rules) for spec in config.segments]
    return AnalysisResult(config=config, calibration=calib, screen=screen, trace=trace,
                          segments=segments)


def analyze_file(config_path: str | Path,
                 rules: ReliabilityRules = DEFAULT_RULES) -> AnalysisResult:
    """설정 JSON 경로 하나로 분석한다."""
    config = AnalysisConfig.load(config_path)
    return analyze(load_image(config.image_path), config, rules)
