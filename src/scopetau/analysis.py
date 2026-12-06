"""한 장 분석: 설정 읽기 → 축 보정 → 화면 펴기 → 파형 추적 → 구간마다 τ 추정과 판독 판정.

이 모듈은 정답(τ, 생성 전압)을 전혀 읽지 않는다. 입력은 사진과 사용자가 정한 설정뿐이다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import estimate
from .bmp_io import read_bmp24
from .calibrate import RectifiedScreen, ScreenCalibration, calibrate, rectify
from .reliability import DEFAULT_RULES, ReliabilityRules, hold_reasons, settle_check
from .trace import Trace, TraceColor, extract_trace

STEP_GUARD_COLUMNS = 1      # 스텝 바로 옆 열은 세로선이 지나므로 쓰지 않는다
EDGE_SEARCH_HALF_DIV = 0.3  # 급변 지점을 찾는 범위: 설정한 시작 위치 ± 0.3칸
EDGE_RUN_FACTOR = 2.5       # 색 구간 길이가 평소의 2.5배 이상인 열 = 세로 급변선이 지나는 열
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
    t_start: float
    v_start: float
    v_final: float               # 끝부분 중앙값으로 정한 최종 전압
    tau_632: float
    tau_fit: float
    tau_loglin: float
    tau_free: float
    v_final_free: float          # 확장 방법이 추정한 최종 전압
    crossing_time: float
    crossing_gap: int
    valid_ratio: float
    n_samples: int
    settle_rel_diff: float
    change_div: float
    fit_rmse_v: float
    window_s: float              # 시작점부터 마지막 표본까지의 시간
    samples_t: np.ndarray = field(repr=False, default=None)
    samples_v: np.ndarray = field(repr=False, default=None)

    @property
    def is_read(self) -> bool:
        return self.status == STATUS_READ

    def summary(self) -> dict:
        """CSV·JSON에 쓸 값(표본 배열은 뺀다)."""
        keys = ["label", "mode", "status", "t_start", "v_start", "v_final", "tau_632", "tau_fit",
                "tau_loglin", "tau_free", "v_final_free", "crossing_time", "crossing_gap",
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


def _jump_start_column(trace: Trace, spec: SegmentSpec, columns: np.ndarray) -> int | None:
    """급변 직후 첫 열. 3강 차분: 이웃 열 높이 차가 가장 큰 곳을 급변 지점으로 본다.

    급변 지점에서는 세로선이 지나 색 구간이 길게 잡히므로, 구간 길이가 평소로 돌아올 때까지 건너뛴다.
    """
    valid = trace.valid
    near = np.flatnonzero(valid & (np.abs(trace.gx - spec.start_div) <= EDGE_SEARCH_HALF_DIV))
    if len(near) < 2:
        return None
    edge = int(near[int(np.argmax(np.abs(np.diff(trace.gy[near])))) + 1])
    found = columns[valid[columns]]
    typical_run = np.median(trace.run_length_px[found]) if len(found) else 1
    def on_edge_line(col: int) -> bool:
        return not valid[col] or trace.run_length_px[col] > EDGE_RUN_FACTOR * typical_run

    col = edge
    while col < len(valid) and on_edge_line(col):
        col += 1
    return col if col < len(valid) else None


def _start_after_jump(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec) -> _SegmentStart:
    """급변 직후 첫 표본을 시작점(시각·전압)으로 쓴다."""
    columns = _segment_columns(trace, spec.start_div - EDGE_SEARCH_HALF_DIV, spec.end_div, 0)
    first = _jump_start_column(trace, spec, columns)
    if first is None:
        raise ValueError(f"구간 '{spec.label}': 급변 지점을 찾지 못했습니다")
    t_start = float(calib.time_of(trace.gx[first]))
    v_start = float(calib.volt_of(trace.gy[first]))
    return _SegmentStart(columns[columns >= first], t_start, v_start, None)


def _find_start(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec) -> _SegmentStart:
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
    used = start.columns[trace.valid[start.columns]]
    if len(used) < MIN_SEGMENT_SAMPLES:
        raise ValueError(f"구간 '{spec.label}': 파형 표본이 {MIN_SEGMENT_SAMPLES}개 미만입니다")
    t = calib.time_of(trace.gx[used])
    v = calib.volt_of(trace.gy[used])
    # 기준선이 없으면 첫 표본으로 대신 계산한다(이 경우 아래 규칙에서 보류된다)
    v_start = start.v_start if math.isfinite(start.v_start) else float(v[0])

    settle = settle_check(t, v, start.t_start, v_start, rules.settle_tail_fraction)
    v_final = settle.final_value
    change_div = abs(v_final - v_start) / calib.volt_per_div
    tau = _estimate_tau(t, v, used, start.t_start, v_start, v_final)

    valid_ratio = len(used) / len(start.columns)
    reasons = hold_reasons(rules, valid_ratio=valid_ratio, baseline_samples=start.baseline_samples,
                           settle=settle, change_div=change_div,
                           crossing_found=math.isfinite(tau.crossing.tau),
                           crossing_gap=tau.crossing.gap_columns)
    return SegmentResult(
        label=spec.label, mode=spec.mode, status=STATUS_HOLD if reasons else STATUS_READ,
        reasons=reasons, t_start=start.t_start, v_start=v_start, v_final=v_final,
        tau_632=tau.crossing.tau, tau_fit=tau.fit.tau, tau_loglin=tau.loglin,
        tau_free=tau.free.tau, v_final_free=tau.free.v_final,
        crossing_time=tau.crossing.time, crossing_gap=tau.crossing.gap_columns,
        valid_ratio=valid_ratio, n_samples=len(used), settle_rel_diff=settle.rel_diff,
        change_div=change_div, fit_rmse_v=tau.fit.rmse, window_s=float(t[-1] - start.t_start),
        samples_t=t, samples_v=v,
    )


# =====================================================================================
# 5. 전체 흐름
# =====================================================================================
def analyze(image: np.ndarray, config: AnalysisConfig,
            rules: ReliabilityRules = DEFAULT_RULES) -> AnalysisResult:
    """사진 배열과 설정으로 전체 분석을 실행한다."""
    calib = calibrate(config.control_points, config.divisions, config.time_per_div,
                      config.volt_per_div, config.time_at_left, config.volt_at_bottom)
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
