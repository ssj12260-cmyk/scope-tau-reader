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

STEP_GUARD_COLUMNS = 1        # 스텝 표시 바로 옆 열은 쓰지 않는다
EDGE_SEARCH_HALF_DIV = 0.3    # 급변 지점을 찾을 범위(설정한 시작 위치 ± 0.3칸)
EDGE_RUN_FACTOR = 2.5         # 세로 급변선이 지나는 열: 색 구간 길이가 평소의 2.5배 이상
STATUS_READ, STATUS_HOLD = "판독", "보류"


@dataclass(frozen=True)
class SegmentSpec:
    """분석할 구간. mode가 'step'이면 스텝 전 기준선을 시작 전압으로,
    'jump'이면 급변(세로선) 직후 첫 표본을 시작 전압으로 쓴다(지수함수는 시작 시각을 옮겨도 τ가 같다)."""

    label: str
    mode: str
    start_div: float
    end_div: float | None = None
    baseline_div: float = 1.0


@dataclass
class AnalysisConfig:
    image_path: Path
    control_points: list[dict]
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
        trace = data["trace"]
        return cls(
            image_path=(base_dir / data["image"]).resolve(),
            control_points=data["grid"]["control_points"],
            divisions=tuple(data["grid"].get("divisions", (10, 8))),
            time_per_div=float(scale["time_per_div"]),
            volt_per_div=float(scale["volt_per_div"]),
            time_at_left=float(scale.get("time_at_left", 0.0)),
            volt_at_bottom=float(scale.get("volt_at_bottom", 0.0)),
            trace=TraceColor(rgb=tuple(trace["color"]),
                             max_chroma_distance=float(trace.get("max_chroma_distance", TraceColor.max_chroma_distance)),
                             min_brightness=float(trace.get("min_brightness", TraceColor.min_brightness)),
                             min_run_px=int(trace.get("min_run_px", TraceColor.min_run_px))),
            segments=[SegmentSpec(**seg) for seg in data["segments"]],
            rectified_px_per_div=data.get("rectified_px_per_div"),
        )

    @classmethod
    def load(cls, path: str | Path) -> "AnalysisConfig":
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), path.parent)


def load_image(path: str | Path) -> np.ndarray:
    """BMP는 직접 구현한 읽기 함수로, 그 밖의 형식(PNG, JPEG)은 Pillow로 읽는다."""
    path = Path(path)
    if path.suffix.lower() == ".bmp":
        return read_bmp24(path)
    return np.asarray(Image.open(path).convert("RGB"))


@dataclass
class SegmentResult:
    label: str
    mode: str
    status: str
    reasons: list[str]
    t_start: float
    v_start: float
    v_final: float
    tau_632: float
    tau_fit: float
    tau_loglin: float
    tau_free: float
    v_final_free: float
    crossing_time: float
    crossing_gap: int
    valid_ratio: float
    n_samples: int
    settle_rel_diff: float
    change_div: float
    fit_rmse_v: float
    window_s: float
    samples_t: np.ndarray = field(repr=False, default=None)
    samples_v: np.ndarray = field(repr=False, default=None)

    @property
    def is_read(self) -> bool:
        return self.status == STATUS_READ

    def summary(self) -> dict:
        """CSV·JSON에 쓸 값(배열 제외)."""
        keys = ["label", "mode", "status", "t_start", "v_start", "v_final", "tau_632", "tau_fit", "tau_loglin",
                "tau_free", "v_final_free", "crossing_time", "crossing_gap", "valid_ratio", "n_samples",
                "settle_rel_diff", "change_div", "fit_rmse_v", "window_s"]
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


def _segment_columns(trace: Trace, start_div: float, end_div: float | None, guard: int) -> np.ndarray:
    """구간에 속하는 '사진 안' 열(파형을 못 찾은 열 포함)."""
    view = np.flatnonzero(trace.in_view)
    last_gx = trace.gx[view[-1]] if len(view) else -math.inf
    end = last_gx if end_div is None else min(end_div, last_gx)
    return np.flatnonzero(trace.in_view & (trace.gx > start_div + guard / trace.px_per_div - 1e-9)
                          & (trace.gx <= end + 1e-9))


def _jump_start_column(trace: Trace, spec: SegmentSpec, columns: np.ndarray) -> int | None:
    """급변 지점(3강 차분: 이웃 열 높이 차가 가장 큰 곳)을 찾고, 세로 급변선이 걸친 열을 건너뛴다."""
    valid = trace.valid
    near = np.flatnonzero(valid & (np.abs(trace.gx - spec.start_div) <= EDGE_SEARCH_HALF_DIV))
    if len(near) < 2:
        return None
    edge = int(near[int(np.argmax(np.abs(np.diff(trace.gy[near])))) + 1])
    typical = np.median(trace.run_length_px[columns[valid[columns]]]) if np.any(valid[columns]) else 1
    col = edge
    while col < len(valid) and (not valid[col] or trace.run_length_px[col] > EDGE_RUN_FACTOR * typical):
        col += 1
    return col if col < len(valid) else None


def analyze_segment(trace: Trace, calib: ScreenCalibration, spec: SegmentSpec,
                    rules: ReliabilityRules = DEFAULT_RULES) -> SegmentResult:
    valid = trace.valid
    baseline_samples = None
    if spec.mode == "step":
        columns = _segment_columns(trace, spec.start_div, spec.end_div, STEP_GUARD_COLUMNS)
        base = np.flatnonzero(valid & (trace.gx >= spec.start_div - spec.baseline_div)
                              & (trace.gx < spec.start_div - STEP_GUARD_COLUMNS / trace.px_per_div))
        baseline_samples = len(base)
        t_start = float(calib.time_of(spec.start_div))
        v_start = float(np.median(calib.volt_of(trace.gy[base]))) if len(base) else math.nan
    elif spec.mode == "jump":
        columns = _segment_columns(trace, spec.start_div - EDGE_SEARCH_HALF_DIV, spec.end_div, 0)
        first = _jump_start_column(trace, spec, columns)
        if first is None:
            raise ValueError(f"구간 '{spec.label}': 급변 지점을 찾지 못했습니다")
        columns = columns[columns >= first]
        t_start = float(calib.time_of(trace.gx[first]))
        v_start = float(calib.volt_of(trace.gy[first]))
    else:
        raise ValueError(f"알 수 없는 구간 종류: {spec.mode}")

    used = columns[valid[columns]]
    if len(used) < 3:
        raise ValueError(f"구간 '{spec.label}': 파형 표본이 3개 미만입니다")
    valid_ratio = len(used) / len(columns)
    t = calib.time_of(trace.gx[used])
    v = calib.volt_of(trace.gy[used])
    if not math.isfinite(v_start):  # 기준선이 없으면 첫 표본으로 대신 계산하되, 아래 규칙에서 보류된다
        v_start = float(v[0])

    settle = settle_check(t, v, t_start, v_start, rules.settle_tail_fraction)
    v_final = settle.final_value
    change_div = abs(v_final - v_start) / calib.volt_per_div

    crossing = estimate.tau_by_632(t, v, used, t_start, v_start, v_final)
    tau_loglin = estimate.tau_by_log_linear(t, v, t_start, v_start, v_final)
    fit = estimate.tau_by_curve_fit(t, v, t_start, v_start, v_final,
                                    tau_loglin if math.isfinite(tau_loglin) else crossing.tau)
    free = estimate.fit_free_final(t, v, t_start, fit.tau)

    reasons = hold_reasons(rules, valid_ratio=valid_ratio, baseline_samples=baseline_samples, settle=settle,
                           change_div=change_div, crossing_found=math.isfinite(crossing.tau),
                           crossing_gap=crossing.gap_columns)
    return SegmentResult(
        label=spec.label, mode=spec.mode, status=STATUS_HOLD if reasons else STATUS_READ, reasons=reasons,
        t_start=t_start, v_start=v_start, v_final=v_final, tau_632=crossing.tau, tau_fit=fit.tau,
        tau_loglin=tau_loglin, tau_free=free.tau, v_final_free=free.v_final, crossing_time=crossing.time,
        crossing_gap=crossing.gap_columns, valid_ratio=valid_ratio, n_samples=len(used),
        settle_rel_diff=settle.rel_diff, change_div=change_div, fit_rmse_v=fit.rmse,
        window_s=float(t[-1] - t_start) if len(t) else 0.0, samples_t=t, samples_v=v,
    )


def analyze(image: np.ndarray, config: AnalysisConfig, rules: ReliabilityRules = DEFAULT_RULES) -> AnalysisResult:
    calib = calibrate(config.control_points, config.divisions, config.time_per_div, config.volt_per_div,
                      config.time_at_left, config.volt_at_bottom)
    screen = rectify(image, calib, config.rectified_px_per_div)
    trace = extract_trace(screen, config.trace)
    segments = [analyze_segment(trace, calib, spec, rules) for spec in config.segments]
    return AnalysisResult(config=config, calibration=calib, screen=screen, trace=trace, segments=segments)


def analyze_file(config_path: str | Path, rules: ReliabilityRules = DEFAULT_RULES) -> AnalysisResult:
    config = AnalysisConfig.load(config_path)
    return analyze(load_image(config.image_path), config, rules)
