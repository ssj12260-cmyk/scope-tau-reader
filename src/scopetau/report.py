"""분석 결과 저장과 표시: 추적선 CSV, 결과 JSON, 원본 위 오버레이 그림, 콘솔 요약."""
from __future__ import annotations

import csv
import json
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장한다
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .analysis import AnalysisResult, SegmentResult  # noqa: E402
from .calibrate import apply_homography  # noqa: E402
from .estimate import E_FOLD_FRACTION, exp_response  # noqa: E402

TRACE_LINE_COLOR = "#ff3b30"   # 추적선(빨강)
FIT_LINE_COLOR = "#ffffff"     # 맞춘 곡선(흰 점선)
MARK_COLOR = "#ffd60a"         # 시작점·교차점 표시(노랑)

FIG_WIDTH_IN = 9.0             # 오버레이 그림 너비(인치)
MAX_IMAGE_HEIGHT_IN = 6.0      # 세로로 긴 사진도 이 높이를 넘지 않게 줄인다
TEXT_WRAP_CHARS = 105          # 그림 아래 설명 한 줄의 최대 글자 수
TEXT_LINE_HEIGHT_IN = 0.19
FIT_CURVE_POINTS = 200
OVERLAY_DPI = 110


def use_korean_font() -> None:
    """그래프의 한글이 깨지지 않도록 맑은 고딕을 쓴다(없으면 기본 글꼴)."""
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"  # 로그 축 눈금(10⁻³)의 빼기 기호


def ms(seconds: float) -> str:
    """초를 'x.xxx ms' 문자열로. 값이 없으면 '—'."""
    return "—" if not math.isfinite(seconds) else f"{seconds * 1e3:.4g} ms"


def segment_line(seg: SegmentResult) -> str:
    """최종 판독값·선택 방법을 먼저 쓰고, 같은 끝값에 기초한 두 비교값을 구분한다."""
    values = f"끝값 고정 진단: 63.2% {ms(seg.tau_632)}, 곡선 {ms(seg.tau_fit)}"
    if seg.is_read:
        method = "최종 전압 자유 적합" if seg.reported_method == "free_fit" else "끝값 고정 적합"
        check = f", 앞부분 재적합 {ms(seg.tau_prefix)}" if math.isfinite(seg.tau_prefix) else ""
        return (f"[{seg.label}] 판독 | 최종 τ = {ms(seg.reported_tau)} ({method}{check}) | "
                f"{values} | 유효 열 {seg.valid_ratio:.0%}")
    reason = " / ".join(seg.reasons)
    return f"[{seg.label}] 판독 보류: {reason}" + (f" | {values}" if math.isfinite(seg.tau_fit) else "")


# =====================================================================================
# 1. 파일 저장
# =====================================================================================
def _optional(value: float, fmt: str) -> str:
    return "" if not math.isfinite(value) else format(value, fmt)


def write_trace_csv(result: AnalysisResult, path: Path) -> None:
    """열마다 시간·전압과 파형을 찾았는지 여부를 저장한다(엑셀에서 열리도록 BOM 포함 UTF-8)."""
    calib, trace = result.calibration, result.trace
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["column", "gx_div", "time_s", "gy_div", "voltage_V", "found", "in_view"])
        for col in range(len(trace.gx)):
            gx, gy = trace.gx[col], trace.gy[col]
            volt = float(calib.volt_of(gy)) if math.isfinite(gy) else math.nan
            writer.writerow([col, f"{gx:.5f}", f"{float(calib.time_of(gx)):.9g}",
                             _optional(gy, ".5f"), _optional(volt, ".6g"),
                             int(trace.valid[col]), int(trace.in_view[col])])


def result_dict(result: AnalysisResult) -> dict:
    cfg, calib = result.config, result.calibration
    return {
        "image": cfg.image_path.name,
        "input_time_per_div_s": cfg.time_per_div,
        "input_volt_per_div_V": cfg.volt_per_div,
        "control_points": len(cfg.control_points),
        "calibration_rms_px": calib.fit_rms_px,
        "rectified_px_per_div": result.screen.px_per_div,
        "segments": [seg.summary() for seg in result.segments],
    }


def write_result_json(result: AnalysisResult, path: Path) -> None:
    """결과 요약을 JSON으로 저장한다. nan·inf는 JSON에 없으므로 null로 바꾼다."""
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    data = result_dict(result)
    data["segments"] = [{k: clean(v) for k, v in seg.items()} for seg in data["segments"]]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# =====================================================================================
# 2. 오버레이 그림: 원본 사진 위에 추적선, 맞춘 곡선, 시작점·63.2% 교차점
# =====================================================================================
def _to_px(result: AnalysisResult, t, v) -> np.ndarray:
    """시간·전압 → 원본 사진의 픽셀 좌표."""
    calib = result.calibration
    div = np.column_stack([calib.div_of_time(t), calib.div_of_volt(v)])
    return apply_homography(calib.div_to_px, div)


def _wrap(line: str, width: int = TEXT_WRAP_CHARS) -> str:
    """' | '로 나뉜 항목이 중간에서 끊기지 않도록 항목 단위로 줄을 채운다."""
    rows, current = [], ""
    for part in line.split(" | "):
        candidate = part if not current else f"{current} | {part}"
        if current and len(candidate) > width:
            rows.append(current)
            current = part
        else:
            current = candidate
    rows.append(current)
    return "\n".join(textwrap.fill(row, width) for row in rows)


def _overlay_text(result: AnalysisResult) -> str:
    calib = result.calibration
    lines = [segment_line(seg) for seg in result.segments]
    lines.append(f"입력 감도 {calib.time_per_div * 1e3:g} ms/div, {calib.volt_per_div:g} V/div · "
                 "빨강: 추적선, 흰 점선: 채택 곡선(보류 시 진단), ○ 관측 시작점, × 끝값 고정 63.2%")
    return "\n".join(_wrap(line) for line in lines)


def _draw_trace(ax, result: AnalysisResult) -> None:
    """추적선을 원본 좌표로 되돌려 그린다. 파형을 못 찾은 열에서는 선을 끊는다."""
    trace = result.trace
    gy = np.where(trace.valid, trace.gy, 0.0)
    pts = apply_homography(result.calibration.div_to_px, np.column_stack([trace.gx, gy]))
    pts[~trace.valid] = np.nan  # nan인 점에서 matplotlib 선이 끊어진다
    ax.plot(pts[:, 0] - 0.5, pts[:, 1] - 0.5, "-", lw=1.0, color=TRACE_LINE_COLOR)


def _draw_segment_marks(ax, result: AnalysisResult, seg: SegmentResult) -> None:
    """구간 하나의 맞춘 곡선(흰 점선), 시작점(○), 63.2% 교차점(×), 구간 이름."""
    if len(seg.samples_t) == 0 or not math.isfinite(seg.tau_fit):
        return
    t_model = np.linspace(seg.t_start, seg.samples_t[-1], FIT_CURVE_POINTS)
    if seg.reported_method == "free_fit":
        v_model = exp_response(t_model, seg.t_start, seg.v_start_free, seg.v_final_free, seg.reported_tau)
    else:
        v_model = exp_response(t_model, seg.t_start, seg.v_start, seg.v_final, seg.tau_fit)
    model = _to_px(result, t_model, v_model)
    ax.plot(model[:, 0] - 0.5, model[:, 1] - 0.5, "--", lw=1.2, color=FIT_LINE_COLOR)

    start = _to_px(result, [seg.t_start], [seg.v_start])[0]
    ax.plot(start[0] - 0.5, start[1] - 0.5, "o", ms=6, mfc="none", mec=MARK_COLOR, mew=1.5)
    if math.isfinite(seg.crossing_time):
        target = seg.v_start + E_FOLD_FRACTION * (seg.v_final - seg.v_start)
        cross = _to_px(result, [seg.crossing_time], [target])[0]
        ax.plot(cross[0] - 0.5, cross[1] - 0.5, "x", ms=8, mew=2, color=MARK_COLOR)
    ax.annotate(seg.label, (start[0], start[1]), xytext=(6, -10), textcoords="offset points",
                color=MARK_COLOR, fontsize=9, fontweight="bold")


def draw_overlay(image: np.ndarray, result: AnalysisResult, path: Path, title: str = "") -> None:
    """원본 사진 위에 분석 결과를 겹친 그림을 저장한다. 아래에는 구간별 요약을 적는다."""
    use_korean_font()
    height, width = image.shape[:2]
    text = _overlay_text(result)
    text_h = 0.25 + TEXT_LINE_HEIGHT_IN * text.count("\n")
    title_h = 0.35 if title else 0.05
    image_h = min(FIG_WIDTH_IN * height / width, MAX_IMAGE_HEIGHT_IN)
    fig_h = image_h + text_h + title_h + 0.1

    fig = plt.figure(figsize=(FIG_WIDTH_IN, fig_h))
    ax = fig.add_axes([0.01, (text_h + 0.05) / fig_h, 0.98, image_h / fig_h])
    ax.imshow(image)
    _draw_trace(ax, result)
    for seg in result.segments:
        _draw_segment_marks(ax, result, seg)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")

    fig.text(0.01, 0.05 / fig_h, text, fontsize=8.5, va="bottom", ha="left")
    if title:
        fig.text(0.5, 1 - 0.28 / fig_h, title, fontsize=11, ha="center")
    fig.savefig(path, dpi=OVERLAY_DPI)
    plt.close(fig)
