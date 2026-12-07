"""실측 사진 실험: 클램퍼 출력 사진 3장(R ≈ 100 Ω, 1 kΩ, 100 kΩ)을 분석하고, 정답 없이 결과를 검사한다.

    python src/run_lab.py          (저장소 맨 위 폴더에서, 약 3분: 대부분 몬테카를로 300회 분석)

1. 사진마다 분석(축 보정 → 펴기 → 추적 → 구간별 τ와 판독/보류)하고 오버레이 그림을 저장한다.
2. 축 보정 독립 검사: 사각파 주기(함수발생기 1 kHz → 1 ms), 커서 Y1·Y2·ΔY(오실로스코프 표시값).
3. τ를 기준 범위(R: DMM 측정값, C: 공칭 ± 허용오차, 발생기 출력 저항 0~50 Ω)와 비교한다.
4. 최종 전압 가정의 영향: 끝부분 중앙값(기본) / Vf 동시 추정 / 이론값 0 V.
5. 눈금 대응점 몬테카를로(5강): 교차점 99개를 σ = 1 px, 네 모서리만 σ = 2 px로 흔들고,
   시행마다 판독 여부와 확정에 쓴 방법(고정 종점·자유 종점)을 기록한다.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scopetau.analysis import (STATUS_READ, AnalysisConfig, AnalysisResult,  # noqa: E402
                               SegmentResult, analyze, load_image)
from scopetau.lab import (CursorCheck, LabReference, MonteCarloResult, PeriodCheck,  # noqa: E402
                          ReferenceBand, check_cursors, check_period, find_cursor_levels,
                          find_edges, monte_carlo, tau_with_final_voltage)
from scopetau.plots import plain_log_ticks  # noqa: E402
from scopetau.reliability import DEFAULT_RULES  # noqa: E402
from scopetau.report import (draw_overlay, use_korean_font, write_result_json,  # noqa: E402
                             write_trace_csv)

LAB_DIR = Path("data/lab")
PHOTOS = ("clamper_R100", "clamper_R1k", "clamper_R100k")
RESULTS_DIR = Path("results")
DETAIL_DIR = RESULTS_DIR / "lab"

MC_RUNS = 50
MC_SEED = 2026

# 실측 사진 판정 기준(계획서). 격자 한 칸이 약 70 px이므로 양 끝 위치가 1~2 px 틀리는 수준이다.
PERIOD_TOLERANCE_PCT = 1.0
DELTA_Y_TOLERANCE_PCT = 2.0
# 공칭 τ로 잰 관측 길이가 이보다 짧으면 보류, 길면(그리고 변화가 0.5칸 이상이면) 판독되어야 한다.
# 합성 실험의 '잘림' 화면은 약 1τ, '정상' 화면은 6τ 이상이었다.
EXPECT_HOLD_BELOW_TAU = 1.5
EXPECT_READ_ABOVE_TAU = 3.0
NO_EXPECTATION = "—"

READ_COLOR = "#257de0"     # 판독값(채운 표시)
HOLD_COLOR = "#868e96"     # 보류 구간의 진단값(빈 표시)
BAND_COLOR = "#e9ecef"     # 기준 범위
TEXT_COLOR = "#191919"
GRID_COLOR = "#dee2e6"
FIGURE_DPI = 150
METHOD_ROWS = (("tau_632", "63.2% 판독법"), ("tau_loglin", "로그 직선"),
               ("tau_fit", "전체 곡선"), ("tau_free", "Vf 동시 추정"),
               ("theory", "이론 Vf = 0 V"))
SEGMENT_GAP_ROWS = 0.6           # 그래프에서 구간 사이 여백(행 단위)
AXIS_DECADES_AROUND_BAND = 1.3   # 그래프 가로축: 기준 범위 양옆으로 10^1.3 ≈ 20배까지

# 확정에 쓴 방법(reliability.select_tau). 합성 실험 그래프처럼 고정 종점(전체 곡선)은 파랑, 자유 종점
# (Vf 동시 추정)은 보라 계열로 하되, 색각 이상에서도 구분되도록 밝기 차이를 크게 둔 두 색을 쓴다
# (OKLab 거리: 정상 20, 적·녹·청색맹 시뮬레이션 14 이상). 고정 종점에는 빗금도 더한다.
ADOPTED_METHODS = ("free_fit", "tail_fit")   # 히스토그램에 아래부터 쌓는 순서
METHOD_NAMES = {"tail_fit": "고정 종점", "free_fit": "자유 종점"}
METHOD_COLORS = {"tail_fit": "#1864ab", "free_fit": "#9775fa"}
METHOD_HATCHES = {"tail_fit": "///", "free_fit": ""}
MC_HIST_BINS = 15


@dataclass(frozen=True)
class McCondition:
    key: str
    name: str
    sigma_px: float
    corners_only: bool


MC_CONDITIONS = (McCondition("all99", "교차점 99개, σ = 1 px", 1.0, False),
                 McCondition("corners4", "네 모서리만, σ = 2 px", 2.0, True))


@dataclass
class PhotoReport:
    """사진 한 장의 분석 결과와 검사 결과."""

    name: str
    result: AnalysisResult
    band: ReferenceBand
    period: PeriodCheck
    cursors: CursorCheck
    theory_tau: dict[str, float]                          # 구간 → 이론 가정(Vf = 0 V) τ
    monte_carlo: dict[str, dict[str, MonteCarloResult]]   # 조건 key → 구간 → 결과

    def read_segments(self) -> list[SegmentResult]:
        return [seg for seg in self.result.segments if seg.status == STATUS_READ]


# =====================================================================================
# 1. 분석과 검사
# =====================================================================================
def analyze_photo(name: str, reference: LabReference) -> tuple[np.ndarray, PhotoReport]:
    config = AnalysisConfig.load(LAB_DIR / f"{name}.json")
    image = load_image(config.image_path)
    result = analyze(image, config)

    period = check_period(find_edges(result.trace), config.time_per_div, reference.frequency_hz)
    cursors = check_cursors(find_cursor_levels(result.screen), result.calibration.volt_of,
                            reference.cursor_readouts(name))
    theory = {seg.label: tau_with_final_voltage(seg, reference.theory_final_v)
              for seg in result.segments}
    mc = {cond.key: monte_carlo(image, config, cond.sigma_px, MC_RUNS, MC_SEED,
                                cond.corners_only)
          for cond in MC_CONDITIONS}
    report = PhotoReport(name=name, result=result, band=reference.band(name), period=period,
                         cursors=cursors, theory_tau=theory, monte_carlo=mc)
    return image, report


def visible_tau_count(seg: SegmentResult, band: ReferenceBand) -> float:
    """구간 길이를 공칭 τ(R·C)로 나눈 값: 몇 τ가 화면에 보였는가."""
    return seg.window_s / band.nominal


def expected_status(seg: SegmentResult, band: ReferenceBand) -> str:
    """이론으로 기대하는 판정. 중간 길이(1.5τ~3τ)는 기대를 정하지 않는다."""
    count = visible_tau_count(seg, band)
    if count < EXPECT_HOLD_BELOW_TAU or seg.change_div < DEFAULT_RULES.min_change_div:
        return "보류"
    if count >= EXPECT_READ_ABOVE_TAU:
        return STATUS_READ
    return NO_EXPECTATION


def mc_stats(mc: MonteCarloResult, method: str = "tau_fit") -> tuple[float, float]:
    """몬테카를로 τ의 평균과 표준편차(초). 값이 없는 실행은 뺀다."""
    values = mc.tau[method][np.isfinite(mc.tau[method])]
    if len(values) < 2:
        return math.nan, math.nan
    return float(np.mean(values)), float(np.std(values, ddof=1))


def mc_stats_if_read(seg: SegmentResult, mc: MonteCarloResult,
                     method: str = "tau_fit") -> tuple[float, float]:
    """판독 구간만 τ 통계를 낸다. 보류 구간의 진단값은 수십 자릿수까지 흩어져 평균이 의미 없다."""
    return mc_stats(mc, method) if seg.status == STATUS_READ else (math.nan, math.nan)


# =====================================================================================
# 2. 파일 저장
# =====================================================================================
def save_photo_outputs(image: np.ndarray, report: PhotoReport) -> None:
    """사진별 오버레이 그림, 추적선 CSV, 결과 JSON을 results/lab/에 저장한다."""
    DETAIL_DIR.mkdir(parents=True, exist_ok=True)
    write_trace_csv(report.result, DETAIL_DIR / f"{report.name}_trace.csv")
    write_result_json(report.result, DETAIL_DIR / f"{report.name}_result.json")
    draw_overlay(image, report.result, DETAIL_DIR / f"{report.name}_overlay.png",
                 title=f"{report.name} (실측 사진)")


def _us(seconds: float) -> str:
    return "" if not math.isfinite(seconds) else f"{seconds * 1e6:.4g}"


def segment_rows(reports: list[PhotoReport]) -> list[dict]:
    rows = []
    for rep in reports:
        for seg in rep.result.segments:
            row = {
                "photo": rep.name, "segment": seg.label, "status": seg.status,
                "expected_status": expected_status(seg, rep.band),
                "reasons": " / ".join(seg.reasons),
                "window_ms": f"{seg.window_s * 1e3:.4f}",
                "visible_tau_count": f"{visible_tau_count(seg, rep.band):.3g}",
                "change_div": f"{seg.change_div:.3f}",
                "settle_rel_diff_pct": f"{seg.settle_rel_diff * 100:.2f}",
                "v_start_v": f"{seg.v_start:.3f}", "v_final_tail_v": f"{seg.v_final:.3f}",
                "v_final_free_v": f"{seg.v_final_free:.3f}",
                "reported_tau_us": _us(seg.reported_tau), "reported_method": seg.reported_method,
                "tau_prefix_us": _us(seg.tau_prefix),
                "reported_in_band": rep.band.contains(seg.reported_tau) if seg.is_read else "",
                "tau_632_us": _us(seg.tau_632), "tau_loglin_us": _us(seg.tau_loglin),
                "tau_fit_us": _us(seg.tau_fit), "tau_free_us": _us(seg.tau_free),
                "tau_theory_vf0_us": _us(rep.theory_tau[seg.label]),
                "band_low_us": _us(rep.band.low), "band_nominal_us": _us(rep.band.nominal),
                "band_high_us": _us(rep.band.high),
                "fit_in_band": rep.band.contains(seg.tau_fit),
            }
            for cond in MC_CONDITIONS:
                mc = rep.monte_carlo[cond.key][seg.label]
                reported_mean, reported_sd = mc_stats(mc, "reported_tau")
                row[f"mc_{cond.key}_reported_mean_us"] = _us(reported_mean)
                row[f"mc_{cond.key}_reported_sd_us"] = _us(reported_sd)
                mean, sd = mc_stats_if_read(seg, mc)
                free_mean, free_sd = mc_stats_if_read(seg, mc, "tau_free")
                row[f"mc_{cond.key}_fit_mean_us"] = _us(mean)
                row[f"mc_{cond.key}_fit_sd_us"] = _us(sd)
                row[f"mc_{cond.key}_free_mean_us"] = _us(free_mean)
                row[f"mc_{cond.key}_free_sd_us"] = _us(free_sd)
                row[f"mc_{cond.key}_read_fraction"] = f"{mc.read_runs / mc.n_runs:.2f}"
                for method in ADOPTED_METHODS:
                    row[f"mc_{cond.key}_{method}_runs"] = len(mc.adopted(method))
            rows.append(row)
    return rows


def axis_check_rows(reports: list[PhotoReport]) -> list[dict]:
    rows = []
    for rep in reports:
        cur, per = rep.cursors, rep.period
        rows.append({
            "photo": rep.name,
            "homography_rms_px": f"{rep.result.calibration.fit_rms_px:.2f}",
            "periods_ms": ";".join(f"{p * 1e3:.4f}" for p in per.periods_s),
            "expected_period_ms": f"{per.expected_s * 1e3:.4f}",
            "worst_period_error_pct": f"{per.worst_error_pct:.2f}",
            "y1_photo_v": f"{cur.measured_v[0]:.3f}", "y1_readout_v": f"{cur.readout_v[0]:.4f}",
            "y2_photo_v": f"{cur.measured_v[1]:.3f}", "y2_readout_v": f"{cur.readout_v[1]:.4f}",
            "delta_y_photo_v": f"{cur.delta_measured_v:.3f}",
            "delta_y_readout_v": f"{cur.delta_readout_v:.4f}",
            "delta_y_error_pct": f"{cur.delta_error_pct:.2f}",
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # 엑셀에서 한글이 깨지지 않게 BOM
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# =====================================================================================
# 3. 그래프
# =====================================================================================
@dataclass
class _PanelRow:
    label: str          # '구간 · 방법'
    method: str         # METHOD_ROWS의 키
    tau: float
    diagnostic: bool    # 보류 구간의 값이거나 이론 가정 값이면 True(빈 표시)


def _panel_rows(rep: PhotoReport) -> list[_PanelRow]:
    rows = []
    for seg in rep.result.segments:
        for method, method_name in METHOD_ROWS:
            tau = rep.theory_tau[seg.label] if method == "theory" else getattr(seg, method)
            selected = {"tail_fit": "tau_fit", "free_fit": "tau_free"}.get(seg.reported_method)
            diagnostic = method != selected
            rows.append(_PanelRow(f"{seg.label} · {method_name}", method, tau, diagnostic))
    return rows


def _draw_value(ax, row: _PanelRow, y: float, lo: float, hi: float) -> None:
    """τ 하나를 그린다. 축 밖의 값은 축 끝에 화살표(◀ ▶)로 두고 숫자를 적는다."""
    if not math.isfinite(row.tau):
        return
    outside = "<" if row.tau < lo else ">" if row.tau > hi else ""
    x = min(max(row.tau, lo), hi)
    marker = outside or ("D" if row.method == "theory" else "o")
    color = HOLD_COLOR if row.diagnostic else READ_COLOR
    ax.plot(x * 1e3, y, marker=marker, ms=7, mew=1.5, ls="none", color=color,
            mfc="white" if row.diagnostic else color, zorder=3)
    if outside:
        toward_inside = 8 if outside == "<" else -8
        ax.annotate(f"{row.tau * 1e3:.3g} ms", (x * 1e3, y), xytext=(toward_inside, 0),
                    textcoords="offset points", va="center", fontsize=7, color=TEXT_COLOR,
                    ha="left" if outside == "<" else "right")


def _draw_photo_panel(ax, rep: PhotoReport) -> None:
    """사진 한 장: 기준 범위(회색 띠), 공칭 R·C(점선), 구간·방법별 τ(한 행에 하나)."""
    band = rep.band
    lo = band.low / 10 ** AXIS_DECADES_AROUND_BAND
    hi = band.high * 10 ** AXIS_DECADES_AROUND_BAND
    ax.axvspan(band.low * 1e3, band.high * 1e3, color=BAND_COLOR, zorder=0)
    ax.axvline(band.nominal * 1e3, color=TEXT_COLOR, lw=0.8, ls="--", zorder=1)

    rows = _panel_rows(rep)
    ys = [i + SEGMENT_GAP_ROWS * (i // len(METHOD_ROWS)) for i in range(len(rows))]
    for row, y in zip(rows, ys):
        _draw_value(ax, row, y, lo, hi)

    ax.set_yticks(ys, [row.label for row in rows], fontsize=7.5)
    ax.set_ylim(ys[-1] + 0.8, -0.8)
    ax.set_xscale("log")
    ax.set_xlim(lo * 1e3, hi * 1e3)
    plain_log_ticks(ax.xaxis)
    ax.grid(True, axis="x", which="major", lw=0.4, color=GRID_COLOR)
    status = ", ".join(f"{seg.label} {seg.status}" for seg in rep.result.segments)
    ax.set_title(f"{rep.name}: 기준 범위 {band.low * 1e3:.3g}~{band.high * 1e3:.3g} ms "
                 f"({status})", fontsize=9, loc="left", color=TEXT_COLOR)


def plot_tau_vs_reference(reports: list[PhotoReport], path: Path) -> None:
    """구간·방법별 τ를 기준 범위와 비교한다. 채운 표시는 판독값, 빈 표시는 진단값이다."""
    use_korean_font()
    fig, axes = plt.subplots(len(reports), 1, figsize=(8.6, 3.1 * len(reports)))
    for ax, rep in zip(axes, reports):
        _draw_photo_panel(ax, rep)
    axes[-1].set_xlabel("시정수 τ (ms, 로그 눈금)")
    legend = {
        "기준 범위: R·C·0.9 ~ (R+50 Ω)·C·1.1": plt.Rectangle((0, 0), 1, 1, color=BAND_COLOR),
        "공칭 R·C (R: DMM, C = 1 µF)": plt.Line2D([], [], color=TEXT_COLOR, lw=0.8, ls="--"),
        "판독값": plt.Line2D([], [], marker="o", ls="none", color=READ_COLOR, ms=7),
        "비교용 추정값": plt.Line2D([], [], marker="o", ls="none", color=HOLD_COLOR,
                                    mfc="white", ms=7, mew=1.5),
        "이론 가정(Vf = 0 V) 진단값": plt.Line2D([], [], marker="D", ls="none", color=HOLD_COLOR,
                                           mfc="white", ms=6, mew=1.5),
        "축 밖의 값(숫자 표시)": plt.Line2D([], [], marker=">", ls="none", color=HOLD_COLOR,
                                       ms=7),
    }
    fig.legend(list(legend.values()), list(legend.keys()), loc="lower center", ncol=3,
               fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_monte_carlo(rep: PhotoReport, seg: SegmentResult, path: Path) -> None:
    """확정된 τ의 분포를 채택 방법별로 쌓아 그린다. 각 조건에서 보류한 시행은 뺀다."""
    use_korean_font()
    fig, axes = plt.subplots(len(MC_CONDITIONS), 1, figsize=(7.5, 4.6), sharex=True)
    for ax, cond in zip(axes, MC_CONDITIONS):
        mc = rep.monte_carlo[cond.key][seg.label]
        groups = [mc.adopted(method) * 1e6 for method in ADOPTED_METHODS]
        bins = np.histogram_bin_edges(np.concatenate(groups), bins=MC_HIST_BINS)
        mean, sd = mc_stats(mc, "reported_tau")
        _, _, bars = ax.hist(groups, bins=bins, stacked=True, edgecolor="white", linewidth=1.0,
                             color=[METHOD_COLORS[m] for m in ADOPTED_METHODS],
                             label=[f"{METHOD_NAMES[m]} 채택 {len(g)}회"
                                    for m, g in zip(ADOPTED_METHODS, groups)])
        for method, bar_group in zip(ADOPTED_METHODS, bars):
            for bar in bar_group:
                bar.set_hatch(METHOD_HATCHES[method])
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        ax.axvline(seg.reported_tau * 1e6, color=TEXT_COLOR, ls="--", lw=1.0)
        ax.set_ylabel("실행 수")
        ax.set_title(f"{cond.name}: 평균 {mean * 1e6:.1f} µs, 표준편차 {sd * 1e6:.2f} µs "
                     f"({sd / mean:.1%}), 판독 {mc.read_runs}/{mc.n_runs}회",
                     fontsize=9, loc="left")
        ax.grid(True, axis="x", lw=0.4, color=GRID_COLOR)
    axes[-1].set_xlabel(f"{seg.label}의 확정 시정수 (µs) · "
                        f"점선: 흔들기 전 {seg.reported_tau * 1e6:.1f} µs")
    fig.suptitle(f"눈금 대응점 몬테카를로 {MC_RUNS}회 × {len(MC_CONDITIONS)}조건 (시드 {MC_SEED})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


# =====================================================================================
# 4. 요약 문서
# =====================================================================================
def fmt_tau(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "—"
    return f"{seconds * 1e6:.4g} µs" if seconds < 1e-3 else f"{seconds * 1e3:.4g} ms"


def criteria_section(reports: list[PhotoReport]) -> list[str]:
    segments = [(rep, seg) for rep in reports for seg in rep.result.segments]
    read = [(rep, seg) for rep in reports for seg in rep.read_segments()]
    in_band = sum(rep.band.contains(seg.reported_tau) for rep, seg in read)
    decided = [(rep, seg) for rep, seg in segments
               if expected_status(seg, rep.band) != NO_EXPECTATION]
    agree = sum(seg.status == expected_status(seg, rep.band) for rep, seg in decided)
    worst_period = max(rep.period.worst_error_pct for rep in reports)
    worst_dy = max(abs(rep.cursors.delta_error_pct) for rep in reports)

    def verdict(ok: bool) -> str:
        return "충족" if ok else "미충족"

    return ["## 판정(계획서의 실측 사진 기준)", "",
            f"- 확정한 τ가 기준 범위 안: {in_band}/{len(read)} → "
            f"{verdict(len(read) > 0 and in_band == len(read))}",
            f"- 판독/보류 판정이 이론 기대와 일치: {agree}/{len(decided)} → "
            f"{verdict(agree == len(decided))}",
            f"- 주기 오차 ≤ {PERIOD_TOLERANCE_PCT:g}%: 최대 {worst_period:.2f}% → "
            f"{verdict(worst_period <= PERIOD_TOLERANCE_PCT)}",
            f"- 커서 ΔY 오차 ≤ {DELTA_Y_TOLERANCE_PCT:g}%: 최대 {worst_dy:.2f}% → "
            f"{verdict(worst_dy <= DELTA_Y_TOLERANCE_PCT)}", ""]


def axis_section(reports: list[PhotoReport]) -> list[str]:
    lines = ["## 1. 축 보정 독립 검사(정답 τ 없이 확인할 수 있는 값)", "",
             "| 사진 | 호모그래피 잔차 RMS | 주기(사진) | 주기 오차 | Y1 사진 / 표시 | "
             "Y2 사진 / 표시 | ΔY 사진 / 표시 | ΔY 오차 |",
             "|---|---|---|---|---|---|---|---|"]
    for rep in reports:
        cur, per = rep.cursors, rep.period
        periods = ", ".join(f"{p * 1e3:.4f} ms" for p in per.periods_s)
        errors = ", ".join(f"{e:+.2f}%" for e in per.errors_pct)
        lines.append(
            f"| {rep.name} | {rep.result.calibration.fit_rms_px:.2f} px | {periods} | {errors} | "
            f"{cur.measured_v[0]:.3f} / {cur.readout_v[0]:.4f} V | "
            f"{cur.measured_v[1]:.3f} / {cur.readout_v[1]:.4f} V | "
            f"{cur.delta_measured_v:.3f} / {cur.delta_readout_v:.4f} V | "
            f"{cur.delta_error_pct:+.2f}% |")
    lines += ["",
              "- 주기: 같은 방향 급변 사이 간격 × 입력 시간 감도(200 µs/div). 함수발생기 설정 1 kHz → 1 ms.",
              "- 커서: 화면의 주황 가로 점선 위치를 찾아 전압으로 바꾼 값과 오실로스코프 표시값. "
              "ΔY는 0 V 기준점과 무관하므로 전압 감도 검사에 쓰고, Y1·Y2 절댓값 차이에는 "
              "접지 기호 위치를 사람이 찍은 오차가 들어 있다.", ""]
    return lines


def tau_section(reports: list[PhotoReport]) -> list[str]:
    lines = ["## 2. 구간별 τ와 기준 범위", "",
             "| 사진 | 구간 | 판정(기대) | 보인 길이 | 확정 τ | τ 63.2% | τ 고정 종점 | τ 자유 종점 | "
             "τ 이론(Vf = 0 V) | 기준 범위 | 범위 안 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for rep in reports:
        band = rep.band
        for seg in rep.result.segments:
            band_check = ("예" if band.contains(seg.reported_tau) else "아니오") if seg.is_read else "—"
            lines.append(
                f"| {rep.name} | {seg.label} | {seg.status} ({expected_status(seg, band)}) | "
                f"{visible_tau_count(seg, band):.2g}τ | {fmt_tau(seg.reported_tau)} | {fmt_tau(seg.tau_632)} | "
                f"{fmt_tau(seg.tau_fit)} | {fmt_tau(seg.tau_free)} | "
                f"{fmt_tau(rep.theory_tau[seg.label])} (진단) | "
                f"{fmt_tau(band.low)} ~ {fmt_tau(band.high)} | "
                f"{band_check} |")
    lines += ["",
              f"- 보인 길이: 구간 길이 ÷ 공칭 τ(R·C). 기대 판정은 {EXPECT_HOLD_BELOW_TAU:g}τ 미만이거나 "
              f"변화가 {DEFAULT_RULES.min_change_div:g}칸 미만이면 보류, "
              f"{EXPECT_READ_ABOVE_TAU:g}τ 이상이면 판독.",
              "- 보류 사유:"]
    for rep in reports:
        for seg in rep.result.segments:
            if seg.reasons:
                lines.append(f"  - {seg.label}: {' / '.join(seg.reasons)}")
    lines.append("")
    return lines


def final_voltage_section(reports: list[PhotoReport]) -> list[str]:
    lines = ["## 3. 최종 전압 가정이 τ에 주는 영향(판독 구간)", ""]
    for rep in reports:
        for seg in rep.read_segments():
            lines.append(f"- {seg.label}: 끝부분 중앙값 Vf = {seg.v_final:.3f} V → "
                         f"τ = {fmt_tau(seg.tau_fit)} / Vf 동시 추정 = {seg.v_final_free:.3f} V → "
                         f"τ = {fmt_tau(seg.tau_free)} / 이론값 Vf = 0 V → "
                         f"τ = {fmt_tau(rep.theory_tau[seg.label])}. 확정값 {fmt_tau(seg.reported_tau)} "
                         f"({seg.reported_method}), 앞 80% 재적합 {fmt_tau(seg.tau_prefix)}.")
    lines.append("")
    return lines


def monte_carlo_section(reports: list[PhotoReport]) -> list[str]:
    lines = [f"## 4. 눈금 대응점 몬테카를로({MC_RUNS}회, 시드 {MC_SEED})", "",
             "| 구간 | 조건 | 판독 횟수 | 채택(고정/자유) | 확정 τ (판독한 시행) | 고정 종점 (전체 시행) | "
             "자유 종점 (전체 시행) |",
             "|---|---|---|---|---|---|---|"]
    for rep in reports:
        for seg in rep.result.segments:
            for cond in MC_CONDITIONS:
                mc = rep.monte_carlo[cond.key][seg.label]
                adopted = (f"{len(mc.adopted('tail_fit'))}/{len(mc.adopted('free_fit'))}"
                           if mc.read_runs else "—")
                reported = _mean_sd_cell(*mc_stats(mc, "reported_tau"))
                cells = [_mean_sd_cell(*mc_stats_if_read(seg, mc, method))
                         for method in ("tau_fit", "tau_free")]
                lines.append(f"| {seg.label} | {cond.name} | {mc.read_runs}/{mc.n_runs} | {adopted} | "
                             f"{reported} | {cells[0]} | {cells[1]} |")
    lines += ["", "- 보류 구간은 판독 횟수만 본다(진단값은 수십 자릿수까지 흩어져 평균이 의미 없다).",
              "- 판독 횟수: 대응점을 흔들어도 판정이 바뀌지 않는지(판정의 안정성)를 보여 준다.",
              "- 채택(고정/자유): 판독한 시행 중 고정 종점과 자유 종점으로 확정한 횟수. 두 적합의 차이가 "
              f"채택 경계({DEFAULT_RULES.tau_agreement_limit:.0%}) 부근이면 흔들림에 따라 채택 방법이 바뀌어 "
              "확정 τ가 두 묶음으로 갈리고, 확정 τ의 표준편차에도 이 전환이 들어간다."]
    for rep in reports:
        for seg in rep.read_segments():
            gap = abs(seg.tau_fit / seg.tau_free - 1)
            lines.append(f"- {seg.label}: 흔들기 전 두 적합의 차이 {gap:.1%}"
                         f"(채택 경계 {DEFAULT_RULES.tau_agreement_limit:.0%})")
            for cond in MC_CONDITIONS:
                mc = rep.monte_carlo[cond.key][seg.label]
                lines.append(f"  - {cond.name}: {_adopted_summary(mc)} · 확정 τ 제곱합 중 "
                             f"채택 방법 사이의 차이 몫 {switching_share(mc):.0%}")
    for rep in reports:
        for seg in rep.read_segments():
            for cond in MC_CONDITIONS:
                mc = rep.monte_carlo[cond.key][seg.label]
                corr = float(np.corrcoef(mc.v_start, mc.tau["tau_fit"])[0, 1])
                lines.append(f"- {seg.label}({cond.name}): 시작 전압(첫 표본) {mc.v_start.min():.3f}"
                             f" ~ {mc.v_start.max():.3f} V, 시작 전압과 τ(전체 곡선)의 상관계수 {corr:.2f}")
    lines.append("")
    return lines


def _adopted_summary(mc: MonteCarloResult) -> str:
    """'자유 종점 47회 130.1 µs ± 0.52 µs, 고정 종점 3회 124.7 µs ± …' 형식의 방법별 요약."""
    parts = []
    for method in ADOPTED_METHODS:
        values = mc.adopted(method)
        if len(values) == 0:
            continue
        spread = f" ± {fmt_tau(float(np.std(values, ddof=1)))}" if len(values) > 1 else ""
        parts.append(f"{METHOD_NAMES[method]} {len(values)}회 {fmt_tau(float(np.mean(values)))}{spread}")
    return ", ".join(parts) if parts else "판독한 시행 없음"


def switching_share(mc: MonteCarloResult) -> float:
    """확정 τ의 제곱합 가운데 채택 방법 사이의 차이(집단 간 제곱합)가 차지하는 비율.

    1에 가까우면 확정 τ의 흩어짐이 주로 고정 종점·자유 종점 사이를 오간 데서 나온 것이고,
    0에 가까우면 같은 방법 안에서 좌표 오차가 τ를 흔든 것이다.
    """
    values = mc.tau["reported_tau"][np.isfinite(mc.tau["reported_tau"])]
    total = float(np.sum((values - values.mean()) ** 2)) if len(values) else 0.0
    groups = [mc.adopted(method) for method in ADOPTED_METHODS]
    within = sum(float(np.sum((g - g.mean()) ** 2)) for g in groups if len(g))
    return 1 - within / total if total > 0 else math.nan


def _mean_sd_cell(mean: float, sd: float) -> str:
    if not (math.isfinite(mean) and mean > 0):
        return "—"
    return f"{fmt_tau(mean)} ± {fmt_tau(sd)} ({sd / mean:.1%})"


def write_summary(reports: list[PhotoReport], reference: LabReference, path: Path) -> None:
    lines = ["# 실측 사진 실험 결과(클램퍼 출력 3장)", "",
             f"- 자료: {reference.source}",
             "- 실행: `python src/run_lab.py` (저장소 맨 위 폴더)",
             f"- 기준 범위: τ = (R + Rs)·C, R = DMM 측정값, C = 1 µF ± "
             f"{reference.capacitance_tolerance:.0%}(가정), Rs = 함수발생기 출력 저항 "
             f"{reference.source_ohm_range[0]:g}~{reference.source_ohm_range[1]:g} Ω", ""]
    lines += criteria_section(reports)
    lines += axis_section(reports)
    lines += tau_section(reports)
    lines += final_voltage_section(reports)
    lines += monte_carlo_section(reports)
    lines += ["그림: `lab_tau_vs_reference.png`(τ와 기준 범위), `lab_monte_carlo.png`(대응점 흔들기), "
              "`lab/<사진>_overlay.png`(추적 결과), `lab/<사진>_grid_check.png`(격자 교차점)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# =====================================================================================
# 5. 실행
# =====================================================================================
def main() -> None:
    reference = LabReference.load(LAB_DIR / "reference.json")
    reports = []
    for name in PHOTOS:
        image, report = analyze_photo(name, reference)
        save_photo_outputs(image, report)
        reports.append(report)
        for seg in report.result.segments:
            print(f"[{name}] {seg.label}: {seg.status}, 확정 τ = {fmt_tau(seg.reported_tau)}, "
                  f"기준 범위 {fmt_tau(report.band.low)} ~ {fmt_tau(report.band.high)}")

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(segment_rows(reports), RESULTS_DIR / "lab_segments.csv")
    write_csv(axis_check_rows(reports), RESULTS_DIR / "lab_axis_checks.csv")
    plot_tau_vs_reference(reports, RESULTS_DIR / "lab_tau_vs_reference.png")
    read = [(rep, seg) for rep in reports for seg in rep.read_segments()]
    if read:
        plot_monte_carlo(*read[0], RESULTS_DIR / "lab_monte_carlo.png")
    write_summary(reports, reference, RESULTS_DIR / "lab_summary.md")
    print("\n".join(criteria_section(reports)))
    print(f"저장: {RESULTS_DIR / 'lab_summary.md'}, lab_segments.csv, lab_axis_checks.csv, 그림 2개, "
          f"{DETAIL_DIR}/")


if __name__ == "__main__":
    main()
