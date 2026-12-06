"""결과 그래프. 모든 그래프에 축 이름·단위·범례·표본 수를 적는다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import synth  # noqa: E402
from .evaluate import (HAND_CALC_TRUNCATED_632, JITTER_CONDITIONS, METHOD_KEYS,  # noqa: E402
                       TIMESCALE_EXPECTED_PCT, TOLERANCE_PCT, by_condition, jitter_summary,
                       timescale_changes, truncation_outcomes)
from .report import use_korean_font  # noqa: E402

COLORS = {"632": "#e8590c", "fit": "#1c7ed6", "loglin": "#2f9e44", "free": "#7048e8"}
LABELS = {"632": "63.2% 판독법", "fit": "전체 곡선 최소제곱", "loglin": "로그 직선 최소제곱",
          "free": "확장: Vf 동시 추정"}
OUTCOME_COLORS = {"within": "#2f9e44", "outside": "#e03131", "held": "#adb5bd"}
BAND_COLOR = "#e9ecef"   # 허용오차·기대 범위를 칠하는 회색 띠
FIGURE_DPI = 150


def _plain_log_ticks(axis, fmt: str = "{:g}") -> None:
    """로그 축 눈금을 수식 글꼴 대신 일반 숫자(0.01, 1e-12 등)로 표시한다."""
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: fmt.format(value)))


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)


def _spread(center: float, n: int, half_width: float = 0.15) -> np.ndarray:
    """점이 겹치지 않도록 같은 x 위치의 점 n개를 좌우로 조금씩 벌린다."""
    return np.full(n, center) + np.linspace(-half_width, half_width, n)


def _case_labels(rows: list[dict]) -> tuple[list[str], list[str]]:
    """정답 τ 오름차순의 원본 ID와 'ID\\nτ ms' 눈금 이름."""
    ordered = sorted(rows, key=lambda r: r["tau_true_ms"])
    ids = [r["case_id"] for r in ordered]
    labels = [f"{r['case_id']}\n{r['tau_true_ms']:.3g} ms" for r in ordered]
    return ids, labels


# =====================================================================================
# 기준 1·2: 정상·흔들림 화면의 오차
# =====================================================================================
def plot_normal_errors(rows: list[dict], path: Path) -> None:
    """정상 화면과 흔들림 화면의 원본별 τ 상대오차(정답 τ 순으로 정렬)."""
    use_korean_font()
    normal = by_condition(rows, "normal")
    jitter = by_condition(rows, *JITTER_CONDITIONS)
    ids, labels = _case_labels(normal)
    x = np.arange(len(ids))

    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axhspan(-TOLERANCE_PCT, TOLERANCE_PCT, color=BAND_COLOR, label=f"허용오차 ±{TOLERANCE_PCT:g}%")
    ax.axhline(0, color="0.4", lw=0.8)
    for offset, method, marker in ((-0.12, "632", "o"), (0.12, "fit", "s")):
        err = {r["case_id"]: r[f"err_{method}_pct"] for r in normal}
        ax.plot(x + offset, [err[i] for i in ids], marker, color=COLORS[method], ms=7,
                label=f"{LABELS[method]} · 정상 화면")
        for k, cid in enumerate(ids):
            values = [r[f"err_{method}_pct"] for r in jitter if r["case_id"] == cid]
            ax.plot([k + offset] * len(values), values, marker, mfc="none", color=COLORS[method],
                    ms=5, alpha=0.8, label=f"{LABELS[method]} · 흔들림 시드 3개" if k == 0 else None)

    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlabel("최종 합성 원본(정답 τ 오름차순)")
    ax.set_ylabel("τ 상대오차 (%)")
    ax.set_title(f"정상 화면 {len(normal)}개와 흔들림 화면 {len(jitter)}개의 τ 상대오차")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    all_errors = [r[f"err_{m}_pct"] for r in normal + jitter for m in ("632", "fit")]
    largest = np.nanmax(np.abs(all_errors))
    ymax = max(6.0, largest * 1.2)
    ax.set_ylim(-ymax, ymax)
    _save(fig, path)


def plot_jitter_paired(rows: list[dict], path: Path) -> None:
    """같은 흔들림 화면에서 두 방법의 절대오차를 짝지어 비교한다(대각선 아래 = 전체 곡선법이 더 정확)."""
    use_korean_font()
    jitter = by_condition(rows, *JITTER_CONDITIONS)
    s = jitter_summary(rows)
    err_632 = np.abs([r["err_632_pct"] for r in jitter])
    err_fit = np.abs([r["err_fit_pct"] for r in jitter])
    lim = max(err_632.max(), err_fit.max()) * 1.1

    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, lim], [0, lim], color="0.5", lw=1, label="두 방법 오차가 같음")
    ax.scatter(err_632, err_fit, s=28, color=COLORS["fit"], alpha=0.75,
               label=f"흔들림 화면 {len(jitter)}개")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("63.2% 판독법 |τ 오차| (%)")
    ax.set_ylabel("전체 곡선 최소제곱 |τ 오차| (%)")
    ax.set_title("세로 흔들림 σ = 1픽셀: 같은 화면의 두 방법 비교", fontsize=10.5)
    summary = (f"평균 |오차|\n63.2%법 {s['mean_abs_632']:.2f}%\n전체 곡선법 {s['mean_abs_fit']:.2f}%\n"
               f"대각선 아래 {s['run_wins_fit']}/{s['n_runs']}개")
    ax.text(0.97, 0.05, summary, transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, path)


# =====================================================================================
# 기준 3: 시간축 입력 오류
# =====================================================================================
def plot_timescale(rows: list[dict], path: Path) -> None:
    """시간 눈금만 1.05배로 잘못 넣었을 때 원본별 τ 변화율."""
    use_korean_font()
    order = {r["case_id"]: r["tau_true_ms"] for r in by_condition(rows, "normal")}
    changes = sorted(timescale_changes(rows), key=lambda c: order[c["case_id"]])
    x = np.arange(len(changes))
    lo, hi = TIMESCALE_EXPECTED_PCT

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.axhspan(lo, hi, color=BAND_COLOR, label=f"기대 범위 +{lo:g}~+{hi:g}%")
    ax.bar(x - 0.18, [c["change_632_pct"] for c in changes], 0.36, color=COLORS["632"],
           label=LABELS["632"])
    ax.bar(x + 0.18, [c["change_fit_pct"] for c in changes], 0.36, color=COLORS["fit"],
           label=LABELS["fit"])
    ax.set_xticks(x, [c["case_id"] for c in changes])
    ax.set_ylim(0, 7)
    ax.set_xlabel("최종 합성 원본")
    ax.set_ylabel("같은 사진 대비 τ 변화율 (%)")
    ax.set_title("시간 눈금을 1.05배로 잘못 입력했을 때 추정값 변화(사진은 동일)")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    _save(fig, path)


# =====================================================================================
# 기준 4: 판독 보류
# =====================================================================================
def _draw_outcome_bars(ax, rows: list[dict]) -> None:
    """정상·잘린 화면의 판독/보류 건수를 쌓은 막대로 그리고, 조각마다 건수를 적는다."""
    groups = [("정상 화면", truncation_outcomes(rows, "normal")),
              ("약 1τ에서 잘린 화면", truncation_outcomes(rows, "truncated"))]
    names = [name for name, _ in groups]
    parts = [("within", "판독 · 오차 ±5% 이내", "read_within"),
             ("outside", "판독 · 오차 ±5% 밖(잘못 확정)", "read_outside"),
             ("held", "판독 보류", "held")]
    bottom = np.zeros(len(groups))
    for color_key, label, count_key in parts:
        counts = np.array([outcome[count_key] for _, outcome in groups])
        ax.bar(names, counts, bottom=bottom, color=OUTCOME_COLORS[color_key], label=label)
        for i, count in enumerate(counts):
            if count:
                ax.text(i, bottom[i] + count / 2, f"{count}", ha="center", va="center",
                        fontsize=10, color="white", fontweight="bold")
        bottom += counts
    ax.set_ylim(0, bottom.max() * 1.55)  # 위쪽에 범례 자리를 남긴다
    ax.set_ylabel("화면 수")
    ax.set_title("판독 결과(전체 곡선법 기준)")
    ax.legend(fontsize=8, loc="upper center")


def _draw_truncated_ratios(ax, rows: list[dict]) -> None:
    """보류된 잘린 화면에서 각 방법의 진단값(추정 τ / 정답 τ)."""
    cut = by_condition(rows, "truncated")
    methods = ("632", "fit", "loglin", "free")
    for k, method in enumerate(methods):
        ratio = [r[f"tau_{method}_ms"] / r["tau_true_ms"] for r in cut]
        ax.plot(_spread(k, len(ratio)), ratio, "o", color=COLORS[method], ms=5)
        ax.text(k, min(ratio) - 0.05, f"평균 {np.mean(ratio):.3f}", ha="center", va="top",
                fontsize=8.5)
    ax.axhline(1.0, color="0.3", lw=1, label="정답 (추정 τ / 정답 τ = 1)")
    ax.axhline(HAND_CALC_TRUNCATED_632, color=COLORS["632"], lw=1, ls="--",
               label=f"손계산 {HAND_CALC_TRUNCATED_632:.3f}τ (63.2%법, 끝값을 최종 전압으로 오인)")
    ax.set_xticks(range(len(methods)), [LABELS[m] for m in methods], fontsize=8)
    ax.set_ylabel("추정 τ / 정답 τ")
    ax.set_ylim(0, 1.35)
    ax.set_title(f"잘린 화면 {len(cut)}개의 진단값(보류되어 확정하지 않은 값)")
    ax.legend(fontsize=7.5, loc="upper left")


def plot_truncation(rows: list[dict], path: Path) -> None:
    """(왼쪽) 정상·잘린 화면의 판독/보류 건수, (오른쪽) 보류된 잘린 화면에서 각 방법의 진단값."""
    use_korean_font()
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10.5, 4.2),
                                            gridspec_kw={"width_ratios": [1, 1.4]})
    _draw_outcome_bars(ax_left, rows)
    _draw_truncated_ratios(ax_right, rows)
    _save(fig, path)


def plot_settle_dev(rows: list[dict], threshold: float, path: Path) -> None:
    """개발용 자료에서 끝부분 정착 지표의 분포와 고정한 임계값."""
    use_korean_font()
    groups = [("정상", ("normal",)), ("흔들림", JITTER_CONDITIONS), ("시간축 오입력", ("timescale",)),
              ("1τ 잘림", ("truncated",))]
    floor_pct = 1e-3  # 로그 축이므로 차이가 0인 화면은 이 값에 표시한다

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for k, (name, conditions) in enumerate(groups):
        values = np.array([r["settle_rel_diff"] for r in by_condition(rows, *conditions)]) * 100
        color = "#e03131" if "잘림" in name else "#1c7ed6"
        shown = np.maximum(values, floor_pct)
        ax.plot(_spread(k, len(values), 0.12), shown, "o", color=color, ms=6)
        ax.text(k, max(values.max(), floor_pct) * 1.6, f"N = {len(values)}\n최대 {values.max():.2f}%",
                ha="center", fontsize=8)
    ax.axhline(threshold * 100, color="0.2", ls="--", lw=1.2, label=f"고정한 보류 임계값 {threshold:.0%}")
    ax.set_yscale("log")
    ax.set_ylim(floor_pct, 100)
    _plain_log_ticks(ax.yaxis)
    ax.set_xticks(range(len(groups)), [name for name, _ in groups])
    ax.set_ylabel("끝부분 두 구간 중앙값 차이 / 전압 변화폭 (%)")
    ax.set_title("개발용 자료 6개: 최종 전압 정착 지표와 임계값 선택")
    ax.text(0.99, 0.02, f"※ 차이가 0인 화면은 아래 경계({floor_pct:g}%)에 표시", transform=ax.transAxes,
            ha="right", fontsize=7.5, color="0.35")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, path)


# =====================================================================================
# 생성기 검증과 방법 요약
# =====================================================================================
def plot_generator_error(path: Path, largest_used_ratio: float) -> None:
    """3강 수치적분 확장: 같은 RC 방정식을 오일러 합과 RK4로 풀었을 때 dt별 최대 오차.

    largest_used_ratio: 합성 자료를 만들 때 실제로 쓴 가장 큰 dt/τ(정답 파일에서 읽은 값).
    """
    use_korean_font()
    tau = 1e-3
    ratios = np.array([1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 1 / 200, 1 / 500])
    solvers = {"오일러 합(3강)": synth.euler_rc_response, "4차 룽게-쿠타(RK4)": synth.rk4_rc_response}
    errors = {name: [] for name in solvers}
    for ratio in ratios:
        for name, solver in solvers.items():
            t, v = solver(0.0, 1.0, tau, 6 * tau, ratio * tau)
            exact = synth.analytic_rc_response(t, 0.0, 1.0, tau)
            errors[name].append(np.max(np.abs(v - exact)))

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for (name, err), color in zip(errors.items(), ("#e8590c", "#1c7ed6")):
        ax.loglog(ratios, err, "o-", color=color, label=name)
    _plain_log_ticks(ax.yaxis, "{:.0e}")
    _plain_log_ticks(ax.xaxis, "{:g}")
    ax.axvline(largest_used_ratio, color="0.5", ls=":",
               label=f"합성 자료에 쓴 가장 큰 간격(τ/{1 / largest_used_ratio:.0f})")
    ax.set_xlabel("적분 간격 dt / τ")
    ax.set_ylabel("해석해 대비 최대 오차 (전압 변화폭 = 1)")
    ax.set_title("정답 파형 생성기 검증: dt를 줄일 때 오차 감소")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, path)


def plot_method_summary(table: list[dict], path: Path) -> None:
    """조건별 네 방법의 평균 절대오차(로그 축)."""
    use_korean_font()
    x = np.arange(len(table))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for k, method in enumerate(METHOD_KEYS):
        means = [row[method][0] for row in table]
        bars = ax.bar(x + (k - 1.5) * width, means, width, color=COLORS[method],
                      label=LABELS[method])
        for bar, value in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15, f"{value:.2g}", ha="center",
                    fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(top=max(row[m][0] for row in table for m in METHOD_KEYS) * 3)
    _plain_log_ticks(ax.yaxis)
    ax.set_xticks(x, [f"{row['조건']}\n(N = {row['N']})" for row in table])
    ax.set_ylabel("평균 |τ 오차| (%)")
    ax.set_title("조건별 방법 비교(잘림 조건은 보류된 진단값)")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, path)
