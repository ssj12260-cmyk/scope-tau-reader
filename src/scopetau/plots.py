"""결과 그래프. 모든 그래프에 축 이름·단위·범례·표본 수를 적는다."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from . import synth  # noqa: E402
from .evaluate import (JITTER_CONDITIONS, TIMESCALE_EXPECTED_PCT, TOLERANCE_PCT, by_condition,  # noqa: E402
                       jitter_summary, timescale_changes, truncation_outcomes)
from .report import use_korean_font  # noqa: E402

COLORS = {"632": "#e8590c", "fit": "#1c7ed6", "loglin": "#2f9e44", "free": "#7048e8"}
LABELS = {"632": "63.2% 판독법", "fit": "전체 곡선 최소제곱", "loglin": "로그 직선 최소제곱",
          "free": "확장: Vf 동시 추정"}
BAND_COLOR = "#e9ecef"


def _plain_log_ticks(axis, fmt: str = "{:g}") -> None:
    """로그 축 눈금을 수식 글꼴 대신 일반 숫자(0.01, 1e-12 등)로 표시한다."""
    axis.set_major_formatter(FuncFormatter(lambda value, _pos: fmt.format(value)))


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _case_labels(rows: list[dict]) -> tuple[list[str], list[str]]:
    ordered = sorted(rows, key=lambda r: r["tau_true_ms"])
    ids = [r["case_id"] for r in ordered]
    labels = [f"{r['case_id']}\n{r['tau_true_ms']:.3g} ms" for r in ordered]
    return ids, labels


def plot_normal_errors(rows: list[dict], path: Path) -> None:
    """정상 화면과 흔들림 화면의 원본별 τ 상대오차(정답 τ 순으로 정렬)."""
    use_korean_font()
    normal = by_condition(rows, "normal")
    ids, labels = _case_labels(normal)
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axhspan(-TOLERANCE_PCT, TOLERANCE_PCT, color=BAND_COLOR, label=f"허용오차 ±{TOLERANCE_PCT:g}%")
    ax.axhline(0, color="0.4", lw=0.8)
    for offset, method, marker in ((-0.12, "632", "o"), (0.12, "fit", "s")):
        err = {r["case_id"]: r[f"err_{method}_pct"] for r in normal}
        ax.plot(x + offset, [err[i] for i in ids], marker, color=COLORS[method], ms=7,
                label=f"{LABELS[method]} · 정상 화면")
        jit = by_condition(rows, *JITTER_CONDITIONS)
        for cid_index, cid in enumerate(ids):
            vals = [r[f"err_{method}_pct"] for r in jit if r["case_id"] == cid]
            ax.plot([cid_index + offset] * len(vals), vals, marker, mfc="none", color=COLORS[method], ms=5, alpha=0.8,
                    label=f"{LABELS[method]} · 흔들림 시드 3개" if cid_index == 0 else None)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlabel("최종 합성 원본(정답 τ 오름차순)")
    ax.set_ylabel("τ 상대오차 (%)")
    ax.set_title(f"정상 화면 {len(normal)}개와 흔들림 화면 {len(normal) * 3}개의 τ 상대오차")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    ymax = max(6.0, np.nanmax(np.abs([r[f"err_{m}_pct"] for r in by_condition(rows, "normal", *JITTER_CONDITIONS)
                                      for m in ("632", "fit")])) * 1.2)
    ax.set_ylim(-ymax, ymax)
    _save(fig, path)


def plot_jitter_paired(rows: list[dict], path: Path) -> None:
    """같은 흔들림 화면에서 두 방법의 절대오차를 짝지어 비교(대각선 아래 = 전체 곡선법이 더 정확)."""
    use_korean_font()
    jit = by_condition(rows, *JITTER_CONDITIONS)
    s = jitter_summary(rows)
    a = np.abs([r["err_632_pct"] for r in jit])
    b = np.abs([r["err_fit_pct"] for r in jit])
    lim = max(a.max(), b.max()) * 1.1
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, lim], [0, lim], color="0.5", lw=1, label="두 방법 오차가 같음")
    ax.scatter(a, b, s=28, color=COLORS["fit"], alpha=0.75, label=f"흔들림 화면 {len(jit)}개")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("63.2% 판독법 |τ 오차| (%)")
    ax.set_ylabel("전체 곡선 최소제곱 |τ 오차| (%)")
    ax.set_title("세로 흔들림 σ = 1픽셀: 같은 화면의 두 방법 비교", fontsize=10.5)
    ax.text(0.97, 0.05, f"평균 |오차|\n63.2%법 {s['mean_abs_632']:.2f}%\n전체 곡선법 {s['mean_abs_fit']:.2f}%\n"
            f"대각선 아래 {s['run_wins_fit']}/{s['n_runs']}개", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, path)


def plot_timescale(rows: list[dict], path: Path) -> None:
    use_korean_font()
    changes = timescale_changes(rows)
    order = {r["case_id"]: r["tau_true_ms"] for r in by_condition(rows, "normal")}
    changes.sort(key=lambda c: order[c["case_id"]])
    x = np.arange(len(changes))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    lo, hi = TIMESCALE_EXPECTED_PCT
    ax.axhspan(lo, hi, color=BAND_COLOR, label=f"기대 범위 +{lo:g}~+{hi:g}%")
    ax.bar(x - 0.18, [c["change_632_pct"] for c in changes], 0.36, color=COLORS["632"], label=LABELS["632"])
    ax.bar(x + 0.18, [c["change_fit_pct"] for c in changes], 0.36, color=COLORS["fit"], label=LABELS["fit"])
    ax.set_xticks(x, [c["case_id"] for c in changes])
    ax.set_ylim(0, 7)
    ax.set_xlabel("최종 합성 원본")
    ax.set_ylabel("같은 사진 대비 τ 변화율 (%)")
    ax.set_title("시간 눈금을 1.05배로 잘못 입력했을 때 추정값 변화(사진은 동일)")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    _save(fig, path)


def plot_truncation(rows: list[dict], path: Path) -> None:
    """(왼쪽) 정상·잘린 화면의 판독/보류 건수, (오른쪽) 보류된 잘린 화면에서 각 방법의 진단값."""
    use_korean_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    groups = [("정상 화면", truncation_outcomes(rows, "normal")), ("약 1τ에서 잘린 화면", truncation_outcomes(rows, "truncated"))]
    names = [g[0] for g in groups]
    within = np.array([g[1]["read_within"] for g in groups])
    outside = np.array([g[1]["read_outside"] for g in groups])
    held = np.array([g[1]["held"] for g in groups])
    ax1.bar(names, within, color="#2f9e44", label="판독 · 오차 ±5% 이내")
    ax1.bar(names, outside, bottom=within, color="#e03131", label="판독 · 오차 ±5% 밖(잘못 확정)")
    ax1.bar(names, held, bottom=within + outside, color="#adb5bd", label="판독 보류")
    for i, (w, o, h) in enumerate(zip(within, outside, held)):
        bottom = 0
        for count in (w, o, h):  # 각 막대 조각 가운데에 건수를 적는다
            if count:
                ax1.text(i, bottom + count / 2, f"{count}", ha="center", va="center", fontsize=10,
                         color="white", fontweight="bold")
            bottom += count
    totals = within + outside + held
    ax1.set_ylim(0, max(totals) * 1.55)
    ax1.set_ylabel("화면 수")
    ax1.set_title("판독 결과(전체 곡선법 기준)")
    ax1.legend(fontsize=8, loc="upper center")

    cut = by_condition(rows, "truncated")
    for k, method in enumerate(("632", "fit", "loglin", "free")):
        ratio = [r[f"tau_{method}_ms"] / r["tau_true_ms"] for r in cut]
        ax2.plot(np.full(len(ratio), k) + np.linspace(-0.15, 0.15, len(ratio)), ratio, "o", color=COLORS[method], ms=5)
        ax2.text(k, min(ratio) - 0.05, f"평균 {np.mean(ratio):.3f}", ha="center", va="top", fontsize=8.5)
    ax2.axhline(1.0, color="0.3", lw=1, label="정답 (추정 τ / 정답 τ = 1)")
    ax2.axhline(0.510, color=COLORS["632"], lw=1, ls="--", label="손계산 0.510τ (63.2%법, 끝값을 최종 전압으로 오인)")
    ax2.set_xticks(range(4), [LABELS[m] for m in ("632", "fit", "loglin", "free")], fontsize=8)
    ax2.set_ylabel("추정 τ / 정답 τ")
    ax2.set_ylim(0, 1.35)
    ax2.set_title(f"잘린 화면 {len(cut)}개의 진단값(보류되어 확정하지 않은 값)")
    ax2.legend(fontsize=7.5, loc="upper left")
    _save(fig, path)


def plot_settle_dev(rows: list[dict], threshold: float, path: Path) -> None:
    """개발용 자료에서 끝부분 정착 지표의 분포와 고정한 임계값."""
    use_korean_font()
    groups = [("정상", ("normal",)), ("흔들림", JITTER_CONDITIONS), ("시간축 오입력", ("timescale",)),
              ("1τ 잘림", ("truncated",))]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for k, (name, conds) in enumerate(groups):
        vals = np.array([r["settle_rel_diff"] for r in by_condition(rows, *conds)]) * 100
        ax.plot(np.full(len(vals), k) + np.linspace(-0.12, 0.12, len(vals)), np.maximum(vals, 1e-3), "o",
                color="#e03131" if "잘림" in name else "#1c7ed6", ms=6)
        ax.text(k, max(vals.max(), 1e-3) * 1.6, f"N = {len(vals)}\n최대 {vals.max():.2f}%", ha="center", fontsize=8)
    ax.axhline(threshold * 100, color="0.2", ls="--", lw=1.2, label=f"고정한 보류 임계값 {threshold:.0%}")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 100)
    _plain_log_ticks(ax.yaxis)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("끝부분 두 구간 중앙값 차이 / 전압 변화폭 (%)")
    ax.set_title("개발용 자료 6개: 최종 전압 정착 지표와 임계값 선택")
    ax.text(0.99, 0.02, "※ 차이가 0인 화면은 아래 경계(0.001%)에 표시", transform=ax.transAxes, ha="right",
            fontsize=7.5, color="0.35")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, path)


def plot_generator_error(path: Path, largest_used_ratio: float) -> None:
    """3강 수치적분 확장: 같은 RC 방정식을 오일러 합과 RK4로 풀었을 때 dt별 최대 오차.

    largest_used_ratio: 합성 자료를 만들 때 실제로 쓴 가장 큰 dt/τ(정답 파일에서 읽은 값).
    """
    use_korean_font()
    tau = 1e-3
    ratios = np.array([1 / 5, 1 / 10, 1 / 20, 1 / 50, 1 / 100, 1 / 200, 1 / 500])
    errors = {"오일러 합(3강)": [], "4차 룽게-쿠타(RK4)": []}
    for r in ratios:
        for name, solver in (("오일러 합(3강)", synth.euler_rc_response), ("4차 룽게-쿠타(RK4)", synth.rk4_rc_response)):
            t, v = solver(0.0, 1.0, tau, 6 * tau, r * tau)
            errors[name].append(np.max(np.abs(v - synth.analytic_rc_response(t, 0.0, 1.0, tau))))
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
    """조건별 네 방법의 평균 절대오차."""
    use_korean_font()
    methods = ("632", "loglin", "fit", "free")
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for k, m in enumerate(methods):
        means = [row[m][0] for row in table]
        bars = ax.bar(x + (k - 1.5) * 0.2, means, 0.2, color=COLORS[m], label=LABELS[m])
        for bar, value in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, value * 1.15, f"{value:.2g}", ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(top=max(row[m][0] for row in table for m in methods) * 3)
    _plain_log_ticks(ax.yaxis)
    ax.set_xticks(x, [f"{row['조건']}\n(N = {row['N']})" for row in table])
    ax.set_ylabel("평균 |τ 오차| (%)")
    ax.set_title("조건별 방법 비교(잘림 조건은 보류된 진단값)")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, path)
