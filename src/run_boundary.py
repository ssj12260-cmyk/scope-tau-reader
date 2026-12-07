"""관측 길이에 따른 판독·보류와 ±5% 밖 오판독을 같은 파형에서 비교한다.

    python src/run_boundary.py --set dev       # 개발용 원본 6개(보류 임계값을 정한 자료)
    python src/run_boundary.py --set final     # 발견용: 기존 최종 원본 12개(여기서 3τ·4τ 오판독을 발견)
    python src/run_boundary.py --set holdout   # 독립 검증용: 수정 규칙을 고정한 뒤 만든 새 R·C 조합 12개
    python src/run_boundary.py                 # 세 세트 모두

원본 하나를 여러 길이로 잘라, 같은 추적선에 이전 규칙(끝값 고정 적합만 사용)과
수정 규칙(reliability.select_tau)을 함께 적용한다. 정답 τ는 화면 생성·자르기와 사후 채점에만 사용한다.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_dataset import ROOT, SETS, analysis_config, set_specs
from scopetau import synth
from scopetau.analysis import AnalysisConfig, analyze, analyze_segment
from scopetau.evaluate import TOLERANCE_PCT, rel_err_pct, write_rows
from scopetau.reliability import DEFAULT_RULES
from scopetau.report import use_korean_font

HOLDOUT_SEED = 31073
HOLDOUT_COUNT = 12
CUT_LENGTHS = (1, 2, 3, 4, 4.5, 5, 6)
JITTER_PX = (0, 1)
MIN_LONG_READ_FRACTION = 0.90
PREVIOUS_RULES = replace(DEFAULT_RULES, tau_agreement_limit=None)

SPLITS = ("dev", "final", "holdout")
SPLIT_TITLES = {"dev": "개발용", "final": "발견용(기존 최종 원본)", "holdout": "독립 검증용"}
SPLIT_NOTES = {
    "dev": "보류 임계값을 정할 때 쓴 개발용 원본이다.",
    "final": "계획서 기준을 처음 평가한 최종 원본이다. 이 세트를 3τ·4τ로 잘라 이전 규칙의 오판독을 발견했고 "
             "수정 규칙은 그 뒤에 만들었으므로, 이 결과는 독립 검증으로 세지 않는다.",
    "holdout": "수정 규칙을 고정한 뒤 처음 평가한 세트다. 기존 개발·최종 세트의 R·C 조합은 제외했다.",
}


@dataclass(frozen=True)
class VersionStyle:
    """그래프에서 이전·수정 규칙을 구분하는 선 모양."""

    label: str
    fmt: str             # matplotlib 선·표식 모양
    color: str
    marker_size: float
    marker_fill: str     # "none"이면 속이 빈 표식
    zorder: int


VERSION_STYLES = {
    "old": VersionStyle("수정 전", "o--", "#92551f", 8, "none", 3),
    "new": VersionStyle("수정 후", "s-", "#287c62", 4, "#287c62", 2),
}


def boundary_specs(split: str) -> tuple[list[synth.ScreenSpec], int]:
    """dev·final은 기존 합성 원본을 그대로 쓰고, holdout은 두 세트와 겹치지 않는 R·C 조합으로 새로 만든다."""
    if split in SETS:
        return set_specs(split), SETS[split]["seed"]
    excluded = {(s.r_ohm, s.c_farad) for name in SETS for s in set_specs(name)}
    specs = synth.make_screen_specs("B", HOLDOUT_COUNT, HOLDOUT_SEED, exclude_pairs=excluded)
    return specs, HOLDOUT_SEED


def evaluate_cut(screen, spec: synth.ScreenSpec, length: float) -> dict:
    """화면을 스텝 뒤 length τ에서 자르고, 이전·수정 규칙의 판정과 오차를 한 행으로 만든다."""
    crop, actual_length = synth.truncate_screen(screen, spec, length)
    settings = analysis_config(spec, f"{spec.case_id}.png", crop.width, spec.time_per_div)
    config = AnalysisConfig.from_dict(settings, ROOT)
    current = analyze(np.asarray(crop), config)
    # 두 버전이 완전히 같은 추적선과 축을 쓰도록 현재 추적 결과를 이전 규칙에 넘긴다.
    previous = analyze_segment(current.trace, current.calibration, config.segments[0], PREVIOUS_RULES)
    updated = current.segments[0]
    row = {"target_tau_count": length, "actual_tau_count": actual_length,
           "tail_fit_ms": 1000 * updated.tau_fit, "free_fit_ms": 1000 * updated.tau_free,
           "prefix_fit_ms": 1000 * updated.tau_prefix}
    for version, segment in (("old", previous), ("new", updated)):
        error = rel_err_pct(segment.reported_tau, spec.tau)
        unsafe = segment.is_read and (not math.isfinite(error) or abs(error) > TOLERANCE_PCT)
        row.update({
            f"{version}_status": segment.status,
            f"{version}_method": segment.reported_method,
            f"{version}_tau_ms": segment.reported_tau * 1000,
            f"{version}_error_pct": error,
            f"{version}_unsafe_read": unsafe,
            f"{version}_reason": " / ".join(segment.reasons),
        })
    return row


def evaluate_split(split: str) -> list[dict]:
    """세트의 원본마다 잡음 2조건 × 관측 길이 7가지를 평가한다."""
    specs, seed = boundary_specs(split)
    rows = []
    for index, spec in enumerate(specs):
        wave = synth.truth_waveform(spec)
        for sigma in JITTER_PX:
            # 한 원본과 잡음 수준에서는 하나의 사진을 여러 길이로 자른다.
            rng = np.random.default_rng([seed, index, sigma])
            screen = synth.render_screen(spec, wave, sigma, rng)
            for length in CUT_LENGTHS:
                row = {"case_id": spec.case_id, "split": split, "seed": seed,
                       "case_index": index, "jitter_px": sigma, "r_ohm": spec.r_ohm,
                       "c_farad": spec.c_farad, "tau_true_ms": 1000 * spec.tau}
                row.update(evaluate_cut(screen, spec, length))
                rows.append(row)
    return rows


def counts(rows: list[dict], version: str) -> tuple[int, int]:
    """(판독 수, ±5% 밖에서 확정한 수)."""
    read = sum(row[f"{version}_status"] == "판독" for row in rows)
    unsafe = sum(row[f"{version}_unsafe_read"] for row in rows)
    return read, unsafe


def read_errors(rows: list[dict], version: str) -> list[float]:
    """판독한 행의 오차(%)."""
    return [row[f"{version}_error_pct"] for row in rows
            if row[f"{version}_status"] == "판독" and math.isfinite(row[f"{version}_error_pct"])]


def error_range(rows: list[dict], version: str) -> str:
    errors = read_errors(rows, version)
    return f"{min(errors):+.2f} ~ {max(errors):+.2f}%" if errors else "—"


def by_length(rows: list[dict], length: float) -> list[dict]:
    return [row for row in rows if row["target_tau_count"] == length]


def summary_row(name: str, rows: list[dict]) -> str:
    """표 한 줄: 전체 수, 그리고 이전·수정 후 각각의 판독 수, 오판독 수, 오차 범위."""
    cells = [name, str(len(rows))]
    for version in ("old", "new"):
        read, unsafe = counts(rows, version)
        cells += [str(read), str(unsafe), error_range(rows, version)]
    return "| " + " | ".join(cells) + " |"


def worst_read_line(rows: list[dict]) -> str:
    """수정 후 확정값 가운데 오차가 가장 큰 조건."""
    read = [row for row in rows if row["new_status"] == "판독" and math.isfinite(row["new_error_pct"])]
    if not read:
        return "수정 후 확정한 조건이 없다."
    worst = max(read, key=lambda row: abs(row["new_error_pct"]))
    return (f"수정 후 확정값의 최대 |오차|는 {abs(worst['new_error_pct']):.2f}%"
            f"({worst['case_id']}, {worst['target_tau_count']:g}τ, σ = {worst['jitter_px']} px, "
            f"{worst['new_method']})였다.")


def write_summary(rows: list[dict], split: str, path: Path) -> None:
    n = len({row["case_id"] for row in rows})
    old_read, _ = counts(rows, "old")
    new_read, new_unsafe = counts(rows, "new")
    long_rows = by_length(rows, CUT_LENGTHS[-1])
    long_read, _ = counts(long_rows, "new")
    passed = new_unsafe == 0 and long_read >= MIN_LONG_READ_FRACTION * len(long_rows)
    lines = [
        f"# 잘린 RC 파형의 판독 신뢰성 · {SPLIT_TITLES[split]}",
        "",
        f"실행 명령은 `python src/run_boundary.py --set {split}`이다.",
        f"원본 {n}개(생성 시드 {rows[0]['seed']})에 관측 길이 7종과 세로 흔들림 σ = 0·1 px를 적용했다.",
        SPLIT_NOTES[split],
        "같은 원본에서 자른 화면들은 서로 짝지은 반복 조건이다. 서로 다른 실험 사진으로 세지 않는다.",
        "정답 τ는 캡처 길이와 평가 오차를 계산할 때만 쓴다. 분석 입력은 사진과 격자·감도·시작점이다.",
        "",
        f"오판독은 프로그램이 최종 출력한 시정수의 오차가 ±{TOLERANCE_PCT:g}%를 벗어나거나 값이 유한하지 않은 경우이다.",
        "수정 전은 끝값을 고정한 전체 곡선법을 쓴다. 수정 후는 판독마다 선택한 방법(tail_fit/free_fit)을 CSV에 남긴다.",
        "보류된 진단값은 오판독 건수와 오차 범위에서 제외한다. 보류 수는 전체 수에서 판독 수를 빼면 된다.",
        "",
        "| 관측 길이 | 전체 수 | 이전 판독 | 이전 오판독 | 이전 오차 범위 | 수정 후 판독 | 수정 후 오판독 | "
        "수정 후 오차 범위 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines += [summary_row(f"{length:g}τ", by_length(rows, length)) for length in CUT_LENGTHS]
    lines.extend([
        summary_row("전체", rows),
        "",
        f"보류율은 이전 {1 - old_read / len(rows):.1%}, 수정 후 {1 - new_read / len(rows):.1%}였다.",
        f"수정 후 확정한 {new_read}건 중 끝값 고정은 {sum(r['new_method'] == 'tail_fit' for r in rows)}건, "
        f"끝값 동시 추정은 {sum(r['new_method'] == 'free_fit' for r in rows)}건이었다.",
        worst_read_line(rows),
        f"평가 기준은 오판독 0건과 6τ 대조군 판독률 {MIN_LONG_READ_FRACTION:.0%} 이상을 동시에 충족하는 것이다.",
        f"이 세트에서 오판독 {new_unsafe}/{len(rows)}건, 6τ 판독 {long_read}/{len(long_rows)}건으로 "
        f"기준을 {'충족했다' if passed else '충족하지 못했다'}.",
        "같은 생성기 계열의 단일 지수 파형에 대한 결과이며 실제 회로에서의 정확도는 별도로 확인해야 한다.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def draw_holdout(rows: list[dict], path: Path) -> None:
    use_korean_font()
    fig, (risk, coverage) = plt.subplots(2, 1, figsize=(7.6, 5.0), sharex=True, layout="constrained")
    groups = [by_length(rows, length) for length in CUT_LENGTHS]
    for version, style in VERSION_STYLES.items():
        outcomes = [counts(group, version) for group in groups]
        options = dict(color=style.color, markersize=style.marker_size,
                       markerfacecolor=style.marker_fill, zorder=style.zorder)
        risk.plot(CUT_LENGTHS, [unsafe for _, unsafe in outcomes], style.fmt, label=style.label, **options)
        fractions = [100 * read / len(group) for (read, _), group in zip(outcomes, groups)]
        coverage.plot(CUT_LENGTHS, fractions, style.fmt, **options)
    risk.set_title(f"독립 원본 {HOLDOUT_COUNT}개 · 무잡음 및 1 px 흔들림 (길이당 {len(groups[0])}건)")
    risk.set_ylabel("±5% 밖 확정 (건)")
    risk.set_ylim(-1, len(groups[0]) + 1)
    risk.legend()
    coverage.set_ylabel("판독률 (%)")
    coverage.set_ylim(-5, 105)
    coverage.set_xticks(CUT_LENGTHS, [f"{x:g}" for x in CUT_LENGTHS])
    coverage.set_xlabel("스텝 이후 남긴 시간 / 정답 τ")
    for axis in (risk, coverage):
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="잘린 합성 화면의 경계 조건 평가")
    parser.add_argument("--set", choices=(*SPLITS, "all"), default="all")
    args = parser.parse_args()
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    for split in (SPLITS if args.set == "all" else (args.set,)):
        rows = evaluate_split(split)
        write_rows(rows, out / f"boundary_{split}.csv")
        summary = out / f"boundary_{split}.md"
        write_summary(rows, split, summary)
        if split == "holdout":
            draw_holdout(rows, out / "boundary_holdout.png")
        print(f"{split}: {len(rows)}건 평가, {summary.relative_to(ROOT)} 저장", flush=True)


if __name__ == "__main__":
    main()
