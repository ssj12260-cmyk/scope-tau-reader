"""관측 길이에 따른 판독·보류와 ±5% 밖 오판독을 같은 파형에서 비교한다.

    python src/run_boundary.py --set dev
    python src/run_boundary.py --set holdout

기존 개발 원본은 점검용으로, 새 R·C 조합은 규칙 확정 후 평가용으로 사용한다.
정답 τ는 화면 생성·자르기와 사후 채점에만 사용한다.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace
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


def boundary_specs(split: str):
    if split == "dev":
        return set_specs("dev"), SETS["dev"]["seed"]
    excluded = {(s.r_ohm, s.c_farad) for name in ("dev", "final") for s in set_specs(name)}
    specs = synth.make_screen_specs("B", HOLDOUT_COUNT, HOLDOUT_SEED, exclude_pairs=excluded)
    return specs, HOLDOUT_SEED


def evaluate_cut(screen, spec: synth.ScreenSpec, length: float) -> dict:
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
    read = sum(row[f"{version}_status"] == "판독" for row in rows)
    unsafe = sum(row[f"{version}_unsafe_read"] for row in rows)
    return read, unsafe


def by_length(rows: list[dict], length: float) -> list[dict]:
    return [row for row in rows if row["target_tau_count"] == length]


def write_summary(rows: list[dict], split: str, path: Path) -> None:
    title = "개발용" if split == "dev" else "독립 검증용"
    n = len({row["case_id"] for row in rows})
    old_read, old_unsafe = counts(rows, "old")
    new_read, new_unsafe = counts(rows, "new")
    long_rows = by_length(rows, CUT_LENGTHS[-1])
    long_read, _ = counts(long_rows, "new")
    passed = new_unsafe == 0 and long_read >= MIN_LONG_READ_FRACTION * len(long_rows)
    lines = [
        f"# 잘린 RC 파형의 판독 신뢰성 · {title}",
        "",
        f"실행 명령은 `python src/run_boundary.py --set {split}`이다.",
        f"원본 {n}개(생성 시드 {rows[0]['seed']})에 관측 길이 7종과 세로 흔들림 σ = 0·1 px를 적용했다.",
        "같은 원본에서 자른 화면들은 서로 짝지은 반복 조건이다. 서로 다른 실험 사진으로 세지 않는다.",
        "기존 개발·최종 세트의 R·C 조합은 새 독립 검증 세트에서 제외했다.",
        "정답 τ는 캡처 길이와 평가 오차를 계산할 때만 쓴다. 분석 입력은 사진과 격자·감도·시작점이다.",
        "",
        f"오판독은 프로그램이 최종 출력한 시정수의 오차가 ±{TOLERANCE_PCT:g}%를 벗어나거나 값이 유한하지 않은 경우이다.",
        "수정 전은 끝값을 고정한 전체 곡선법을 쓴다. 수정 후는 판독마다 선택한 방법(tail_fit/free_fit)을 CSV에 남긴다.",
        "보류된 진단값은 오판독 건수에서 제외한다. 보류 수는 전체 수에서 판독 수를 빼면 된다.",
        "",
        "| 관측 길이 | 전체 수 | 이전 판독 | 이전 오판독 | 수정 후 판독 | 수정 후 오판독 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for length in CUT_LENGTHS:
        group = by_length(rows, length)
        before, outside_before = counts(group, "old")
        after, outside_after = counts(group, "new")
        lines.append(f"| {length:g}τ | {len(group)} | {before} | {outside_before} | {after} | {outside_after} |")
    lines.extend([
        f"| 전체 | {len(rows)} | {old_read} | {old_unsafe} | {new_read} | {new_unsafe} |",
        "",
        f"보류율은 이전 {1 - old_read / len(rows):.1%}, 수정 후 {1 - new_read / len(rows):.1%}였다.",
        f"수정 후 확정한 {new_read}건 중 끝값 고정은 {sum(r['new_method'] == 'tail_fit' for r in rows)}건, "
        f"끝값 동시 추정은 {sum(r['new_method'] == 'free_fit' for r in rows)}건이었다.",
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
    styles = (("old", "수정 전", "o--", 8, "none", 3),
              ("new", "수정 후", "s-", 4, "#287c62", 2))
    for version, label, style, size, marker_fill, zorder in styles:
        outcomes = [counts(group, version) for group in groups]
        options = dict(markersize=size, markerfacecolor=marker_fill, zorder=zorder,
                       color="#92551f" if version == "old" else "#287c62")
        risk.plot(CUT_LENGTHS, [n for _, n in outcomes], style, label=label, **options)
        fractions = [100 * read / len(group) for (read, _), group in zip(outcomes, groups)]
        coverage.plot(CUT_LENGTHS, fractions, style, **options)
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
    parser.add_argument("--set", choices=("dev", "holdout", "all"), default="all")
    args = parser.parse_args()
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    for split in (("dev", "holdout") if args.set == "all" else (args.set,)):
        rows = evaluate_split(split)
        write_rows(rows, out / f"boundary_{split}.csv")
        summary = out / f"boundary_{split}.md"
        write_summary(rows, split, summary)
        if split == "holdout":
            draw_holdout(rows, out / "boundary_holdout.png")
        print(f"{split}: {len(rows)}건 평가, {summary.relative_to(ROOT)} 저장", flush=True)


if __name__ == "__main__":
    main()
