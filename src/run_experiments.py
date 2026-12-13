"""합성 자료 평가.

    python src/run_experiments.py --set dev     # 개발용 6개: 보류 임계값 확인
    python src/run_experiments.py --set final   # 최종 12개: 성공 기준 판정, 그래프, 요약표

결과: results/의 대표 그래프 01, figures/의 추가 그림, tables/의 원자료, summaries/의 요약표
"""
from __future__ import annotations

import argparse
import json

from scopetau import plots, result_paths
from scopetau.analysis import analyze_file, load_image
from scopetau.evaluate import (METHOD_KEYS, all_criteria, by_condition, evaluate_set, method_table,
                               write_rows)
from scopetau.reliability import DEFAULT_RULES
from scopetau.report import draw_overlay

ROOT = result_paths.ROOT


def criteria_section(rows: list[dict]) -> list[str]:
    lines = ["## 성공 기준", "", "| 기준 | 목표 | 측정 | 판정 |", "|---|---|---|---|"]
    for c in all_criteria(rows):
        lines.append(f"| {c.name} | {c.target} | {c.measured} | {'달성' if c.passed else '미달'} |")
    return lines


def method_section(rows: list[dict]) -> list[str]:
    lines = ["## 방법별 평균 / 최대 |τ 오차| (%)", "",
             "| 조건 | N | 63.2% 판독법 | 로그 직선 최소제곱 | 전체 곡선 최소제곱 | 확장: Vf 동시 추정 |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in method_table(rows):
        cells = " | ".join(f"{row[m][0]:.3f} / {row[m][1]:.3f}" for m in METHOD_KEYS)
        lines.append(f"| {row['조건']} | {row['N']} | {cells} |")
    return lines


def normal_case_section(rows: list[dict]) -> list[str]:
    lines = ["## 원본별 정상 화면 결과", "",
             "| ID | 정답 τ (ms) | τ의 가로 픽셀 | 전압 폭 (px) | 63.2%법 오차 | 전체 곡선법 오차 "
             "| 추적선 RMSE | 상태 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in sorted(by_condition(rows, "normal"), key=lambda r: r["tau_true_ms"]):
        lines.append(f"| {r['case_id']} | {r['tau_true_ms']:.4g} | {r['px_per_tau']:.0f} | "
                     f"{r['swing_px']:.0f} | {r['err_632_pct']:+.2f}% | {r['err_fit_pct']:+.2f}% | "
                     f"{r['trace_nrmse_pct']:.2f}% | {r['status']} |")
    return lines


def markdown_summary(set_name: str, rows: list[dict]) -> str:
    lines = [f"# 합성 자료 평가 요약 ({set_name})", "",
             f"생성 명령: `python src/run_experiments.py --set {set_name}` · 화면 {len(rows)}건", ""]
    lines += criteria_section(rows) + [""] + method_section(rows) + [""] + normal_case_section(rows)
    return "\n".join(lines) + "\n"


def largest_rk4_step_ratio() -> float:
    ratios = []
    for path in (ROOT / "data" / "truth").glob("*/*.json"):
        info = json.loads(path.read_text(encoding="utf-8"))
        ratios.append(info["rk4_step_s"] / info["tau_s"])
    return max(ratios)


def save_example_overlays(rows: list[dict], set_name: str) -> None:
    """정답 τ가 중간인 원본 하나의 정상·잘린 화면 오버레이."""
    normal = sorted(by_condition(rows, "normal"), key=lambda r: r["tau_true_ms"])
    cid = normal[len(normal) // 2]["case_id"]
    for condition in ("normal", "truncated"):
        config = ROOT / "data" / "synthetic" / set_name / f"{cid}_{condition}.json"
        result = analyze_file(config)
        image = load_image(result.config.image_path)
        draw_overlay(image, result, result_paths.FIGURES / f"overlay_synthetic_{condition}.png",
                     title=f"{cid}_{condition}")


def save_final_figures(rows: list[dict], set_name: str) -> None:
    figures = result_paths.FIGURES
    plots.plot_normal_errors(rows, figures / "tau_error_normal_and_jitter.png")
    plots.plot_jitter_paired(rows, result_paths.JITTER_PLOT)
    plots.plot_timescale(rows, figures / "timescale_input_error_check.png")
    plots.plot_truncation(rows, figures / "truncation_hold_outcomes.png")
    plots.plot_method_summary(method_table(rows), figures / "method_error_summary.png")
    plots.plot_generator_error(figures / "generator_rk4_vs_euler.png", largest_rk4_step_ratio())
    save_example_overlays(rows, set_name)


def run(set_name: str) -> None:
    rows = evaluate_set(ROOT / "data" / "synthetic" / set_name, ROOT / "data" / "truth" / set_name)
    result_paths.prepare_directories()
    write_rows(rows, result_paths.TABLES / f"{set_name}_cases.csv")
    summary = markdown_summary(set_name, rows)
    (result_paths.SUMMARIES / f"summary_{set_name}.md").write_text(summary, encoding="utf-8")
    if set_name == "dev":
        plots.plot_settle_dev(rows, DEFAULT_RULES.settle_max_rel_diff,
                              result_paths.FIGURES / "dev_settle_threshold.png")
    else:
        save_final_figures(rows, set_name)

    print(f"== {set_name}: 화면 {len(rows)}건 ==")
    for c in all_criteria(rows):
        print(f"[{'달성' if c.passed else '미달'}] {c.name}: {c.measured}")


def main() -> None:
    parser = argparse.ArgumentParser(description="합성 자료 평가")
    parser.add_argument("--set", choices=["dev", "final", "all"], default="all")
    args = parser.parse_args()
    for name in (["dev", "final"] if args.set == "all" else [args.set]):
        run(name)


if __name__ == "__main__":
    main()
