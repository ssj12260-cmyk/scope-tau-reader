"""평가: 분석 결과를 정답과 비교하고 계획서의 성공 기준을 판정한다.

정답 파일(data/truth)은 이 모듈만 읽는다. 분석 함수에는 사진과 설정만 넘긴다.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .analysis import AnalysisResult, analyze_file

CONDITIONS = ("normal", "jitter1", "jitter2", "jitter3", "timescale", "truncated")
JITTER_CONDITIONS = ("jitter1", "jitter2", "jitter3")
METHOD_KEYS = ("632", "loglin", "fit", "free")  # CSV 열 이름 err_<key>_pct, tau_<key>_ms
TOLERANCE_PCT = 5.0                  # 기준 1·4의 허용오차
TIMESCALE_EXPECTED_PCT = (4.5, 5.5)  # 기준 3: 시간 눈금 1.05배 입력 시 기대 변화율
HAND_CALC_TRUNCATED_632 = 0.510      # 1τ 잘림 화면에서 63.2%법의 손계산 값(τ 배수)


def rel_err_pct(estimate: float, truth: float) -> float:
    """상대오차(%) = 100 × (추정 / 정답 − 1). 추정값이 없으면 nan."""
    return 100.0 * (estimate / truth - 1.0) if math.isfinite(estimate) else math.nan


def load_truth(truth_dir: Path, case_id: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """정답 정보(JSON)와 정답 전압 배열(CSV)을 읽는다."""
    info = json.loads((truth_dir / f"{case_id}.json").read_text(encoding="utf-8"))
    wave = np.loadtxt(truth_dir / info["waveform_csv"], delimiter=",", skiprows=1)
    return info, wave[:, 0], wave[:, 1]


def trace_nrmse_pct(result: AnalysisResult, truth: dict, truth_t: np.ndarray,
                    truth_v: np.ndarray) -> float:
    """추적선 전압과 정답 전압의 RMSE를 전압 변화폭으로 나눈 값(%)."""
    calib, trace = result.calibration, result.trace
    found = trace.valid
    t = calib.time_of(trace.gx[found])
    v = calib.volt_of(trace.gy[found])
    v_true = np.interp(t, truth_t, truth_v)
    swing = abs(truth["v_final"] - truth["v_start"])
    return 100.0 * float(np.sqrt(np.mean((v - v_true) ** 2))) / swing


def evaluate_case(config_path: Path, condition: str, truth: dict, truth_t: np.ndarray,
                  truth_v: np.ndarray) -> dict:
    """화면 한 장을 분석하고 정답과 비교한 결과 한 행(CSV 한 줄)."""
    result = analyze_file(config_path)
    seg = result.segments[0]
    tau = truth["tau_s"]
    row = {
        "case_id": truth["case_id"], "condition": condition, "tau_true_ms": tau * 1e3,
        "px_per_tau": truth["px_per_tau"], "swing_px": truth["swing_px"],
        "trace": truth["trace_name"], "input_time_per_div_ms": result.config.time_per_div * 1e3,
        "status": seg.status, "reasons": " / ".join(seg.reasons),
        "reported_tau_ms": seg.reported_tau * 1e3, "reported_method": seg.reported_method,
        "err_reported_pct": rel_err_pct(seg.reported_tau, tau),
        "tau_632_ms": seg.tau_632 * 1e3, "tau_fit_ms": seg.tau_fit * 1e3,
        "tau_loglin_ms": seg.tau_loglin * 1e3, "tau_free_ms": seg.tau_free * 1e3,
        "err_632_pct": rel_err_pct(seg.tau_632, tau), "err_fit_pct": rel_err_pct(seg.tau_fit, tau),
        "err_loglin_pct": rel_err_pct(seg.tau_loglin, tau),
        "err_free_pct": rel_err_pct(seg.tau_free, tau),
        "valid_ratio": seg.valid_ratio, "settle_rel_diff": seg.settle_rel_diff,
        "change_div": seg.change_div, "crossing_gap": seg.crossing_gap,
        "window_tau": seg.window_s / tau,
        "trace_nrmse_pct": math.nan,
    }
    # 시간 눈금을 일부러 틀리게 준 조건은 시간축이 어긋나 있으므로 추적선 비교에서 뺀다
    if condition != "timescale":
        row["trace_nrmse_pct"] = trace_nrmse_pct(result, truth, truth_t, truth_v)
    return row


def evaluate_set(data_dir: Path, truth_dir: Path) -> list[dict]:
    """자료 묶음(dev 또는 final)의 모든 원본 × 조건을 평가한다."""
    rows = []
    for truth_file in sorted(truth_dir.glob("*.json")):
        truth, truth_t, truth_v = load_truth(truth_dir, truth_file.stem)
        for condition in CONDITIONS:
            config = data_dir / f"{truth['case_id']}_{condition}.json"
            rows.append(evaluate_case(config, condition, truth, truth_t, truth_v))
    return rows


def write_rows(rows: list[dict], path: Path) -> None:
    """평가 행을 CSV로 저장한다. 실수는 유효숫자 6자리로 적는다."""
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def by_condition(rows: list[dict], *conditions: str) -> list[dict]:
    return [r for r in rows if r["condition"] in conditions]


# =====================================================================================
# 성공 기준(계획서 5장)
# =====================================================================================
@dataclass
class Criterion:
    name: str
    target: str
    measured: str
    passed: bool


def criterion_normal(rows: list[dict]) -> Criterion:
    """기준 1: 정상 화면 N개 중 N−1개 이상에서 전체 곡선법 오차가 5% 이내."""
    normal = by_condition(rows, "normal")
    good = [r for r in normal if r["status"] == "판독" and abs(r["err_fit_pct"]) <= TOLERANCE_PCT]
    worst = max(abs(r["err_fit_pct"]) for r in normal)
    mean_nrmse = np.mean([r["trace_nrmse_pct"] for r in normal])
    return Criterion(
        "1. 정상 화면", f"{len(normal)}개 중 {len(normal) - 1}개 이상 전체 곡선법 오차 5% 이내",
        f"{len(good)}/{len(normal)}개 (최대 |오차| {worst:.2f}%, "
        f"추적선 정규화 RMSE 평균 {mean_nrmse:.2f}%)",
        len(good) >= len(normal) - 1)


def jitter_summary(rows: list[dict]) -> dict:
    """흔들림 화면에서 두 방법(63.2%법, 전체 곡선법)을 같은 화면끼리 짝지어 비교한다.

    원본별로는 시드 3개의 절대오차를 평균한 뒤 어느 방법이 더 정확했는지 센다.
    """
    jitter = by_condition(rows, *JITTER_CONDITIONS)
    abs_632 = [abs(r["err_632_pct"]) for r in jitter]
    abs_fit = [abs(r["err_fit_pct"]) for r in jitter]
    per_case = {}
    for cid in sorted({r["case_id"] for r in jitter}):
        runs = [r for r in jitter if r["case_id"] == cid]
        per_case[cid] = {m: float(np.mean([abs(r[f"err_{m}_pct"]) for r in runs]))
                         for m in ("632", "fit", "free")}
    return {
        "cases": per_case,
        "mean_abs_632": float(np.mean(abs_632)), "mean_abs_fit": float(np.mean(abs_fit)),
        "max_abs_632": float(np.max(abs_632)), "max_abs_fit": float(np.max(abs_fit)),
        "case_wins_fit": sum(v["fit"] < v["632"] for v in per_case.values()),
        "run_wins_fit": sum(b < a for a, b in zip(abs_632, abs_fit)),
        "n_runs": len(jitter), "n_cases": len(per_case),
        "held": sum(r["status"] != "판독" for r in jitter),
    }


def criterion_jitter(rows: list[dict]) -> Criterion:
    """기준 2: 두 방법의 비교 결과를 보고한다(특정 방법의 승리는 성공 조건이 아니다)."""
    s = jitter_summary(rows)
    return Criterion(
        "2. 두 방법 비교(흔들림 σ = 1픽셀)", "파형별 오차·쌍별 차이·더 정확한 원본 수 보고(승패는 기준 아님)",
        f"평균 |오차| 63.2%법 {s['mean_abs_632']:.2f}%, 전체 곡선법 {s['mean_abs_fit']:.2f}% · "
        f"전체 곡선법이 더 정확한 원본 {s['case_wins_fit']}/{s['n_cases']}개 "
        f"(실행 {s['run_wins_fit']}/{s['n_runs']}회)",
        True)


def timescale_changes(rows: list[dict]) -> list[dict]:
    """같은 사진에서 시간 눈금만 1.05배로 넣었을 때 각 추정값의 변화율(%)."""
    normal = {r["case_id"]: r for r in by_condition(rows, "normal")}
    changes = []
    for r in by_condition(rows, "timescale"):
        base = normal[r["case_id"]]
        changes.append({"case_id": r["case_id"],
                        "change_632_pct": 100 * (r["tau_632_ms"] / base["tau_632_ms"] - 1),
                        "change_fit_pct": 100 * (r["tau_fit_ms"] / base["tau_fit_ms"] - 1)})
    return changes


def criterion_timescale(rows: list[dict]) -> Criterion:
    """기준 3: 시간 눈금 입력 오류(1.05배)가 τ에 그대로(+5%) 전달되는지 검산한다."""
    changes = timescale_changes(rows)
    lo, hi = TIMESCALE_EXPECTED_PCT
    values = [c[k] for c in changes for k in ("change_632_pct", "change_fit_pct")]
    inside = all(lo <= v <= hi for v in values)
    return Criterion(
        "3. 시간축 입력 오류 검산", "시간 눈금 1.05배 입력 시 두 추정값 모두 +4.5~+5.5%",
        f"{len(changes)}개 원본에서 변화율 {min(values):+.3f}% ~ {max(values):+.3f}%", inside)


def truncation_outcomes(rows: list[dict], condition: str) -> dict:
    """보류 / 판독·허용오차 이내 / 판독·허용오차 밖 건수(프로그램이 실제로 확정한 τ 기준)."""
    group = by_condition(rows, condition)
    read = [r for r in group if r["status"] == "판독"]
    within = sum(abs(r["err_reported_pct"]) <= TOLERANCE_PCT for r in read)
    return {"n": len(group), "held": len(group) - len(read),
            "read_within": within, "read_outside": len(read) - within}


def criterion_truncation(rows: list[dict]) -> Criterion:
    """기준 4: 잘린 화면에서 틀린 값을 확정하지 않고, 정상 화면은 보류하지 않는다."""
    cut = truncation_outcomes(rows, "truncated")
    normal = truncation_outcomes(rows, "normal")
    ratio = np.mean([r["tau_632_ms"] / r["tau_true_ms"] for r in by_condition(rows, "truncated")])
    passed = cut["read_outside"] <= 1 and normal["held"] <= 1
    return Criterion(
        "4. 판독 보류", "잘린 화면에서 ±5% 밖 값 확정 1개 이하, 정상 화면 보류 1개 이하",
        f"잘린 {cut['n']}개: 보류 {cut['held']}, 판독·이내 {cut['read_within']}, "
        f"판독·밖 {cut['read_outside']} · 정상 보류 {normal['held']}개 · "
        f"보류된 63.2% 진단값 평균 {ratio:.3f}τ(손계산 {HAND_CALC_TRUNCATED_632:.3f}τ)",
        passed)


def all_criteria(rows: list[dict]) -> list[Criterion]:
    return [criterion_normal(rows), criterion_jitter(rows), criterion_timescale(rows),
            criterion_truncation(rows)]


def method_table(rows: list[dict]) -> list[dict]:
    """조건별 네 방법의 평균·최대 절대오차(%). 잘림 조건은 보류된 진단값이다."""
    table = []
    groups = {"정상": ("normal",), "흔들림": JITTER_CONDITIONS, "잘림(진단값)": ("truncated",)}
    for label, conditions in groups.items():
        group = by_condition(rows, *conditions)
        entry = {"조건": label, "N": len(group)}
        for m in METHOD_KEYS:
            errs = np.abs([r[f"err_{m}_pct"] for r in group])
            entry[m] = (float(np.nanmean(errs)), float(np.nanmax(errs)))
        table.append(entry)
    return table
