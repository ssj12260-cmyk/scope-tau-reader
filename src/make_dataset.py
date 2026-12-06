"""개발용(dev)·최종(final) 합성 시험 자료를 만든다.

    python src/make_dataset.py              # dev, final 모두
    python src/make_dataset.py --set dev

출력
- data/synthetic/<set>/<ID>_<조건>.png, .json : 분석 입력(사진 + 사용자가 정하는 설정). 정답 없음.
- data/truth/<set>/<ID>.json, <ID>_waveform.csv : 정답(τ = RC, RK4 전압 배열). 평가 코드만 읽는다.

조건: normal(정상), jitter1~3(세로 흔들림 σ = 1픽셀, 시드 3개), timescale(시간 눈금을 1.05배로
잘못 입력), truncated(스텝 뒤 약 1τ에서 사진 오른쪽이 잘림).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scopetau import synth

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "dev": {"prefix": "D", "n": 6, "seed": 1001},
    "final": {"prefix": "F", "n": 12, "seed": 2002},
}
JITTER_PX = 1.0           # 세로 흔들림의 표준편차(픽셀)
JITTER_SEEDS = (1, 2, 3)
TIMESCALE_ERROR = 1.05    # 시간 눈금 입력 오류 배율
TRUNCATE_AT_TAU = 1.0     # 잘린 화면: 스텝 뒤 몇 τ에서 자르는지


def set_specs(name: str) -> list[synth.ScreenSpec]:
    """자료 묶음의 화면 설정. final은 dev와 겹치지 않는 R·C 조합으로 만든다(새 원본)."""
    params = SETS[name]
    exclude = set()
    if name == "final":
        exclude = {(s.r_ohm, s.c_farad) for s in set_specs("dev")}
    return synth.make_screen_specs(params["prefix"], params["n"], params["seed"],
                                   exclude_pairs=exclude)


def analysis_config(spec: synth.ScreenSpec, image_name: str, image_width: int,
                    time_per_div: float) -> dict:
    """사용자가 화면을 보고 입력하는 값만 담은 분석 설정(정답은 넣지 않는다)."""
    return {
        "image": image_name,
        "grid": {"divisions": list(synth.GRID_DIVISIONS),
                 "control_points": synth.grid_control_points(spec, image_width)},
        "scale": {"time_per_div": time_per_div, "volt_per_div": spec.volt_per_div,
                  "time_at_left": 0.0, "volt_at_bottom": spec.volt_at_bottom},
        "trace": {"color": list(spec.trace_rgb)},
        "segments": [{"label": "스텝", "mode": "step", "start_div": spec.step_div}],
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def save_screen(out_dir: Path, name: str, image: Image.Image, spec: synth.ScreenSpec,
                time_per_div: float, image_name: str | None = None) -> None:
    """사진(이미 저장했으면 생략)과 분석 설정 JSON을 저장한다."""
    if image_name is None:
        image_name = f"{name}.png"
        image.save(out_dir / image_name)
    config = analysis_config(spec, image_name, image.width, time_per_div)
    write_json(out_dir / f"{name}.json", config)


def save_condition_screens(spec: synth.ScreenSpec, truth: synth.TruthWaveform, out_dir: Path,
                           seed_prefix: list[int]) -> dict:
    """원본 하나의 네 조건 화면을 저장하고, 정답 파일에 남길 조건 정보를 돌려준다."""
    cid = spec.case_id
    normal = synth.render_screen(spec, truth)
    save_screen(out_dir, f"{cid}_normal", normal, spec, spec.time_per_div)
    # 같은 사진에 시간 눈금만 틀리게 넣은 설정
    save_screen(out_dir, f"{cid}_timescale", normal, spec, spec.time_per_div * TIMESCALE_ERROR,
                image_name=f"{cid}_normal.png")

    jitter_seeds = {}
    for k in JITTER_SEEDS:
        seed = seed_prefix + [k]  # [묶음 시드, 원본 번호, k]: 화면마다 다른 재현 가능한 난수
        image = synth.render_screen(spec, truth, JITTER_PX, np.random.default_rng(seed))
        save_screen(out_dir, f"{cid}_jitter{k}", image, spec, spec.time_per_div)
        jitter_seeds[f"jitter{k}"] = seed

    cut, kept_tau = synth.truncate_screen(normal, spec, TRUNCATE_AT_TAU)
    save_screen(out_dir, f"{cid}_truncated", cut, spec, spec.time_per_div)
    return {"jitter_seeds": jitter_seeds, "truncated_kept_tau": kept_tau}


def save_truth(spec: synth.ScreenSpec, truth: synth.TruthWaveform, set_name: str,
               conditions: dict, truth_dir: Path) -> dict:
    """정답 정보 JSON과 정답 전압 CSV를 저장한다."""
    info = spec.to_dict()
    info.update({
        "set": set_name,
        "px_per_tau": spec.tau / spec.time_per_div * spec.px_per_div,
        "swing_px": abs(spec.v_final - spec.v_start) / spec.volt_per_div * spec.px_per_div,
        "post_window_tau": (synth.GRID_DIVISIONS[0] - spec.step_div) * spec.time_per_div / spec.tau,
        "rk4_step_s": truth.rk4_step,
        "rk4_max_abs_error_vs_analytic_V": truth.max_abs_error_vs_analytic,
        "jitter_px": JITTER_PX, "jitter_seeds": conditions["jitter_seeds"],
        "timescale_error": TIMESCALE_ERROR,
        "truncated_kept_tau": conditions["truncated_kept_tau"],
        "waveform_csv": f"{spec.case_id}_waveform.csv",
    })
    write_json(truth_dir / f"{spec.case_id}.json", info)
    with (truth_dir / info["waveform_csv"]).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "voltage_V"])
        writer.writerows(zip(np.round(truth.t, 12), np.round(truth.v, 9)))
    return info


def build_set(name: str) -> None:
    out_dir = ROOT / "data" / "synthetic" / name
    truth_dir = ROOT / "data" / "truth" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)

    for index, spec in enumerate(set_specs(name)):
        truth = synth.truth_waveform(spec)
        conditions = save_condition_screens(spec, truth, out_dir, [SETS[name]["seed"], index])
        info = save_truth(spec, truth, name, conditions, truth_dir)
        print(f"{spec.case_id}: τ = {spec.tau * 1e3:.4g} ms (R = {spec.r_ohm:g} Ω, "
              f"C = {spec.c_farad:g} F), {spec.time_per_div * 1e3:g} ms/div, "
              f"τ = {info['px_per_tau']:.0f} px, 잘린 화면 {conditions['truncated_kept_tau']:.2f}τ, "
              f"RK4 오차 {truth.max_abs_error_vs_analytic:.1e} V")


def main() -> None:
    parser = argparse.ArgumentParser(description="합성 시험 자료 생성")
    parser.add_argument("--set", choices=[*SETS, "all"], default="all")
    args = parser.parse_args()
    for name in (SETS if args.set == "all" else [args.set]):
        print(f"== {name} ==")
        build_set(name)


if __name__ == "__main__":
    main()
