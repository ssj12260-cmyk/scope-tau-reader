"""개발용(dev)·최종(final) 합성 시험 자료를 만든다.

    python src/make_dataset.py              # dev, final 모두
    python src/make_dataset.py --set dev

출력
- data/synthetic/<set>/<ID>_<조건>.png, .json : 분석 입력(사진 + 사용자가 정하는 설정). 정답 없음.
- data/truth/<set>/<ID>.json, <ID>_waveform.csv : 정답(τ = RC, RK4 전압 배열). 평가 코드만 읽는다.

조건: normal(정상), jitter1~3(세로 흔들림 σ = 1픽셀, 시드 3개), timescale(시간 눈금을 1.05배로 잘못 입력),
truncated(스텝 뒤 약 1τ에서 사진 오른쪽이 잘림).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scopetau import synth

ROOT = Path(__file__).resolve().parents[1]
SETS = {
    "dev": {"prefix": "D", "n": 6, "seed": 1001},
    "final": {"prefix": "F", "n": 12, "seed": 2002},
}
JITTER_PX = 1.0
JITTER_SEEDS = (1, 2, 3)
TIMESCALE_ERROR = 1.05
TRUNCATE_AT_TAU = 1.0


def set_specs(name: str) -> list[synth.ScreenSpec]:
    """final은 dev와 겹치지 않는 R·C 조합으로 만든다(새 원본)."""
    params = SETS[name]
    exclude = set()
    if name == "final":
        exclude = {(s.r_ohm, s.c_farad) for s in set_specs("dev")}
    return synth.make_screen_specs(params["prefix"], params["n"], params["seed"], exclude_pairs=exclude)


def analysis_config(spec: synth.ScreenSpec, image_name: str, image_width: int, time_per_div: float) -> dict:
    """사용자가 화면을 보고 입력하는 값만 담은 분석 설정."""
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


def build_set(name: str) -> None:
    out_dir = ROOT / "data" / "synthetic" / name
    truth_dir = ROOT / "data" / "truth" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_dir.mkdir(parents=True, exist_ok=True)
    set_seed = SETS[name]["seed"]

    for index, spec in enumerate(set_specs(name)):
        truth = synth.truth_waveform(spec)
        cid = spec.case_id
        normal = synth.render_screen(spec, truth)
        normal.save(out_dir / f"{cid}_normal.png")
        write_json(out_dir / f"{cid}_normal.json",
                   analysis_config(spec, f"{cid}_normal.png", normal.width, spec.time_per_div))
        write_json(out_dir / f"{cid}_timescale.json",
                   analysis_config(spec, f"{cid}_normal.png", normal.width, spec.time_per_div * TIMESCALE_ERROR))

        jitter_seeds = {}
        for k in JITTER_SEEDS:
            seed = [set_seed, index, k]
            image = synth.render_screen(spec, truth, JITTER_PX, np.random.default_rng(seed))
            image.save(out_dir / f"{cid}_jitter{k}.png")
            write_json(out_dir / f"{cid}_jitter{k}.json",
                       analysis_config(spec, f"{cid}_jitter{k}.png", image.width, spec.time_per_div))
            jitter_seeds[f"jitter{k}"] = seed

        cut, kept_tau = synth.truncate_screen(normal, spec, TRUNCATE_AT_TAU)
        cut.save(out_dir / f"{cid}_truncated.png")
        write_json(out_dir / f"{cid}_truncated.json",
                   analysis_config(spec, f"{cid}_truncated.png", cut.width, spec.time_per_div))

        truth_info = spec.to_dict()
        truth_info.update({
            "set": name,
            "px_per_tau": spec.tau / spec.time_per_div * spec.px_per_div,
            "swing_px": abs(spec.v_final - spec.v_start) / spec.volt_per_div * spec.px_per_div,
            "post_window_tau": (synth.GRID_DIVISIONS[0] - spec.step_div) * spec.time_per_div / spec.tau,
            "rk4_step_s": truth.rk4_step,
            "rk4_max_abs_error_vs_analytic_V": truth.max_abs_error_vs_analytic,
            "jitter_px": JITTER_PX, "jitter_seeds": jitter_seeds,
            "timescale_error": TIMESCALE_ERROR,
            "truncated_kept_tau": kept_tau,
            "waveform_csv": f"{cid}_waveform.csv",
        })
        write_json(truth_dir / f"{cid}.json", truth_info)
        with (truth_dir / f"{cid}_waveform.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["time_s", "voltage_V"])
            writer.writerows(zip(np.round(truth.t, 12), np.round(truth.v, 9)))
        print(f"{cid}: τ = {spec.tau * 1e3:.4g} ms (R = {spec.r_ohm:g} Ω, C = {spec.c_farad:g} F), "
              f"{spec.time_per_div * 1e3:g} ms/div, τ = {truth_info['px_per_tau']:.0f} px, "
              f"잘린 화면 {kept_tau:.2f}τ, RK4 오차 {truth.max_abs_error_vs_analytic:.1e} V")


def main() -> None:
    parser = argparse.ArgumentParser(description="합성 시험 자료 생성")
    parser.add_argument("--set", choices=[*SETS, "all"], default="all")
    args = parser.parse_args()
    for name in (SETS if args.set == "all" else [args.set]):
        print(f"== {name} ==")
        build_set(name)


if __name__ == "__main__":
    main()
