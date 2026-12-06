"""사진 한 장 분석.

사용 예(저장소 맨 위 폴더에서):
    python src/analyze.py data/lab/clamper_R100.json --out results/lab
    python src/analyze.py data/synthetic/final/F01_normal.json --out results/demo --save-rectified
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from scopetau.analysis import AnalysisConfig, AnalysisResult, analyze, load_image
from scopetau.bmp_io import write_bmp24
from scopetau.report import draw_overlay, segment_line, write_result_json, write_trace_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="오실로스코프 화면 사진에서 RC 시정수를 읽는다.")
    parser.add_argument("config", type=Path,
                        help="분석 설정 JSON(사진, 눈금 대응점, 감도, 파형 색, 구간)")
    parser.add_argument("--out", type=Path, default=Path("results/analyze"), help="결과 폴더")
    parser.add_argument("--save-rectified", action="store_true",
                        help="펴진 화면을 24비트 BMP로 저장")
    parser.add_argument("--no-overlay", action="store_true", help="오버레이 그림을 만들지 않음")
    return parser.parse_args()


def print_summary(image: np.ndarray, config: AnalysisConfig, result: AnalysisResult) -> None:
    """입력 사진, 축 보정 품질, 입력 감도, 구간별 결과를 콘솔에 출력한다."""
    calib = result.calibration
    print(f"사진: {config.image_path.name}  ({image.shape[1]}×{image.shape[0]} px)")
    print(f"축 보정: 대응점 {len(config.control_points)}개, 재투영 오차 RMS {calib.fit_rms_px:.2f} px, "
          f"펴진 화면 한 칸 = {result.screen.px_per_div} px")
    # 시간 눈금 입력 오류는 사진만으로 찾을 수 없으므로 입력값을 항상 함께 보여 준다
    print(f"입력 감도: {config.time_per_div * 1e6:g} µs/div, {config.volt_per_div:g} V/div "
          "(시간 눈금을 잘못 입력하면 τ도 같은 비율로 틀린다)")
    for seg in result.segments:
        print(segment_line(seg))


def save_outputs(image: np.ndarray, result: AnalysisResult, out_dir: Path, stem: str,
                 overlay: bool, rectified: bool) -> None:
    """추적선 CSV, 결과 JSON, (선택) 오버레이 그림과 펴진 화면 BMP를 저장한다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_trace_csv(result, out_dir / f"{stem}_trace.csv")
    write_result_json(result, out_dir / f"{stem}_result.json")
    if overlay:
        draw_overlay(image, result, out_dir / f"{stem}_overlay.png", title=stem)
    if rectified:
        rgb = np.clip(result.screen.rgb, 0, 255).astype(np.uint8)
        write_bmp24(out_dir / f"{stem}_rectified.bmp", rgb)


def main() -> None:
    args = parse_args()
    config = AnalysisConfig.load(args.config)
    image = load_image(config.image_path)
    result = analyze(image, config)
    print_summary(image, config, result)
    save_outputs(image, result, args.out, args.config.stem, overlay=not args.no_overlay,
                 rectified=args.save_rectified)
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()
