"""실측 사진의 격자 교차점(대응점)을 찾아 분석 설정에 넣는다.

    python src/suggest_grid.py data/lab/clamper_R100.json --corners 27,42 1043,42 1043,478 27,478

--corners: 격자 바깥 네 모서리의 대략적인 픽셀 위치(왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래).
           그림판에서 마우스를 올리면 창 아래쪽에 나오는 좌표를 적으면 된다(± 10픽셀 정도면 충분).
설정 JSON의 grid.control_points를 찾은 교차점으로 바꾸고, 확인용 그림을 저장한다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scopetau.analysis import load_image  # noqa: E402
from scopetau.gridfind import GridResult, refine_grid  # noqa: E402
from scopetau.report import use_korean_font  # noqa: E402


def parse_corner(text: str) -> tuple[float, float]:
    x, y = text.split(",")
    return float(x), float(y)


def save_check_figure(image, grid: GridResult, path: Path, title: str) -> None:
    """찾은 격자선(하늘색)과 교차점(빨강)을 원본 위에 그린다."""
    use_korean_font()
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(9, 9 * height / width + 0.5))
    ax.imshow(image)
    for line in grid.lines:
        if line.vertical:
            ys = [0, height]
            xs = [line.slope * y + line.offset for y in ys]
        else:
            xs = [0, width]
            ys = [line.slope * x + line.offset for x in xs]
        ax.plot([x - 0.5 for x in xs], [y - 0.5 for y in ys], color="#66d9ff", lw=0.6)
    u = [p["px"][0] - 0.5 for p in grid.control_points]
    v = [p["px"][1] - 0.5 for p in grid.control_points]
    ax.plot(u, v, "+", color="#ff3b30", ms=7, mew=1.2)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    ax.set_title(f"{title}: 교차점 {len(grid.control_points)}개, "
                 f"호모그래피 잔차 RMS {grid.homography_rms_px:.2f} px", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="실측 사진의 격자 교차점을 찾아 설정에 넣는다.")
    parser.add_argument("config", type=Path, help="분석 설정 JSON(사진 경로가 들어 있어야 함)")
    parser.add_argument("--corners", nargs=4, type=parse_corner, required=True,
                        metavar="X,Y", help="왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래")
    parser.add_argument("--check-dir", type=Path, default=Path("results/lab"),
                        help="확인용 그림을 저장할 폴더")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    divisions = tuple(config.get("grid", {}).get("divisions", (10, 8)))
    image = load_image(args.config.parent / config["image"])
    grid = refine_grid(image, args.corners, divisions)

    config["grid"] = {"divisions": list(divisions), "control_points": grid.control_points}
    args.config.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")

    args.check_dir.mkdir(parents=True, exist_ok=True)
    check_path = args.check_dir / f"{args.config.stem}_grid_check.png"
    save_check_figure(image, grid, check_path, args.config.stem)
    missing = [f"{'세로' if ln.vertical else '가로'}{ln.index}" for ln in grid.lines
               if ln.found_points == 0]
    print(f"교차점 {len(grid.control_points)}개 저장 → {args.config}")
    print(f"호모그래피 잔차 RMS {grid.homography_rms_px:.2f} px, 확인 그림 {check_path}")
    if missing:
        print(f"점을 충분히 찾지 못해 예측 위치를 쓴 격자선: {', '.join(missing)}")


if __name__ == "__main__":
    main()
