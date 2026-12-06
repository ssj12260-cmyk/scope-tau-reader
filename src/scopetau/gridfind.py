"""격자 교차점 찾기(보조 도구): 바깥 네 모서리만 대략 지정하면 격자선을 따라 교차점 위치를 다듬는다.

실측 사진의 대응점(control_points)을 사람이 99개 모두 찍는 대신 쓴다.
1. 네 모서리로 첫 호모그래피를 구해 각 격자선이 사진의 어디쯤 있는지 예측한다(4-1강).
2. 격자선을 따라 여러 위치에서, 선을 가로지르는 짧은 구간의 '격자선 점수'가 가장 큰 곳을 찾는다.
   격자선은 푸른 기가 도는 회색이다. 파형(초록이 가장 큼)·커서와 트리거 선(빨강이 가장 큼)은
   과노출로 흰색에 가까워도 가장 큰 채널이 다르므로 점수에서 뺀다.
3. 예측 위치에서 크게 벗어난 점(파형과 겹친 곳 등)을 버리고, 격자선마다 직선을 최소제곱으로 맞춘다
   (4-2강). 세로선과 가로선의 교점을 대응점으로 쓴다.
4. 교점으로 호모그래피를 다시 구해 2~3을 반복한다. 첫 회는 넓게(± 0.45칸), 다음부터는 좁게 찾는다.
   비스듬히 찍은 사진은 네 모서리만으로는 안쪽 격자선 위치가 0.3칸 넘게 어긋날 수 있기 때문이다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibrate import apply_homography, bilinear_sample, fit_homography, solve_normal_equations

MAX_GRID_CHROMA = 70.0      # 격자선 픽셀의 (RGB 최댓값 − 최솟값) 상한: 이보다 색이 진하면 격자선이 아니다
BLUE_TOLERANCE = 3.0        # 파랑이 빨강·초록보다 이만큼 작아도 '푸른 회색'으로 본다
SEARCH_HALF_DIVS = (0.45, 0.2, 0.2)  # 회차별 탐색 범위: 예측 위치 ± 이 칸 수 안에서 격자선을 찾는다
SEARCH_STEP_PX = 0.5        # 선을 가로지르며 점수를 읽는 간격
SAMPLES_PER_LINE = 80       # 격자선 하나를 따라 찾아보는 위치 수
AVOID_CROSSING_DIV = 0.12   # 다른 격자선·가운데 축 눈금과 겹치는 위치는 건너뛴다
MIN_PEAK_CONTRAST = 12.0    # 봉우리가 구간 중앙값보다 이만큼 밝아야 격자선으로 인정한다
MAX_FIT_RESIDUAL_PX = 2.0   # 직선에서 이보다 먼 점은 빼고 다시 맞춘다
MAX_SHIFT_SPREAD_PX = 3.0   # 예측 위치로부터의 이동량이 중앙값에서 이보다 다르면 이상점으로 버린다
MIN_POINTS_PER_LINE = 5     # 이보다 적게 찾으면 그 선은 예측 위치를 그대로 쓴다


@dataclass
class GridLine:
    """사진 속 격자선 하나. 세로선은 x = slope·y + offset, 가로선은 y = slope·x + offset."""

    vertical: bool
    index: int          # 세로선이면 gx, 가로선이면 gy
    slope: float
    offset: float
    found_points: int   # 직선 맞춤에 쓴 점 수(0이면 예측 위치를 쓴 선)


@dataclass
class GridResult:
    control_points: list[dict]
    lines: list[GridLine]
    homography_rms_px: float   # 교차점들을 호모그래피 하나로 설명할 때의 잔차 RMS(렌즈 왜곡 지표)


def grid_score(image: np.ndarray) -> np.ndarray:
    """픽셀마다 '격자선다운 정도': 색이 옅고 파랑이 가장 큰(푸른 회색) 픽셀은 밝기, 나머지는 0."""
    rgb = image.astype(float)
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    bluish = rgb[..., 2] >= np.maximum(rgb[..., 0], rgb[..., 1]) - BLUE_TOLERANCE
    return np.where((chroma <= MAX_GRID_CHROMA) & bluish, rgb.mean(axis=-1), 0.0)


def _px_per_div(h: np.ndarray, divisions: tuple[int, int]) -> float:
    center = np.array([[divisions[0] / 2, divisions[1] / 2]])
    p = apply_homography(h, np.vstack([center, center + [1, 0], center + [0, 1]]))
    return float(np.sqrt(np.linalg.norm(p[1] - p[0]) * np.linalg.norm(p[2] - p[0])))


def _peak_offset(profile: np.ndarray, offsets: np.ndarray) -> float | None:
    """점수 단면에서 봉우리 위치(픽셀). 세 점 포물선으로 칸 사이 위치까지 구한다."""
    k = int(np.argmax(profile))
    if k == 0 or k == len(profile) - 1:
        return None  # 봉우리가 탐색 구간 끝이면 격자선이 구간 밖에 있다
    if profile[k] - np.median(profile) < MIN_PEAK_CONTRAST:
        return None
    left, mid, right = profile[k - 1], profile[k], profile[k + 1]
    curvature = left - 2 * mid + right
    shift = 0.5 * (left - right) / curvature if curvature != 0 else 0.0
    return float(offsets[k] + shift * SEARCH_STEP_PX)


def _find_line_points(score: np.ndarray, h: np.ndarray, divisions: tuple[int, int],
                      index: int, vertical: bool, half_width_px: float) -> np.ndarray:
    """격자선 하나를 따라가며, 선을 가로지르는 방향으로 실제 선 위치를 찾는다. 반환: (N, 2) 픽셀 좌표.

    예측 위치로부터의 이동량이 대부분의 점과 크게 다른 점(파형·글자와 겹친 곳)은 버린다.
    """
    length = divisions[1] if vertical else divisions[0]
    positions = np.linspace(0, length, SAMPLES_PER_LINE + 2)[1:-1]
    positions = positions[np.abs(positions - np.round(positions)) > AVOID_CROSSING_DIV]
    offsets = np.arange(-half_width_px, half_width_px + 1e-9, SEARCH_STEP_PX)

    found = []
    for pos in positions:
        div = [index, pos] if vertical else [pos, index]
        u0, v0 = apply_homography(h, np.array([div], dtype=float))[0]
        u = u0 + offsets if vertical else np.full_like(offsets, u0)
        v = np.full_like(offsets, v0) if vertical else v0 + offsets
        profile, inside = bilinear_sample(score[..., None], u, v)
        if not inside.all():
            continue
        shift = _peak_offset(profile[:, 0], offsets)
        if shift is not None:
            found.append((u0 + shift, v0, shift) if vertical else (u0, v0 + shift, shift))
    if not found:
        return np.empty((0, 2))
    found = np.array(found)
    shifts = found[:, 2]
    consistent = np.abs(shifts - np.median(shifts)) <= MAX_SHIFT_SPREAD_PX
    return found[consistent, :2]


def _fit_line(points: np.ndarray, vertical: bool) -> tuple[float, float, int]:
    """세로선은 x = a·y + b, 가로선은 y = a·x + b 를 최소제곱으로 맞춘다(먼 점은 한 번 빼고 다시)."""
    along = points[:, 1] if vertical else points[:, 0]
    across = points[:, 0] if vertical else points[:, 1]
    design = np.column_stack([along, np.ones_like(along)])
    slope, offset = solve_normal_equations(design, across)
    keep = np.abs(design @ np.array([slope, offset]) - across) <= MAX_FIT_RESIDUAL_PX
    if MIN_POINTS_PER_LINE <= keep.sum() < len(keep):
        slope, offset = solve_normal_equations(design[keep], across[keep])
    return float(slope), float(offset), int(keep.sum())


def _predicted_line(h: np.ndarray, divisions: tuple[int, int], index: int,
                    vertical: bool) -> tuple[float, float]:
    """점을 충분히 찾지 못한 선: 현재 호모그래피가 예측하는 선 양 끝을 잇는다."""
    length = divisions[1] if vertical else divisions[0]
    ends = [[index, 0], [index, length]] if vertical else [[0, index], [length, index]]
    points = apply_homography(h, np.array(ends, dtype=float))
    slope, offset, _ = _fit_line(points, vertical)
    return slope, offset


def _intersection(v_line: GridLine, h_line: GridLine) -> tuple[float, float]:
    """x = a·y + b(세로선)와 y = c·x + d(가로선)의 교점."""
    a, b = v_line.slope, v_line.offset
    c, d = h_line.slope, h_line.offset
    x = (a * d + b) / (1 - a * c)
    return x, c * x + d


def _detect_lines(score: np.ndarray, h: np.ndarray, divisions: tuple[int, int],
                  search_half_div: float) -> list[GridLine]:
    half_width = search_half_div * _px_per_div(h, divisions)
    lines = []
    for vertical, count in ((True, divisions[0] + 1), (False, divisions[1] + 1)):
        for index in range(count):
            points = _find_line_points(score, h, divisions, index, vertical, half_width)
            if len(points) >= MIN_POINTS_PER_LINE:
                slope, offset, used = _fit_line(points, vertical)
            else:
                (slope, offset), used = _predicted_line(h, divisions, index, vertical), 0
            lines.append(GridLine(vertical, index, slope, offset, used))
    return lines


def refine_grid(image: np.ndarray, corners_px, divisions: tuple[int, int] = (10, 8),
                search_half_divs=SEARCH_HALF_DIVS) -> GridResult:
    """대략적인 네 모서리(왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래)로 모든 격자 교차점을 찾는다."""
    n_x, n_y = divisions
    corner_div = np.array([[0, n_y], [n_x, n_y], [n_x, 0], [0, 0]], dtype=float)
    h = fit_homography(corner_div, np.asarray(corners_px, dtype=float) + 0.5)  # 픽셀 중심 = 번호 + 0.5
    score = grid_score(image)

    for search_half_div in search_half_divs:
        lines = _detect_lines(score, h, divisions, search_half_div)
        verticals = {ln.index: ln for ln in lines if ln.vertical}
        horizontals = {ln.index: ln for ln in lines if not ln.vertical}
        div, px = [], []
        for gx in range(n_x + 1):
            for gy in range(n_y + 1):
                div.append([gx, gy])
                px.append(_intersection(verticals[gx], horizontals[gy]))
        div, px = np.array(div, dtype=float), np.array(px)
        h = fit_homography(div, px)

    residual = apply_homography(h, div) - px
    rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    points = [{"px": [round(float(u), 2), round(float(v), 2)], "div": [int(gx), int(gy)]}
              for (u, v), (gx, gy) in zip(px, div)]
    return GridResult(control_points=points, lines=lines, homography_rms_px=rms)
