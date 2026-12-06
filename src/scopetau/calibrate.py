"""축 보정: 사진의 픽셀 좌표 ↔ 화면 격자 좌표(칸) ↔ 시간·전압.

- 4-2강 최소제곱법: 정규방정식 XᵀX a = Xᵀy 를 직접 세워 푼다(solve_normal_equations).
- 4-1강 행렬: 눈금 교차점 여러 개로 3×3 사영 변환(호모그래피) H를 구한다.
  정면 사진이면 H는 단순한 배율·이동이 되고, 비스듬히 찍은 사진이면 원근까지 보정된다.
- 구한 H로 사진을 '격자 한 칸이 정사각형인' 정면 화면으로 다시 샘플링한다(쌍선형 보간).

격자 좌표 gx는 왼쪽 격자선에서 오른쪽으로, gy는 맨 아래 격자선에서 위로 센 칸 수다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_RECTIFIED_PX_PER_DIV = 10  # 펴진 화면의 한 칸이 이보다 작으면 선을 구분하기 어렵다


# =====================================================================================
# 1. 최소제곱 호모그래피
# =====================================================================================
def solve_normal_equations(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    """최소제곱 해 a = argmin |X a − y|². 4-2강의 XᵀX a = Xᵀy 를 그대로 푼다."""
    xtx = design.T @ design
    xty = design.T @ target
    return np.linalg.solve(xtx, xty)


def _normalizing_transform(points: np.ndarray) -> np.ndarray:
    """점들의 중심을 원점으로, 원점까지 평균 거리를 √2로 옮기는 3×3 변환.

    픽셀 좌표(수백)와 1을 한 행렬에 섞으면 XᵀX의 크기 차이가 커져 수치 오차가 생기므로,
    정규방정식을 풀기 전에 좌표의 크기를 맞춘다(Hartley 정규화).
    """
    center = points.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(points - center, axis=1))
    scale = np.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    return np.array([[scale, 0, -scale * center[0]],
                     [0, scale, -scale * center[1]],
                     [0, 0, 1.0]])


def apply_homography(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 2) 점들에 3×3 사영 변환을 적용한다: [x', y', w] = H [u, v, 1], 결과는 (x'/w, y'/w)."""
    pts = np.asarray(points, dtype=float)
    homogeneous = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src → dst 사영 변환 H(h33 = 1)를 대응점 4개 이상으로부터 최소제곱으로 구한다.

    대응점 하나가 식 두 개를 만든다.
        x' = (h11 u + h12 v + h13) / (h31 u + h32 v + 1)
        y' = (h21 u + h22 v + h23) / (h31 u + h32 v + 1)
    양변에 분모를 곱하면 h에 대한 1차식이 되므로, 미지수 8개를 정규방정식으로 푼다.
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 4:
        raise ValueError("호모그래피에는 대응점이 4개 이상 필요합니다")

    norm_src = _normalizing_transform(src)
    norm_dst = _normalizing_transform(dst)
    src_n = apply_homography(norm_src, src)
    dst_n = apply_homography(norm_dst, dst)

    rows, rhs = [], []
    for (u, v), (x, y) in zip(src_n, dst_n):
        rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        rhs.append(x)
        rows.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        rhs.append(y)
    h8 = solve_normal_equations(np.array(rows), np.array(rhs))
    h_normalized = np.append(h8, 1.0).reshape(3, 3)

    h = np.linalg.inv(norm_dst) @ h_normalized @ norm_src  # 정규화를 되돌린다
    return h / h[2, 2]


# =====================================================================================
# 2. 보정 결과: 픽셀 ↔ 칸 ↔ 시간·전압
# =====================================================================================
@dataclass
class ScreenCalibration:
    """사진 픽셀 ↔ 격자(칸) ↔ 시간·전압 변환."""

    px_to_div: np.ndarray       # 3×3 호모그래피: 사진 픽셀 → 칸
    div_to_px: np.ndarray       # 3×3 호모그래피: 칸 → 사진 픽셀
    divisions: tuple[int, int]
    time_per_div: float
    volt_per_div: float
    time_at_left: float         # 왼쪽 격자선의 시각
    volt_at_bottom: float       # 맨 아래 격자선의 전압
    fit_rms_px: float           # 대응점의 재투영 오차 RMS(픽셀)

    def time_of(self, gx):
        return self.time_at_left + np.asarray(gx, dtype=float) * self.time_per_div

    def volt_of(self, gy):
        return self.volt_at_bottom + np.asarray(gy, dtype=float) * self.volt_per_div

    def div_of_time(self, t):
        return (np.asarray(t, dtype=float) - self.time_at_left) / self.time_per_div

    def div_of_volt(self, volt):
        return (np.asarray(volt, dtype=float) - self.volt_at_bottom) / self.volt_per_div

    def px_per_div_estimate(self) -> float:
        """화면 가운데에서 한 칸이 사진에서 몇 픽셀인지(가로·세로 길이의 기하평균)."""
        cx, cy = self.divisions[0] / 2, self.divisions[1] / 2
        center_right_up = np.array([[cx, cy], [cx + 1, cy], [cx, cy + 1]])
        p = apply_homography(self.div_to_px, center_right_up)
        horizontal = np.linalg.norm(p[1] - p[0])
        vertical = np.linalg.norm(p[2] - p[0])
        return float(np.sqrt(horizontal * vertical))


def calibrate(control_points: list[dict], divisions: tuple[int, int], time_per_div: float,
              volt_per_div: float, time_at_left: float = 0.0,
              volt_at_bottom: float = 0.0) -> ScreenCalibration:
    """설정 파일의 대응점({"px": [u, v], "div": [gx, gy]})으로 변환식을 만든다."""
    px = np.array([p["px"] for p in control_points], dtype=float)
    div = np.array([p["div"] for p in control_points], dtype=float)
    px_to_div = fit_homography(px, div)
    div_to_px = fit_homography(div, px)
    residual = apply_homography(div_to_px, div) - px
    rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    return ScreenCalibration(
        px_to_div=px_to_div, div_to_px=div_to_px, divisions=tuple(divisions),
        time_per_div=time_per_div, volt_per_div=volt_per_div, time_at_left=time_at_left,
        volt_at_bottom=volt_at_bottom, fit_rms_px=rms,
    )


# =====================================================================================
# 3. 화면 펴기(정면 격자 화면으로 다시 샘플링)
# =====================================================================================
def bilinear_sample(image: np.ndarray, u: np.ndarray, v: np.ndarray):
    """연속 좌표(픽셀 중심 = 정수 + 0.5)에서 쌍선형 보간한 RGB 값과 '사진 안' 여부를 돌려준다.

    주변 네 픽셀 값을 가로 비율 fx, 세로 비율 fy로 가중 평균한다.
    """
    height, width = image.shape[:2]
    x = u - 0.5  # 픽셀 중심이 정수가 되도록 옮긴 좌표
    y = v - 0.5
    inside = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)

    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]

    img = image.astype(float)
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bottom * fy, inside


@dataclass
class RectifiedScreen:
    """격자 한 칸이 px_per_div × px_per_div 픽셀인 정면 화면.

    열 j의 가로 위치는 gx = j / px_per_div, 행 i의 세로 위치는 gy = 세로 칸 수 − i / px_per_div 이다.
    """

    rgb: np.ndarray
    inside: np.ndarray   # 원본 사진 안에서 가져온 픽셀이면 True
    px_per_div: int
    divisions: tuple[int, int]

    @property
    def gx(self) -> np.ndarray:
        return np.arange(self.rgb.shape[1]) / self.px_per_div

    def gy_of_row(self, row):
        return self.divisions[1] - np.asarray(row, dtype=float) / self.px_per_div


def rectify(image: np.ndarray, calib: ScreenCalibration,
            px_per_div: int | None = None) -> RectifiedScreen:
    """사진을 정면 격자 화면으로 다시 샘플링한다.

    px_per_div를 주지 않으면 사진의 해상도와 비슷하게 정한다.
    정면 합성 화면에서는 원래 픽셀을 그대로 옮기게 된다.
    """
    if px_per_div is None:
        px_per_div = max(int(round(calib.px_per_div_estimate())), MIN_RECTIFIED_PX_PER_DIV)
    n_cols = calib.divisions[0] * px_per_div + 1
    n_rows = calib.divisions[1] * px_per_div + 1
    gx = np.arange(n_cols) / px_per_div
    gy = calib.divisions[1] - np.arange(n_rows) / px_per_div
    grid_x, grid_y = np.meshgrid(gx, gy)

    div_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    px_points = apply_homography(calib.div_to_px, div_points)
    u = px_points[:, 0].reshape(grid_x.shape)
    v = px_points[:, 1].reshape(grid_x.shape)
    rgb, inside = bilinear_sample(image, u, v)
    return RectifiedScreen(rgb=rgb, inside=inside, px_per_div=px_per_div,
                           divisions=calib.divisions)
