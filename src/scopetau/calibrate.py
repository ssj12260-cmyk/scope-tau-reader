"""축 보정: 사진의 픽셀 좌표 ↔ 화면 격자 좌표(칸) ↔ 시간·전압.

- 4-2강 최소제곱법: 정규방정식 XᵀX a = Xᵀy 를 직접 세워 푼다(solve_normal_equations).
- 4-1강 행렬: 눈금 교차점 여러 개로 3×3 사영 변환(호모그래피) H를 구한다.
  정면 사진이면 H는 단순한 배율·이동이 되고, 비스듬한 사진이면 원근까지 보정된다.
- 구한 H로 사진을 '격자 칸이 정사각형인' 정면 화면으로 다시 샘플링한다(쌍선형 보간).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def solve_normal_equations(design: np.ndarray, target: np.ndarray) -> np.ndarray:
    """최소제곱 해 a = argmin |X a − y|². 4-2강의 XᵀX a = Xᵀy 를 그대로 푼다."""
    xtx = design.T @ design
    xty = design.T @ target
    return np.linalg.solve(xtx, xty)


def _normalizing_transform(points: np.ndarray) -> np.ndarray:
    """점들의 중심을 원점으로, 평균 거리를 √2로 맞추는 3×3 변환(정규방정식의 수치 안정성을 위해)."""
    center = points.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(points - center, axis=1))
    s = np.sqrt(2.0) / mean_dist if mean_dist > 0 else 1.0
    return np.array([[s, 0, -s * center[0]], [0, s, -s * center[1]], [0, 0, 1.0]])


def apply_homography(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 2) 점들에 3×3 사영 변환을 적용한다."""
    pts = np.asarray(points, dtype=float)
    homog = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return homog[:, :2] / homog[:, 2:3]


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src → dst 사영 변환 H(h33 = 1)를 대응점 4개 이상으로부터 최소제곱으로 구한다.

    대응점 하나가 식 두 개를 만든다.
        x' = (h11 u + h12 v + h13) / (h31 u + h32 v + 1)
        y' = (h21 u + h22 v + h23) / (h31 u + h32 v + 1)
    분모를 곱해 h에 대한 선형식으로 바꾼 뒤, 8개 미지수를 정규방정식으로 푼다.
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    if len(src) < 4:
        raise ValueError("호모그래피에는 대응점이 4개 이상 필요합니다")
    t_src, t_dst = _normalizing_transform(src), _normalizing_transform(dst)
    s = apply_homography(t_src, src)
    d = apply_homography(t_dst, dst)
    rows, rhs = [], []
    for (u, v), (x, y) in zip(s, d):
        rows.append([u, v, 1, 0, 0, 0, -x * u, -x * v])
        rhs.append(x)
        rows.append([0, 0, 0, u, v, 1, -y * u, -y * v])
        rhs.append(y)
    h_norm = np.append(solve_normal_equations(np.array(rows), np.array(rhs)), 1.0).reshape(3, 3)
    h = np.linalg.inv(t_dst) @ h_norm @ t_src
    return h / h[2, 2]


@dataclass
class ScreenCalibration:
    """사진 픽셀 ↔ 격자(칸) ↔ 시간·전압 변환.

    격자 좌표 gx는 왼쪽 격자선에서 오른쪽으로, gy는 맨 아래 격자선에서 위로 센 칸 수다.
    """

    px_to_div: np.ndarray
    div_to_px: np.ndarray
    divisions: tuple[int, int]
    time_per_div: float
    volt_per_div: float
    time_at_left: float
    volt_at_bottom: float
    fit_rms_px: float

    def time_of(self, gx):
        return self.time_at_left + np.asarray(gx, dtype=float) * self.time_per_div

    def volt_of(self, gy):
        return self.volt_at_bottom + np.asarray(gy, dtype=float) * self.volt_per_div

    def div_of_time(self, t):
        return (np.asarray(t, dtype=float) - self.time_at_left) / self.time_per_div

    def div_of_volt(self, volt):
        return (np.asarray(volt, dtype=float) - self.volt_at_bottom) / self.volt_per_div

    def px_per_div_estimate(self) -> float:
        """화면 가운데에서 한 칸이 사진에서 평균 몇 픽셀인지(가로·세로 기하평균)."""
        cx, cy = self.divisions[0] / 2, self.divisions[1] / 2
        p = apply_homography(self.div_to_px, np.array([[cx, cy], [cx + 1, cy], [cx, cy + 1]]))
        return float(np.sqrt(np.linalg.norm(p[1] - p[0]) * np.linalg.norm(p[2] - p[0])))


def calibrate(control_points: list[dict], divisions: tuple[int, int], time_per_div: float, volt_per_div: float,
              time_at_left: float = 0.0, volt_at_bottom: float = 0.0) -> ScreenCalibration:
    """설정 파일의 대응점({"px": [u, v], "div": [gx, gy]})으로 변환식을 만든다."""
    px = np.array([p["px"] for p in control_points], dtype=float)
    div = np.array([p["div"] for p in control_points], dtype=float)
    px_to_div = fit_homography(px, div)
    div_to_px = fit_homography(div, px)
    residual = apply_homography(div_to_px, div) - px
    return ScreenCalibration(
        px_to_div=px_to_div, div_to_px=div_to_px, divisions=tuple(divisions),
        time_per_div=time_per_div, volt_per_div=volt_per_div, time_at_left=time_at_left,
        volt_at_bottom=volt_at_bottom, fit_rms_px=float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))),
    )


def bilinear_sample(image: np.ndarray, u: np.ndarray, v: np.ndarray):
    """연속 좌표(픽셀 중심 = 정수 + 0.5)에서 쌍선형 보간한 RGB 값과 '사진 안' 여부를 돌려준다."""
    height, width = image.shape[:2]
    x = u - 0.5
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

    열 j의 가로 위치는 gx = j / px_per_div, 행 i의 세로 위치는 gy = 높이 − i / px_per_div 이다.
    """

    rgb: np.ndarray
    inside: np.ndarray
    px_per_div: int
    divisions: tuple[int, int]

    @property
    def gx(self) -> np.ndarray:
        return np.arange(self.rgb.shape[1]) / self.px_per_div

    def gy_of_row(self, row):
        return self.divisions[1] - np.asarray(row, dtype=float) / self.px_per_div


def rectify(image: np.ndarray, calib: ScreenCalibration, px_per_div: int | None = None) -> RectifiedScreen:
    """사진을 정면 격자 화면으로 다시 샘플링한다. 정면 합성 화면에서는 원래 픽셀을 그대로 옮기게 된다."""
    if px_per_div is None:
        px_per_div = max(int(round(calib.px_per_div_estimate())), 10)
    n_cols = calib.divisions[0] * px_per_div + 1
    n_rows = calib.divisions[1] * px_per_div + 1
    gx = np.arange(n_cols) / px_per_div
    gy = calib.divisions[1] - np.arange(n_rows) / px_per_div
    grid_x, grid_y = np.meshgrid(gx, gy)
    pts = apply_homography(calib.div_to_px, np.column_stack([grid_x.ravel(), grid_y.ravel()]))
    rgb, inside = bilinear_sample(image, pts[:, 0].reshape(grid_x.shape), pts[:, 1].reshape(grid_x.shape))
    return RectifiedScreen(rgb=rgb, inside=inside, px_per_div=px_per_div, divisions=calib.divisions)
