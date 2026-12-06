"""파형 추적: 펴진 화면에서 파형 색에 가까운 픽셀을 골라 열마다 중심 높이를 읽는다(2강 픽셀 처리).

색 비교는 밝기에 덜 민감하도록 색도(chromaticity) r = R/(R+G+B), g, b 공간에서 한다.
사진에서는 같은 선도 가운데는 밝고 가장자리는 어둡기 때문이다. 너무 어두운 픽셀은 색도가
불안정하므로 최소 밝기 조건을 함께 둔다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibrate import RectifiedScreen

MIN_INSIDE_FRACTION = 0.9  # 열의 90% 이상이 사진 안에 있어야 '보이는 열'로 본다


@dataclass(frozen=True)
class TraceColor:
    """추적할 파형 색과 허용 범위."""

    rgb: tuple[int, int, int]
    max_chroma_distance: float = 0.06
    min_brightness: float = 60.0
    min_run_px: int = 1


def chromaticity(rgb: np.ndarray) -> np.ndarray:
    total = rgb.sum(axis=-1, keepdims=True)
    return rgb / np.maximum(total, 1e-9)


def trace_mask(rgb: np.ndarray, color: TraceColor) -> np.ndarray:
    """파형 색으로 보이는 픽셀이면 True."""
    target = chromaticity(np.asarray(color.rgb, dtype=float))
    distance = np.linalg.norm(chromaticity(rgb) - target, axis=-1)
    bright = rgb.max(axis=-1) >= color.min_brightness
    return bright & (distance <= color.max_chroma_distance)


def longest_run(column: np.ndarray) -> tuple[int, int]:
    """True가 가장 길게 이어진 구간의 (시작 행, 길이). 없으면 (-1, 0)."""
    padded = np.concatenate([[False], column, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    if len(edges) == 0:
        return -1, 0
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k] - starts[k])


@dataclass
class Trace:
    """열마다 읽은 파형 높이. gy가 nan인 열은 파형을 찾지 못한 열이다."""

    gx: np.ndarray
    gy: np.ndarray
    run_length_px: np.ndarray
    in_view: np.ndarray
    px_per_div: int

    @property
    def valid(self) -> np.ndarray:
        return self.in_view & np.isfinite(self.gy)


def extract_trace(screen: RectifiedScreen, color: TraceColor) -> Trace:
    """펴진 화면에서 파형을 추적한다. 열마다 가장 긴 색 구간의 가운데 행을 그 열의 파형 높이로 쓴다."""
    in_view = screen.inside.mean(axis=0) >= MIN_INSIDE_FRACTION
    mask = trace_mask(screen.rgb, color) & screen.inside
    n_cols = mask.shape[1]
    gy = np.full(n_cols, np.nan)
    run_len = np.zeros(n_cols, dtype=int)
    for col in np.flatnonzero(in_view):
        start, length = longest_run(mask[:, col])
        if length >= color.min_run_px:
            center_row = start + (length - 1) / 2.0
            gy[col] = screen.gy_of_row(center_row)
            run_len[col] = length
    return Trace(gx=screen.gx, gy=gy, run_length_px=run_len, in_view=in_view, px_per_div=screen.px_per_div)
