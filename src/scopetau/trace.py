"""파형 추적(2강 픽셀 처리): 펴진 화면에서 파형 색에 가까운 픽셀을 골라 열마다 높이를 읽는다.

- "chroma"(기본): 색도 r = R/(R+G+B), g, b 공간에서 지정 색과의 거리로 고른다. 밝기에 덜 민감해서
  화면 캡처처럼 색이 살아 있는 사진에 맞다.
- "dominant": 지정 색에서 가장 큰 채널(예: 초록)이 픽셀에서도 가장 크면(같아도 됨) 고른다.
  휴대폰 사진은 선 가운데가 과노출로 흰색에 가까워져 색도가 회색이 되지만, 초록 채널이 조금이라도
  가장 크다는 점은 남는다. 노란 트리거 선(빨강 ≥ 초록), 주황 커서, 푸른 격자선은 이 조건에서 빠진다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibrate import RectifiedScreen

MIN_INSIDE_FRACTION = 0.9  # 한 열의 90% 이상이 원본 사진 안이어야 '보이는 열'로 본다


@dataclass(frozen=True)
class TraceColor:
    rgb: tuple[int, int, int]
    max_chroma_distance: float = 0.06  # chroma 방식: 색도 거리가 이 값 이하인 픽셀만 파형으로 본다
    min_brightness: float = 60.0       # R, G, B 중 최댓값이 이보다 어두우면 배경으로 본다
    min_run_px: int = 1                # 한 열에서 이보다 짧게 이어진 색 구간은 무시한다
    mode: str = "chroma"               # "chroma" 또는 "dominant"


def chromaticity(rgb: np.ndarray) -> np.ndarray:
    total = rgb.sum(axis=-1, keepdims=True)
    return rgb / np.maximum(total, 1e-9)


def dominant_channel_mask(rgb: np.ndarray, target_rgb) -> np.ndarray:
    channel = int(np.argmax(target_rgb))
    main = rgb[..., channel]
    return np.all(rgb <= main[..., None], axis=-1)


def trace_mask(rgb: np.ndarray, color: TraceColor) -> np.ndarray:
    bright = rgb.max(axis=-1) >= color.min_brightness
    if color.mode == "dominant":
        return bright & dominant_channel_mask(rgb, color.rgb)
    if color.mode != "chroma":
        raise ValueError(f"알 수 없는 파형 색 방식: {color.mode}")
    target = chromaticity(np.asarray(color.rgb, dtype=float))
    distance = np.linalg.norm(chromaticity(rgb) - target, axis=-1)
    return bright & (distance <= color.max_chroma_distance)


def longest_run(column: np.ndarray) -> tuple[int, int]:
    """True가 가장 길게 이어진 구간의 (시작 행, 길이). True가 없으면 (-1, 0).

    앞뒤에 False를 붙이고 이웃 값이 바뀌는 곳을 찾으면 짝수 번째가 구간의 시작, 홀수 번째가 끝이다.
    """
    padded = np.concatenate([[False], column, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    if len(edges) == 0:
        return -1, 0
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k] - starts[k])


@dataclass
class Trace:
    """gy가 nan인 열은 파형을 찾지 못한 열이다."""

    gx: np.ndarray             # 열의 가로 위치(칸)
    gy: np.ndarray             # 파형 중심의 세로 위치(칸)
    in_view: np.ndarray        # 원본 사진 안에 있는 열
    px_per_div: int

    @property
    def valid(self) -> np.ndarray:
        return self.in_view & np.isfinite(self.gy)


def extract_trace(screen: RectifiedScreen, color: TraceColor) -> Trace:
    in_view = screen.inside.mean(axis=0) >= MIN_INSIDE_FRACTION
    mask = trace_mask(screen.rgb, color) & screen.inside
    n_cols = mask.shape[1]
    gy = np.full(n_cols, np.nan)

    for col in np.flatnonzero(in_view):
        start, length = longest_run(mask[:, col])
        if length >= color.min_run_px:
            center_row = start + (length - 1) / 2.0
            gy[col] = screen.gy_of_row(center_row)
    return Trace(gx=screen.gx, gy=gy, in_view=in_view, px_per_div=screen.px_per_div)
