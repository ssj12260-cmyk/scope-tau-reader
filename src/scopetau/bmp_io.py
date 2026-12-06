"""24비트 BMP 읽기·쓰기(2강 BMP 구조를 직접 구현).

파일 헤더 14바이트 + 정보 헤더 40바이트 = 54바이트 뒤에 픽셀이 온다.
픽셀은 B, G, R 순서이고 아래 행부터 저장되며, 한 행의 바이트 수는 4의 배수가 되도록 0을 채운다.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

FILE_HEADER = struct.Struct("<2sIHHI")
INFO_HEADER = struct.Struct("<IiiHHIIiiII")
HEADER_SIZE = FILE_HEADER.size + INFO_HEADER.size  # 54


def _row_stride(width: int) -> int:
    return (width * 3 + 3) // 4 * 4


def write_bmp24(path: str | Path, rgb: np.ndarray) -> None:
    """(높이, 너비, 3) uint8 RGB 배열을 24비트 BMP로 저장한다."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    height, width = rgb.shape[:2]
    stride = _row_stride(width)
    image_size = stride * height
    rows = np.zeros((height, stride), dtype=np.uint8)
    rows[:, :width * 3] = rgb[::-1, :, ::-1].reshape(height, width * 3)  # 아래 행부터, BGR 순서
    file_header = FILE_HEADER.pack(b"BM", HEADER_SIZE + image_size, 0, 0, HEADER_SIZE)
    info_header = INFO_HEADER.pack(40, width, height, 1, 24, 0, image_size, 2835, 2835, 0, 0)
    Path(path).write_bytes(file_header + info_header + rows.tobytes())


def read_bmp24(path: str | Path) -> np.ndarray:
    """압축하지 않은 24비트 BMP를 (높이, 너비, 3) uint8 RGB 배열로 읽는다."""
    data = Path(path).read_bytes()
    magic, _size, _r1, _r2, offset = FILE_HEADER.unpack_from(data, 0)
    if magic != b"BM":
        raise ValueError(f"{path}: BMP 파일이 아닙니다")
    _hsize, width, height, _planes, bits, compression, *_ = INFO_HEADER.unpack_from(data, FILE_HEADER.size)
    if bits != 24 or compression != 0:
        raise ValueError(f"{path}: 24비트 무압축 BMP만 지원합니다(bits={bits}, compression={compression})")
    bottom_up = height > 0
    height = abs(height)
    stride = _row_stride(width)
    rows = np.frombuffer(data, dtype=np.uint8, count=stride * height, offset=offset).reshape(height, stride)
    bgr = rows[:, :width * 3].reshape(height, width, 3)
    rgb = bgr[:, :, ::-1]
    return np.ascontiguousarray(rgb[::-1] if bottom_up else rgb)
