"""정답을 아는 시험 화면 생성기.

1. RC 회로 미분방정식 dV/dt = (Vin - V) / τ 를 4차 룽게-쿠타(RK4)로 적분해 정답 전압 배열을 만든다.
   3강에서 다룬 수치적분(오일러 합)을 고차 방법으로 확장하고, 해석해와 비교해 생성기 오차를 확인한다.
2. 그 전압 배열을 오실로스코프 화면처럼 그린다(어두운 격자 위 3픽셀 폭 단색 선).

추정 코드(trace, estimate, analysis)는 이 모듈을 사용하지 않는다. 정답은 별도 파일로만 평가 코드에 전달된다.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

# 화면 배치(픽셀). 격자 바깥 여백과 격자 칸 수는 일반적인 오실로스코프 화면(10 × 8칸)을 따른다.
GRID_DIVISIONS = (10, 8)
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 40, 30, 36, 30
TRACE_WIDTH_PX = 3.0
RK4_SUBSTEPS_PER_COLUMN = 4

BACKGROUND_RGB = (12, 14, 18)
GRID_RGB = (70, 74, 80)
BORDER_RGB = (120, 124, 130)
LABEL_RGB = (200, 200, 200)
TRACE_PALETTE = {
    "green": (90, 230, 100),
    "yellow": (240, 220, 60),
    "cyan": (70, 210, 240),
    "magenta": (235, 90, 220),
}

E6_SERIES = (1.0, 1.5, 2.2, 3.3, 4.7, 6.8)
SCALE_SERIES = (1.0, 2.0, 5.0)  # 오실로스코프의 1-2-5 감도 단계


# ---------------------------------------------------------------------------
# 1. 정답 파형: RK4 수치적분과 해석해
# ---------------------------------------------------------------------------
def rc_rate(v: float, v_in: float, tau: float) -> float:
    """RC 회로의 dV/dt."""
    return (v_in - v) / tau


def rk4_rc_response(v_start: float, v_in: float, tau: float, duration: float, step: float):
    """계단 입력 이후의 커패시터 전압을 RK4로 적분한다. 반환값은 (t, v) 배열이며 t는 스텝 시각 기준이다."""
    n_steps = int(round(duration / step))
    t = np.arange(n_steps + 1) * step
    v = np.empty(n_steps + 1)
    v[0] = v_start
    for k in range(n_steps):
        k1 = rc_rate(v[k], v_in, tau)
        k2 = rc_rate(v[k] + 0.5 * step * k1, v_in, tau)
        k3 = rc_rate(v[k] + 0.5 * step * k2, v_in, tau)
        k4 = rc_rate(v[k] + step * k3, v_in, tau)
        v[k + 1] = v[k] + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return t, v


def euler_rc_response(v_start: float, v_in: float, tau: float, duration: float, step: float):
    """강의 3강의 직사각형(오일러) 합으로 같은 방정식을 적분한다. 생성기 오차 비교용."""
    n_steps = int(round(duration / step))
    t = np.arange(n_steps + 1) * step
    v = np.empty(n_steps + 1)
    v[0] = v_start
    for k in range(n_steps):
        v[k + 1] = v[k] + step * rc_rate(v[k], v_in, tau)
    return t, v


def analytic_rc_response(t: np.ndarray, v_start: float, v_in: float, tau: float) -> np.ndarray:
    """해석해 V(t) = Vin + (V0 - Vin)·exp(-t/τ)."""
    return v_in + (v_start - v_in) * np.exp(-np.asarray(t) / tau)


# ---------------------------------------------------------------------------
# 2. 화면 설정
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ScreenSpec:
    """합성 화면 한 장의 설정. 정답(τ = R·C)을 포함하므로 평가 코드만 읽는다."""

    case_id: str
    r_ohm: float
    c_farad: float
    v_start: float
    v_final: float
    step_div: float
    time_per_div: float
    volt_per_div: float
    volt_at_bottom: float
    px_per_div: int
    trace_name: str

    @property
    def tau(self) -> float:
        return self.r_ohm * self.c_farad

    @property
    def trace_rgb(self) -> tuple[int, int, int]:
        return TRACE_PALETTE[self.trace_name]

    @property
    def grid_size_px(self) -> tuple[int, int]:
        return GRID_DIVISIONS[0] * self.px_per_div, GRID_DIVISIONS[1] * self.px_per_div

    @property
    def image_size_px(self) -> tuple[int, int]:
        grid_w, grid_h = self.grid_size_px
        return MARGIN_LEFT + grid_w + 1 + MARGIN_RIGHT, MARGIN_TOP + grid_h + 1 + MARGIN_BOTTOM

    def div_to_px(self, gx, gy):
        """격자 좌표(칸)를 연속 픽셀 좌표로 바꾼다. 픽셀 (i, j)의 중심은 (i + 0.5, j + 0.5)이다."""
        u = MARGIN_LEFT + 0.5 + np.asarray(gx, dtype=float) * self.px_per_div
        v = MARGIN_TOP + 0.5 + (GRID_DIVISIONS[1] - np.asarray(gy, dtype=float)) * self.px_per_div
        return u, v

    def volt_to_div(self, volt):
        return (np.asarray(volt, dtype=float) - self.volt_at_bottom) / self.volt_per_div

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tau_s"] = self.tau
        data["trace_rgb"] = list(self.trace_rgb)
        return data


def series_values(series, low_exp: int, high_exp: int) -> list[float]:
    return [m * 10.0 ** e for e in range(low_exp, high_exp + 1) for m in series]


def smallest_scale_at_least(value: float) -> float:
    """1-2-5 단계 중 value 이상인 가장 작은 감도."""
    exponent = math.floor(math.log10(value)) - 1
    for candidate in series_values(SCALE_SERIES, exponent, exponent + 3):
        if candidate >= value * (1 - 1e-12):
            return candidate
    raise ValueError(value)


def standard_rc_pairs() -> list[tuple[float, float]]:
    """E6 계열 저항(100 Ω~680 kΩ)과 커패시터(1 nF~6.8 µF) 조합."""
    resistors = series_values(E6_SERIES, 2, 5)
    capacitors = series_values(E6_SERIES, -9, -6)
    return [(r, c) for r in resistors for c in capacitors]


def choose_rc_pairs(n: int, tau_range: tuple[float, float], rng: np.random.Generator,
                    exclude: set[tuple[float, float]] = frozenset()) -> list[tuple[float, float]]:
    """로그 구간을 n칸으로 나누고 칸마다 τ가 들어가는 표준 R·C 조합을 하나씩 고른다."""
    log_lo, log_hi = math.log10(tau_range[0]), math.log10(tau_range[1])
    edges = np.linspace(log_lo, log_hi, n + 1)
    pairs = [p for p in standard_rc_pairs() if p not in exclude]
    chosen: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = [p for p in pairs if lo <= math.log10(p[0] * p[1]) < hi and p not in chosen]
        if not in_bin:
            raise ValueError(f"τ 구간 [{10**lo:.2e}, {10**hi:.2e}) 에 맞는 R·C 조합이 없습니다")
        chosen.append(in_bin[rng.integers(len(in_bin))])
    return chosen


def make_screen_specs(prefix: str, n: int, seed: int, tau_range=(1e-4, 1e-2), min_tau_count: float = 6.0,
                      exclude_pairs: set[tuple[float, float]] = frozenset()) -> list[ScreenSpec]:
    """τ, 시간 눈금, 전압 폭, 화면 해상도, 선 색이 서로 다른 화면 설정 n개를 만든다.

    스텝 뒤에는 최소 min_tau_count·τ 이상이 보이도록 시간 눈금을 고른다(정상 화면 조건).
    """
    rng = np.random.default_rng(seed)
    pairs = choose_rc_pairs(n, tau_range, rng, exclude_pairs)
    specs = []
    for k, (r_ohm, c_farad) in enumerate(pairs, start=1):
        tau = r_ohm * c_farad
        px_per_div = int(rng.choice([50, 60, 70, 80]))
        step_div = round(rng.uniform(0.8, 2.0) * px_per_div) / px_per_div  # 스텝을 픽셀 열에 맞춘다
        time_per_div = smallest_scale_at_least(min_tau_count * tau / (GRID_DIVISIONS[0] - step_div))
        rising = rng.random() < 2.0 / 3.0
        swing = rng.uniform(2.0, 8.0)
        v_start = round(rng.uniform(-3.0, 3.0), 2)
        v_final = round(v_start + (swing if rising else -swing), 2)
        volt_per_div = smallest_scale_at_least(abs(v_final - v_start) / 6.0)
        mid = 0.5 * (v_start + v_final)
        volt_at_bottom = round((mid - 0.5 * GRID_DIVISIONS[1] * volt_per_div) / (volt_per_div / 10)) * (volt_per_div / 10)
        specs.append(ScreenSpec(
            case_id=f"{prefix}{k:02d}", r_ohm=r_ohm, c_farad=c_farad, v_start=v_start, v_final=v_final,
            step_div=step_div, time_per_div=time_per_div, volt_per_div=volt_per_div,
            volt_at_bottom=round(volt_at_bottom, 6), px_per_div=px_per_div,
            trace_name=str(rng.choice(list(TRACE_PALETTE))),
        ))
    return specs


# ---------------------------------------------------------------------------
# 3. 정답 파형 샘플
# ---------------------------------------------------------------------------
@dataclass
class TruthWaveform:
    """화면 왼쪽 격자선을 t = 0으로 하는 정답 시간·전압 배열(RK4)과 해석해 대비 최대 오차."""

    t: np.ndarray
    v: np.ndarray
    max_abs_error_vs_analytic: float
    rk4_step: float


def truth_waveform(spec: ScreenSpec) -> TruthWaveform:
    """화면 전체(10칸)의 정답 전압. 스텝 전은 V0, 스텝 뒤는 RK4 적분 결과다."""
    column_dt = spec.time_per_div / spec.px_per_div
    step = column_dt / RK4_SUBSTEPS_PER_COLUMN
    t_step = spec.step_div * spec.time_per_div
    duration = GRID_DIVISIONS[0] * spec.time_per_div - t_step
    t_after, v_after = rk4_rc_response(spec.v_start, spec.v_final, spec.tau, duration, step)
    exact = analytic_rc_response(t_after, spec.v_start, spec.v_final, spec.tau)
    n_before = int(round(t_step / step))
    t_before = np.arange(n_before) * step
    t = np.concatenate([t_before, t_step + t_after])
    v = np.concatenate([np.full(n_before, spec.v_start), v_after])
    return TruthWaveform(t=t, v=v, max_abs_error_vs_analytic=float(np.max(np.abs(v_after - exact))), rk4_step=step)


# ---------------------------------------------------------------------------
# 4. 화면 그리기
# ---------------------------------------------------------------------------
def format_time_per_div(seconds: float) -> str:
    for unit, factor in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= factor:
            return f"{seconds / factor:g}{unit}"
    return f"{seconds * 1e9:g}ns"


def draw_grid(draw: ImageDraw.ImageDraw, spec: ScreenSpec) -> None:
    p = spec.px_per_div
    x0, y0 = MARGIN_LEFT, MARGIN_TOP
    grid_w, grid_h = spec.grid_size_px
    for i in range(GRID_DIVISIONS[0] + 1):
        color = BORDER_RGB if i in (0, GRID_DIVISIONS[0]) else GRID_RGB
        draw.line([(x0 + i * p, y0), (x0 + i * p, y0 + grid_h)], fill=color)
    for j in range(GRID_DIVISIONS[1] + 1):
        color = BORDER_RGB if j in (0, GRID_DIVISIONS[1]) else GRID_RGB
        draw.line([(x0, y0 + j * p), (x0 + grid_w, y0 + j * p)], fill=color)
    # 가운데 축의 작은 눈금(한 칸을 5등분)
    cx, cy = x0 + grid_w // 2, y0 + grid_h // 2
    for k in range(GRID_DIVISIONS[0] * 5 + 1):
        x = x0 + round(k * p / 5)
        draw.line([(x, cy - 3), (x, cy + 3)], fill=GRID_RGB)
    for k in range(GRID_DIVISIONS[1] * 5 + 1):
        y = y0 + round(k * p / 5)
        draw.line([(cx - 3, y), (cx + 3, y)], fill=GRID_RGB)


def rasterize_polyline(pixels: np.ndarray, u_centers: np.ndarray, v_points: np.ndarray,
                       rgb: tuple[int, int, int], width: float) -> None:
    """열마다 하나씩 주어진 점을 직선으로 잇고, 두께 width의 선이 덮는 픽셀을 칠한다.

    u_centers는 픽셀 열의 중심(정수 + 0.5)이어야 한다. 한 열이 덮는 세로 범위는
    그 열의 왼쪽 경계·중심·오른쪽 경계에서의 선 높이의 최소~최대에 두께의 절반을 더한 구간이다.
    """
    height = pixels.shape[0]
    left = np.empty_like(v_points)
    right = np.empty_like(v_points)
    left[1:] = 0.5 * (v_points[1:] + v_points[:-1])
    left[0] = v_points[0]
    right[:-1] = 0.5 * (v_points[1:] + v_points[:-1])
    right[-1] = v_points[-1]
    lows = np.minimum(np.minimum(left, right), v_points) - width / 2
    highs = np.maximum(np.maximum(left, right), v_points) + width / 2
    for u, lo, hi in zip(u_centers, lows, highs):
        col = int(math.floor(u))
        r0 = max(int(math.ceil(lo - 0.5)), 0)
        r1 = min(int(math.floor(hi - 0.5)), height - 1)
        if 0 <= col < pixels.shape[1] and r0 <= r1:
            pixels[r0:r1 + 1, col] = rgb


def render_screen(spec: ScreenSpec, truth: TruthWaveform, jitter_px: float = 0.0,
                  rng: np.random.Generator | None = None) -> Image.Image:
    """정답 파형을 화면에 그린다. jitter_px > 0이면 열마다 독립인 가우시안 세로 흔들림을 더한다."""
    image = Image.new("RGB", spec.image_size_px, BACKGROUND_RGB)
    draw = ImageDraw.Draw(image)
    draw_grid(draw, spec)
    draw.text((MARGIN_LEFT, 10), f"CH {spec.volt_per_div:g}V/div    {format_time_per_div(spec.time_per_div)}/div"
              f"    {spec.case_id}", fill=LABEL_RGB)

    n_columns = GRID_DIVISIONS[0] * spec.px_per_div + 1
    columns = np.arange(n_columns)
    t_columns = columns / spec.px_per_div * spec.time_per_div
    v_columns = np.interp(t_columns, truth.t, truth.v)
    u_centers, v_px = spec.div_to_px(columns / spec.px_per_div, spec.volt_to_div(v_columns))
    if jitter_px > 0:
        if rng is None:
            raise ValueError("흔들림을 넣으려면 난수 생성기가 필요합니다")
        v_px = v_px + rng.normal(0.0, jitter_px, size=v_px.shape)
    pixels = np.array(image)
    rasterize_polyline(pixels, u_centers, v_px, spec.trace_rgb, TRACE_WIDTH_PX)
    return Image.fromarray(pixels)


def truncate_screen(image: Image.Image, spec: ScreenSpec, tau_multiple: float) -> tuple[Image.Image, float]:
    """스텝 뒤 tau_multiple·τ 지점에서 사진 오른쪽이 잘린 화면을 만든다. 실제로 남은 τ 배수를 함께 돌려준다."""
    cut_div = spec.step_div + tau_multiple * spec.tau / spec.time_per_div
    u_cut, _ = spec.div_to_px(cut_div, 0.0)
    width = int(round(float(u_cut))) + 1
    last_column_div = (width - 1 + 0.5 - (MARGIN_LEFT + 0.5)) / spec.px_per_div
    kept_tau = (last_column_div - spec.step_div) * spec.time_per_div / spec.tau
    return image.crop((0, 0, width, image.height)), kept_tau


def grid_control_points(spec: ScreenSpec, image_width: int) -> list[dict]:
    """사용자가 화면에서 지정하는 눈금 위치를 흉내 낸다: 사진 안에 보이는 모든 격자 교차점."""
    points = []
    for gx in range(GRID_DIVISIONS[0] + 1):
        for gy in range(GRID_DIVISIONS[1] + 1):
            u, v = spec.div_to_px(gx, gy)
            if u < image_width - 1:
                points.append({"px": [round(float(u), 3), round(float(v), 3)], "div": [gx, gy]})
    return points
