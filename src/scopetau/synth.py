"""정답을 아는 시험 화면 생성기 (3강 수치적분의 확장).

1. RC 회로 미분방정식 dV/dt = (Vin − V) / τ 를 4차 룽게-쿠타(RK4)로 적분해 정답 전압 배열을 만든다.
   3강의 오일러 합(직사각형 적분)보다 정확한 방법이며, 해석해와 비교해 생성기 오차를 먼저 확인한다.
2. 그 전압 배열을 오실로스코프 화면처럼 그린다(어두운 격자 위 3픽셀 폭 단색 선).

추정 코드(trace, estimate, analysis)는 이 모듈을 쓰지 않는다.
정답은 별도 파일(data/truth)로만 평가 코드에 전달된다.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

# --- 화면 배치(픽셀) ---------------------------------------------------------------
GRID_DIVISIONS = (10, 8)      # 가로 10칸 × 세로 8칸: 일반적인 오실로스코프 화면
MARGIN_LEFT = 40              # 격자 바깥 여백
MARGIN_RIGHT = 30
MARGIN_TOP = 36               # 위쪽 여백에는 감도 표시 글자가 들어간다
MARGIN_BOTTOM = 30
LABEL_POSITION = (MARGIN_LEFT, 10)
TRACE_WIDTH_PX = 3.0          # 파형 선 두께
MINOR_TICKS_PER_DIV = 5       # 가운데 축의 작은 눈금: 한 칸을 5등분
MINOR_TICK_HALF_PX = 3        # 작은 눈금의 반 길이

# --- 색(R, G, B) --------------------------------------------------------------------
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

# --- 무작위 화면 설정의 범위 ----------------------------------------------------------
E6_SERIES = (1.0, 1.5, 2.2, 3.3, 4.7, 6.8)  # 표준 저항·커패시터 값 계열
SCALE_SERIES = (1.0, 2.0, 5.0)             # 오실로스코프 감도의 1-2-5 단계
PX_PER_DIV_CHOICES = (50, 60, 70, 80)      # 한 칸의 픽셀 수(화면 해상도)
STEP_DIV_RANGE = (0.8, 2.0)                # 스텝이 일어나는 가로 위치(칸)
RISING_PROBABILITY = 2.0 / 3.0             # 충전(상승) 파형의 비율. 나머지는 방전(하강)
SWING_RANGE_V = (2.0, 8.0)                 # 스텝 전후 전압 차
START_VOLTAGE_RANGE_V = (-3.0, 3.0)        # 스텝 전 전압
MAX_SWING_DIVS = 6.0                       # 전압 변화가 6칸 이내로 보이도록 V/div를 고른다
OFFSET_STEPS_PER_DIV = 10                  # 맨 아래 격자선 전압을 1/10칸 단위로 맞춘다

# --- 정답 파형 적분 -------------------------------------------------------------------
RK4_SUBSTEPS_PER_COLUMN = 4   # 화면 한 열(픽셀)의 시간 간격을 4번에 나눠 적분한다


# =====================================================================================
# 1. 정답 파형: RK4 수치적분, 오일러 합, 해석해
# =====================================================================================
def rc_rate(v: float, v_in: float, tau: float) -> float:
    """RC 회로의 전압 변화율 dV/dt = (Vin − V) / τ."""
    return (v_in - v) / tau


def rk4_rc_response(v_start: float, v_in: float, tau: float, duration: float, step: float):
    """계단 입력 뒤의 커패시터 전압을 RK4로 적분한다.

    반환값은 (t, v) 배열이고, t는 스텝 시각을 0으로 센다.
    한 간격마다 기울기를 네 번(시작, 가운데 두 번, 끝) 구해 가중 평균한다.
    """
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
    """3강의 직사각형(오일러) 합으로 같은 방정식을 적분한다. RK4와 오차를 비교하는 용도다."""
    n_steps = int(round(duration / step))
    t = np.arange(n_steps + 1) * step
    v = np.empty(n_steps + 1)
    v[0] = v_start
    for k in range(n_steps):
        v[k + 1] = v[k] + step * rc_rate(v[k], v_in, tau)
    return t, v


def analytic_rc_response(t: np.ndarray, v_start: float, v_in: float, tau: float) -> np.ndarray:
    """해석해 V(t) = Vin + (V0 − Vin)·exp(−t/τ)."""
    return v_in + (v_start - v_in) * np.exp(-np.asarray(t) / tau)


# =====================================================================================
# 2. 화면 설정
# =====================================================================================
@dataclass(frozen=True)
class ScreenSpec:
    """합성 화면 한 장의 설정. 정답(τ = R·C)을 담고 있으므로 평가 코드만 읽는다."""

    case_id: str
    r_ohm: float
    c_farad: float
    v_start: float
    v_final: float
    step_div: float        # 스텝이 일어나는 가로 위치(칸)
    time_per_div: float
    volt_per_div: float
    volt_at_bottom: float  # 맨 아래 격자선의 전압
    px_per_div: int
    trace_name: str        # TRACE_PALETTE의 색 이름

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
        width = MARGIN_LEFT + grid_w + 1 + MARGIN_RIGHT
        height = MARGIN_TOP + grid_h + 1 + MARGIN_BOTTOM
        return width, height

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
    """계열 값에 10의 거듭제곱을 곱해 나열한다. 예: (1, 2, 5), 0~1 → 1, 2, 5, 10, 20, 50."""
    return [m * 10.0 ** e for e in range(low_exp, high_exp + 1) for m in series]


def smallest_scale_at_least(value: float) -> float:
    """1-2-5 감도 단계 중 value 이상인 가장 작은 값."""
    exponent = math.floor(math.log10(value)) - 1
    for candidate in series_values(SCALE_SERIES, exponent, exponent + 3):
        if candidate >= value * (1 - 1e-12):
            return candidate
    raise ValueError(value)


def standard_rc_pairs() -> list[tuple[float, float]]:
    """E6 계열 저항(100 Ω~680 kΩ)과 커패시터(1 nF~6.8 µF)의 모든 조합."""
    resistors = series_values(E6_SERIES, 2, 5)
    capacitors = series_values(E6_SERIES, -9, -6)
    return [(r, c) for r in resistors for c in capacitors]


def choose_rc_pairs(n: int, tau_range: tuple[float, float], rng: np.random.Generator,
                    exclude: set[tuple[float, float]] = frozenset()) -> list[tuple[float, float]]:
    """τ 범위를 로그 눈금으로 n칸 나누고, 칸마다 τ가 들어가는 표준 R·C 조합을 하나씩 고른다."""
    edges = np.linspace(math.log10(tau_range[0]), math.log10(tau_range[1]), n + 1)
    pairs = [p for p in standard_rc_pairs() if p not in exclude]
    chosen: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = [p for p in pairs if lo <= math.log10(p[0] * p[1]) < hi and p not in chosen]
        if not in_bin:
            raise ValueError(f"τ 구간 [{10**lo:.2e}, {10**hi:.2e}) 에 맞는 R·C 조합이 없습니다")
        chosen.append(in_bin[rng.integers(len(in_bin))])
    return chosen


def centered_volt_at_bottom(v_start: float, v_final: float, volt_per_div: float) -> float:
    """파형이 화면 세로 가운데에 오도록 맨 아래 격자선의 전압을 정한다(1/10칸 단위로 반올림)."""
    middle = 0.5 * (v_start + v_final)
    quantum = volt_per_div / OFFSET_STEPS_PER_DIV
    bottom = round((middle - 0.5 * GRID_DIVISIONS[1] * volt_per_div) / quantum) * quantum
    return round(bottom, 6)


def random_screen_spec(case_id: str, r_ohm: float, c_farad: float, min_tau_count: float,
                       rng: np.random.Generator) -> ScreenSpec:
    """R·C 하나에 대해 해상도, 스텝 위치, 전압, 감도, 선 색을 무작위로 정한다.

    난수를 꺼내는 순서가 바뀌면 같은 시드에서도 다른 자료가 만들어지므로 순서를 유지한다.
    """
    tau = r_ohm * c_farad
    px_per_div = int(rng.choice(list(PX_PER_DIV_CHOICES)))
    step_div = round(rng.uniform(*STEP_DIV_RANGE) * px_per_div) / px_per_div  # 픽셀 열에 맞춘다
    # 스텝 뒤로 min_tau_count·τ 이상이 보이는 가장 작은 시간 감도(정상 화면 조건)
    time_per_div = smallest_scale_at_least(min_tau_count * tau / (GRID_DIVISIONS[0] - step_div))

    rising = rng.random() < RISING_PROBABILITY
    swing = rng.uniform(*SWING_RANGE_V)
    v_start = round(rng.uniform(*START_VOLTAGE_RANGE_V), 2)
    v_final = round(v_start + (swing if rising else -swing), 2)
    volt_per_div = smallest_scale_at_least(abs(v_final - v_start) / MAX_SWING_DIVS)
    trace_name = str(rng.choice(list(TRACE_PALETTE)))

    return ScreenSpec(
        case_id=case_id, r_ohm=r_ohm, c_farad=c_farad, v_start=v_start, v_final=v_final,
        step_div=step_div, time_per_div=time_per_div, volt_per_div=volt_per_div,
        volt_at_bottom=centered_volt_at_bottom(v_start, v_final, volt_per_div),
        px_per_div=px_per_div, trace_name=trace_name,
    )


def make_screen_specs(prefix: str, n: int, seed: int, tau_range=(1e-4, 1e-2),
                      min_tau_count: float = 6.0,
                      exclude_pairs: set[tuple[float, float]] = frozenset()) -> list[ScreenSpec]:
    """τ, 시간 눈금, 전압 폭, 화면 해상도, 선 색이 서로 다른 화면 설정 n개를 만든다."""
    rng = np.random.default_rng(seed)
    pairs = choose_rc_pairs(n, tau_range, rng, exclude_pairs)
    return [random_screen_spec(f"{prefix}{k:02d}", r_ohm, c_farad, min_tau_count, rng)
            for k, (r_ohm, c_farad) in enumerate(pairs, start=1)]


# =====================================================================================
# 3. 정답 파형 샘플
# =====================================================================================
@dataclass
class TruthWaveform:
    """화면 왼쪽 격자선을 t = 0으로 하는 정답 시간·전압 배열(RK4)과 해석해 대비 최대 오차."""

    t: np.ndarray
    v: np.ndarray
    max_abs_error_vs_analytic: float
    rk4_step: float


def truth_waveform(spec: ScreenSpec) -> TruthWaveform:
    """화면 전체(10칸)의 정답 전압. 스텝 전은 V0로 일정하고, 스텝 뒤는 RK4 적분 결과다."""
    column_dt = spec.time_per_div / spec.px_per_div
    step = column_dt / RK4_SUBSTEPS_PER_COLUMN
    t_step = spec.step_div * spec.time_per_div
    duration = GRID_DIVISIONS[0] * spec.time_per_div - t_step

    t_after, v_after = rk4_rc_response(spec.v_start, spec.v_final, spec.tau, duration, step)
    exact = analytic_rc_response(t_after, spec.v_start, spec.v_final, spec.tau)

    n_before = int(round(t_step / step))
    t = np.concatenate([np.arange(n_before) * step, t_step + t_after])
    v = np.concatenate([np.full(n_before, spec.v_start), v_after])
    max_error = float(np.max(np.abs(v_after - exact)))
    return TruthWaveform(t=t, v=v, max_abs_error_vs_analytic=max_error, rk4_step=step)


# =====================================================================================
# 4. 화면 그리기
# =====================================================================================
def format_time_per_div(seconds: float) -> str:
    """0.0005 → '500us'처럼 화면 위쪽에 표시할 시간 감도 문자열."""
    for unit, factor in (("s", 1.0), ("ms", 1e-3), ("us", 1e-6)):
        if seconds >= factor:
            return f"{seconds / factor:g}{unit}"
    return f"{seconds * 1e9:g}ns"


def screen_label(spec: ScreenSpec) -> str:
    return (f"CH {spec.volt_per_div:g}V/div    {format_time_per_div(spec.time_per_div)}/div"
            f"    {spec.case_id}")


def draw_grid(draw: ImageDraw.ImageDraw, spec: ScreenSpec) -> None:
    """격자선(바깥 테두리는 더 밝게)과 가운데 축의 작은 눈금을 그린다."""
    step = spec.px_per_div
    left, top = MARGIN_LEFT, MARGIN_TOP
    grid_w, grid_h = spec.grid_size_px
    n_cols, n_rows = GRID_DIVISIONS

    for i in range(n_cols + 1):
        color = BORDER_RGB if i in (0, n_cols) else GRID_RGB
        draw.line([(left + i * step, top), (left + i * step, top + grid_h)], fill=color)
    for j in range(n_rows + 1):
        color = BORDER_RGB if j in (0, n_rows) else GRID_RGB
        draw.line([(left, top + j * step), (left + grid_w, top + j * step)], fill=color)

    center_x, center_y = left + grid_w // 2, top + grid_h // 2
    tick = MINOR_TICK_HALF_PX
    for k in range(n_cols * MINOR_TICKS_PER_DIV + 1):
        x = left + round(k * step / MINOR_TICKS_PER_DIV)
        draw.line([(x, center_y - tick), (x, center_y + tick)], fill=GRID_RGB)
    for k in range(n_rows * MINOR_TICKS_PER_DIV + 1):
        y = top + round(k * step / MINOR_TICKS_PER_DIV)
        draw.line([(center_x - tick, y), (center_x + tick, y)], fill=GRID_RGB)


def rasterize_polyline(pixels: np.ndarray, u_centers: np.ndarray, v_points: np.ndarray,
                       rgb: tuple[int, int, int], width: float) -> None:
    """열마다 하나씩 주어진 점을 직선으로 잇고, 두께 width인 선이 덮는 픽셀을 칠한다.

    u_centers는 픽셀 열의 중심(정수 + 0.5)이어야 한다. 한 열이 덮는 세로 범위는
    그 열의 왼쪽 경계·중심·오른쪽 경계에서의 선 높이 중 최소~최대에 두께의 절반을 더한 구간이다.
    """
    height, width_px = pixels.shape[:2]
    midpoints = 0.5 * (v_points[1:] + v_points[:-1])        # 이웃한 두 열 사이 경계에서의 높이
    left_edge = np.concatenate([[v_points[0]], midpoints])
    right_edge = np.concatenate([midpoints, [v_points[-1]]])
    lows = np.minimum(np.minimum(left_edge, right_edge), v_points) - width / 2
    highs = np.maximum(np.maximum(left_edge, right_edge), v_points) + width / 2

    for u, low, high in zip(u_centers, lows, highs):
        col = int(math.floor(u))
        first_row = max(int(math.ceil(low - 0.5)), 0)          # 중심이 범위 안인 첫 행
        last_row = min(int(math.floor(high - 0.5)), height - 1)
        if 0 <= col < width_px and first_row <= last_row:
            pixels[first_row:last_row + 1, col] = rgb


def render_screen(spec: ScreenSpec, truth: TruthWaveform, jitter_px: float = 0.0,
                  rng: np.random.Generator | None = None) -> Image.Image:
    """정답 파형을 화면에 그린다. jitter_px > 0이면 열마다 독립인 가우시안 세로 흔들림을 더한다(5강)."""
    image = Image.new("RGB", spec.image_size_px, BACKGROUND_RGB)
    draw = ImageDraw.Draw(image)
    draw_grid(draw, spec)
    draw.text(LABEL_POSITION, screen_label(spec), fill=LABEL_RGB)

    columns = np.arange(GRID_DIVISIONS[0] * spec.px_per_div + 1)  # 격자 안의 모든 픽셀 열
    gx = columns / spec.px_per_div
    v_columns = np.interp(gx * spec.time_per_div, truth.t, truth.v)
    u_centers, v_px = spec.div_to_px(gx, spec.volt_to_div(v_columns))
    if jitter_px > 0:
        if rng is None:
            raise ValueError("흔들림을 넣으려면 난수 생성기가 필요합니다")
        v_px = v_px + rng.normal(0.0, jitter_px, size=v_px.shape)

    pixels = np.array(image)
    rasterize_polyline(pixels, u_centers, v_px, spec.trace_rgb, TRACE_WIDTH_PX)
    return Image.fromarray(pixels)


def truncate_screen(image: Image.Image, spec: ScreenSpec,
                    tau_multiple: float) -> tuple[Image.Image, float]:
    """스텝 뒤 tau_multiple·τ 지점에서 오른쪽이 잘린 사진을 만든다. 실제로 남은 τ 배수도 돌려준다."""
    cut_div = spec.step_div + tau_multiple * spec.tau / spec.time_per_div
    u_cut, _ = spec.div_to_px(cut_div, 0.0)
    width = int(round(float(u_cut))) + 1
    last_column_div = (width - 1 + 0.5 - (MARGIN_LEFT + 0.5)) / spec.px_per_div
    kept_tau = (last_column_div - spec.step_div) * spec.time_per_div / spec.tau
    return image.crop((0, 0, width, image.height)), kept_tau


def grid_control_points(spec: ScreenSpec, image_width: int) -> list[dict]:
    """사용자가 사진에서 지정하는 눈금 위치를 흉내 낸다: 사진 안에 보이는 모든 격자 교차점."""
    points = []
    for gx in range(GRID_DIVISIONS[0] + 1):
        for gy in range(GRID_DIVISIONS[1] + 1):
            u, v = spec.div_to_px(gx, gy)
            if u < image_width - 1:
                points.append({"px": [round(float(u), 3), round(float(v), 3)], "div": [gx, gy]})
    return points
