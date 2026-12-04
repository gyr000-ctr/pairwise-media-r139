"""题面五条可测约束 + 扩展行为的验收测试（仅标准库）。

约束映射：
  1. 基频与延迟线长度的解析关系 <=1e-9  -> TestAnalyticPitch
  2. 全通环幅频平坦度 <=0.1 dB          -> TestAllpassFlatness
  3. g<1 稳定、最大值有界               -> TestStability
  4. 激励停止后能量单调衰减             -> TestEnergyDecay
  5. 100 万样本 <=900 ms                -> TestPerformance
  6. 非法延迟/增益/全通系数可区分报错   -> TestErrors
另含波导物理（实测振荡频率）与音高分频测试。
"""

import cmath
import math
import time

import pytest

import audiowaveguide
from audiowaveguide import (
    Waveguide,
    DelayLengthError,
    FeedbackGainError,
    AllpassCoefficientError,
    SignalError,
    mode_frequency,
    delay_for_frequency,
    tune_allpass,
)

SR = 48000.0


def independent_allpass_phase(a, w):
    """用 cmath 独立计算全通的连续（解卷绕）相位。

    与生产代码的实公式完全不同的代码路径：cmath 复数 → atan2 主值 → 解卷绕。
    群延迟恒正，连续支在 w∈(0,π] 上恒为负；atan2 主值跳到正支时减 2π。
    """
    z = cmath.exp(-1j * w)
    h = (a + z) / (1.0 + a * z)
    phi = math.atan2(h.imag, h.real)
    if phi > 0.0:
        phi -= 2.0 * math.pi
    return phi


def independent_mode_frequency(n, a):
    """独立二分求解 N·w - φ_a(w) = 2π，返回归一化频率（周期/样本）。

    与生产代码完全不同的代码路径（cmath 复数 + 独立二分）。
    返回 None 表示带内无模态或根恰落在 Nyquist 边界（边界另行精确测试）。
    """
    lo, hi = 1e-12, math.pi

    def f(w):
        return n * w - independent_allpass_phase(a, w) - 2.0 * math.pi

    f_hi = f(hi)
    if f_hi <= 0.0:
        return None  # 无内根（含根恰好位于 Nyquist 边界的情形）
    for _ in range(80):
        mid = (lo + hi) * 0.5
        if f(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) * 0.5 / (2.0 * math.pi)  # 角频率 → 归一化频率


class TestAnalyticPitch:
    """约束 1：基频—延迟长度解析关系，频率误差 <= 1e-9。"""

    @pytest.mark.parametrize("n", [3, 5, 7, 16, 33, 64, 128, 256])
    @pytest.mark.parametrize("a", [-0.3, 0.0, 0.2, 0.5, 0.9])
    def test_matches_independent_solver(self, n, a):
        ref = independent_mode_frequency(n, a)
        assert ref is not None
        got = mode_frequency(n, a)
        assert abs(got - ref) <= 1e-9

    def test_nyquist_boundary_roots_exact(self):
        # 根恰好落在 Nyquist 边界（归一化频率精确为 0.5）的参数组合
        assert mode_frequency(1, 0.0) == 0.5
        assert mode_frequency(1, 0.9) == 0.5
        assert mode_frequency(1, -0.9) == 0.5  # n+1=2·mode，边界根与 a 无关
        # 真无模态：n+1 < 2·mode（第二阶模态超出 Nyquist）
        with pytest.raises(DelayLengthError):
            mode_frequency(1, 0.0, mode=2)

    def test_pitch_equals_fs_times_mode(self):
        wg = Waveguide(64, 0.9, 0.5)
        assert isinstance(wg.pitch(SR), float)
        assert wg.pitch(SR) == pytest.approx(mode_frequency(64, 0.5) * SR)

    @pytest.mark.parametrize("n,a", [(64, 0.5), (128, -0.3), (256, 0.0), (33, 0.7)])
    def test_oscillation_equation_residual_in_frequency_units(self, n, a):
        # 把相位残差换算成归一化频率误差，必须 <=1e-9
        f0 = mode_frequency(n, a)
        w0 = 2.0 * math.pi * f0
        eps = 1e-8
        target = lambda w: n * w - independent_allpass_phase(a, w) - 2 * math.pi
        dfdw = (target(w0 + eps) - target(w0 - eps)) / (2 * eps)
        assert abs(target(w0) / dfdw / (2 * math.pi)) <= 1e-9

    def test_zero_coefficient_exact_relation(self):
        # a=0：全通退化为 1 样本延迟，环总延迟 N+1，解析关系精确成立
        assert mode_frequency(64, 0.0) == 1.0 / 65.0
        assert Waveguide(64, 0.9, 0.0).pitch(SR) == pytest.approx(SR / 65.0)

    def test_measured_oscillation_matches_analytic_pitch(self):
        # a=0 无色散：输出严格周期，周期 = N+1 样本
        n = 64
        wg = Waveguide(n, 0.95, 0.0)
        y = wg.pluck([1.0] + [0.0] * 4000)
        f0 = mode_frequency(n, 0.0) * SR
        start = 3 * (n + 1)  # 跳过初始瞬态
        crossings = [
            i for i in range(start, len(y))
            if y[i - 1] <= 0.0 < y[i]
        ]
        gaps = [crossings[k + 1] - crossings[k] for k in range(len(crossings) - 1)]
        measured_period = sum(gaps) / len(gaps)
        measured_f = SR / measured_period
        assert abs(measured_f - f0) / f0 < 1e-9

    def test_tune_allpass_roundtrip(self):
        # 固定 N 下全通仅能在 [1/(N+2), 1/N] 归一化区间内调谐
        for n, f in [(64, 732.0), (128, 366.0), (256, 186.0)]:
            a = tune_allpass(n, f, SR)
            assert abs(a) < 1.0
            assert abs(mode_frequency(n, a) * SR - f) <= 1e-9

    def test_tune_allpass_rejects_unreachable(self):
        with pytest.raises(AllpassCoefficientError):
            tune_allpass(64, 50.0, SR)  # 远低于可达下限 ~48000/66 Hz

    def test_delay_for_frequency_picks_nearest(self):
        n = delay_for_frequency(440.0, SR, 0.0)
        assert isinstance(n, int) and n >= 1
        got = mode_frequency(n, 0.0) * SR
        # 邻域内最优
        for m in range(max(1, n - 2), n + 3):
            assert abs(mode_frequency(m, 0.0) * SR - 440.0) >= abs(got - 440.0) - 1e-9


class TestAllpassFlatness:
    """约束 2：全通环保持幅度，幅频平坦度 <=0.1 dB。"""

    @pytest.mark.parametrize("a", [-0.95, -0.5, 0.0, 0.3, 0.8, 0.95])
    def test_flatness_under_0p1_db(self, a):
        wg = Waveguide(64, 0.9, a)
        freqs = [SR * k / 2000.0 for k in range(1000)]  # 覆盖 0..Nyquist
        db = [wg.allpass_response(f, SR) for f in freqs]
        assert max(db) - min(db) <= 0.1

    def test_ideal_allpass_is_zero_db(self):
        wg = Waveguide(64, 0.9, 0.5)
        for f in [0.0, 100.0, 1000.0, 12000.0, SR / 2 - 1.0]:
            assert abs(wg.allpass_response(f, SR)) < 1e-10

    def test_time_domain_allpass_preserves_energy(self):
        # g=0 开环：拾取输出是输入的 N 样本延迟，对齐后能量逐段相等
        import random

        rng = random.Random(42)
        n = 128
        xs = [rng.uniform(-1, 1) for _ in range(4096)]
        wg = Waveguide(n, 0.0, 0.6)
        y = wg.pluck(xs)
        assert y[:n] == [0.0] * n  # 延迟线初态为零
        e_in = sum(v * v for v in xs[:-n])
        e_out = sum(v * v for v in y[n:])
        assert abs(e_out - e_in) / e_in < 1e-12

    def test_response_is_float(self):
        assert isinstance(Waveguide(64, 0.9, 0.5).allpass_response(1000.0), float)


class TestStability:
    """约束 3：g<1 时 BIBO 稳定，输出最大值有界。"""

    @pytest.mark.parametrize("g", [0.0, 0.3, 0.8, 0.99, 0.999])
    def test_impulse_response_bounded(self, g):
        wg = Waveguide(64, g, 0.5)
        y = wg.pluck([1.0] + [0.0] * 100_000)
        assert all(math.isfinite(v) and abs(v) <= 10.0 for v in y)
        # 衰减系统：按环时间常数 τ≈(N+1)/(1-g) 取足够靠后的尾部，能量须显著下降
        tau = 65 / max(1e-6, 1 - g)
        tail_start = min(95_000, int(15 * tau))
        if tail_start < 99_000:
            tail = sum(v * v for v in y[tail_start:])
            head = sum(v * v for v in y[:1000])
            assert tail < head * 0.5

    def test_sustained_input_bounded(self):
        wg = Waveguide(33, 0.99, -0.5)
        xs = [math.sin(0.1 * i) for i in range(200_000)]
        y = wg.process(xs)
        assert all(abs(v) <= 10.0 for v in y)

    def test_gain_one_is_rejected(self):
        with pytest.raises(FeedbackGainError):
            Waveguide(64, 1.0, 0.5)

    def test_state_energy_bounded_by_input(self):
        # 零输入下状态能量永不超过初始能量
        wg = Waveguide(16, 0.95, 0.4)
        wg.pluck([1.0, -1.0, 0.5])
        e0 = wg.state_energy()
        for _ in range(10_000):
            wg.process(1)
            assert wg.state_energy() <= e0 + 1e-15


class TestEnergyDecay:
    """约束 4：激励停止后能量单调衰减（可测）。"""

    @pytest.mark.parametrize("n,g,a,steps", [
        (64, 0.9, 0.5, 20_000),
        (33, 0.99, -0.7, 20_000),
        (128, 0.5, 0.9, 20_000),
        (7, 0.0, 0.3, 5_000),
        (256, 0.999, 0.0, 1_200_000),  # g→1：按环时间常数 ~2.6e5 取 ~4.5τ
        (16, 0.8, -0.4, 20_000),
    ])
    def test_state_energy_monotone(self, n, g, a, steps):
        wg = Waveguide(n, g, a)
        wg.pluck([math.sin(i * 0.37) for i in range(n * 3)])
        prev = wg.state_energy()
        assert prev > 0.0
        e0 = prev
        for _ in range(steps):
            wg.process(1)
            e = wg.state_energy()
            assert e <= prev + 1e-15  # 单调性（可测）
            prev = e
        # 充分长时间（多个时间常数）后能量相对初态显著衰减
        assert prev < e0 * 0.01

    def test_energy_identity(self):
        # E[n+1]-E[n] == -(1-g²)·y[n]²（全通保测度、增益严格耗散）
        wg = Waveguide(16, 0.8, 0.4)
        wg.pluck([math.sin(i) for i in range(40)])
        g = wg.gain
        for _ in range(500):
            e0 = wg.state_energy()
            d = wg._delay[wg._head]
            s = wg._ap_state
            sp = d - wg._a * s
            y = wg._a * sp + s
            wg.process(1)
            assert abs((wg.state_energy() - e0) + (1 - g * g) * y * y) < 1e-14

    def test_output_envelope_decays(self):
        wg = Waveguide(64, 0.9, 0.5)
        y = wg.pluck([1.0] + [0.0] * 30_000)
        block = 2000
        peaks = [max(abs(v) for v in y[i:i + block]) for i in range(0, 20_000, block)]
        assert all(peaks[k + 1] <= peaks[k] + 1e-15 for k in range(len(peaks) - 1))


class TestPerformance:
    """约束 5：100 万样本 <= 900 ms。"""

    def test_integer_path_1m_under_900ms(self):
        wg = Waveguide(256, 0.95, 0.5)
        wg.pluck([1.0])
        t0 = time.perf_counter()
        y = wg.process(1_000_000)
        dt = (time.perf_counter() - t0) * 1000.0
        assert len(y) == 1_000_000
        assert dt <= 900.0

    def test_list_path_1m_under_900ms(self):
        wg = Waveguide(256, 0.95, 0.5)
        xs = [0.0] * 1_000_000
        xs[0] = 1.0
        t0 = time.perf_counter()
        y = wg.process(xs)
        dt = (time.perf_counter() - t0) * 1000.0
        assert len(y) == 1_000_000
        assert dt <= 900.0

    def test_paths_equivalent(self):
        w1 = Waveguide(48, 0.92, -0.3)
        w2 = Waveguide(48, 0.92, -0.3)
        w1.pluck([1.0, 0.7, -0.3])
        w2.pluck([1.0, 0.7, -0.3])
        assert w1.process(3000) == w2.process([0.0] * 3000)


class TestErrors:
    """约束 6：非法延迟长度、反馈增益、全通系数可区分报错。"""

    @pytest.mark.parametrize("bad", [0, -1, -100, 1.5, "8", 1.0, True, None])
    def test_bad_delay(self, bad):
        with pytest.raises(DelayLengthError):
            Waveguide(bad, 0.9, 0.5)

    @pytest.mark.parametrize("bad", [1.0, 1.5, -0.1, -1.0, float("nan"), float("inf")])
    def test_bad_gain(self, bad):
        with pytest.raises(FeedbackGainError):
            Waveguide(64, bad, 0.5)

    @pytest.mark.parametrize("bad", [1.0, -1.0, 2.0, -2.0, float("nan"), float("inf")])
    def test_bad_allpass(self, bad):
        with pytest.raises(AllpassCoefficientError):
            Waveguide(64, 0.9, bad)

    def test_error_types_are_distinct(self):
        for cls in (DelayLengthError, FeedbackGainError, AllpassCoefficientError, SignalError):
            assert issubclass(cls, ValueError)
        assert not issubclass(FeedbackGainError, DelayLengthError)
        assert not issubclass(AllpassCoefficientError, DelayLengthError)
        assert not issubclass(FeedbackGainError, AllpassCoefficientError)

    def test_delay_validated_before_gain(self):
        with pytest.raises(DelayLengthError):
            Waveguide(0, 1.5, 2.0)

    def test_non_finite_samples_raise(self):
        wg = Waveguide(64, 0.9, 0.5)
        with pytest.raises(SignalError):
            wg.process([float("nan")])
        with pytest.raises(SignalError):
            wg.process([float("inf")])

    def test_negative_count_raises(self):
        with pytest.raises(SignalError):
            Waveguide(64, 0.9, 0.5).process(-3)

    def test_mode_frequency_validates(self):
        with pytest.raises(DelayLengthError):
            mode_frequency(0, 0.5)
        with pytest.raises(AllpassCoefficientError):
            mode_frequency(64, 1.0)
        with pytest.raises(DelayLengthError):
            mode_frequency(1, 0.0, mode=2)  # 第 2 阶模态超出 Nyquist


class TestDeterminismAndTypes:
    def test_deterministic(self):
        sig = [1.0] + [0.0] * 1024
        assert Waveguide(64, 0.9, 0.5).process(sig) == Waveguide(64, 0.9, 0.5).process(sig)

    def test_output_types(self):
        y = Waveguide(64, 0.9, 0.5).process([1] + [0] * 99)  # 整数输入也转 float
        assert isinstance(y, list) and all(isinstance(v, float) for v in y)

    def test_pluck_resets_state(self):
        wg = Waveguide(8, 0.8, 0.2)
        wg.process([1.0] * 20)
        a = wg.pluck([1.0])
        b = Waveguide(8, 0.8, 0.2).pluck([1.0])
        assert a == b

    def test_input_not_mutated(self):
        src = [1.0, 0.5, 0.0]
        src_copy = list(src)
        Waveguide(8, 0.8, 0.2).pluck(src)
        assert src == src_copy

    def test_reset_clears_state(self):
        wg = Waveguide(8, 0.8, 0.2)
        wg.pluck([1.0] * 10)
        assert wg.state_energy() > 0.0
        wg.reset()
        assert wg.state_energy() == 0.0
        assert wg.process(10) == [0.0] * 10


class TestPitchDivision:
    """音高分频：分频后基频按 1/k 下降，延迟长度成倍增加。"""

    def test_division_halves_pitch(self):
        # 分频序列由整数延迟 Nk=k·base_n 物理决定：延迟成倍 → 基频按 1/k 下降
        freqs = Waveguide.divide_pitch(440.0, 4, SR, 0.0)
        assert len(freqs) == 4
        base_n = delay_for_frequency(440.0, SR, 0.0)
        for k, f in enumerate(freqs, start=1):
            Nk = base_n * k
            assert f == pytest.approx(mode_frequency(Nk, 0.0) * SR)
            # base_n 的量化误差经 k 次分频按 √k 累积（单步量化 ~SR/Nk²）
            quant = 2.0 * math.sqrt(k) * SR / (Nk * Nk) * k
            assert abs(f * k - freqs[0]) <= quant + 1e-12

    def test_division_with_allpass(self):
        freqs = Waveguide.divide_pitch(330.0, 3, SR, 0.4)
        base = freqs[0]
        base_n = delay_for_frequency(330.0, SR, 0.4)
        for k, f in enumerate(freqs, start=1):
            assert f == pytest.approx(mode_frequency(base_n * k, 0.4) * SR)
            assert abs(f * k - base) / base < 0.02

    def test_division_matches_physical_delays(self):
        base_n = delay_for_frequency(440.0, SR, 0.0)
        freqs = Waveguide.divide_pitch(440.0, 3, SR, 0.0)
        for k, f in enumerate(freqs, start=1):
            assert f == pytest.approx(mode_frequency(base_n * k, 0.0) * SR)
