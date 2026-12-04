"""题面约束的回归测试（仅标准库）。

覆盖题面中的每一条可测约束：

1. 脉冲间隔均值与解析式（rate / pulse_rate，采样点）误差 <= 1e-9
2. 共振频率与解析式（res）误差 <= 1e-9
3. 同种子完全可复现（跨调用、跨实例）
4. 抖动增大时频谱展宽单调增（解析 spread() 与实测频谱均单调）
5. 空脉冲串严格静音（<= 1e-12）
6. 100 万样本 <= 800 ms
7. 非法脉冲率与非法抖动可区分报错

另含：脉冲串必须由随机抖动决定（不同种子不同、抖动=0 严格周期）、
冲激响应解析式、显式脉冲串渲染、边界参数等。
"""

import cmath
import math
import random
import time

import pytest

import audioscrape
from audioscrape import (
    Scrape,
    SampleRateError,
    PulseRateError,
    ResonanceError,
    JitterError,
    DurationError,
)

SR = 48000.0
RES = 2000.0
JIT = 0.2
SEED = 1


def _s():
    return Scrape(SR, RES, JIT, SEED)


# ---------------------------------------------------------------------------
# 1. 脉冲间隔均值
# ---------------------------------------------------------------------------
class TestMeanGap:
    """任意一次实现的间隔均值都精确等于 rate / pulse_rate。"""

    def test_analytic_value(self):
        s = _s()
        assert s.mean_gap(0.1) == pytest.approx(SR / RES, abs=1e-9)
        assert s.mean_gap_samples == pytest.approx(SR / RES, abs=1e-9)
        assert s.mean_gap_seconds == pytest.approx(1.0 / RES, abs=1e-9)

    @pytest.mark.parametrize("dur", [0.1, 0.37, 1.0, 2.5])
    @pytest.mark.parametrize("jitter", [0.0, 0.1, 0.2, 0.5, 0.9])
    def test_empirical_mean_matches_analytic(self, dur, jitter):
        s = Scrape(SR, RES, jitter, SEED)
        p = s.pulses(dur)
        assert len(p) >= 2
        gaps = [p[i + 1] - p[i] for i in range(len(p) - 1)]
        mean = sum(gaps) / len(gaps)
        assert abs(mean - s.mean_gap(dur)) <= 1e-9

    def test_mean_gap_independent_of_seed(self):
        for seed in (0, 1, 12345):
            s = Scrape(SR, RES, JIT, seed)
            p = s.pulses(0.5)
            gaps = [p[i + 1] - p[i] for i in range(len(p) - 1)]
            assert abs(sum(gaps) / len(gaps) - s.mean_gap(0.5)) <= 1e-9

    def test_custom_pulse_rate(self):
        s = Scrape(SR, RES, JIT, SEED, pulse_rate=800.0)
        assert s.pulse_rate == 800.0
        g = SR / 800.0
        assert s.mean_gap(0.1) == pytest.approx(g, abs=1e-9)
        p = s.pulses(0.2)
        gaps = [p[i + 1] - p[i] for i in range(len(p) - 1)]
        assert abs(sum(gaps) / len(gaps) - g) <= 1e-9


# ---------------------------------------------------------------------------
# 2. 共振频率
# ---------------------------------------------------------------------------
class TestResonance:
    """复数一阶极点共振器的峰值频率精确等于 res。"""

    def test_accessors(self):
        s = _s()
        for fn in (s.resonance, s.resonance_frequency, s.resonance_hz,
                   s.center_frequency, s.peak_frequency):
            assert fn() == pytest.approx(RES, abs=1e-9)

    def test_response_peak_at_res(self):
        s = _s()
        # 在 res 附近细扫，峰值必须落在 res（步长 1e-6 Hz）
        best_f, best_v = RES - 1.0, -1.0
        steps = 20000
        for k in range(steps + 1):
            f = RES - 1.0 + 2.0 * k / steps
            v = s.response(f)
            if v > best_v:
                best_v, best_f = v, f
        assert abs(best_f - RES) <= 1e-9

    def test_impulse_response_analytic(self):
        s = _s()
        h = s.impulse_response(64)
        r = s.pole_radius
        w0 = 2.0 * math.pi * RES / SR
        for k in range(64):
            assert abs(h[k] - (r ** k) * math.cos(w0 * k)) <= 1e-12
        assert isinstance(s.impulse(8), list)
        assert isinstance(s.ring(8), list)

    def test_rendered_spectrum_peak_near_res(self):
        # 用朴素 DFT（仅标准库）扫描低频带，峰值频点应落在 res 附近 1 个 bin 内
        s = Scrape(SR, RES, 0.0, SEED)
        n = 4096
        x = s.render(n / SR)
        def power(f):
            w = 2.0 * math.pi * f / SR
            c = 0j
            for v in x:
                c += v
                v = 0.0  # noqa: F841  (仅示意，实际下面用复数递推)
            # 复数递推求 DFT 单点
            acc = 0j
            rot = cmath.exp(-1j * w)
            z = 1.0
            for v in x:
                acc += v * z
                z *= rot
            return abs(acc)
        band = [(f, power(f)) for f in
                (RES + k * 3.0 for k in range(-8, 9))]
        peak_f = max(band, key=lambda t: t[1])[0]
        assert abs(peak_f - RES) <= 3.0 + 1e-9


# ---------------------------------------------------------------------------
# 3. 同种子可复现
# ---------------------------------------------------------------------------
class TestDeterminism:
    def test_same_seed_same_pulses_and_render(self):
        s = _s()
        assert s.pulses(0.05) == s.pulses(0.05)
        assert s.render(0.05) == s.render(0.05)

    def test_cross_instance(self):
        assert Scrape(SR, RES, JIT, SEED).render(0.02) == \
            Scrape(SR, RES, JIT, SEED).render(0.02)

    def test_different_seed_differs(self):
        a = Scrape(SR, RES, JIT, 1).pulses(0.05)
        b = Scrape(SR, RES, JIT, 2).pulses(0.05)
        assert a != b

    def test_jitter_zero_is_periodic_regardless_of_seed(self):
        a = Scrape(SR, RES, 0.0, 1).pulses(0.1)
        b = Scrape(SR, RES, 0.0, 999).pulses(0.1)
        assert a == b
        g = SR / RES
        for i, p in enumerate(a):
            assert abs(p - i * g) <= 1e-12


# ---------------------------------------------------------------------------
# 4. 抖动 -> 频谱展宽单调
# ---------------------------------------------------------------------------
def _spectral_width(x, rate, center, half_band):
    """朴素功率谱的标准差（Hz），只统计 center±half_band 频带（标准库实现）。

    手写 radix-2 FFT 太啰嗦；这里用 Goertzel 在等间隔频点上求功率，
    频点数 = 2 的幂，足够精细且完全只用标准库。
    """
    n = len(x)
    fmin = center - half_band
    fmax = center + half_band
    steps = 512
    ps = []
    fs = []
    for k in range(steps + 1):
        f = fmin + (fmax - fmin) * k / steps
        w = 2.0 * math.pi * f / rate
        cw = math.cos(w)
        coeff = 2.0 * cw
        s0 = s1 = s2 = 0.0
        for v in x:
            s0 = v + coeff * s1 - s2
            s2, s1 = s1, s0
        p = s1 * s1 + s2 * s2 - coeff * s1 * s2
        ps.append(p)
        fs.append(f)
    total = sum(ps)
    centroid = sum(p * f for p, f in zip(ps, fs)) / total
    var = sum(p * (f - centroid) ** 2 for p, f in zip(ps, fs)) / total
    return math.sqrt(var)


class TestSpreadMonotone:
    def test_analytic_spread_strictly_increasing(self):
        vals = [Scrape(SR, RES, j, SEED).spread()
                for j in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)]
        assert all(v == pytest.approx(j * RES, abs=1e-9)
                   for v, j in zip(vals, (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)))
        assert all(a < b for a, b in zip(vals, vals[1:]))
        assert vals[0] == 0.0

    def test_spread_alias(self):
        s = Scrape(SR, RES, JIT, SEED)
        assert s.bandwidth() == s.spread()

    def test_measured_width_monotone(self):
        widths = []
        for j in (0.0, 0.05, 0.1, 0.2, 0.5):
            s = Scrape(SR, RES, j, SEED)
            x = s.render(0.5)
            widths.append(_spectral_width(x, SR, RES, 300.0))
        assert all(a <= b + 1e-9 for a, b in zip(widths, widths[1:]))
        assert widths[0] < widths[-1]


# ---------------------------------------------------------------------------
# 5. 空脉冲串静音
# ---------------------------------------------------------------------------
class TestSilence:
    def test_empty_explicit_train(self):
        s = _s()
        y = s.render(0.05, pulses=[])
        assert len(y) == int(round(0.05 * SR))
        assert all(abs(v) <= 1e-12 for v in y)

    def test_empty_train_variants(self):
        s = _s()
        assert len(s.render(0.0)) == 0
        # 短于一个标称间隔的窗口：没有脉冲 -> 严格静音
        y = s.render(10.0 / SR)  # 10 采样点 < 24
        assert all(abs(v) <= 1e-12 for v in y)

    def test_out_of_window_pulses_are_ignored(self):
        s = _s()
        y = s.render(0.02, pulses=[100000.0])
        assert all(abs(v) <= 1e-12 for v in y)

    def test_impulse_train_render_pulses(self):
        s = _s()
        y = s.render_pulses([0.0], 32)
        assert len(y) == 32
        assert abs(y[0] - 1.0) <= 1e-12


# ---------------------------------------------------------------------------
# 6. 性能
# ---------------------------------------------------------------------------
class TestPerformance:
    def test_million_samples_under_800ms(self):
        s = _s()
        n = 1_000_000
        t0 = time.perf_counter()
        y = s.render(n / SR)
        dt = time.perf_counter() - t0
        assert len(y) == n
        assert dt <= 0.8, "1M samples took %.3f s" % dt


# ---------------------------------------------------------------------------
# 7. 可区分报错
# ---------------------------------------------------------------------------
class TestErrors:
    def test_distinct_error_types_and_messages(self):
        with pytest.raises(JitterError) as ji:
            Scrape(SR, RES, 1.5, SEED)
        with pytest.raises(PulseRateError) as pi:
            Scrape(SR, RES, JIT, SEED, pulse_rate=0.0)
        assert type(ji.value) is not type(pi.value)
        assert "jitter" in str(ji.value).lower() or "抖动" in str(ji.value)
        assert "pulse_rate" in str(pi.value) or "脉冲率" in str(pi.value)

    def test_rate_and_res_errors_are_value_errors(self):
        with pytest.raises(SampleRateError):
            Scrape(0, RES, JIT, SEED)
        with pytest.raises(ResonanceError):
            Scrape(SR, 0.0, JIT, SEED)
        with pytest.raises(ResonanceError):
            Scrape(SR, SR / 2 + 1.0, JIT, SEED)

    @pytest.mark.parametrize("j", [-0.1, 1.0001, float("inf"), float("nan")])
    def test_bad_jitter(self, j):
        with pytest.raises(JitterError):
            Scrape(SR, RES, j, SEED)

    def test_bad_duration(self):
        s = _s()
        for d in (float("nan"), float("inf"), -0.01):
            with pytest.raises(DurationError):
                s.pulses(d)
            with pytest.raises(DurationError):
                s.render(d)

    def test_all_errors_are_value_errors(self):
        for exc in (SampleRateError, PulseRateError, ResonanceError,
                    JitterError, DurationError):
            assert issubclass(exc, ValueError)

    def test_nonfinite_pulse_time(self):
        with pytest.raises(ValueError):
            _s().render_pulses([float("nan")], 8)

    def test_non_numeric_pulse_time(self):
        with pytest.raises(ValueError):
            _s().render_pulses(["x"], 8)
