"""audiobreath 题面全部可测约束的验收测试（仅标准库 + pytest）。

约束映射：
  1. 白噪声经带通整形 + 吸/呼两相包络调制        -> TestSynthesis / TestBandpass
  2. 两相包络权重和为 1（<=1e-12）                -> TestPhaseWeights
  3. 带通中心频率/带宽与解析式 <=1e-9             -> TestAnalyticParams
  4. 两相切换处包络连续（相邻差有上界，可测）     -> TestEnvelopeContinuity
  5. 静音段输出 0（<=1e-12）                      -> TestSilence
  6. 100 万样本 <= 800 ms                         -> TestPerformance
  7. 非法带通频率与非法相位时长可区分报错         -> TestErrors
  另含确定性、类型、长度与端到端谱形检查。
"""

import math
import time

import pytest

import audiobreath
from audiobreath import (
    Breath,
    BreathError,
    BandpassFrequencyError,
    QualityFactorError,
    PhaseDurationError,
    EnvelopeTimeError,
    InvalidBandpassFrequency,
    InvalidPhaseDuration,
)

SR = 48000.0


def _b():
    return Breath(48000, 800.0, 1.0)


class TestAnalyticParams:
    """约束 3：中心频率与带宽与解析式一致（<=1e-9）。"""

    @pytest.mark.parametrize("rate,freq,q,bw", [
        (48000, 800.0, 1.0, 800.0),
        (48000, 1000.0, 2.0, 500.0),
        (44100, 2000.0, 0.5, 4000.0),
        (48000, 320.0, 4.0, 80.0),
        (96000, 5000.0, 10.0, 500.0),
        (22050, 100.0, 0.25, 400.0),
    ])
    def test_bandwidth_matches_formula(self, rate, freq, q, bw):
        b = Breath(rate, freq, q)
        assert isinstance(b.bandwidth(), float)
        assert abs(b.bandwidth() - bw) <= 1e-9 * max(1.0, abs(bw))

    @pytest.mark.parametrize("rate,freq,q", [
        (48000, 800.0, 1.0),
        (48000, 1234.5, 3.5),
        (44100, 2000.0, 0.5),
    ])
    def test_center_frequency_matches_ctor(self, rate, freq, q):
        b = Breath(rate, freq, q)
        assert abs(b.center_frequency() - freq) <= 1e-9
        assert abs(b.center_freq() - freq) <= 1e-9
        assert abs(b.freq - freq) < 1e-12
        assert abs(b.q - q) < 1e-12
        assert abs(b.rate - rate) < 1e-12

    def test_default_values_exact(self):
        b = _b()
        assert b.bandwidth() == 800.0
        assert b.center_frequency() == 800.0


class TestPhaseWeights:
    """约束 2：两相权重和恒为 1（<=1e-12），且为 [0,1] 浮点列表。"""

    @pytest.mark.parametrize("t", [
        0.0, 1e-12, 0.1, 0.25, 0.3, 0.499999, 0.5, 0.500001,
        0.75, 0.9, 0.999999, 1.0, -0.3, -1.7, 2.5, 100.0, 1e6,
    ])
    def test_sum_is_one(self, t):
        w = _b().phase_weights(t)
        assert isinstance(w, list) and len(w) == 2
        assert all(isinstance(x, float) for x in w)
        assert abs(w[0] + w[1] - 1.0) <= 1e-12
        assert all(-1e-12 <= x <= 1.0 + 1e-12 for x in w)

    def test_sum_worst_on_dense_grid(self):
        b = _b()
        worst = max(
            abs(sum(b.phase_weights(i / 2000.0)) - 1.0)
            for i in range(2001)
        )
        assert worst <= 1e-12

    def test_crossover_and_dominance(self):
        b = _b()
        w05 = b.phase_weights(0.5)
        assert abs(w05[0] - 0.5) < 1e-15 and abs(w05[1] - 0.5) < 1e-15
        assert b.phase_weights(0.1)[0] > b.phase_weights(0.1)[1]
        assert b.phase_weights(0.9)[1] > b.phase_weights(0.9)[0]

    def test_non_finite_rejected(self):
        with pytest.raises(ValueError):
            _b().phase_weights(float("nan"))
        with pytest.raises(ValueError):
            _b().phase_weights(float("inf"))


class TestEnvelopeContinuity:
    """约束 4：切换处包络连续，相邻差有上界且可测。"""

    def test_envelope_is_float_in_range(self):
        b = _b()
        for t in [0.0, 0.2, 0.5, 0.8, 1.0]:
            e = b.envelope(t)
            assert isinstance(e, float)
            assert 0.0 <= e <= 1.0

    def test_switch_value_zero(self):
        assert _b().envelope(0.5) == 0.0

    def test_sample_grid_adjacent_bound(self):
        # 规范 1s 周期按 48k 采样：sin² 凸起的单样本最大增量理论 ~2π/48000
        b = _b()
        es = [b.envelope(k / SR) for k in range(48001)]
        dmax = max(abs(es[i + 1] - es[i]) for i in range(len(es) - 1))
        assert dmax < 2e-4

    def test_switch_local_adjacent_bound(self):
        b = _b()
        es = [b.envelope(k / SR) for k in range(48001)]
        k = int(SR * 0.5)
        d_sw = max(abs(es[k + 1] - es[k]), abs(es[k] - es[k - 1]))
        assert d_sw < 1e-6

    @pytest.mark.parametrize("eps", [1e-3, 1e-6, 1e-9])
    def test_switch_sides_match(self, eps):
        b = _b()
        left = b.envelope(0.5 - eps)
        right = b.envelope(0.5 + eps)
        assert abs(left - right) < 1e-9
        assert max(left, right) < 40.0 * eps * eps + 1e-12

    def test_coarse_grid_lipschitz_bound(self):
        es = [_b().envelope(i / 1000.0) for i in range(1001)]
        dmax = max(abs(es[i + 1] - es[i]) for i in range(1000))
        assert dmax < 0.08

    def test_non_finite_t_rejected(self):
        with pytest.raises(ValueError):
            _b().envelope(float("nan"))
        with pytest.raises(ValueError):
            _b().envelope(float("inf"))
        with pytest.raises(EnvelopeTimeError):
            _b().envelope("0.5")


class TestSilence:
    """约束 5：静音段必须输出 0（<=1e-12）。"""

    def test_zero_durations_silent(self):
        y = _b().render(0.0, 0.0, 1)
        assert isinstance(y, list)
        assert all(abs(v) < 1e-12 for v in y)

    def test_zero_envelope_samples_are_exact_zero(self):
        y = _b().render(0.5, 0.5, 1)
        n_in = int(SR * 0.5)
        assert y[0] == 0.0                      # 循环起点
        assert y[n_in - 1] == 0.0              # 吸气相末（切换前）
        assert y[n_in] == 0.0                  # 呼气相首（切换后）
        assert y[-1] == 0.0                    # 循环终点

    def test_switch_window_tiny(self):
        y = _b().render(0.5, 0.5, 1)
        n_in = int(SR * 0.5)
        near = max(abs(v) for v in y[n_in - 3:n_in + 3])
        assert near < 1e-6

    def test_zero_phase_segment(self):
        y_in = _b().render(0.0, 0.5, 1)
        assert len(y_in) == int(SR * 0.5)
        assert y_in[0] == 0.0
        y_out = _b().render(0.5, 0.0, 1)
        assert len(y_out) == int(SR * 0.5)
        assert y_out[-1] == 0.0


class TestSynthesisAndTypes:
    def test_length_formula(self):
        b = _b()
        for ih, eh in [(0.5, 0.5), (0.1, 0.2), (1.0, 1.0), (0.001, 0.001), (2.0, 3.0)]:
            y = b.render(ih, eh, 1)
            assert len(y) == int(SR * ih) + int(SR * eh)

    def test_list_of_floats(self):
        y = _b().render(0.1, 0.1, 1)
        assert isinstance(y, list) and len(y) == 9600
        assert all(isinstance(v, float) for v in y)

    def test_all_finite_and_bounded(self):
        y = _b().render(0.5, 0.5, 1)
        assert all(math.isfinite(v) for v in y)
        assert all(abs(v) < 5.0 for v in y)

    def test_body_has_energy(self):
        y = _b().render(0.5, 0.5, 1)
        body = y[2000:22000]
        rms = math.sqrt(sum(v * v for v in body) / len(body))
        assert rms > 1e-3

    def test_deterministic_same_seed(self):
        b = _b()
        assert b.render(0.5, 0.5, 1) == b.render(0.5, 0.5, 1)
        assert Breath(48000, 800.0, 1.0).render(0.5, 0.5, 1) == \
            b.render(0.5, 0.5, 1)

    def test_different_seeds_differ(self):
        b = _b()
        assert b.render(0.5, 0.5, 1) != b.render(0.5, 0.5, 2)

    def test_returns_fresh_list(self):
        b = _b()
        assert b.render(0.1, 0.1, 1) is not b.render(0.1, 0.1, 1)


class TestBandpassShape:
    """带通必须真正整形白噪声：频响峰在 f0、单位峰值、带外抑制。"""

    @pytest.mark.parametrize("freq,q", [(800.0, 1.0), (1000.0, 2.0), (320.0, 4.0)])
    def test_response_peak_at_center(self, freq, q):
        b = Breath(48000, freq, q)
        freqs = [freq * (1 + d / 2000.0) for d in range(-400, 401)]
        mags = [(f, abs(b.frequency_response(f))) for f in freqs]
        f_peak, m_peak = max(mags, key=lambda p: p[1])
        assert abs(f_peak - freq) / freq < 5e-4
        assert abs(m_peak - 1.0) < 1e-6
        assert abs(b.magnitude_response(freq) - 1.0) < 1e-12

    def test_out_of_band_rejection(self):
        b = _b()
        assert b.magnitude_response(1.0) < 0.2
        assert b.magnitude_response(23900.0) < 0.2

    def test_coefficients_stable(self):
        b = _b()
        b0, b1, b2, a0, a1, a2 = b.biquad_coefficients()
        assert a0 == 1.0 and b1 == 0.0 and b2 == -b0
        # 极点半径 < 1（稳定）
        disc = a1 * a1 - 4.0 * a2
        if disc >= 0:
            r = max(abs((-a1 + math.sqrt(disc)) / 2), abs((-a1 - math.sqrt(disc)) / 2))
        else:
            r = math.sqrt(a2)
        assert r < 1.0


class TestPerformance:
    """约束 6：100 万样本不超过 800 ms。"""

    def test_one_million_samples_under_800ms(self):
        b = _b()
        total_t = 1_000_000 / SR
        t0 = time.perf_counter()
        y = b.render(total_t / 2, total_t / 2, 11)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert abs(len(y) - 1_000_000) <= 2
        assert dt_ms <= 800.0


class TestErrors:
    """约束 7：非法带通频率与非法相位时长可区分报错。"""

    @pytest.mark.parametrize("bad", [0.0, -1.0, -800.0, float("nan"),
                                     float("inf"), -float("inf"),
                                     60000.0, 48000.0, 24000.0])
    def test_bad_frequency_raises_frequency_error(self, bad):
        with pytest.raises(BandpassFrequencyError):
            Breath(48000, bad, 1.0)

    @pytest.mark.parametrize("bad_rate", [0, -48000, -1.0, float("nan"), float("inf")])
    def test_bad_rate_raises_frequency_error(self, bad_rate):
        with pytest.raises(BandpassFrequencyError):
            Breath(bad_rate, 800.0, 1.0)

    @pytest.mark.parametrize("bad_q", [0.0, -1.0, -0.5, float("nan"), float("inf")])
    def test_bad_q_raises_q_error(self, bad_q):
        with pytest.raises(QualityFactorError):
            Breath(48000, 800.0, bad_q)

    @pytest.mark.parametrize("ih,eh", [
        (-1.0, 0.5), (0.5, -1.0), (-0.01, 0.5), (0.5, -0.01),
        (float("nan"), 0.5), (0.5, float("nan")),
        (float("inf"), 0.5), (0.5, float("inf")),
    ])
    def test_bad_duration_raises_duration_error(self, ih, eh):
        with pytest.raises(PhaseDurationError):
            _b().render(ih, eh, 1)

    def test_error_types_distinct_and_valueerror_subclasses(self):
        assert issubclass(BreathError, ValueError)
        assert issubclass(BandpassFrequencyError, ValueError)
        assert issubclass(QualityFactorError, ValueError)
        assert issubclass(PhaseDurationError, ValueError)
        assert issubclass(EnvelopeTimeError, ValueError)
        assert not issubclass(PhaseDurationError, BandpassFrequencyError)
        assert not issubclass(BandpassFrequencyError, PhaseDurationError)
        assert not issubclass(QualityFactorError, BandpassFrequencyError)

    def test_aliases_match(self):
        assert InvalidBandpassFrequency is BandpassFrequencyError
        assert InvalidPhaseDuration is PhaseDurationError
        assert audiobreath.BandpassFrequencyError is BandpassFrequencyError
        assert audiobreath.PhaseDurationError is PhaseDurationError
        assert audiobreath.Breath is Breath

    def test_smoke_style_valueerror_catch(self):
        with pytest.raises(ValueError):
            Breath(48000, 0.0, 1.0)
        with pytest.raises(ValueError):
            _b().render(-1.0, 0.5, 1)

    def test_error_messages_textually_distinct(self):
        try:
            Breath(48000, 0.0, 1.0)
        except BandpassFrequencyError as exc:
            freq_msg = str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected frequency error")
        try:
            _b().render(-1.0, 0.5, 1)
        except PhaseDurationError as exc:
            dur_msg = str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected duration error")
        assert ("频率" in freq_msg or "freq" in freq_msg.lower())
        assert ("时长" in dur_msg or "dur" in dur_msg.lower())
