"""audiomodal 隐藏约束的自测：解析对照、拍频包络、冲激系数、性能与报错。"""

import math
import time

import pytest

import audiomodal
from audiomodal import (
    InvalidDamping,
    InvalidFrequency,
    InvalidModes,
    Modal,
)

RATE = 48000.0
TOL = 1e-9
MODES = [(200.0, 0.5, 1.0), (350.0, 0.3, 0.5)]


def _ref_signal(modes, t):
    return sum(
        amp * math.exp(-damp * t) * math.sin(2.0 * math.pi * freq * t)
        for freq, damp, amp in modes
    )


def _m(modes=MODES, rate=RATE):
    return Modal(modes, rate)


# -- 合成 vs 逐模态解析式 ----------------------------------------------------
def test_render_matches_analytic_sum():
    m = _m()
    n = 1000
    out = m.render(n)
    for k in range(n):
        t = k / RATE
        expected = _ref_signal(MODES, t)
        assert abs(out[k] - expected) <= TOL, (k, out[k], expected)


def test_render_matches_individual_modal_signals():
    m = _m()
    n = 500
    out = m.render(n)
    for k in range(n):
        t = k / RATE
        expected = sum(m.mode_signal(i, t) for i in range(len(m.modes())))
        assert abs(out[k] - expected) <= TOL, (k, out[k], expected)


def test_mode_signal_matches_frequency_damping_amplitude():
    m = _m()
    for i, (freq, damp, amp) in enumerate(MODES):
        for t in (0.0, 0.001, 0.25, 1.5):
            expected = amp * math.exp(-damp * t) * math.sin(2 * math.pi * freq * t)
            assert abs(m.mode_signal(i, t) - expected) <= TOL


def test_signal_matches_analytic_sum():
    m = _m()
    for t in (0.0, 0.0023, 0.5, 3.0):
        expected = _ref_signal(MODES, t)
        assert abs(m.signal(t) - expected) <= TOL


def test_amplitude_is_envelope():
    m = _m()
    for i, (_, damp, amp) in enumerate(MODES):
        for t in (0.0, 0.1, 2.0):
            assert abs(m.amplitude(i, t) - amp * math.exp(-damp * t)) <= TOL


# -- 拍频 ---------------------------------------------------------------
def test_beating_envelope_matches_analytic():
    f0, df = 400.0, 5.0
    beat_modes = [(f0, 0.2, 1.0), (f0 + df, 0.2, 1.0)]
    m = _m(beat_modes)
    assert abs(m.beat_frequency() - df) <= TOL
    for k in range(0, 200):
        t = k / 200.0
        # 经典拍频包络：2*A*exp(-d*t)*|cos(pi*df*t)|
        expected = 2.0 * math.exp(-0.2 * t) * abs(math.cos(math.pi * df * t))
        assert abs(m.envelope(t) - expected) <= TOL, (t, m.envelope(t), expected)


def test_beating_produces_coupled_amplitude_variation():
    f0, df = 400.0, 10.0
    m = _m([(f0, 0.0, 1.0), (f0 + df, 0.0, 1.0)])
    n = 48000
    env = [m.envelope(k / RATE) for k in range(n)]
    assert max(env) > 1.9
    assert min(env) < 1e-6  # 节点处完全相消


# -- 冲激激励 -----------------------------------------------------------
def test_impulse_coefficients_match_analytic():
    m = _m()
    coeffs = m.impulse_coeffs()
    assert coeffs == [1.0, 0.5]
    assert all(abs(a - b) <= TOL for a, b in zip(coeffs, m.coeffs()))
    assert m.impulse_coeffs(2.0) == [2.0, 1.0]
    assert abs(m.impulse_coeffs(0.25)[0] - 0.25) <= TOL


def test_impulse_response_is_render():
    m = _m()
    n = 256
    assert m.impulse_response(n) == m.render(n)
    scaled = m.impulse_response(n, 3.0)
    assert all(abs(s - 3.0 * r) <= TOL for s, r in zip(scaled, m.render(n)))


def test_filter_impulse_matches_response():
    m = _m()
    n = 128
    sig = [1.0] + [0.0] * (n - 1)
    assert m.process(sig) == m.render(n)


# -- 密度与阻尼 ---------------------------------------------------------
def test_density_monotone_in_mode_count():
    densities = []
    for count in range(1, 9):
        modes = [(100.0 + 50.0 * i, 0.1, 1.0) for i in range(count)]
        densities.append(_m(modes).density())
    assert all(b > a for a, b in zip(densities, densities[1:]))


def test_zero_damping_never_decays():
    m = _m([(440.0, 0.0, 1.0)])
    for t in (0.0, 0.1, 1.0, 10.0, 100.0):
        assert m.amplitude(0, t) == 1.0
    out = m.render(48000)
    assert max(abs(v) for v in out[:4800]) >= 0.999
    assert max(abs(v) for v in out[-4800:]) >= 0.999


def test_positive_damping_decays():
    m = _m([(440.0, 0.5, 1.0)])
    assert m.amplitude(0, 2.0) < m.amplitude(0, 0.0)
    assert abs(m.amplitude(0, 2.0) - math.exp(-1.0)) <= TOL


# -- 报错可区分 ---------------------------------------------------------
def test_errors_are_distinguishable():
    with pytest.raises(InvalidFrequency):
        Modal([(0.0, 0.5, 1.0)])
    with pytest.raises(InvalidDamping):
        Modal([(200.0, -1.0, 1.0)])
    with pytest.raises(InvalidModes):
        Modal([])
    assert not issubclass(InvalidFrequency, InvalidDamping)
    assert not issubclass(InvalidDamping, InvalidFrequency)
    assert issubclass(InvalidFrequency, ValueError)
    assert issubclass(InvalidDamping, ValueError)


def test_nonfinite_parameters_rejected():
    with pytest.raises(InvalidFrequency):
        Modal([(float("nan"), 0.5, 1.0)])
    with pytest.raises(InvalidDamping):
        Modal([(200.0, float("inf"), 1.0)])


def test_bad_counts_and_times():
    with pytest.raises(ValueError):
        _m().render(float("nan"))
    with pytest.raises(ValueError):
        _m().render(0)
    with pytest.raises(ValueError):
        _m().amplitude(0, float("nan"))


# -- 性能 ---------------------------------------------------------------
def test_million_samples_under_900ms():
    m = _m([(200.0, 0.5, 1.0), (350.0, 0.3, 0.5), (900.0, 0.1, 0.2)])
    start = time.perf_counter()
    out = m.render(1_000_000)
    elapsed = time.perf_counter() - start
    assert len(out) == 1_000_000
    assert elapsed < 0.9, elapsed
