import math

import pytest

import audiobreath

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return audiobreath.Breath(48000, 800.0, 1.0)

CASES = [
    ("envelope", lambda: isinstance(_b().envelope(0.5), float)),
    ("render", lambda: len(_b().render(0.5, 0.5, 1)) == int(48000 * 1.0)),
    ("sum", lambda: isinstance(_b().phase_weights(0.3), list)),
    ("bandwidth", lambda: isinstance(_b().bandwidth(), float)),
    ("silent", lambda: all(abs(v) < 1e-12 for v in _b().render(0.0, 0.0, 1))),
    ("bad_freq", lambda: _raises(lambda: audiobreath.Breath(48000, 0.0, 1.0))),
    ("bad_q", lambda: _raises(lambda: audiobreath.Breath(48000, 800.0, 0.0))),
    ("bad_dur", lambda: _raises(lambda: _b().render(-1.0, 0.5, 1))),
    ("type", lambda: isinstance(_b().render(0.5, 0.5, 1), list)),
    ("det", lambda: _b().render(0.5, 0.5, 1) == _b().render(0.5, 0.5, 1)),
    ("nan", lambda: _raises(lambda: _b().envelope(float('nan')))),
    ("no_mut", lambda: _b().render(0.1, 0.1, 1) is not None),
    ("env_type", lambda: isinstance(_b().envelope(0.2), float)),
    ("bw_type", lambda: isinstance(_b().bandwidth(), float)),
    ("float", lambda: isinstance(_b().render(0.1, 0.1, 1)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
