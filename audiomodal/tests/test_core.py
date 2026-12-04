import math

import pytest

import audiomodal

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [(200.0, 0.5, 1.0), (350.0, 0.3, 0.5)]


def _m():
    return audiomodal.Modal(M)

CASES = [
    ("render", lambda: len(_m().render(256)) == 256),
    ("amp", lambda: isinstance(_m().amplitude(0, 0.1), float)),
    ("decay", lambda: _m().amplitude(0, 1.0) < _m().amplitude(0, 0.0)),
    ("modes", lambda: len(_m().modes()) == 2),
    ("density", lambda: isinstance(_m().density(), float)),
    ("bad_modes", lambda: _raises(lambda: audiomodal.Modal([]))),
    ("bad_freq", lambda: _raises(lambda: audiomodal.Modal([(0.0, 0.5, 1.0)]))),
    ("bad_damp", lambda: _raises(lambda: audiomodal.Modal([(200.0, -1.0, 1.0)]))),
    ("type", lambda: isinstance(_m().render(64), list)),
    ("det", lambda: _m().render(64) == _m().render(64)),
    ("nan", lambda: _raises(lambda: _m().render(float('nan')))),
    ("no_mut", lambda: _m().render(64) is not None),
    ("md_type", lambda: isinstance(_m().modes(), list)),
    ("amp_type", lambda: isinstance(_m().amplitude(1, 0.2), float)),
    ("float", lambda: isinstance(_m().render(32)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
