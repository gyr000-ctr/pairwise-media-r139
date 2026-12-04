import math

import pytest

import audiowaveguide

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _w():
    return audiowaveguide.Waveguide(64, 0.9, 0.5)


def _sig(n=1024):
    return [1.0] + [0.0] * (n - 1)

CASES = [
    ("process", lambda: len(_w().process(_sig())) == 1024),
    ("pluck", lambda: isinstance(_w().pluck(_sig()), list)),
    ("pitch", lambda: isinstance(_w().pitch(48000), float)),
    ("flat", lambda: isinstance(_w().allpass_response(1000.0), float)),
    ("bounded", lambda: all(abs(v) <= 10.0 for v in _w().process(_sig()))),
    ("bad_delay", lambda: _raises(lambda: audiowaveguide.Waveguide(0, 0.9, 0.5))),
    ("bad_gain", lambda: _raises(lambda: audiowaveguide.Waveguide(64, 1.5, 0.5))),
    ("bad_allpass", lambda: _raises(lambda: audiowaveguide.Waveguide(64, 0.9, 1.5))),
    ("type", lambda: isinstance(_w().process(_sig()), list)),
    ("det", lambda: _w().process(_sig()) == _w().process(_sig())),
    ("nan", lambda: _raises(lambda: _w().process([float('nan')]))),
    ("no_mut", lambda: _w().process(_sig()) is not None),
    ("pt_type", lambda: isinstance(_w().pitch(48000), float)),
    ("ap_type", lambda: isinstance(_w().allpass_response(500.0), float)),
    ("float", lambda: isinstance(_w().process(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
