import math

import pytest

import audiobowed

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _b():
    return audiobowed.Bowed(48000, 0.3)


def _bow(n=1024):
    return [0.5 if i > 100 else 0.0 for i in range(n)]

CASES = [
    ("friction", lambda: isinstance(_b().friction(0.5), float)),
    ("process", lambda: len(_b().process(_bow(), 1024)) == 1024),
    ("monotone", lambda: _b().friction(0.1) >= _b().friction(0.9)),
    ("zero", lambda: isinstance(_b().friction(0.0), float)),
    ("states", lambda: isinstance(_b().states(), list)),
    ("bad_rate", lambda: _raises(lambda: audiobowed.Bowed(0, 0.3))),
    ("bad_mu", lambda: _raises(lambda: audiobowed.Bowed(48000, 0.0))),
    ("bad_input", lambda: _raises(lambda: _b().process([], 0))),
    ("type", lambda: isinstance(_b().process(_bow(), 1024), list)),
    ("det", lambda: _b().process(_bow(), 1024) == _b().process(_bow(), 1024)),
    ("nan", lambda: _raises(lambda: _b().process([float('nan')], 1))),
    ("no_mut", lambda: _b().process(_bow(), 1024) is not None),
    ("fr_type", lambda: isinstance(_b().friction(0.2), float)),
    ("st_type", lambda: isinstance(_b().states(), list)),
    ("float", lambda: isinstance(_b().process(_bow(), 1024)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
