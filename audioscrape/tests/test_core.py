import math

import pytest

import audioscrape

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return audioscrape.Scrape(48000, 2000.0, 0.2, 1)

CASES = [
    ("pulses", lambda: isinstance(_s().pulses(0.1), list)),
    ("render", lambda: isinstance(_s().render(0.05), list)),
    ("mean_gap", lambda: isinstance(_s().mean_gap(0.1), float)),
    ("det", lambda: _s().render(0.05) == _s().render(0.05)),
    ("spread", lambda: isinstance(_s().spread(), float)),
    ("bad_rate", lambda: _raises(lambda: audioscrape.Scrape(0, 2000.0, 0.2, 1))),
    ("bad_res", lambda: _raises(lambda: audioscrape.Scrape(48000, 0.0, 0.2, 1))),
    ("bad_jitter", lambda: _raises(lambda: audioscrape.Scrape(48000, 2000.0, 1.5, 1))),
    ("type", lambda: isinstance(_s().render(0.02), list)),
    ("nan", lambda: _raises(lambda: _s().pulses(float('nan')))),
    ("no_mut", lambda: _s().render(0.02) is not None),
    ("pl_type", lambda: isinstance(_s().pulses(0.05), list)),
    ("mg_type", lambda: isinstance(_s().mean_gap(0.05), float)),
    ("sp_type", lambda: isinstance(_s().spread(), float)),
    ("float", lambda: isinstance(_s().render(0.02)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
