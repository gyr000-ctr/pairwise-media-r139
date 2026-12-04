"""audiobowed 题面全部可测约束的验收测试（仅标准库 + pytest）。

约束映射：
  1. 粘着/滑动两态状态机                     -> TestStateMachine
  2. 状态切换按相对速度阈值判定（逐样本）    -> TestStateThreshold
  3. 摩擦曲线严格单调递减且过零点             -> TestFrictionCurve
  4. 滑动阶段输出与摩擦曲线一致（<=1e-9）    -> TestSlideConsistency
  5. 粘着阶段相对速度为 0（<=1e-12）         -> TestStickZero
  6. 100 万样本 <= 900 ms                    -> TestPerformance
  7. 非法弓速与非法摩擦系数可区分报错         -> TestErrors
  另含确定性、类型、长度、不修改输入等检查。
"""

import math
import time

import pytest

import audiobowed
from audiobowed import (
    Bowed,
    BowedError,
    InvalidBowSpeed,
    InvalidFriction,
    InvalidInput,
)

SR = 48000.0
MU = 0.3
TOL = 1e-9
STICK_TOL = 1e-12


def _b():
    return Bowed(SR, MU)


def _bow(n=1024):
    return [0.5 if i > 100 else 0.0 for i in range(n)]


def _random_bow(n, seed=20261204):
    """确定性伪随机弓速序列（标准库 random）。"""
    import random

    rng = random.Random(seed)
    return [rng.uniform(-1.5, 1.5) for _ in range(n)]


class TestStateMachine:
    """约束 1：两态状态机，states() 逐样本可查。"""

    def test_states_length_matches_output(self):
        b = _b()
        y = b.process(_bow(), 1024)
        assert isinstance(b.states(), list)
        assert len(b.states()) == len(y) == 1024

    def test_states_are_two_valued(self):
        b = _b()
        rng = __import__("random").Random(20261204)
        # 夹入若干近零弓速样本，确保粘着态出现（|诗速|<=阈值 -> 粘着）。
        bow = [0.0 if i % 7 == 0 else rng.uniform(-1.5, 1.5) for i in range(2000)]
        b.process(bow, 2000)
        st = b.states()
        assert all(s in (0, 1) for s in st)
        assert len(set(st)) == 2  # 序列中确实出现两种状态

    def test_states_name_comparison(self):
        b = _b()
        b.process(_bow(), 1024)
        st = b.states()
        assert st == [0] * 101 + [1] * (1024 - 101)
        assert st == ["stick"] * 101 + ["slide"] * (1024 - 101)
        assert b.state_name(0) == "stick"
        assert b.state_name(1) == "slide"

    def test_still_bow_stays_stick_throughout(self):
        b = _b()
        y = b.process([0.0] * 512, 512)
        assert b.states() == [0] * 512
        assert y == [0.0] * 512

    def test_constant_bow_slides_once_excited(self):
        # 从静弦开始：首个样本相对速度 0.5 -> 滑动；滑动态弦速保持 0，
        # 相对速度持续为弓速，因此恒定弓速下持续滑动。
        b = _b()
        y = b.process([0.5] * 64, 64)
        st = b.states()
        assert st == [1] * 64
        assert all(abs(o - b.friction(0.5)) == 0.0 for o in y)


class TestStateThreshold:
    """约束 2：状态切换严格由相对速度阈值判定（逐样本可测）。"""

    @pytest.mark.parametrize("extra", [0.5, -0.5, 1.0, -1.0, 1e-3, -1e-3])
    def test_threshold_rule_holds_per_sample(self, extra):
        b = _b()
        n = 512
        # 交替 0 / extra，强制在滑动与粘着之间反复切换。
        bow = [extra if i % 2 else 0.0 for i in range(n)]
        b.process(bow, n)
        st = b.states()
        rv = b.relative_velocities()
        thr = b.THRESHOLD
        for s, r in zip(st, rv):
            expected = 1 if abs(r) > thr else 0
            assert s == expected

    def test_transition_only_when_rel_exceeds_threshold(self):
        b = _b()
        thr = b.THRESHOLD
        n = 64
        # 相对速度略微低于/高于阈值，观察状态随之切换。
        bow = [0.0] * 32 + [thr * 0.5] * 16 + [thr * 2.0] * 16
        b.process(bow, n)
        st = b.states()
        assert st[:32] == [0] * 32
        # 0.5*thr 仍在阈值内 -> 粘着；2*thr 超阈值 -> 首个样本滑动
        assert st[32:48] == [0] * 16
        assert st[48] == 1

    def test_relative_velocity_equals_bow_minus_string(self):
        b = _b()
        n = 256
        bow = _random_bow(n)
        b.process(bow, n)
        rv = b.relative_velocities()
        sv = b.string_velocities()
        assert len(rv) == len(sv) == n
        for bi, r, s in zip(bow, rv, sv):
            assert abs(r - (bi - s)) <= 1e-15 * max(1.0, abs(bi))

    def test_stick_string_tracks_bow_exactly(self):
        b = _b()
        n = 128
        bow = [0.0] * 8 + [0.25] * 120
        b.process(bow, n)
        st = b.states()
        sv = b.string_velocities()
        for bi, s, sv_i in zip(bow, st, sv):
            if s == 0:
                assert sv_i == bi


class TestFrictionCurve:
    """约束 3：摩擦曲线单调递减、过零点、类型正确。"""

    def test_returns_float(self):
        b = _b()
        assert isinstance(b.friction(0.5), float)
        assert isinstance(b.friction(0.2), float)

    def test_zero_crossing(self):
        b = _b()
        for mu in (0.1, 0.3, 1.0, 2.5):
            assert Bowed(SR, mu).friction(0.0) == 0.0

    @pytest.mark.parametrize("mu", [0.05, 0.3, 1.0, 2.0])
    def test_strictly_monotone_decreasing(self, mu):
        b = Bowed(SR, mu)
        prev = None
        v = -1000.0
        while v <= 1000.0:
            f = b.friction(v)
            if prev is not None:
                assert f < prev, "curve not strictly decreasing at %r" % (v,)
            prev = f
            v += 1.0
        # 大速度范围仍严格递减（无 tanh 型饱和平台）
        samples = [-1e6, -1e5, -1e3, -1.0, -1e-3, 0.0, 1e-3, 1.0, 1e3, 1e5, 1e6]
        vals = [b.friction(v) for v in samples]
        assert all(a > c for a, c in zip(vals, vals[1:]))

    def test_odd_symmetry(self):
        b = _b()
        for v in (1e-9, 1e-3, 0.1, 0.5, 1.0, 10.0):
            assert b.friction(-v) == -b.friction(v)

    def test_matches_analytic_formula(self):
        for mu in (0.1, 0.3, 1.0):
            b = Bowed(SR, mu)
            for v in (-2.0, -0.5, -1e-3, 1e-3, 0.5, 2.0):
                expected = -mu * v / (1.0 + abs(v))
                assert abs(b.friction(v) - expected) <= 1e-15 * max(1.0, abs(expected))

    def test_bounded_by_mu(self):
        b = _b()
        for v in (-1e6, -10.0, 10.0, 1e6):
            assert abs(b.friction(v)) < b.mu


class TestSlideConsistency:
    """约束 4：滑动阶段输出与摩擦曲线一致（<=1e-9，实测逐位相等）。"""

    def test_slide_output_equals_friction_of_relative(self):
        b = _b()
        n = 4096
        bow = _random_bow(n, seed=7)
        y = b.process(bow, n)
        st = b.states()
        rv = b.relative_velocities()
        max_err = 0.0
        for s, r, o in zip(st, rv, y):
            if s == 1:
                max_err = max(max_err, abs(o - b.friction(r)))
        assert max_err <= TOL
        assert max_err == 0.0

    def test_alternating_bow_all_slide_linearly_tracks_curve(self):
        b = _b()
        n = 2048
        bow = [0.7 if i % 2 else -0.7 for i in range(n)]
        y = b.process(bow, n)
        assert b.states() == [1] * n
        for r, o in zip(b.relative_velocities(), y):
            assert abs(o - b.friction(r)) <= TOL

    def test_slide_output_has_expected_sign(self):
        b = _b()
        y = b.process([1.0, -1.0, 0.5, -0.5], 4)
        assert y[0] < 0.0 and y[1] > 0.0 and y[2] < 0.0 and y[3] > 0.0


class TestStickZero:
    """约束 5：粘着阶段相对速度严格为 0（<=1e-12，实测精确 0.0）。"""

    def test_stick_relative_velocity_is_exactly_zero(self):
        b = _b()
        n = 1024
        bow = _bow(n)
        y = b.process(bow, n)
        st = b.states()
        rv = b.relative_velocities()
        stick_rel = [r for s, r in zip(st, rv) if s == 0]
        assert stick_rel, "test input should produce sticking samples"
        assert max(abs(r) for r in stick_rel) <= STICK_TOL
        assert all(r == 0.0 for r in stick_rel)

    def test_stick_output_is_silent(self):
        b = _b()
        y = b.process(_bow(), 1024)
        st = b.states()
        for s, o in zip(st, y):
            if s == 0:
                assert abs(o) <= 1e-12

    def test_stick_after_slide_when_bow_stops(self):
        # 弓运动时滑动；弓停下（弓速回到近零）时相对速度落回阈值内 -> 粘着。
        b = _b()
        y = b.process([0.6, 0.6, 0.0, 0.0], 4)
        assert b.states() == [1, 1, 0, 0]
        assert b.relative_velocities() == [0.6, 0.6, 0.0, 0.0]
        assert y[2] == 0.0 and y[3] == 0.0


class TestErrors:
    """约束 7：非法弓速与非法摩擦系数可区分报错（类型互不相同）。"""

    def test_invalid_rate_raises_bow_speed_error(self):
        with pytest.raises(InvalidBowSpeed):
            Bowed(0, 0.3)
        with pytest.raises(InvalidBowSpeed):
            Bowed(-48000, 0.3)
        with pytest.raises(InvalidBowSpeed):
            Bowed(float("nan"), 0.3)

    def test_invalid_mu_raises_friction_error(self):
        with pytest.raises(InvalidFriction):
            Bowed(48000, 0.0)
        with pytest.raises(InvalidFriction):
            Bowed(48000, -0.3)
        with pytest.raises(InvalidFriction):
            Bowed(48000, float("inf"))

    def test_error_types_are_distinguishable(self):
        assert InvalidBowSpeed is not InvalidFriction
        assert not issubclass(InvalidBowSpeed, InvalidFriction)
        assert not issubclass(InvalidFriction, InvalidBowSpeed)
        for cls in (InvalidBowSpeed, InvalidFriction, InvalidInput):
            assert issubclass(cls, ValueError)
            assert issubclass(cls, BowedError)

    def test_invalid_bow_sample_raises_bow_speed_error(self):
        b = _b()
        with pytest.raises(InvalidBowSpeed):
            b.process([float("nan")], 1)
        with pytest.raises(InvalidBowSpeed):
            b.process([float("inf")], 1)
        with pytest.raises(InvalidBowSpeed):
            b.process([float("-inf")], 1)

    def test_invalid_shape_and_count_raise_input_error(self):
        b = _b()
        with pytest.raises(InvalidInput):
            b.process([], 0)
        with pytest.raises(InvalidInput):
            b.process([0.1, 0.2], 3)  # 请求样本数超过序列长度
        with pytest.raises(InvalidInput):
            b.process([0.1], -1)
        with pytest.raises(InvalidInput):
            b.process([0.1], 1.5)
        with pytest.raises(InvalidInput):
            b.process([0.1], True)

    def test_non_finite_friction_argument(self):
        b = _b()
        with pytest.raises(InvalidInput):
            b.friction(float("nan"))
        with pytest.raises(InvalidInput):
            b.friction(float("inf"))


class TestDeterminismAndTypes:
    """确定性、返回类型、长度、不修改输入。"""

    def test_process_returns_list_of_floats(self):
        b = _b()
        y = b.process(_bow(), 1024)
        assert isinstance(y, list) and len(y) == 1024
        assert all(isinstance(o, float) for o in y)

    def test_repeat_calls_identical(self):
        b = _b()
        assert b.process(_bow(), 1024) == b.process(_bow(), 1024)

    def test_two_instances_identical(self):
        bow = _random_bow(512, seed=3)
        assert Bowed(SR, MU).process(bow, 512) == Bowed(SR, MU).process(bow, 512)

    def test_input_not_mutated(self):
        b = _b()
        bow = _bow()
        snapshot = list(bow)
        b.process(bow, len(bow))
        assert bow == snapshot

    def test_returns_copies(self):
        b = _b()
        b.process(_bow(), 1024)
        st = b.states()
        st.append(99)
        assert 99 not in b.states()

    def test_n_omitted_uses_full_length(self):
        b = _b()
        bow = _bow(256)
        assert len(b.process(bow)) == 256

    def test_n_prefix_only(self):
        b = _b()
        bow = _bow(1024)
        y = b.process(bow, 300)
        assert len(y) == 300


class TestPerformance:
    """约束 6：100 万样本 <= 900 ms。"""

    def test_million_samples_under_budget(self):
        n = 1_000_000
        bow = [0.0 if (i % 1000) < 500 else 1.0 for i in range(n)]
        b = _b()
        start = time.perf_counter()
        y = b.process(bow, n)
        elapsed = time.perf_counter() - start
        assert len(y) == n
        assert elapsed <= 0.9, "1M samples took %.3f s (> 0.9 s)" % elapsed
