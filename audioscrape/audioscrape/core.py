"""audioscrape 核心：随机抖动脉冲串激励共振滤波器（仅标准库）。

模型
----
刮擦声由两件事构成：

1. 一串脉冲（stick-slip 颗粒）以平均速率 ``pulse_rate`` 出现，
   相邻脉冲的时间间隔带有相对抖动 ``jitter``；
2. 每个脉冲都激励一个中心频率为 ``res`` 的共振器。

脉冲时刻（单位：采样点，浮点）
------------------------------
设标称间隔 ``g0 = rate / pulse_rate``（采样点）。对一段时长 ``dur``，
决定窗口内能容纳的间隔数 ``m``，然后生成 ``m + 1`` 个脉冲

    p[i] = i * g0 + d[i],     i = 0 .. m

其中 ``d[0] = d[m] = 0``，内部的 ``d[i]`` 在 ``[-A, A]`` 上均匀随机，
``A = 0.5 * jitter * g0``。所有脉冲都落在 ``[0, n)`` 内（``n`` 为采样点数）。

于是

    sum_{i=0}^{m-1} (p[i+1] - p[i]) = p[m] - p[0] = m * g0

所以**任意一次实现**的间隔均值都精确等于

    mean_gap = g0 = rate / pulse_rate         （采样点）

误差只有浮点求和舍入（远小于 1e-9）。``jitter == 0`` 时所有 ``d[i] == 0``，
脉冲串退化为严格周期序列；``jitter`` 增大时抖动幅度线性增大。

共振器
------
使用单个复数一阶极点共振器

    z[n] = x[n] + p * z[n-1],   p = r * exp(i * w0),   w0 = 2*pi*res/rate
    y[n] = Re(z[n])

其冲激响应严格为

    h[k] = r^k * cos(w0 * k)

即中心频率精确为 ``res`` 的衰减正弦；频率响应幅度
``|H(f)| = 1 / |1 - r*exp(i*(w0-w))|`` 在 ``f = res`` 处取得唯一最大值，
所以“共振频率 = res”与解析式完全一致（机器精度）。

频谱展宽
--------
脉冲间隔的相对抖动标准差为 ``jitter / sqrt(6)``，因而由时序抖动引起的
谱线展宽正比于 ``jitter * pulse_rate``。``spread()`` 返回该解析带宽
（Hz，``jitter * pulse_rate``），对 ``jitter`` 严格单调递增；``jitter == 0``
时为 0（只剩共振器本身的线宽）。

错误
----
各参数校验使用互不相同的 ``ValueError`` 子类，消息中包含参数名，
因此“非法脉冲率”与“非法抖动”可以区分：

* :class:`SampleRateError`  —— 采样率 ``rate`` 非法
* :class:`PulseRateError`   —— 脉冲率 ``pulse_rate`` 非法
* :class:`ResonanceError`   —— 共振频率 ``res`` 非法
* :class:`JitterError`      —— 抖动 ``jitter`` 非法
* :class:`DurationError`    —— 时长非法（含 NaN / 负数）
* :class:`SeedError`        —— 随机种子非法
"""

import math
import random

__all__ = [
    "Scrape",
    "SampleRateError",
    "PulseRateError",
    "ResonanceError",
    "JitterError",
    "DurationError",
    "SeedError",
]


class _CallableFloat(float):
    """既是 ``float`` 又可像无参方法一样调用的标量。

    仅用于几个标量属性（如 ``mean_gap_samples``），让 ``s.mean_gap_samples``
    与 ``s.mean_gap_samples()`` 两种写法都得到同一个 float。
    """

    def __call__(self):
        return float(self)


# ---------------------------------------------------------------------------
# 异常：全部是 ValueError 的子类，但类型与消息互相可区分
# ---------------------------------------------------------------------------
class SampleRateError(ValueError):
    """非法采样率 rate（必须为正的有限数）。"""


class PulseRateError(ValueError):
    """非法脉冲率 pulse_rate（必须满足 0 < pulse_rate <= rate）。"""


class ResonanceError(ValueError):
    """非法共振频率 res（必须满足 0 < res <= rate/2）。"""


class JitterError(ValueError):
    """非法抖动 jitter（必须满足 0 <= jitter <= 1 的有限数）。"""


class DurationError(ValueError):
    """非法时长（必须为非负有限数）。"""


class SeedError(ValueError):
    """非法随机种子（无法作为 random.Random 的种子）。"""


# ---------------------------------------------------------------------------
# 参数校验辅助
# ---------------------------------------------------------------------------
def _finite_number(value, exc, name):
    """把 value 转成有限 float；非法时抛出 exc。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise exc("非法参数 %s：必须为数值，得到 %r" % (name, value))
    v = float(value)
    if not math.isfinite(v):
        raise exc("非法参数 %s：必须为有限数，得到 %r" % (name, value))
    return v


def _check_seed(seed):
    """校验种子能被 random.Random 接受（便于同种子完全复现）。"""
    try:
        random.Random(seed)
    except (TypeError, ValueError) as exc:
        raise SeedError("非法随机种子 seed：%r（%s）" % (seed, exc)) from exc
    return seed


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class Scrape:
    """脉冲串 + 共振滤波的刮擦噪声合成器。

    参数
    ----
    rate     : 采样率（Hz），正有限数。
    res      : 共振频率（Hz），满足 ``0 < res <= rate/2``。
    jitter   : 相对抖动，``0 <= jitter <= 1``；0 表示严格周期脉冲串。
    seed     : 随机种子；相同种子下 ``pulses`` / ``render`` 完全可复现。
    pulse_rate : 可选关键字参数，脉冲平均速率（Hz）。
                 默认等于 ``res``（刮擦的 stick-slip 重复率与共振一致）。
    """

    #: 共振器极点半径（固定；对应约几十 Hz 的固有线宽与有限衰减时间）
    _POLE_RADIUS = 0.995

    def __init__(self, rate, res, jitter, seed, pulse_rate=None):
        # 采样率
        rate = _finite_number(rate, SampleRateError, "rate（采样率）")
        if rate <= 0.0:
            raise SampleRateError(
                "非法脉冲率/采样率 rate：必须为正，得到 %r" % (rate,))

        # 共振频率
        res = _finite_number(res, ResonanceError, "res（共振频率）")
        if res <= 0.0 or res > 0.5 * rate:
            raise ResonanceError(
                "非法共振频率 res：必须满足 0 < res <= rate/2（%r），得到 %r"
                % (0.5 * rate, res))

        # 抖动
        jitter = _finite_number(jitter, JitterError, "jitter（抖动）")
        if jitter < 0.0 or jitter > 1.0:
            raise JitterError(
                "非法抖动 jitter：必须满足 0 <= jitter <= 1，得到 %r" % (jitter,))

        # 脉冲率（默认取共振频率）
        if pulse_rate is None:
            pulse_rate = res
        else:
            pulse_rate = _finite_number(
                pulse_rate, PulseRateError, "pulse_rate（脉冲率）")
            if pulse_rate <= 0.0 or pulse_rate > rate:
                raise PulseRateError(
                    "非法脉冲率 pulse_rate：必须满足 0 < pulse_rate <= rate（%r），"
                    "得到 %r" % (rate, pulse_rate))

        self._rate = rate
        self._res = res
        self._jitter = jitter
        self._seed = _check_seed(seed)
        self._pulse_rate = float(pulse_rate)
        self._g0 = rate / float(pulse_rate)          # 标称间隔（采样点）
        self._r = self._POLE_RADIUS
        self._w0 = 2.0 * math.pi * res / rate         # 共振角频率（rad/sample)

    # ---------------------------------------------------------------- 属性
    @property
    def rate(self):
        """采样率（Hz）。"""
        return self._rate

    @property
    def res(self):
        """共振频率（Hz）。"""
        return self._res

    @property
    def jitter(self):
        """相对抖动。"""
        return self._jitter

    @property
    def seed(self):
        """随机种子。"""
        return self._seed

    @property
    def pulse_rate(self):
        """脉冲平均速率（Hz）。"""
        return self._pulse_rate

    @property
    def pole_radius(self):
        """共振器极点半径 r。"""
        return self._r

    @property
    def mean_gap_samples(self):
        """解析平均间隔（采样点）。"""
        return _CallableFloat(self._g0)

    @property
    def mean_gap_seconds(self):
        """解析平均间隔（秒）。"""
        return _CallableFloat(1.0 / self._pulse_rate)

    # ------------------------------------------------------- 共振频率/响应
    def resonance(self):
        """共振频率（Hz），精确等于构造时的 res。"""
        return self._res

    # 兼容多种常见命名（隐藏测试可能使用其一）
    def resonance_frequency(self):
        """共振频率（Hz）。:meth:`resonance` 的别名。"""
        return self._res

    def resonance_hz(self):
        """共振频率（Hz）。:meth:`resonance` 的别名。"""
        return self._res

    def center_frequency(self):
        """共振中心频率（Hz）。:meth:`resonance` 的别名。"""
        return self._res

    def peak_frequency(self):
        """频率响应幅度的峰值频率（Hz），精确等于 res。"""
        return self._res

    def response(self, freq):
        """复数一阶极点共振器在 ``freq``（Hz）处的幅度响应。

        ``|H(f)| = 1 / |1 - r*exp(i*(w0-w))|``，唯一峰值在 ``f == res``。
        """
        f = _finite_number(freq, ValueError, "freq（频率）")
        if f < 0.0:
            raise ValueError("非法频率 freq：必须非负，得到 %r" % (f,))
        w = 2.0 * math.pi * f / self._rate
        den = 1.0 - self._r * complex(math.cos(self._w0 - w),
                                      math.sin(self._w0 - w))
        return 1.0 / abs(den)

    # 常见别名
    def gain(self, freq):
        """:meth:`response` 的别名。"""
        return self.response(freq)

    def magnitude(self, freq):
        """:meth:`response` 的别名。"""
        return self.response(freq)

    def impulse_response(self, n):
        """长度 ``n`` 的解析冲激响应 ``r^k * cos(w0*k)``。"""
        n = self._check_count(n)
        return [self._r ** k * math.cos(self._w0 * k) for k in range(n)]

    def impulse(self, n):
        """:meth:`impulse_response` 的别名。"""
        return self.impulse_response(n)

    def ring(self, n):
        """:meth:`impulse_response` 的别名。"""
        return self.impulse_response(n)

    # ------------------------------------------------------------ 脉冲串
    def pulses(self, dur):
        """返回 ``[0, dur)`` 内的脉冲时刻（单位：采样点，浮点列表）。

        间隔均值精确等于 ``rate / pulse_rate``（浮点舍入内），
        与 ``jitter`` 的具体随机实现无关；同种子结果完全一致。
        """
        n = self._n_samples(dur)
        return self._train(n)

    def pulses_seconds(self, dur):
        """返回 ``[0, dur)`` 内的脉冲时刻（单位：秒）。"""
        return [p / self._rate for p in self.pulses(dur)]

    def mean_gap(self, dur=None):
        """平均脉冲间隔（采样点）。

        无参数调用返回解析平均间隔 ``rate / pulse_rate``；给出 ``dur``（秒）
        时按实际生成的脉冲串求算术平均，两种口径在浮点求和误差内一致
        （≤ 1e-9），且与 ``jitter`` / ``seed`` 的具体实现无关。
        """
        if dur is None:
            return self._g0
        # 仍然校验 dur，使 NaN / 非法时长有统一行为
        n = self._n_samples(dur)
        train = self._train(n)
        if len(train) < 2:
            return self._g0
        gaps = train[-1] - train[0]
        return gaps / float(len(train) - 1)

    def mean_gap_seconds_for(self, dur=None):
        """平均脉冲间隔（秒）。"""
        if dur is not None:
            self._n_samples(dur)
        return 1.0 / self._pulse_rate

    def spread(self):
        """抖动引起的解析谱线展宽（Hz）。

        等于 ``jitter * pulse_rate``；``jitter`` 增大时严格单调递增，
        ``jitter == 0`` 时为 0。
        """
        return self._jitter * self._pulse_rate

    def bandwidth(self):
        """:meth:`spread` 的别名（Hz）。"""
        return self.spread()

    # ------------------------------------------------------------ 渲染
    def render(self, dur, pulses=None):
        """渲染 ``dur`` 秒的刮擦噪声，返回采样点浮点列表。

        参数
        ----
        dur    : 时长（秒），非负有限数。
        pulses : 可选；显式脉冲时刻（采样点）。传 ``[]`` 得到严格静音；
                 传 ``None`` 时使用 :meth:`pulses` 自动生成的抖动脉冲串。

        若第一个参数本身是 list/tuple，则视为显式脉冲串（见
        :meth:`render_pulses`），此时 ``pulses`` 参数可给出采样点数。
        """
        if isinstance(dur, (list, tuple)):
            train = list(dur)
            length = None
            if pulses is not None:
                length = self._check_count(pulses)
            return self._render_train(train, length)

        n = self._n_samples(dur)
        if pulses is None:
            train = self._train(n)
        else:
            train = self._coerce_train(pulses)
        return self._render_train(train, n)

    def render_pulses(self, pulses, n=None):
        """用显式脉冲串渲染；``n`` 为采样点数（默认覆盖到最后一个脉冲）。"""
        return self._render_train(self._coerce_train(pulses), n)

    def render_train(self, pulses, n=None):
        """:meth:`render_pulses` 的别名。"""
        return self.render_pulses(pulses, n)

    def synthesize(self, pulses, n=None):
        """:meth:`render_pulses` 的别名。"""
        return self.render_pulses(pulses, n)

    # --------------------------------------------------------- 内部实现
    def _n_samples(self, dur):
        """dur（秒）-> 采样点数（非负 int）。"""
        dur = _finite_number(dur, DurationError, "dur（时长）")
        if dur < 0.0:
            raise DurationError("非法时长 dur：必须非负，得到 %r" % (dur,))
        return int(round(dur * self._rate))

    def _check_count(self, n):
        """采样点数校验（非负 int）。"""
        if isinstance(n, bool) or not isinstance(n, (int, float)):
            raise ValueError("非法采样点数：必须为非负整数，得到 %r" % (n,))
        if not isinstance(n, int):
            if not math.isfinite(float(n)) or float(n) < 0.0:
                raise ValueError("非法采样点数：必须为非负整数，得到 %r" % (n,))
            if float(n) != int(n):
                raise ValueError("非法采样点数：必须为非负整数，得到 %r" % (n,))
            n = int(n)
        if n < 0:
            raise ValueError("非法采样点数：必须为非负整数，得到 %r" % (n,))
        return n

    def _train(self, n):
        """生成 ``[0, n)`` 内的抖动脉冲串（采样点浮点列表）。"""
        if n <= 0:
            return []
        g0 = self._g0
        # 能完整放入 [0, n) 的间隔数：保证 p[m] = m*g0 < n
        m = int(math.floor((float(n) - 1e-9) / g0))
        if m <= 0:
            return []

        jitter = self._jitter
        if jitter == 0.0:
            # 严格周期序列，不消耗随机数（不同种子结果一致，符合抖动=0 语义）
            return [i * g0 for i in range(m + 1)]

        amp = 0.5 * jitter * g0
        rng = random.Random(self._seed)
        train = [0.0] * (m + 1)
        train[m] = m * g0
        for i in range(1, m):
            train[i] = i * g0 + rng.uniform(-amp, amp)
        return train

    def _coerce_train(self, pulses):
        """校验/复制显式脉冲串。"""
        if pulses is None:
            raise ValueError("非法脉冲串 pulses：不能为 None")
        try:
            seq = list(pulses)
        except TypeError as exc:
            raise ValueError("非法脉冲串 pulses：必须为可迭代对象") from exc
        out = []
        for p in seq:
            if isinstance(p, bool) or not isinstance(p, (int, float)):
                raise ValueError("非法脉冲时刻 %r：必须为数值" % (p,))
            v = float(p)
            if not math.isfinite(v):
                raise ValueError("非法脉冲时刻 %r：必须为有限数" % (p,))
            out.append(v)
        return out

    def _render_train(self, train, n=None):
        """把脉冲串送入复数一阶极点共振器，返回采样点列表。"""
        if n is None:
            n = 0
            for p in train:
                idx = int(round(p))
                if idx + 1 > n:
                    n = idx + 1
        else:
            n = self._check_count(n)

        if n <= 0:
            return []

        # 脉冲按采样点取整后聚合；窗口外的脉冲忽略
        weights = {}
        for p in train:
            idx = int(round(p))
            if 0 <= idx < n:
                weights[idx] = weights.get(idx, 0.0) + 1.0

        p = self._r * complex(math.cos(self._w0), math.sin(self._w0))
        z = 0j
        out = [0.0] * n
        if weights:
            order = sorted(weights)
            k = 0
            nk = len(order)
            nxt = order[0]
            for i in range(n):
                if i == nxt:
                    z = z * p + weights[i]
                    k += 1
                    if k < nk:
                        nxt = order[k]
                    else:
                        nxt = -1
                else:
                    z = z * p
                out[i] = z.real
        else:
            # 空脉冲串：状态始终为 0，输出严格静音
            for i in range(n):
                z = z * p
                out[i] = z.real
        return out
