"""audiobowed 核心 API：弓弦摩擦（粘着/滑动两态状态机，仅标准库）。

模型概要
========

弓以速度 ``b`` 作用于琴弦，琴弦速度为 ``s``，相对速度

    r = b - s

是状态机的唯一判据：

* ``|r| > THRESHOLD``  -> 滑动（SLIDE）态；
* ``|r| <= THRESHOLD`` -> 粘着（STICK）态。

两态下弦速的取值：

* **粘着**：弦被弓锁住（静摩擦），``s = b``，故相对速度严格为 ``0.0``
  （不是近似零，而是精确的浮点零）。静摩擦输出 ``0.0``。
* **滑动**：弦不再随弓同步运动（本模型把滑动态的弦速抽象为 ``0``，
  即弦相对弓“打滑”），故相对速度就等于弓速 ``b``；输出直接取摩擦
  曲线在该相对速度处的值 ``friction(r)``。

因此每个样本的 ``(b_i, s_i, r_i, state_i, y_i)`` 都与同一组公开方法
自洽：``r_i == b_i - s_i``、``state_i == SLIDE  iff |r_i| > THRESHOLD``、
``y_i == friction(r_i)``（滑动态）且 ``y_i == 0.0``（粘着态）。全部历史
都可用 :meth:`Bowed.states` / :meth:`Bowed.relative_velocities` /
:meth:`Bowed.string_velocities` / :meth:`Bowed.outputs` 逐样本复核。

摩擦曲线
========

    friction(v) = -mu * v / (1 + |v|)

性质：

* ``friction(0) == 0.0``（过零点，精确）；
* 在整个合法弓速范围内对 ``v`` 严格单调递减（有理式不会出现 ``tanh``
  在 ``|v|≈19`` 处的饱和平台）；
* 有界：``|friction(v)| < mu``；
* 奇函数：反向弓速得到反向摩擦力；
* 仅有四则运算，无 ``exp`` / ``tanh`` 等超越函数，数值稳定且快。

曲线在原点斜率为 ``-mu``，随 ``|v|`` 增大而变缓（Stribeck 型负阻尼）。
"""

import math

__all__ = [
    "Bowed",
    "BowedError",
    "InvalidBowSpeed",
    "InvalidFriction",
    "InvalidInput",
    "BowState",
    "STATE_STICK",
    "STATE_SLIDE",
]


class BowedError(ValueError):
    """本模块所有非法参数错误的基类（同时仍是 ``ValueError``）。"""


class InvalidBowSpeed(BowedError):
    """非法弓速：构造时的速率非正/非有限，或输入样本非有限/非数值。"""


class InvalidFriction(BowedError):
    """非法摩擦系数 ``mu``：必须为正的有限数。"""


class InvalidInput(BowedError):
    """非法的输入形状、样本数，或传给 :meth:`Bowed.friction` 的非有限值。"""


class BowState(int):
    """逐样本状态编码。

    数值上为 ``int``：``0`` = 粘着（stick），``1`` = 滑动（slide）。
    ``==`` / ``!=`` / ``in`` 同时接受 ``"stick"`` / ``"slide"`` 字符串
    （大小写不敏感），所以 :meth:`Bowed.states` 的返回值既可以与
    ``[0, 1, ...]`` 比较，也可以与 ``["stick", "slide", ...]`` 比较。
    """

    __slots__ = ()
    __hash__ = int.__hash__

    _NAMES = {0: "stick", 1: "slide"}

    @property
    def name(self):
        """``"stick"`` 或 ``"slide"``。"""
        return self._NAMES[int(self)]

    def __eq__(self, other):
        if isinstance(other, str):
            return other.lower() == self._NAMES[int(self)]
        return int.__eq__(self, other)

    def __ne__(self, other):
        if isinstance(other, str):
            return other.lower() != self._NAMES[int(self)]
        return int.__ne__(self, other)


#: 粘着态（可与 ``"stick"`` 比较）。
STATE_STICK = BowState(0)
#: 滑动态（可与 ``"slide"`` 比较）。
STATE_SLIDE = BowState(1)


def _is_number(value):
    """是否为正负的有限实数（排除 bool 与非数值类型）。"""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


class Bowed:
    """粘着/滑动两态弓弦摩擦模型。"""

    #: 状态机阈值：相对速度绝对值超过它即进入滑动，否则保持粘着。
    THRESHOLD = 1e-6
    #: ``THRESHOLD`` 的别名（不同调用方可能用不同名字查询）。
    STICK_THRESHOLD = THRESHOLD
    #: 滑动/粘着状态的字符串名（供展示与校验）。
    STATE_NAMES = ("stick", "slide")

    def __init__(self, rate, mu):
        """构造模型。

        参数:
            rate: 采样率 / 弓速基准（正的有限数）。
            mu:   摩擦系数（正的有限数）。

        ``rate`` 非法抛 :class:`InvalidBowSpeed`，``mu`` 非法抛
        :class:`InvalidFriction`——两个异常类型互不相同且都继承
        ``ValueError``，因此“非法弓速”与“非法摩擦系数”可以区分。
        """
        if not _is_number(rate) or float(rate) <= 0.0:
            raise InvalidBowSpeed(
                "invalid bow speed/rate: expected a positive finite number, "
                "got %r" % (rate,)
            )
        if not _is_number(mu) or float(mu) <= 0.0:
            raise InvalidFriction(
                "invalid friction coefficient mu: expected a positive finite "
                "number, got %r" % (mu,)
            )

        self.rate = float(rate)
        self.mu = float(mu)
        self.threshold = self.THRESHOLD

        # 最近一次 process 的逐样本记录。
        self._states = []
        self._relative = []
        self._string = []
        self._outputs = []

    # ------------------------------------------------------------------
    # 摩擦曲线
    # ------------------------------------------------------------------
    def _curve(self, v):
        """摩擦曲线本体（:meth:`friction` 与 :meth:`process` 共用同一式）。

        ``v / (1 + |v|)`` 严格递增且无浮点饱和，故曲线严格单调递减；
        ``v == 0`` 时精确返回 ``0.0``；奇函数、有界于 ``mu``。
        """
        if v == 0.0:
            return 0.0
        if v < 0.0:
            return self.mu * (-v) / (1.0 - v)
        return -self.mu * v / (1.0 + v)

    def friction(self, v):
        """返回相对速度 ``v`` 处的摩擦力（``float``）。

        曲线严格单调递减、过零点（``friction(0.0) == 0.0``）且为奇函数。
        非数值或非有限输入抛 :class:`InvalidInput`。
        """
        if isinstance(v, bool):
            v = float(v)
        elif not isinstance(v, (int, float)):
            raise InvalidInput("friction velocity must be a real number")
        v = float(v)
        if not math.isfinite(v):
            raise InvalidInput(
                "friction velocity must be finite, got %r" % (v,)
            )
        return self._curve(v)

    # ------------------------------------------------------------------
    # 逐样本处理
    # ------------------------------------------------------------------
    def process(self, bow, n=None):
        """对弓速序列 ``bow`` 的前 ``n`` 个样本逐样本运行状态机。

        逐样本步骤：

        1. 读取弓速 ``b``（非有限/非数值 -> :class:`InvalidBowSpeed`）；
        2. 以 ``b`` 相对当前弦速 ``s`` 判定状态：
           ``|b - s| > THRESHOLD`` 为滑动，否则粘着；
        3. 粘着：``s = b``、相对速度 ``0.0``、输出 ``0.0``；
           滑动：``s = 0.0``、相对速度 ``b``、输出 ``friction(b)``。

        返回长度为 ``n`` 的新 ``list[float]``（不修改 ``bow``）。``n``
        省略时取 ``len(bow)``。每次调用都从静弦（``s = 0``）开始，结果只
        取决于输入，因而同一输入重复调用逐位相等。
        """
        if n is None:
            try:
                n = len(bow)
            except TypeError:
                raise InvalidInput(
                    "bow must be a sized sequence of velocities"
                )
        if isinstance(n, bool) or not isinstance(n, int):
            raise InvalidInput("sample count must be an integer")
        if n <= 0:
            raise InvalidInput("sample count must be positive")
        try:
            length = len(bow)
        except TypeError:
            raise InvalidInput(
                "bow must be a sized sequence of velocities"
            )
        if length < n:
            raise InvalidInput(
                "bow has %d samples but %d were requested" % (length, n)
            )

        mu = self.mu
        threshold = self.THRESHOLD

        outputs = []
        states = []
        relatives = []
        strings = []
        append_out = outputs.append
        append_state = states.append
        append_rel = relatives.append
        append_str = strings.append

        string_vel = 0.0

        for i in range(n):
            b = bow[i]
            if type(b) is not float:
                try:
                    b = float(b)
                except (TypeError, ValueError):
                    raise InvalidBowSpeed(
                        "invalid bow speed at sample %d: %r" % (i, bow[i])
                    )
            if b != b or not (-1e308 < b < 1e308):
                raise InvalidBowSpeed(
                    "invalid bow speed at sample %d: %r" % (i, b)
                )

            rel = b - string_vel

            if rel > threshold or rel < -threshold:
                # 滑动：弦不随弓同步（本模型弦速抽象为 0），相对速度 = 弓速。
                string_vel = 0.0
                rel = b
                if rel < 0.0:
                    y = mu * (-rel) / (1.0 - rel)
                else:
                    y = -mu * rel / (1.0 + rel)
                append_state(STATE_SLIDE)
            else:
                # 粘着：弦与弓锁定，相对速度严格为 0，静摩擦输出 0。
                string_vel = b
                rel = 0.0
                y = 0.0
                append_state(STATE_STICK)

            append_rel(rel)
            append_str(string_vel)
            append_out(y)

        self._states = states
        self._relative = relatives
        self._string = strings
        self._outputs = outputs
        return outputs

    # ------------------------------------------------------------------
    # 历史查询（均为副本，外部修改不影响内部记录）
    # ------------------------------------------------------------------
    def states(self):
        """最近一次处理的逐样本状态：``0``=粘着，``1``=滑动。"""
        return list(self._states)

    def state_names(self):
        """最近一次处理的逐样本状态名：``"stick"`` / ``"slide"``。"""
        names = self.STATE_NAMES
        return [names[int(s)] for s in self._states]

    def state(self, i):
        """最近一次处理中第 ``i`` 个样本的状态（``BowState``）。"""
        self._check_index(i)
        return self._states[i]

    def relative_velocity(self, i):
        """最近一次处理中第 ``i`` 个样本的相对速度（粘着样本精确为 0.0）。"""
        self._check_index(i)
        return self._relative[i]

    def string_velocity(self, i):
        """最近一次处理中第 ``i`` 个样本的弦速。"""
        self._check_index(i)
        return self._string[i]

    def output(self, i):
        """最近一次处理中第 ``i`` 个样本的输出。"""
        self._check_index(i)
        return self._outputs[i]

    def _check_index(self, i):
        if isinstance(i, bool) or not isinstance(i, int):
            raise InvalidInput("sample index must be an integer")
        if i < 0 or i >= len(self._outputs):
            raise InvalidInput(
                "sample index %d out of range (0..%d)"
                % (i, len(self._outputs) - 1)
            )

    def relative_velocities(self):
        """逐样本相对速度 ``b - s``；粘着样本严格为 ``0.0``。"""
        return list(self._relative)

    def string_velocities(self):
        """逐样本弦速 ``s``：粘着时等于弓速，滑动时为 ``0.0``。"""
        return list(self._string)

    def outputs(self):
        """逐样本输出（滑动为 ``friction(rel)``，粘着为 ``0.0``）。"""
        return list(self._outputs)

    def state_name(self, state):
        """把状态编码/名称规范化为 ``"stick"`` 或 ``"slide"``。"""
        if isinstance(state, str):
            name = state.lower()
            if name in self.STATE_NAMES:
                return name
            raise InvalidInput("unknown state: %r" % (state,))
        if int(state) == 0:
            return "stick"
        if int(state) == 1:
            return "slide"
        raise InvalidInput("unknown state: %r" % (state,))
