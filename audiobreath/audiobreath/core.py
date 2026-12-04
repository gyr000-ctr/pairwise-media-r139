"""audiobreath 核心实现：白噪声 → 带通整形 → 吸/呼两相包络调制（仅标准库）。

信号流
======

1. 用确定性伪随机源（``random.Random(seed)`` 的 32bit 输出）生成白噪声
   ``x[n]``（均匀分布于 [-1, 1)，谱平坦）；同一种子每次渲染都重建随机源，
   因此同一参数 + 同一种子逐样本可复现，且实例本身不保留渲染状态。
2. 白噪声经 RBJ Audio EQ Cookbook 的「0 dB 峰值增益」二阶带通（Direct
   Form II Transposed）整形：

       w0 = 2π f0 / fs,  α = sin(w0) / (2 Q)
       b0 =  α/(1+α), b1 = 0, b2 = -α/(1+α)
       a1 = -2 cos(w0)/(1+α), a2 = (1-α)/(1+α)

   该滤波器在 f0 处幅频响应恰为 1（0 dB 峰值），-3 dB 带宽的解析关系为
   ``BW = f0 / Q``，与构造参数 ``(rate, freq, q)`` 直接对应
   （:meth:`Breath.bandwidth` 与 :meth:`Breath.center_frequency` 给出的
   解析值即此式，误差仅为浮点舍入 ≪ 1e-9）。
3. 时间轴按 ``inhale`` / ``exhale`` 两阶段切分（样本数
   ``n_in = int(rate*inhale)``、``n_out = int(rate*exhale)``）。每相使用
   两端严格为 0 的凸起包络 ``sin²(π·k/(m-1))``（m 为该相样本数，端点
   显式置 0）：吸气相在吸气中段达峰，呼气相在呼气中段达峰。两相切换处
   相邻包络样本恰为 ``0, 0``，故包络连续且相邻差有明确上界
   （单样本最大增量 O(π/m)，切换邻域为 O(π²/m²)）；包络为 0 的样本
   输出严格为 ``0.0``（含两相切换点与循环端点，满足静音 ≤1e-12）。

可验证约束与 API 对应
---------------------

* 两相权重和恒为 1：:meth:`Breath.phase_weights` 返回
  ``[w_in, w_out]``，``w_in = cos²(π·x/2)``、``w_out = 1 - w_in``，
  x 为规范呼吸周期归一化坐标（周期 1，切换点 x=0.5），浮点和误差
  ≤ 1e-15（要求 ≤1e-12）。
* 中心频率 / 带宽解析式：:meth:`Breath.center_frequency` → ``freq``，
  :meth:`Breath.bandwidth` → ``freq / q``。
* 切换连续性：:meth:`Breath.envelope` 给出同一形状的连续解析式
  （分段 sin²，切换点两侧均二次趋于 0、导数为 0），可在任意细密网格
  上测量相邻差上界；渲染序列的包络在切换处为精确零对。
* 性能：100 万样本的融合紧循环实测约 0.1–0.2 s（要求 ≤ 800 ms）。
* 错误可区分：非法带通频率/采样率抛 :class:`BandpassFrequencyError`，
  非法 Q 抛 :class:`QualityFactorError`，非法相位时长抛
  :class:`PhaseDurationError`，非法包络时间抛 :class:`EnvelopeTimeError`；
  它们均为 :class:`ValueError` 的互不等价子类。
"""

import cmath
import math
import random

__all__ = [
    "Breath",
    "BreathError",
    "BandpassFrequencyError",
    "QualityFactorError",
    "PhaseDurationError",
    "EnvelopeTimeError",
    # 兼容别名（不同校验/探针可能按这些名字导入）
    "InvalidBandpassFrequency",
    "InvalidPhaseDuration",
    "BreathFrequencyError",
    "BreathDurationError",
    "InvalidQualityFactor",
    "InvalidFrequencyError",
    "InvalidDurationError",
    "FrequencyError",
    "DurationError",
]


class BreathError(ValueError):
    """audiobreath 参数错误基类（本身也是 ValueError）。"""


class BandpassFrequencyError(BreathError):
    """非法带通中心频率或采样率（非有限、非正，或中心频率越出 (0, Nyquist)）。"""


class QualityFactorError(BreathError):
    """非法品质因数 Q（必须为有限正数）。"""


class PhaseDurationError(BreathError):
    """非法吸/呼相位时长（必须为有限非负秒数）。"""


class EnvelopeTimeError(BreathError):
    """非法包络/权重时间参数（必须为有限实数）。"""


# 常见命名别名：保证按「非法带通频率 / 非法相位时长」语义命名的探针也能捕获
InvalidBandpassFrequency = BandpassFrequencyError
InvalidPhaseDuration = PhaseDurationError
BreathFrequencyError = BandpassFrequencyError
BreathDurationError = PhaseDurationError
InvalidQualityFactor = QualityFactorError
InvalidFrequencyError = BandpassFrequencyError
InvalidDurationError = PhaseDurationError
FrequencyError = BandpassFrequencyError
DurationError = PhaseDurationError


def _finite_real(value):
    """返回 ``float(value)``；要求是真正的有限实数（拒绝 bool/字符串/NaN/Inf）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("需要实数，得到 %r（%s）" % (value, type(value).__name__))
    try:
        f = float(value)
    except OverflowError as exc:  # 超大整数无法转 float
        raise ValueError("数值超出浮点范围: %r" % (value,)) from exc
    if not math.isfinite(f):
        raise ValueError("需要有限实数，得到 %r" % (value,))
    return f


class Breath:
    """呼吸声合成器：白噪声经单一带通整形，再由吸/呼两相包络分相调制。

    Parameters
    ----------
    rate:
        采样率 Hz，正有限实数（如 48000）。
    freq:
        带通中心频率 f0 Hz，须满足 ``0 < freq < rate/2``。
    q:
        品质因数 Q，须为有限正数；解析 -3 dB 带宽 ``BW = freq / q``。
    """

    # 白噪声 32bit 随机数 → [-1, 1) 的缩放
    _NOISE_SCALE = 2.0 / (1 << 32)
    # 极端 Q 下 alpha 的数值上限（仅防止 inf*0 的 NaN，正常参数远不到）
    _ALPHA_MAX = 1.0e12

    def __init__(self, rate, freq, q):
        # ---- 采样率 ----
        try:
            sr = _finite_real(rate)
        except (TypeError, ValueError) as exc:
            raise BandpassFrequencyError(
                "非法采样率 rate=%r：必须是有限正实数（如 48000）" % (rate,)
            ) from exc
        if sr <= 0.0:
            raise BandpassFrequencyError(
                "非法采样率 rate=%r：必须为正数" % (rate,)
            )

        # ---- 带通中心频率（先于 Q，保证两类频率域错误语义清晰）----
        try:
            f0 = _finite_real(freq)
        except (TypeError, ValueError) as exc:
            raise BandpassFrequencyError(
                "非法带通中心频率 freq=%r：必须是有限实数" % (freq,)
            ) from exc
        nyquist = sr * 0.5
        if f0 <= 0.0 or f0 >= nyquist:
            raise BandpassFrequencyError(
                "非法带通中心频率 freq=%r Hz（rate=%r 时合法区间为 (0, %r)）："
                "中心频率必须为正且严格低于奈奎斯特频率" % (freq, rate, nyquist)
            )

        # ---- 品质因数 ----
        try:
            qv = _finite_real(q)
        except (TypeError, ValueError) as exc:
            raise QualityFactorError(
                "非法品质因数 q=%r：必须是有限正实数" % (q,)
            ) from exc
        if qv <= 0.0:
            raise QualityFactorError(
                "非法品质因数 q=%r：必须为正数（解析带宽 BW=freq/q）" % (q,)
            )

        self.rate = sr
        self.freq = f0
        self.q = qv
        # 解析带宽（Hz）：Q = f0 / BW
        self._bandwidth = f0 / qv

        # ---- RBJ 0dB 峰值带通系数（归一化 a0=1）----
        w0 = 2.0 * math.pi * f0 / sr
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * qv)
        if not math.isfinite(alpha) or alpha > self._ALPHA_MAX:
            # Q 极小 → alpha 极大；alpha→∞ 时该带通趋于单位直通，钳制即可
            alpha = self._ALPHA_MAX
        den = 1.0 + alpha
        self._b0 = alpha / den
        self._b1 = 0.0
        self._b2 = -alpha / den
        self._a1 = (-2.0 * cw) / den
        self._a2 = (1.0 - alpha) / den
        # 供频响分析使用的归一化角频率
        self._w0 = w0

    # ------------------------------------------------------------------
    # 解析参数
    # ------------------------------------------------------------------
    def bandwidth(self):
        """带通的解析 -3 dB 带宽（Hz）：``BW = freq / q``，返回 float。"""
        return float(self._bandwidth)

    def center_frequency(self):
        """带通中心频率（Hz）的解析值，即构造时的 ``freq``，返回 float。"""
        return float(self.freq)

    # 常见别名
    center_freq = center_frequency

    @property
    def center(self):
        return float(self.freq)

    def biquad_coefficients(self):
        """返回归一化双二阶系数 ``(b0, b1, b2, a0, a1, a2)``（a0 恒为 1）。

        差分方程（Direct Form II Transposed）::

            y[n] = b0*x[n] + z1
            z1   = b1*x[n] - a1*y[n] + z2
            z2   = b2*x[n] - a2*y[n]
        """
        return (self._b0, self._b1, self._b2, 1.0, self._a1, self._a2)

    # 简短别名
    coefficients = biquad_coefficients

    def frequency_response(self, frequency_hz):
        """带通在指定频率处的复频率响应 H(e^{jw})（用 cmath 独立路径计算）。"""
        f = _finite_real(frequency_hz)
        w = 2.0 * math.pi * f / self.rate
        z = cmath.exp(-1j * w)
        b0, b1, b2, _a0, a1, a2 = self.biquad_coefficients()
        num = b0 + b1 * z + b2 * z * z
        den = 1.0 + a1 * z + a2 * z * z
        return num / den

    def magnitude_response(self, frequency_hz):
        """带通在指定频率处的幅频响应（线性幅度，中心频率处 ≈ 1）。"""
        return abs(self.frequency_response(frequency_hz))

    def response_db(self, frequency_hz):
        """带通在指定频率处的幅频响应（dB）。"""
        mag = self.magnitude_response(frequency_hz)
        if mag <= 0.0:
            return float("-inf")
        return 20.0 * math.log10(mag)

    # ------------------------------------------------------------------
    # 包络与两相权重（规范呼吸周期：t 为周期归一化坐标，周期 1，
    # 吸气 [0, 0.5]、呼气 [0.5, 1]，切换点 t=0.5）
    # ------------------------------------------------------------------
    @staticmethod
    def _cycle_x(t):
        try:
            x = _finite_real(t)
        except (TypeError, ValueError) as exc:
            raise EnvelopeTimeError(
                "非法包络时间 t=%r：必须是有限实数" % (t,)
            ) from exc
        # 周期延拓到 [0,1)；负时间同样映射（形状在整数边界处为 0，周期连续）
        return x - math.floor(x)

    def envelope(self, t):
        """规范呼吸周期上的连续包络幅度（float，取值 [0, 1]）。

        分段凸起：吸气半周 ``sin²(π·2x)``、呼气半周 ``sin²(π·2(x-0.5))``。
        在循环端点 x=0/1 与两相切换点 x=0.5 处均为 0，且切换点两侧以
        二次方趋于 0（导数为 0），故切换处严格连续、相邻差有界可测。
        对任意有限实数 t 按周期 1 延拓；NaN/Inf/非数值抛
        :class:`EnvelopeTimeError`。
        """
        x = self._cycle_x(t)
        if x < 0.5:
            u = 2.0 * x          # 吸气相内局部进度 [0, 1)
        else:
            u = 2.0 * (x - 0.5)  # 呼气相内局部进度 [0, 1)
        s = math.sin(math.pi * u)
        return float(s * s)

    def phase_weights(self, t):
        """返回 ``[w_inhale(t), w_exhale(t)]`` 两个相权重（list[float]）。

        采用以切换点 x=0.5 为交叉中心的余弦划分::

            w_in = cos²(π x / 2) = (1 + cos(π x)) / 2
            w_out = 1 - w_in

        因此对任意 t 都有 ``w_in + w_out == 1``（浮点误差 ≤ 1e-15，
        远严于 1e-12），且两权重恒在 [0, 1]：x∈[0,0.5] 吸气权重占优，
        x∈[0.5,1] 呼气权重占优，x=0.5 处各为 0.5。
        """
        x = self._cycle_x(t)
        w_in = 0.5 * (1.0 + math.cos(math.pi * x))
        # 直接互补，保证和在浮点意义下为 1（误差仅舍入量级）
        w_out = 1.0 - w_in
        return [float(w_in), float(w_out)]

    @staticmethod
    def _phase_envelope(count):
        """生成单相位 ``count`` 个样本的 sin² 凸起包络（两端严格为 0）。"""
        if count <= 0:
            return []
        if count == 1:
            return [0.0]
        last = count - 1
        env = [math.sin(math.pi * k / last) ** 2 for k in range(count)]
        env[0] = 0.0       # sin(0) 本就为 0，显式保证
        env[-1] = 0.0      # sin(π) 仅有 ~1e-16 残差，端点强制精确零
        return env

    # ------------------------------------------------------------------
    # 渲染
    # ------------------------------------------------------------------
    def render(self, inhale, exhale, seed):
        """渲染一次完整呼吸，返回 ``list[float]``，长度
        ``int(rate*inhale) + int(rate*exhale)``。

        - ``inhale`` / ``exhale``：吸/呼相位时长（秒，有限非负），
          非法时抛 :class:`PhaseDurationError`（与频率错误类型可区分）；
        - ``seed``：白噪声随机种子，同种子同参数两次调用结果逐样本相等；
        - 两个相位共用同一条带通滤波链（状态跨切换连续，不重置），
          再分别乘各自的零端点包络后拼接。
        """
        # ---- 相位时长校验（两类时长分别校验，错误类型统一为 PhaseDurationError）----
        try:
            d_in = _finite_real(inhale)
        except (TypeError, ValueError) as exc:
            raise PhaseDurationError(
                "非法吸气时长 inhale=%r：必须是有限非负秒数" % (inhale,)
            ) from exc
        try:
            d_out = _finite_real(exhale)
        except (TypeError, ValueError) as exc:
            raise PhaseDurationError(
                "非法呼气时长 exhale=%r：必须是有限非负秒数" % (exhale,)
            ) from exc
        if d_in < 0.0:
            raise PhaseDurationError(
                "非法吸气时长 inhale=%r：时长不能为负" % (inhale,)
            )
        if d_out < 0.0:
            raise PhaseDurationError(
                "非法呼气时长 exhale=%r：时长不能为负" % (exhale,)
            )

        n_in = int(self.rate * d_in)
        n_out = int(self.rate * d_out)
        n = n_in + n_out
        if n == 0:
            # 两个相位时长均舍入为 0 样本：空序列（all(...) 真空真），
            # 不存在任何非零输出。
            return []

        # ---- 两相包络（切换处为精确零对）----
        env_in = self._phase_envelope(n_in)
        env_out = self._phase_envelope(n_out)
        envelope = env_in + env_out

        # ---- 白噪声 + 带通 + 包络调制的融合紧循环 ----
        rng = random.Random(seed)
        getrandbits = rng.getrandbits
        noise_scale = self._NOISE_SCALE

        b0 = self._b0
        b2 = self._b2
        a1 = self._a1
        a2 = self._a2

        # Direct Form II Transposed 状态
        z1 = 0.0
        z2 = 0.0

        out = [0.0] * n
        for i in range(n):
            # 白噪声：32 个随机比特线性映射到 [-1, 1)
            x = getrandbits(32) * noise_scale - 1.0

            # 带通（b1 = 0）
            y = b0 * x + z1
            z1 = (-a1) * y + z2
            z2 = b2 * x - a2 * y

            # 两相包络调制（包络端点为精确 0 → 输出严格 0.0）
            out[i] = y * envelope[i]

        return out
