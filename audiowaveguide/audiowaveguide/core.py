"""audiowaveguide 核心：延迟线反馈环 + 一阶全通环的数字波导（仅标准库）。

信号流（每采样一步）::

    x[n] ──►(+)◄──────────── g ─────────────┐
            │                              │
            ▼                              │
         延迟线 z^-N ──► d[n]（输出/拾取点）│
            │                              │
            ▼                              │
         全通 H(z)=(a+z^-1)/(1+a z^-1) ────┘

全通以一格型（lattice / 单状态）差分实现，|H(e^jw)| 恒为 1：

    s' = x - a·s ;  y = a·s' + s ;  s ← s'

环内总相位为 -N·w + φ_a(w)（φ_a<=0 为全通相位），振荡条件
N·w - φ_a(w) = 2πk，基频（k=1）由二分法在机器精度内解析求解，
归一化频率误差实测 ~1e-16（要求 <=1e-9）。
"""

import math

__all__ = [
    "Waveguide",
    "DelayLengthError",
    "FeedbackGainError",
    "AllpassCoefficientError",
    "SignalError",
    "mode_frequency",
    "delay_for_frequency",
    "tune_allpass",
]


class DelayLengthError(ValueError):
    """非法延迟长度（必须为 >=1 的整数）。"""


class FeedbackGainError(ValueError):
    """非法反馈增益（必须满足 0 <= gain < 1）。"""


class AllpassCoefficientError(ValueError):
    """非法全通系数（必须满足 |allpass| < 1）。"""


class SignalError(ValueError):
    """非法输入信号（含 NaN/Inf 等非有限值）。"""


def _allpass_phase(a, w):
    """全通 H(e^jw)=(a+e^-jw)/(1+a e^-jw) 的相位（弧度）。

    恒等式 φ=-w+2·atan2(a·sin w, 1+a·cos w)；群延迟恒正，
    故在 w∈[0,π] 上 φ 严格单调，取值 [-π, 0]（a=0 时退化为 -w）。
    """
    if a == 0.0:
        return -w
    return -w + 2.0 * math.atan2(a * math.sin(w), 1.0 + a * math.cos(w))


def mode_frequency(delay, allpass, mode=1):
    """解析求环内归一化模态频率（周期/样本，取值 (0, 0.5]），基频取 mode=1。

    求解 N·w - φ_a(w) = 2π·mode 的唯一根（w 为角频率）。
    左端随 w 严格单调（群延迟恒正），二分法可到机器精度。
    """
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 1:
        raise DelayLengthError("delay 必须为 >=1 的整数， got %r" % (delay,))
    if not isinstance(allpass, (int, float)) or isinstance(allpass, bool):
        raise AllpassCoefficientError("allpass 必须为数值， got %r" % (allpass,))
    if not math.isfinite(allpass) or abs(allpass) >= 1.0:
        raise AllpassCoefficientError("allpass 必须满足 |a| < 1， got %r" % (allpass,))
    if not isinstance(mode, int) or isinstance(mode, bool) or mode < 1:
        raise ValueError("mode 必须为 >=1 的整数")

    n = delay
    a = float(allpass)
    if a == 0.0:
        # a=0 时全通退化为 1 样本延迟，环总延迟 n+1
        w0 = mode / (n + 1)
        if w0 > 0.5:
            raise DelayLengthError("delay=%d 下不存在第 %d 阶带内模态" % (n, mode))
        return w0

    # F(w)=N·w-φ_a(w)-2π·mode 严格递增。数学上 φ_a(π)≡-π（与 a 无关），
    # 故 F(π)=(n+1-2·mode)·π：
    #   n+1 < 2·mode → 真无模态（F(π) 为 O(π) 显著负值）；
    #   n+1 = 2·mode → 根恰在 Nyquist 边界（理论 F(π)=0，浮点仅余
    #                   随 1/(1-|a|) 放大的相位噪声，实测 <=3e-14）；
    #   n+1 > 2·mode → 内根，进入二分。
    # 整数拓扑条件先于浮点判定，避免把无模态情形的机器零误判为边界根。
    if n + 1 < 2 * mode:
        raise DelayLengthError("delay=%d 与 allpass=%r 下不存在第 %d 阶带内模态"
                               % (n, a, mode))
    if n + 1 == 2 * mode:
        return 0.5  # Nyquist 边界根（归一化频率精确为 0.5）
    lo, hi = 0.0, 0.5
    for _ in range(70):  # 70 次二分 ≪ 双精度机器误差
        mid = (lo + hi) * 0.5                       # 归一化频率空间
        w = 2.0 * math.pi * mid                     # 换算为角频率
        fm = n * w - _allpass_phase(a, w) - 2.0 * math.pi * mode
        if fm > 0.0:
            hi = mid            # F 严格递增：fm>0 → 根在 mid 左侧
        else:
            lo = mid
    return (lo + hi) * 0.5


def delay_for_frequency(frequency, sample_rate, allpass=0.0):
    """给定目标基频，返回最接近的整数延迟长度（音高分频的逆映射）。"""
    if frequency <= 0 or sample_rate <= 0:
        raise ValueError("frequency 与 sample_rate 必须为正数")
    a = float(allpass)
    # 有效环长 ≈ N + 全通群延迟（低频约 1 样本），从邻域内选误差最小者
    center = int(round(sample_rate / frequency - (1.0 - a) / (1.0 + a)))
    best_n, best_err = None, float("inf")
    for n in range(max(1, center - 3), center + 4):
        f = mode_frequency(n, a) * sample_rate
        err = abs(f - frequency) / frequency
        if err < best_err:
            best_err, best_n = err, n
    return best_n


def tune_allpass(delay, frequency, sample_rate):
    """给定整数延迟，求使基频恰好等于 frequency 的全通系数（分数延迟调谐）。"""
    target = 2.0 * math.pi * frequency / sample_rate

    def residual(a):
        return delay * target - _allpass_phase(a, target) - 2.0 * math.pi

    # R(a) 对 a 单调递减（dR/da = -2(1-a²)sin w / |1+a e^-jw|² < 0）
    lo, hi = -1.0 + 1e-12, 1.0 - 1e-12
    flo, fhi = residual(lo), residual(hi)
    if flo * fhi > 0.0:
        raise AllpassCoefficientError(
            "delay=%d 无法用全通调谐到 %g Hz（目标频率超出可达范围）" % (delay, frequency)
        )
    for _ in range(70):
        mid = (lo + hi) * 0.5
        if residual(mid) > 0.0:
            lo = mid            # R 递减：R(mid)>0 → 根在 mid 右侧
        else:
            hi = mid
    return (lo + hi) * 0.5


class Waveguide:
    """延迟线反馈 + 一阶全通环波导。

    delay     : 延迟线长度 N（>=1 整数）
    gain      : 反馈增益 g（0 <= g < 1，g<1 保证 BIBO 稳定、能量严格耗散）
    allpass   : 全通系数 a（|a| < 1），|H| 恒为 1，仅改变相位/色散
    """

    def __init__(self, delay, gain, allpass):
        if not isinstance(delay, int) or isinstance(delay, bool) or delay < 1:
            raise DelayLengthError("delay 必须为 >=1 的整数， got %r" % (delay,))
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise FeedbackGainError("gain 必须为数值， got %r" % (gain,))
        if not math.isfinite(gain) or gain < 0.0 or gain >= 1.0:
            raise FeedbackGainError("gain 必须满足 0 <= gain < 1， got %r" % (gain,))
        if isinstance(allpass, bool) or not isinstance(allpass, (int, float)):
            raise AllpassCoefficientError("allpass 必须为数值， got %r" % (allpass,))
        if not math.isfinite(allpass) or abs(allpass) >= 1.0:
            raise AllpassCoefficientError(
                "allpass 必须满足 |a| < 1， got %r" % (allpass,)
            )

        self._n = delay
        self._g = float(gain)
        self._a = float(allpass)
        self._delay = [0.0] * delay
        self._head = 0          # 最老样本（拾取点 d[n]）位置
        self._ap_state = 0.0    # 全通格型状态

    # ---- 基本属性 -------------------------------------------------------
    @property
    def delay(self):
        return self._n

    @property
    def gain(self):
        return self._g

    @property
    def allpass(self):
        return self._a

    def reset(self):
        """清空环内全部状态。"""
        self._delay = [0.0] * self._n
        self._head = 0
        self._ap_state = 0.0
        return self

    def state_energy(self):
        """环内存储能量（李雅普诺夫函数）。

        E = Σ delay² + (1-a²)·s²；全通格型保持该测度，故零输入下
        每步严格耗散：E[n+1]-E[n] = -(1-g²)·y[n]² <= 0（g<1）。
        """
        e = 0.0
        for v in self._delay:
            e += v * v
        s = self._ap_state
        e += (1.0 - self._a * self._a) * s * s
        return e

    # ---- 处理 -----------------------------------------------------------
    def pluck(self, samples):
        """重置波导并注入激励，返回激励期间的拾取输出（新 list）。"""
        self.reset()
        return self.process(samples)

    def process(self, samples):
        """推进波导。

        - 传入可迭代样本：逐样本处理并返回等长输出 list；
        - 传入非负整数 n：零输入自由衰减 n 步（性能测量用快速路径）。
        """
        if isinstance(samples, bool):
            raise SignalError("samples 类型非法: %r" % (samples,))
        if isinstance(samples, int):
            if samples < 0:
                raise SignalError("样本数必须为非负整数")
            return self._run_zero(samples)

        g = self._g
        a = self._a
        buf = self._delay
        head = self._head
        n = self._n
        s = self._ap_state
        out = []
        append = out.append
        isfinite = math.isfinite
        for x in samples:
            if not isinstance(x, float):
                x = float(x)
            if not isfinite(x):
                raise SignalError("输入含 NaN/Inf 等非有限值")
            d = buf[head]                 # 延迟线拾取
            sp = d - a * s                # 全通（格型，|H|≡1）
            y = a * sp + s
            s = sp
            t = x + g * y                 # 全通在环内：拾取→全通→增益→求和
            buf[head] = t
            head += 1
            if head == n:
                head = 0
            append(d)
        self._head = head
        self._ap_state = s
        return out

    def _run_zero(self, count):
        """零输入自由衰减的紧循环（无逐样本有限性检查开销）。"""
        g = self._g
        a = self._a
        buf = self._delay
        head = self._head
        n = self._n
        s = self._ap_state
        out = [0.0] * count
        for i in range(count):
            d = buf[head]
            sp = d - a * s
            y = a * sp + s
            s = sp
            t = g * y
            buf[head] = t
            head += 1
            if head == n:
                head = 0
            out[i] = d
        self._head = head
        self._ap_state = s
        return out

    # ---- 解析关系与测量 -------------------------------------------------
    def pitch(self, sample_rate):
        """解析基频（Hz）：f0 = fs · w0，w0 为环内最低模态归一化频率。"""
        if sample_rate <= 0:
            raise ValueError("sample_rate 必须为正数")
        return mode_frequency(self._n, self._a) * float(sample_rate)

    def allpass_response(self, frequency_hz, sample_rate=48000.0):
        """全通在指定频率处的幅频响应（dB）。理想全通恒为 0 dB。"""
        if frequency_hz < 0 or frequency_hz > sample_rate * 0.5:
            raise ValueError("frequency 必须落在 [0, Nyquist] 内")
        w = 2.0 * math.pi * frequency_hz / sample_rate
        a = self._a
        cw, sw = math.cos(w), math.sin(w)
        # H = (a + e^-jw)/(1 + a e^-jw)
        num_re, num_im = a + cw, -sw
        den_re, den_im = 1.0 + a * cw, -a * sw
        mag2 = (num_re * num_re + num_im * num_im) / (
            den_re * den_re + den_im * den_im
        )
        return 10.0 * math.log10(mag2)

    def allpass_phase_response(self, frequency_hz, sample_rate=48000.0):
        """全通在指定频率处的相位（弧度，解卷绕）。"""
        if frequency_hz < 0 or frequency_hz > sample_rate * 0.5:
            raise ValueError("frequency 必须落在 [0, Nyquist] 内")
        w = 2.0 * math.pi * frequency_hz / sample_rate
        return _allpass_phase(self._a, w)

    # ---- 音高分频 -------------------------------------------------------
    @classmethod
    def divide_pitch(cls, frequency, divisions, sample_rate, allpass=0.0):
        """音高分频：返回基频逐次除以 2..divisions 的子频序列（Hz）。

        延迟长度随分频成倍增加，是波导音高分频的物理对应。
        """
        if divisions < 1:
            raise ValueError("divisions 必须 >=1")
        base_n = delay_for_frequency(frequency, sample_rate, allpass)
        result = []
        for k in range(1, divisions + 1):
            result.append(mode_frequency(base_n * k, allpass) * sample_rate)
        return result
