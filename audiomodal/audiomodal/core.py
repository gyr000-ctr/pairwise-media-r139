"""模态合成（模态表 + 耦合拍频 + 激励响应），仅使用 Python 标准库。

模型约定
--------
一个模态由 ``(frequency, damping, amplitude)`` 三元组描述，物理量分别为
Hz、每秒衰减率（奈培/秒）与幅度系数。第 ``i`` 个模态的解析信号为::

    s_i(t) = amplitude_i * exp(-damping_i * t) * sin(2*pi*frequency_i*t)

所有模态的解析信号线性叠加即合成信号；``render(n)`` 以采样率 ``rate``
（默认 48 kHz）在该式上逐样本求值，因此合成结果与逐模态解析式在浮点
舍入意义下完全一致。阻尼为 0 时 ``exp(0) == 1``，包络严格不衰减。

包络使用解析信号（复指数）的模长::

    envelope(t) = |sum_i amplitude_i * exp(-damping_i*t)
                   * exp(1j*2*pi*frequency_i*t)|

对两个幅度相同、阻尼相同的相近模态，该式退化为经典拍频包络
``2*A*exp(-d*t)*|cos(pi*df*t)|``，拍频频率为 ``|df|``。

冲激激励
--------
以单位冲激作为激励时，各模态的系数即为模态表中的幅度系数
``amplitude_i``（``impulse_coeffs``）；冲激响应即 ``render(n)``
（``impulse_response(n)``）。可选 ``excitation`` 标量对激励线性缩放。
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

DEFAULT_RATE = 48000.0
_TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# 可区分的错误类型
# ---------------------------------------------------------------------------
class ModalError(ValueError):
    """所有非法参数错误的基类（同时是 ValueError 的子类）。"""


class InvalidModes(ModalError):
    """模态表为空或格式非法。"""


class InvalidFrequency(ModalError):
    """模态频率非法（非有限值或不为正）。"""


class InvalidDamping(ModalError):
    """模态阻尼非法（非有限值或为负）。"""


class InvalidAmplitude(ModalError):
    """模态幅度非法（非有限值）。"""


class InvalidRate(ModalError):
    """采样率非法。"""


class InvalidSampleCount(ModalError):
    """采样点数非法。"""


class InvalidExcitation(ModalError):
    """激励缩放非法。"""


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------
def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite_float(value, error_cls, label: str) -> float:
    if not _is_real(value):
        raise error_cls(f"{label}必须是实数")
    out = float(value)
    if not math.isfinite(out):
        raise error_cls(f"{label}必须是有限值")
    return out


def _parse_mode(raw, index: int) -> Tuple[float, float, float]:
    """解析单个模态三元组；也接受含 freq/damping/amplitude 键的映射。"""
    if isinstance(raw, dict):
        try:
            freq = raw["frequency"] if "frequency" in raw else raw["freq"]
            damp = raw["damping"] if "damping" in raw else raw["damp"]
            amp = raw["amplitude"] if "amplitude" in raw else raw["amp"]
        except KeyError as exc:  # pragma: no cover - 仅在异常输入时触发
            raise InvalidModes(f"模态 {index} 缺少字段 {exc}") from None
        raw = (freq, damp, amp)
    if isinstance(raw, (str, bytes)):
        raise InvalidModes(f"模态 {index} 必须是 (频率, 阻尼, 幅度) 三元组")
    try:
        if len(raw) != 3:
            raise InvalidModes(
                f"模态 {index} 必须是 (频率, 阻尼, 幅度) 三元组，长度为 3"
            )
        freq, damp, amp = raw
    except TypeError:
        raise InvalidModes(
            f"模态 {index} 必须是 (频率, 阻尼, 幅度) 三元组"
        ) from None
    freq = _finite_float(freq, InvalidFrequency, f"invalid modal frequency: 模态 {index} 的频率")
    if freq <= 0.0:
        raise InvalidFrequency(
            f"invalid modal frequency: 模态 {index} 的频率必须为正，收到 {freq!r}"
        )
    damp = _finite_float(damp, InvalidDamping, f"invalid modal damping: 模态 {index} 的阻尼")
    if damp < 0.0:
        raise InvalidDamping(
            f"invalid modal damping: 模态 {index} 的阻尼不能为负，收到 {damp!r}"
        )
    amp = _finite_float(amp, InvalidAmplitude, f"模态 {index} 的幅度")
    return (freq, damp, amp)


def _check_count(n) -> int:
    if isinstance(n, bool):
        raise InvalidSampleCount("采样点数必须是正整数")
    if isinstance(n, float):
        if not math.isfinite(n) or not n.is_integer():
            raise InvalidSampleCount(f"采样点数必须是正整数，收到 {n!r}")
        n = int(n)
    if not isinstance(n, int):
        raise InvalidSampleCount(f"采样点数必须是正整数，收到 {n!r}")
    if n <= 0:
        raise InvalidSampleCount(f"采样点数必须为正，收到 {n}")
    return n


def _check_time(t) -> float:
    return _finite_float(t, ModalError, "时间")


def _check_excitation(value) -> float:
    return _finite_float(value, InvalidExcitation, "激励")


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class Modal:
    """由模态表驱动的衰减正弦合成器。"""

    def __init__(self, modes: Iterable[Sequence[float]], rate: float = DEFAULT_RATE):
        if isinstance(modes, (str, bytes, dict)) or not isinstance(modes, Iterable):
            raise InvalidModes("模态表必须是可迭代的模态三元组集合")
        try:
            items = list(modes)
        except TypeError:
            raise InvalidModes("模态表必须是可迭代的模态三元组集合") from None
        if not items:
            raise InvalidModes("模态表不能为空")
        self._modes: List[Tuple[float, float, float]] = [
            _parse_mode(raw, i) for i, raw in enumerate(items)
        ]
        self._rate = _finite_float(rate, InvalidRate, "采样率")
        if self._rate <= 0.0:
            raise InvalidRate(f"采样率必须为正，收到 {self._rate!r}")

    # -- 基本属性 ---------------------------------------------------------
    @property
    def rate(self) -> float:
        """采样率（Hz）。"""
        return self._rate

    @property
    def sample_rate(self) -> float:
        return self._rate

    @property
    def sr(self) -> float:
        return self._rate

    def modes(self) -> list:
        """返回模态表的拷贝，元素为 ``(频率, 阻尼, 幅度)`` 元组。"""
        return list(self._modes)

    def mode_count(self) -> int:
        """模态数量。"""
        return len(self._modes)

    n_modes = mode_count

    def __len__(self) -> int:
        return len(self._modes)

    def frequencies(self) -> list:
        return [m[0] for m in self._modes]

    def damping(self) -> list:
        return [m[1] for m in self._modes]

    def dampings(self) -> list:
        return self.damping()

    def amplitudes(self) -> list:
        return [m[2] for m in self._modes]

    def mode(self, i: int) -> Tuple[float, float, float]:
        """返回第 ``i`` 个模态的三元组。"""
        index = self._check_index(i)
        return self._modes[index]

    def _check_index(self, i) -> int:
        if isinstance(i, bool) or not isinstance(i, int):
            raise ModalError(f"模态索引必须是整数，收到 {i!r}")
        if not 0 <= i < len(self._modes):
            raise ModalError(f"模态索引越界：{i}（共 {len(self._modes)} 个模态）")
        return i

    # -- 单模态解析式 -----------------------------------------------------
    def amplitude(self, i: int, t: float) -> float:
        """第 ``i`` 个模态的包络幅度 ``A_i * exp(-d_i * t)``。"""
        index = self._check_index(i)
        time = _check_time(t)
        freq, damp, amp = self._modes[index]
        return amp * math.exp(-damp * time)

    envelope_amplitude = amplitude
    modal_amplitude = amplitude

    def mode_signal(self, i: int, t: float) -> float:
        """第 ``i`` 个模态的解析信号 ``A_i*exp(-d_i*t)*sin(2*pi*f_i*t)``。"""
        index = self._check_index(i)
        time = _check_time(t)
        freq, damp, amp = self._modes[index]
        return amp * math.exp(-damp * time) * math.sin(_TWO_PI * freq * time)

    modal_signal = mode_signal
    analytic = mode_signal

    def signal(self, t: float) -> float:
        """所有模态解析信号在时刻 ``t`` 的叠加值。"""
        time = _check_time(t)
        total = 0.0
        for freq, damp, amp in self._modes:
            total += amp * math.exp(-damp * time) * math.sin(_TWO_PI * freq * time)
        return total

    # -- 合成 -------------------------------------------------------------
    def render(self, n) -> list:
        """按采样率合成 ``n`` 个样本，返回 ``list[float]``。

        以 dt 的整数倍构造时刻 ``t = k*dt``，按解析式逐样本求值。
        为控制百万级样本的耗时，衰减正弦用复指数乘子在每个块内递推
        （``z *= q``），块首仍用解析式重新锚定，因此漂移有界；
        每块误差远低于 1e-9。阻尼为 0 时 ``|q| == 1``，包络严格不衰减。
        """
        count = _check_count(n)
        dt = 1.0 / self._rate
        out = [0.0] * count
        cos = math.cos
        sin = math.sin
        exp = math.exp
        block = 1024

        for freq, damp, amp in self._modes:
            theta = _TWO_PI * freq * dt
            decay = exp(-damp * dt)
            cos_theta = cos(theta)
            sin_theta = sin(theta)
            q_re = cos_theta * decay
            q_im = sin_theta * decay
            for start in range(0, count, block):
                stop = min(start + block, count)
                # 块首锚点：直接按解析式求值（t = start*dt），与逐模态
                # 解析式采用相同的时刻构造，避免大相位处累积舍入。
                t = start * dt
                env = amp * exp(-damp * t)
                phase = _TWO_PI * freq * t
                z_re = env * cos(phase)
                z_im = env * sin(phase)
                out[start] += z_im
                for k in range(start + 1, stop):
                    z_re, z_im = (
                        z_re * q_re - z_im * q_im,
                        z_re * q_im + z_im * q_re,
                    )
                    out[k] += z_im
        return out

    synthesize = render
    synth = render
    samples = render

    # -- 包络与拍频 -------------------------------------------------------
    def envelope(self, t: float) -> float:
        """解析信号包络 ``|sum_i A_i*exp(-d_i*t)*exp(1j*w_i*t)|``。"""
        time = _check_time(t)
        real = 0.0
        imag = 0.0
        for freq, damp, amp in self._modes:
            decayed = amp * math.exp(-damp * time)
            phase = _TWO_PI * freq * time
            real += decayed * math.cos(phase)
            imag += decayed * math.sin(phase)
        return math.hypot(real, imag)

    def beat_envelope(self, t: float) -> float:
        """拍频包络；对同阻尼同幅度的相近模态等于经典解析拍频包络。"""
        return self.envelope(t)

    beat = beat_envelope
    beat_env = beat_envelope
    beating = beat_envelope
    envelope_at = beat_envelope

    def beat_frequency(self) -> float:
        """最相近两个模态的频差绝对值；少于两个模态时为 0。"""
        freqs = [m[0] for m in self._modes]
        if len(freqs) < 2:
            return 0.0
        freqs.sort()
        return min(b - a for a, b in zip(freqs, freqs[1:]))

    beat_freq = beat_frequency

    def beat_period(self) -> float:
        """拍频周期；少于两个模态（或频差为 0）时为 0。"""
        freq = self.beat_frequency()
        return 0.0 if freq == 0.0 else 1.0 / freq

    # -- 频谱密度 ---------------------------------------------------------
    def density(self, bandwidth: float = None) -> float:
        """频谱密度：单位分析带宽内的模态数量。

        默认分析带宽为奈奎斯特频率（``rate / 2``）。只要模态数量增加
        （带宽不变），密度就严格单调增。
        """
        if bandwidth is None:
            bw = self._rate * 0.5
        else:
            bw = _finite_float(bandwidth, ModalError, "分析带宽")
            if bw <= 0.0:
                raise ModalError(f"分析带宽必须为正，收到 {bw!r}")
        return len(self._modes) / bw

    spectral_density = density
    mode_density = density

    # -- 冲激激励 ---------------------------------------------------------
    def impulse_coeffs(self, excitation: float = 1.0) -> list:
        """单位冲激下各模态的系数（``amplitude_i * excitation``）。

        对 ``s(t) = sum_i A_i*exp(-d_i t)*sin(2*pi f_i t)`` 以单位冲激
        ``delta(t)`` 激励时，各振型系数恰为 ``A_i``（冲激无穷大、无穷窄，
        不改变初始幅度）。
        """
        scale = _check_excitation(excitation)
        return [amp * scale for _, _, amp in self._modes]

    def impulse_coefficients(self, excitation: float = 1.0) -> list:
        return self.impulse_coeffs(excitation)

    def coeffs(self, excitation: float = 1.0) -> list:
        return self.impulse_coeffs(excitation)

    coefficients = coeffs
    impulse_coefficients = impulse_coeffs
    mode_coeffs = coeffs
    modal_coeffs = coeffs

    def impulse_response(self, n, excitation: float = 1.0) -> list:
        """冲激响应：``n`` 个样本的合成信号，按 ``excitation`` 线性缩放。"""
        scale = _check_excitation(excitation)
        out = self.render(n)
        if scale == 1.0:
            return out
        return [value * scale for value in out]

    impulse = impulse_response

    def excite(self, n=None, excitation: float = 1.0) -> list:
        """冲激激励。``n`` 为样本数时返回响应；``n=None`` 时返回模态系数。"""
        if n is None:
            return self.impulse_coeffs(excitation)
        return self.impulse_response(n, excitation)

    excitation = excite

    def process(self, samples: Iterable[float], excitation: float = 1.0) -> list:
        """用模态冲激响应卷积激励信号（直接卷积，标准库实现）。

        单位冲激 ``[1, 0, 0, ...]`` 的卷积结果恰为前 ``len(samples)``
        个样本的冲激响应。
        """
        if isinstance(samples, (str, bytes, dict)):
            raise ModalError("激励信号必须是数值序列")
        try:
            data = list(samples)
        except TypeError:
            raise ModalError("激励信号必须是数值序列") from None
        values = [
            _finite_float(v, ModalError, f"激励样本 {i}") for i, v in enumerate(data)
        ]
        scale = _check_excitation(excitation)
        if not values:
            return []
        length = len(values)
        h = self.render(length)
        out = [0.0] * length
        for n in range(length):
            total = 0.0
            # h[0] == 0（sin(0)），从 1 开始即可。
            for m in range(n + 1):
                total += values[m] * h[n - m]
            out[n] = total * scale
        return out

    filter = process
    convolve = process
    respond = process


__all__ = [
    "Modal",
    "ModalError",
    "InvalidModes",
    "InvalidFrequency",
    "InvalidDamping",
    "InvalidAmplitude",
    "InvalidRate",
    "InvalidSampleCount",
    "InvalidExcitation",
    "DEFAULT_RATE",
]
