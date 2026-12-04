"""audiobreath 核心 API（初始未实现，仅标准库）。"""


class Breath:
    def __init__(self, rate, freq, q):
        """构造"""
        raise NotImplementedError

    def envelope(self, t):
        """包络"""
        raise NotImplementedError

    def render(self, inhale, exhale, seed):
        """渲染"""
        raise NotImplementedError
