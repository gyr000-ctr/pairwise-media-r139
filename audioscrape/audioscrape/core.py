"""audioscrape 核心 API（初始未实现，仅标准库）。"""


class Scrape:
    def __init__(self, rate, res, jitter, seed):
        """构造"""
        raise NotImplementedError

    def pulses(self, dur):
        """脉冲"""
        raise NotImplementedError

    def render(self, dur):
        """渲染"""
        raise NotImplementedError
