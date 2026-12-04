"""audiowaveguide 核心 API（初始未实现，仅标准库）。"""


class Waveguide:
    def __init__(self, delay, gain, allpass):
        """构造"""
        raise NotImplementedError

    def pluck(self, samples):
        """激励"""
        raise NotImplementedError

    def process(self, samples):
        """处理"""
        raise NotImplementedError
