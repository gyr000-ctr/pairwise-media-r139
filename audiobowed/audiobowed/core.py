"""audiobowed 核心 API（初始未实现，仅标准库）。"""


class Bowed:
    def __init__(self, rate, mu):
        """构造"""
        raise NotImplementedError

    def friction(self, v):
        """摩擦曲线"""
        raise NotImplementedError

    def process(self, bow, n):
        """处理"""
        raise NotImplementedError
