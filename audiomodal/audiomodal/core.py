"""audiomodal 核心 API（初始未实现，仅标准库）。"""


class Modal:
    def __init__(self, modes):
        """构造"""
        raise NotImplementedError

    def render(self, n):
        """合成"""
        raise NotImplementedError

    def amplitude(self, i, t):
        """模态幅度"""
        raise NotImplementedError
