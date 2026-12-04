# audioscrape

## 题面（可直接粘贴）

刮擦噪声（脉冲串 + 共振滤波 + 随机抖动）。约束：必须用随机抖动的脉冲串激励共振滤波器，脉冲间隔均值与解析式 ≤1e-9；共振频率与解析式 ≤1e-9；同种子必须完全可复现（可测）；抖动增大时频谱展宽单调增（可测）；空脉冲串必须输出静音（≤1e-12）；100 万样本不超过 800 ms；非法脉冲率与非法抖动可区分报错。 工作目录为仓库内的 audioscrape/。 验收：cd audioscrape && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioscrape && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
