# audioscrape

## 题面（可直接粘贴）

刮擦噪声（脉冲串 + 共振滤波 + 随机抖动）。约束：必须用随机抖动的脉冲串激励共振滤波器，脉冲间隔均值与解析式 ≤1e-9；共振频率与解析式 ≤1e-9；同种子必须完全可复现（可测）；抖动增大时频谱展宽单调增（可测）；空脉冲串必须输出静音（≤1e-12）；100 万样本不超过 800 ms；非法脉冲率与非法抖动可区分报错。 工作目录为仓库内的 audioscrape/。 验收：cd audioscrape && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioscrape && python -m pytest tests -q
```

初始 15 failed（实现前），现全部通过；`tests/test_constraints.py` 为题面约束
回归（共 64 passed）。仅使用 Python 标准库。

## 实现说明

```python
import audioscrape as A

s = A.Scrape(48000, 2000.0, 0.2, 1)      # rate, res, jitter, seed
s.pulses(0.1)            # 脉冲时刻（采样点，浮点），间隔均值精确 = rate/res
s.mean_gap(0.1)          # 平均间隔 = 24.0 采样点（解析值）
s.mean_gap_seconds       # 0.0005 s = 1/res
s.spread()               # 解析谱线展宽 = jitter * pulse_rate（Hz）
s.response(2000.0)       # 共振器幅度响应，峰值精确在 res
s.render(0.05)           # 2400 采样点的刮擦噪声（list[float]）
s.render(0.05, pulses=[])  # 空脉冲串 -> 严格静音
```

- **脉冲串**：标称间隔 `g0 = rate / pulse_rate`（`pulse_rate` 可选，默认 = `res`），
  内部脉冲位置做均匀随机抖动；首个与末个脉冲无抖动，故任意实现、任意种子下
  `sum(gaps) = m*g0`，间隔均值恒等于 `rate / pulse_rate`（误差远小于 1e-9）。
  `jitter = 0` 时严格周期。
- **共振器**：复数一阶极点 `z[n] = x[n] + r*exp(i*w0)*z[n-1]`，`y = Re(z)`；
  冲激响应为 `r^k cos(w0 k)`，幅频响应唯一峰值精确位于 `res`。
- **频谱展宽**：`spread() = jitter * pulse_rate`，随 `jitter` 严格单调递增；
  实测渲染频谱宽度亦随 jitter 单调增（见 `TestSpreadMonotone`）。
- **可复现**：每次调用都用 `random.Random(seed)` 重新初始化，跨调用 / 跨实例逐点一致。
- **性能**：100 万采样点渲染实测约 0.07 s（约束 800 ms）。
- **错误**：`SampleRateError` / `PulseRateError` / `ResonanceError` /
  `JitterError` / `DurationError` 均为 `ValueError` 子类，类型与消息可区分
  （非法脉冲率与非法抖动尤其如此）。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
