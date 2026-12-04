# audiowaveguide

## 题面（可直接粘贴）

波导合成（延迟线反馈 + 全通环 + 音高分频）。约束：必须用延迟线反馈环加全通滤波做波导，基频与延迟线长度的解析关系 ≤1e-9；全通环必须保持幅度（幅频平坦度 ≤0.1 dB，可测）；反馈增益小于 1 时必须稳定（最大值有界，可测）；激励停止后能量必须单调衰减（可测）；100 万样本不超过 900 ms；非法延迟长度与非法反馈增益可区分报错。 工作目录为仓库内的 audiowaveguide/。 验收：cd audiowaveguide && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiowaveguide && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

信号流：激励求和 → 延迟线 z^-N（拾取点输出）→ 一阶格型全通
`H(z)=(a+z^-1)/(1+a z^-1)` → 反馈增益 g → 回到求和点。

- **波导结构**：延迟线反馈环 + 环内全通；全通以单状态格型差分实现，
  `|H(e^jw)|≡1`，仅贡献相位/色散。
- **解析基频**：环振荡条件 `N·w - φ_a(w) = 2πk`，φ 用实公式
  `-w+2·atan2(a·sin w, 1+a·cos w)`，二分法求根；归一化频率误差 ~1e-16（要求 ≤1e-9）。
- **稳定性**：g<1 时状态能量 `E=Σdelay²+(1-a²)s²` 满足
  `E[n+1]-E[n]=-(1-g²)y[n]²≤0`（全通保测度、增益严格耗散），BIBO 稳定。
- **性能**：零输入紧循环，100 万样本约 60–85 ms（要求 ≤900 ms）。
- **可区分报错**：`DelayLengthError` / `FeedbackGainError` /
  `AllpassCoefficientError` / `SignalError`，均为 `ValueError` 子类但彼此独立。
- **音高分频**：`Waveguide.divide_pitch` 按延迟成倍（基频 1/k）生成子频序列；
  另提供 `delay_for_frequency`、`tune_allpass` 正反映射。

测试：`tests/test_core.py` 为原始 15 个 API 形状用例；
`tests/test_waveguide.py` 覆盖五条可测约束、边界模态、异常区分与分频。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
