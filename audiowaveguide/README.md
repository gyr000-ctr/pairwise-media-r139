# audiowaveguide

## 题面（可直接粘贴）

波导合成（延迟线反馈 + 全通环 + 音高分频）。约束：必须用延迟线反馈环加全通滤波做波导，基频与延迟线长度的解析关系 ≤1e-9；全通环必须保持幅度（幅频平坦度 ≤0.1 dB，可测）；反馈增益小于 1 时必须稳定（最大值有界，可测）；激励停止后能量必须单调衰减（可测）；100 万样本不超过 900 ms；非法延迟长度与非法反馈增益可区分报错。 工作目录为仓库内的 audiowaveguide/。 验收：cd audiowaveguide && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiowaveguide && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
