# audiobowed

## 题面（可直接粘贴）

弓弦摩擦（粘滑状态机 + 速度阈值 + 摩擦曲线）。约束：必须用粘着/滑动两态状态机模拟弓弦，状态切换必须按相对速度阈值判定（逐样本可测）；摩擦曲线必须单调递减且过零点（可测）；滑动阶段输出必须与摩擦曲线一致（≤1e-9）；粘着阶段相对速度必须为 0（≤1e-12）；100 万样本不超过 900 ms；非法弓速与非法摩擦系数可区分报错。 工作目录为仓库内的 audiobowed/。 验收：cd audiobowed && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiobowed && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
