# audiobreath

## 题面（可直接粘贴）

呼吸声合成（噪声整形 + 带通 + 包络分相）。约束：必须用白噪声经带通整形并按吸/呼两相包络调制，两相包络权重和为 1（≤1e-12）；带通中心频率与带宽与解析式 ≤1e-9；两相切换处包络必须连续（相邻差有上界，可测）；静音段必须输出 0（≤1e-12）；100 万样本不超过 800 ms；非法带通频率与非法相位时长可区分报错。 工作目录为仓库内的 audiobreath/。 验收：cd audiobreath && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiobreath && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
