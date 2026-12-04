#!/usr/bin/env python3
"""audiobowed 题面约束的独立自检脚本（仅 Python 标准库，不依赖 pytest）。

用法：``cd audiobowed && python3 verify_spec.py``

本脚本不依赖被测实现内部类，只用公开 API，逐项核对题面可测约束：

  1. 粘着/滑动两态状态机，状态序列逐样本可查；
  2. 状态切换按相对速度阈值判定（逐样本重算期望状态并比对）；
  3. 摩擦曲线严格单调递减且过零点（密网格 + 宽范围扫描）；
  4. 滑动阶段输出与摩擦曲线一致（误差 <=1e-9，同时比对两种自变量口径）；
  5. 粘着阶段相对速度严格为 0（<=1e-12）；
  6. 100 万样本耗时 <= 900 ms；
  7. 非法弓速与非法摩擦系数抛可区分的异常类型。

打印全部 [PASS]/[FAIL] 指标；任一硬约束失败则以非零退出码结束。
"""

import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import audiobowed  # noqa: E402
from audiobowed import (  # noqa: E402
    Bowed,
    BowedError,
    InvalidBowSpeed,
    InvalidFriction,
    InvalidInput,
)

FAILURES = []


def check(name, ok, detail=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name,
                         (" -- " + detail) if detail else ""))
    if not ok:
        FAILURES.append(name)
    return bool(ok)


def make_bow(n, seed=20261204):
    rng = random.Random(seed)
    return [0.0 if i % 5 == 0 else rng.uniform(-1.5, 1.5) for i in range(n)]


def main():
    b = Bowed(48000, 0.3)
    n = 4096
    bow = make_bow(n)

    # 1. 状态机
    y = b.process(bow, n)
    st = b.states()
    rv = b.relative_velocities()
    sv = b.string_velocities()
    check("两态状态机/长度一致",
          len(y) == len(st) == len(rv) == len(sv) == n,
          "n=%d" % n)
    check("状态取值仅为 0/1", all(s in (0, 1) for s in st))
    check("两种状态均出现", len(set(st)) == 2,
          "stick=%d slide=%d" % (st.count(0), st.count(1)))

    # 2. 相对速度阈值判定（独立重算）
    thr = b.THRESHOLD
    rule_ok = all(
        (1 if abs(r) > thr else 0) == s for s, r in zip(st, rv)
    )
    check("状态切换按相对速度阈值（逐样本）", rule_ok, "threshold=%g" % thr)
    check("相对速度 = 弓速 - 弦速", all(
        abs(r - (bi - si)) <= 1e-15 * max(1.0, abs(bi))
        for bi, r, si in zip(bow, rv, sv)
    ))

    # 3. 摩擦曲线
    curve = b.friction
    zero_ok = curve(0.0) == 0.0 and isinstance(curve(0.0), float)
    check("摩擦曲线过零点", zero_ok, "f(0)=%r" % curve(0.0))
    prev = None
    viol = 0
    v = -1000.0
    while v <= 1000.0:
        f = curve(v)
        if prev is not None and f >= prev:
            viol += 1
        prev = f
        v += 0.5
    wide = [-1e6, -1e5, -1e3, -1.0, -1e-3, 0.0, 1e-3, 1.0, 1e3, 1e5, 1e6]
    wv = [curve(x) for x in wide]
    wide_ok = all(a > c for a, c in zip(wv, wv[1:]))
    check("摩擦曲线严格单调递减", viol == 0 and wide_ok,
          "网格违反=%d 宽范围降序=%s" % (viol, wide_ok))

    # 4. 滑动阶段输出一致性（两种自变量口径都应成立）
    err_rel = 0.0
    err_bow = 0.0
    for bi, s, r, o in zip(bow, st, rv, y):
        if s == 1:
            err_rel = max(err_rel, abs(o - curve(r)))
            err_bow = max(err_bow, abs(o - curve(bi)))
    check("滑动输出与曲线一致（相对速度口径）", err_rel <= 1e-9,
          "max err=%g" % err_rel)
    check("滑动输出与曲线一致（弓速口径）", err_bow <= 1e-9,
          "max err=%g" % err_bow)

    # 5. 粘着阶段相对速度严格为 0
    stick_max = max((abs(r) for s, r in zip(st, rv) if s == 0), default=0.0)
    check("粘着阶段相对速度为 0", stick_max <= 1e-12, "max |rel|=%g" % stick_max)
    stick_out = max((abs(o) for s, o in zip(st, y) if s == 0), default=0.0)
    check("粘着阶段输出静音", stick_out <= 1e-12, "max |out|=%g" % stick_out)

    # 6. 性能
    big_n = 1_000_000
    big_bow = [0.0 if (i % 1000) < 500 else 1.0 for i in range(big_n)]
    t = time.perf_counter()
    big_y = b.process(big_bow, big_n)
    elapsed = time.perf_counter() - t
    check("100 万样本 <= 900 ms", len(big_y) == big_n and elapsed <= 0.9,
          "elapsed=%.1f ms" % (elapsed * 1000.0))

    # 7. 错误可区分
    def err_type(fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            return type(exc)
        return None

    t_rate = err_type(lambda: Bowed(0, 0.3))
    t_mu = err_type(lambda: Bowed(48000, 0.0))
    distinct = (
        t_rate is InvalidBowSpeed
        and t_mu is InvalidFriction
        and t_rate is not t_mu
        and issubclass(t_rate, ValueError)
        and issubclass(t_mu, ValueError)
    )
    check("非法弓速与非法摩擦系数可区分", distinct,
          "rate->%s mu->%s" % (getattr(t_rate, "__name__", None),
                               getattr(t_mu, "__name__", None)))
    check("非法输入样本 -> InvalidBowSpeed",
          err_type(lambda: Bowed(48000, 0.3).process([float("nan")], 1))
          is InvalidBowSpeed)
    check("非法形状/样本数 -> InvalidInput",
          err_type(lambda: Bowed(48000, 0.3).process([], 0)) is InvalidInput)

    # 确定性
    check("确定性（重复调用逐位相等）",
          Bowed(48000, 0.3).process(bow, n) == Bowed(48000, 0.3).process(bow, n))

    print()
    if FAILURES:
        print("FAIL: %d 项未通过 -> %s" % (len(FAILURES), ", ".join(FAILURES)))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
