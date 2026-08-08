# SAGE 2 机 16 卡因果消融与复验

日期：2026-08-03

## 结论

本轮在上一轮 2x8 H20 profile 和正式实验的基础上，剥离
`--compact_single_owner_route`，只保留 `--fused_screen_exchange`，完成了新的
`B1 -> C1 -> C2 -> B2` 性能序列和两次全秩梯度诊断。

结果表明：纯 fused schema 能稳定降低通信 phase，但不能稳定缩短 16-rank 端到端
critical path。其 critical-step mean 为 `72.472211 -> 72.285099 ms`，仅
`1.002589x`，且两次候选与两次基线的 mean 区间重叠。相比之下，上一轮完整 SAGE
候选（fused schema + peer-major coalescing + visibility-invariant route reuse）为
`72.498507 -> 71.118231 ms`，即 `1.019408x`，两次候选均快于两次基线。

因此论文机制应表述为由 autograd liveness 与 rasterizer visibility invariant 共同驱动
的通信路径重构，不能缩减成普通的 collective fusion。严格正确性门仍失败，所以当前
状态仍是有稳定性能与机制证据的研究原型，不能称为严格无损最终结果。

## 实验合同

| 项目 | 值 |
|---|---|
| 拓扑 | 2 nodes x 8 H20，world size 16 |
| 节点 | `28.49.39.244`, `29.162.234.163` |
| live inventory SHA256 | `72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37` |
| 端口 | B1/C1/C2/B2 = `30724/30725/30726/30727` |
| Git HEAD | `00cc3017ddab82831ea15c80b3ad80d16153ceb1` |
| rasterizer SHA256 | `163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212` |
| 场景 | DL3DV `032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7` |
| 训练 | 1024 iterations，bsz 16，64 train cameras，关闭 densification |
| 基线 | `--combined_optimizations`，normal dynamic default |
| 候选 | 基线 + `--fused_screen_exchange` |
| 明确未启用 | `--compact_single_owner_route`, `--no_heuristics_update` |
| 采样 | warmup 20 batches，随后 40 batches；每 batch 取 16-rank max |

每个 arm 启动前都重新扫描 live `gpu-list.txt` 和对应 rendezvous port。目标两台节点
每次均为 8/8 `AVAILABLE`；没有清理或终止任何其他用户进程。六个新 arm 的两个
launcher status 均为 `0`。

## fused-only 正式性能

| arm | role | critical mean (ms) | median (ms) | p90 (ms) | max (ms) |
|---|---|---:|---:|---:|---:|
| B1 | normal | 72.532970 | 71.961697 | 75.153520 | 81.158752 |
| C1 | fused | 72.698053 | 72.283569 | 75.403478 | 76.963364 |
| C2 | fused | 71.872145 | 71.193199 | 73.660361 | 83.295486 |
| B2 | normal | 72.411452 | 72.293407 | 74.211021 | 77.439613 |

聚合结果：

- mean：`72.472211 -> 72.285099 ms`，`1.002589x`；
- median：`72.127552 -> 71.738384 ms`，`1.005425x`；
- `max(C1_mean, C2_mean) < min(B1_mean, B2_mean)` 为 false；
- rank-0 峰值显存均值约 `5.2311 -> 5.2418 GiB`，增加约 `10.7 MiB`。

这个结果只支持 phase 优化，不支持“纯 fused schema 带来稳定端到端加速”的主张。

## phase 因果证据

| phase | baseline (ms) | fused-only (ms) | 变化 |
|---|---:|---:|---:|
| local2j route | 3.748433 | 3.800821 | +1.40% |
| size exchange | 1.011320 | 1.405579 | +38.98% |
| pack | 0.825786 | 0.422460 | -48.84% |
| forward collective | 2.075119 | 2.003444 | -3.45% |
| unpack | 0.203996 | 0.059885 | -70.64% |
| backward collective | 6.186517 | 4.493444 | -27.37% |
| apparent communication | 14.787019 | 12.626737 | -14.61% |

fused-only 节省了 `2.160282 ms` apparent communication，但 critical mean 只减少
`0.187112 ms`。未被消除的 route、size/arrival wait 和 render skew 把大部分通信收益
遮蔽。上一轮完整 SAGE 同时令 route `-5.73%`、size `-9.95%`、pack `-49.06%`、
backward collective `-25.18%`，最终 apparent communication `-18.96%`，这解释了
为什么完整路径才能获得不重叠的 `1.019408x` 端到端收益。

## 正确性诊断

### fused-only 正式四臂

- 1024-camera 顺序完全一致；
- loss envelope gate 失败：baseline repeat max `1.93e-4`，cross-arm max `5.04e-4`；
- PLY cross-arm envelope 在 `f_dc`、`opacity`、`scale` 失败；
- candidate repeat 在 `f_dc`、`f_rest`、`opacity` 超出 baseline-repeat envelope。

### fused-only 全秩梯度

新候选臂 `grad_fused_c1/` 与 `grad_fused_c2/` 各包含 64 个 `.pt`，覆盖
4 iterations x 16 ranks。诊断使用上一轮同一拓扑、同一源码核心与同一冻结 iteration
的 `grad_b1/grad_b2` 作为 baseline-repeat envelope。由于不是重新交错执行的完整四臂，
它只用于定位，不能替代新的正式正确性合同。

| 指标 | 完整 SAGE | fused-only |
|---|---:|---:|
| cross-arm failed keys | 489 | 482 |
| candidate-repeat failed keys | 262 | 205 |
| candidate-repeat worst ratio | 359.65x | 24.06x |
| strict all-rank gradient gate | FAIL | FAIL |

去掉 route reuse 后最坏离群显著收缩，说明它会放大数值调度差异；但 fused-only 仍未
进入 baseline-repeat envelope，因此不能把问题只归因于 route reuse，也不能宣称严格
无损。所有 pair 的 exact-equal key 仍为 `0/384`，当前 warp rasterizer 基线本身不是
bitwise deterministic。

## 论文 claim 边界

当前可以报告：

- 真实 2x8 H20 上，screen-space 交换约占 baseline critical step 的 21%；
- autograd-liveness schema 将 forward 11 列与 backward 9 列显式分离；
- 完整 SAGE 相对当前 combined baseline 的增量性能为 `1.019408x`；
- apparent communication 降低 `18.96%`，pack 降低 `49.06%`，backward collective
  降低 `25.18%`；
- fused-only 消融只有 `1.002589x` 且区间重叠，证明 route/lifecycle 协同是端到端收益
  的必要部分。

当前不能报告：严格无损；完整训练、多场景或跨拓扑的最终论文主表；或将历史
true-original -> combined 的 `2.20812x` 与本轮 `1.019408x` 相乘。

## 复现

```bash
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh normal 30724 \
  exp/comm_bottleneck_2n16_20260803/formal_fused_b1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh fused 30725 \
  exp/comm_bottleneck_2n16_20260803/formal_fused_c1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh fused 30726 \
  exp/comm_bottleneck_2n16_20260803/formal_fused_c2
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh normal 30727 \
  exp/comm_bottleneck_2n16_20260803/formal_fused_b2

/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_2n16_20260802/analyze_formal.py \
  --b1 exp/comm_bottleneck_2n16_20260803/formal_fused_b1 \
  --c1 exp/comm_bottleneck_2n16_20260803/formal_fused_c1 \
  --c2 exp/comm_bottleneck_2n16_20260803/formal_fused_c2 \
  --b2 exp/comm_bottleneck_2n16_20260803/formal_fused_b2

/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_2n16_20260802/analyze_gradients.py \
  --c1 exp/comm_bottleneck_2n16_20260803/grad_fused_c1 \
  --c2 exp/comm_bottleneck_2n16_20260803/grad_fused_c2
```

重新执行必须换用新端口和新输出目录，并在每个 arm 前重新扫描 live inventory。
