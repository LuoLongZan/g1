# 本地 + RDMA 融合候选：2×8 H20 quick A/B 结果

## 结论

融合候选已经在真实 2 节点、16 张 H20 上端到端跑通。这里的 baseline 已经包含本地
warp backward、可分离 SSIM、空 A2A 和 loss-event 优化；下列数字是继续叠加 RDMA
互补路径的**增量加速**，不是相对原始 Grendel-GS 的总加速：

- 稳态 critical step：`110.469 ms -> 72.546 ms`，加速 `1.52275x`；
- 稳态吞吐：`144.837 -> 220.550 images/s`，提升 `52.275%`；
- 整次 1024-iteration makespan：`8.405 s -> 6.292 s`，加速 `1.33582x`；
- 16 rank 全局峰值显存：`6.070754 GB -> 5.649850 GB`，下降 `6.933%`。

因此，`--combined_optimizations` 是当前真实多节点短跑中明显优于本地基线的融合候选。
本次按 quick-run 要求没有执行正式重复、梯度门或质量评估，所以不把它表述为严格无损
或全局稳定最优。

相对真正原版的同节点 paired 总加速结果见
`../original_to_combined_quick_2n16_20260801_234210/RESULTS.md`。

## 实验合同

- 代码树：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS`
- 拓扑：`29.162.234.163` + `28.59.80.224`，每节点 8×H20，`world_size=16`
- 数据：DL3DV032
- warm start：30k PLY，共 `1,505,936` Gaussians，按 global rank 均分为每 rank `94,121`
- 两臂：`iterations=1024`、`bsz=16`、64 个训练相机、GPU preload、normal dynamic wall-time feedback
- baseline：`--normal_dynamic_ssim_halo`
- candidate：`--combined_optimizations`
- profiler：预热 20 global batches，记录随后 40 global batches
- 为缩短试跑，关闭自动 densification；因此本次主要覆盖 renderer、loss、backward、
  通信及 active-intersection 主路径，没有给 densification 快路径计时。

## 指标

下表的 step 是每个对齐 global batch 在 16 rank 上取最大值，再按 40 个样本汇总；
median/p90 沿用仓库 `PhaseProfiler` 的顺序统计口径。

| 指标 | baseline | combined | 变化 |
|---|---:|---:|---:|
| critical step mean | 110.469148 ms | 72.545744 ms | `1.52275x` |
| critical step median | 110.277184 ms | 72.212929 ms | `1.52711x` |
| critical step p90 | 112.810562 ms | 73.970657 ms | `1.52507x` |
| 稳态吞吐 | 144.836819 images/s | 220.550498 images/s | `+52.275%` |
| 1024-iteration makespan | 8.405 s | 6.292 s | `1.33582x` |
| 16-rank 峰值显存 | 6.070754 GB | 5.649850 GB | `-6.933%` |
| rank-mean fwd_render | 26.042277 ms | 14.556780 ms | `-44.103%` |
| rank-mean backward | 57.772060 ms | 33.451793 ms | `-42.097%` |

## loss 与输出

- 最终 epoch-16 loss：`0.03115643374621868 -> 0.0311498511582613`，
  candidate-baseline 为 `-6.58259e-6`（`-0.02113%`）。
- 两臂 1024 个相机顺序完全一致；按日志打印的逐样本 loss，平均绝对差
  `1.01309e-5`，最大绝对差 `8.74e-4`。
- 两臂最终 Gaussian 数都为 `1,505,936`，但对应 PLY 参数并非逐字节一致。

loss 很接近，但本次证据不支持“bitwise 一致”或“严格无损”。

## 完成状态与证据

- 两臂两个 node status 均为 `0`，各有 16/16 rank 日志和 16/16 phase JSON；
- 两臂都出现 `Training complete.`，未发现 Traceback、OOM、NaN、RuntimeError 或 NCCL error；
- 两臂各保存 16 个 `iteration_1009` PLY shard；
- 退出时有 PyTorch `destroy_process_group()` 提示，不影响成功完成；
- 早期同 hostname 配置下的中止尝试保留于 `baseline_aborted_same_hostname/`，未计入结果。

原始证据目录：

- `baseline/`
- `combined/`
- `launch_one_arm.sh`
