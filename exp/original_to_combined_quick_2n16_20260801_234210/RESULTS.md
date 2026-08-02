# 原始 Grendel-GS 到最终融合版：2×8 H20 quick paired 结果

## 最终结论

在相同节点、相同数据、相同 30k PLY 和相同 1024-iteration 合同下，最终融合版相对
真正原版的实测总加速为：

- 稳态 16-rank critical step mean：`168.2297 -> 76.1868 ms`，**2.2081x**；
- 稳态 critical step median：`166.0199 -> 72.5299 ms`，**2.2890x**；
- 稳态吞吐：`95.1081 -> 210.0101 images/s`，提升 **120.81%**；
- 完整 1024-iteration makespan：`13.061 -> 7.528 s`，**1.7350x**。

因此，当前融合版相对原版的稳态总加速可概括为 **约 2.21x（median 2.29x）**；
包含短跑固定开销的端到端加速为 **1.735x**。

## 同合同设置

- 节点：`28.59.80.224` + `28.59.87.74`，每节点 8×H20，`world_size=16`
- 数据：DL3DV032，64 个训练相机
- warm start：相同 30k PLY，每 rank `94,121` Gaussians，总数 `1,505,936`
- 两臂均为 `iterations=1024`、`bsz=16`、GPU preload、normal dynamic wall-time feedback
- 两臂均关闭自动 densification
- profiler：预热 20 global batches，记录随后 40 global batches
- GPU 清单 SHA256：
  `72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37`

## 原版冻结方式

原版不是当前 ABI 下仅关闭 warp 的消融，而是隔离的历史实现：

- worktree：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801`
- superproject：`8802c2e4878f559dd630e95bc8cb564a064238a9`
- rasterizer submodule：`053e6a5906c5344493d52c22fe1d0008c76f5a41`
- 原始 rasterizer SHA256：
  `5d191e657c52106115ecb7f81c1e0e262a5c8d98beff8767253b93f7b09fa166`
- 使用原始 plain backward、dense 11×11 SSIM、全 1 mask、完整 empty A2A
  gather/cat、loss 前后同步计时；不启用 SSIM halo 或 RDMA 优化。

原版 worktree 只加入了三项测试基础设施：`--load_ply_path`、truthy PLY 加载判断，以及
按 global process-group rank 切分 PLY；没有移植性能优化。

融合版使用当前工作树及 rasterizer SHA256：
`07bff194659f5bd28a5075c8f85988264e867141583c359499effc4064ca37f2`。

## 性能

每个 profiler batch 先取 16 rank 最大 step，再沿 40 个 batch 使用仓库
`PhaseProfiler` 的顺序统计口径。

| 指标 | original | combined | 加速 |
|---|---:|---:|---:|
| critical step mean | 168.229673 ms | 76.186809 ms | **2.20812x** |
| critical step median | 166.019867 ms | 72.529854 ms | **2.28899x** |
| critical step p90 | 181.276199 ms | 75.322174 ms | **2.40668x** |
| 稳态吞吐 | 95.108073 images/s | 210.010108 images/s | **2.20812x** |
| 1024-iteration makespan | 13.061 s | 7.528 s | **1.73499x** |
| 16-rank 峰值显存 | 5.639752 GB | 5.629587 GB | -0.18% |

融合版有两个孤立长尾（约 132/152 ms），因此 critical mean 加速低于 median；表中没有
删除这些样本。

| 阶段（16-rank mean） | original | combined | 加速 |
|---|---:|---:|---:|
| fwd_render | 25.7431 ms | 14.5644 ms | 1.7675x |
| loss | 15.3974 ms | 9.0131 ms | 1.7083x |
| backward | 103.3833 ms | 32.9816 ms | 3.1346x |
| finish_strategy | 4.9139 ms | 1.2944 ms | 3.7961x |
| fwd_a2a_pack | 2.8615 ms | 0.8623 ms | 3.3185x |

## 完成状态与数值边界

- 两臂两个 node status 均为 `0`，各有 16/16 rank 日志、16/16 phase JSON 和
  16/16 PLY shard；
- 相机/iteration 顺序 1024/1024 一致，Gaussian 总数一致；
- 未发现 Traceback、RuntimeError、OOM、NCCL error、NaN 或 Inf；
- epoch-16 loss：`0.0310979318 -> 0.0311482009`；
- 1024 个打印 loss 的平均绝对差为 `5.29648e-5`，最大绝对差为 `8.56e-4`。

本次回答的是单次 quick paired 性能结果，不构成严格无损证明。

原始证据：

- `original/`
- `combined/`
- `launch_arm.sh`
