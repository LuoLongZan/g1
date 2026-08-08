# PRB 2×8 H20 进一步探索结果（2026-08-02）

> **归档状态（2026-08-03）**：相关失败候选源码、测试、启动/分析脚本和原始运行目录已从工作区清理；本文仅保留历史结论与失败边界。文中的产物路径、代码哈希和续跑命令属于清理前快照，当前代码已恢复到 SAGE 基线提交 `00cc301`。

## 结论先行

本轮完成了两个新候选的实现和真实 2 机 16 卡探索，但**没有得到可称为论文级正成果的候选**：

- 有序异步分组反向 A2A 在真实 2×8 上可完成，但 4 组版本的关键步为 `78.756523 ms`，分组 collective 与最终 fence 仍分别占 `6.489425 / 6.376456 ms`，不能证明加速。
- 渲染语义感知路由裁剪离线可删除 `11.35%` 必然零贡献行，但同拓扑单轮实测关键步 `74.397768 -> 76.815542 ms`，即 `0.968526x`（慢 `3.2498%`），因此按速度门提前停止，没有进入无损/梯度门。
- 定位到 PRB 的共享零锚点会重新制造全批次 join，已改成“每组独立 loss-level exact-zero anchor”，并把组数降为 2。冻结基线 B1 已完成，关键步 `71.921121 ms`；候选 C1 在 12 次容量复查中始终无法获得同一对安全节点，**尚未执行，不能报告 speedup**。

因此，本轮的有效产出是一个可复现实验边界和一个尚待验证的结构修复，而不是论文 claim。此前 SAGE 的 `1.019408x` 增量加速及 true-original 到 combined 的 `2.20812x` 总加速都存在 correctness mismatch，也不能借用为“无损论文成果”。

## 冻结实验合同

- 场景：DL3DV `032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7`
- 初始模型：30k PLY，约 `1,505,936` Gaussians
- 拓扑：2 台 H20，每台 8 卡，`world_size=16`
- 训练：`1024` iterations，`bsz=16`，64 train cameras，禁用 densification
- 模式：normal dynamic default；没有使用 `--no_heuristics_update`
- 基线：`--combined_optimizations --fused_screen_exchange --compact_single_owner_route`
- 关键步口径：每个 batch 先取 16 ranks 最大值，再对 40 个 profile batches 求均值
- live inventory：`/jizhicfs/pkuhetu/luolongzan/gpu-list.txt`，扫描时 SHA256 为 `72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37`

## 候选一：Join-free ordered reverse A2A

### 实现

`gaussian_renderer/fused_screen_exchange.py` 将相机组做成独立 autograd node。各 rank 的节点允许以不同顺序 ready，但通过单 communicator、单非默认 CUDA stream、固定倒序队列发起 NCCL；最后由共享 fence 保证上游 pack/index 梯度不会提前读取未完成结果。

为处理“某 rank 不渲染某一组相机，导致该组 autograd node 不可达”的真实 16 卡问题，本轮经历了两代锚点：

1. 共享锚点：把所有组的 `sum()*0` 加到每个本地渲染相机。它能消除缺组死锁，但所有组又通过锚点相互依赖，重新引入全批次 join。
2. 独立 loss 锚点：每组单独生成 exact-zero scalar，在 `train_internal.py` 直接作为总 loss 的独立分支。没有本地相机消费者的组仍可达，有消费者的组仍等待自己的真实 render gradient，但不再等待别组。

### 已完成证据

- 2/4 GPU distributed contract：forward 与 9-column gradient 对 whole-batch reference 逐位相等；rank-rotated backward order 完成。
- 第一版真实 2×8 共享锚点：`prb_async_ordered_anchor_c1/`，16 份 phase profile 完整。
- 聚合结果：

| 指标 | 4-group shared-anchor PRB |
|---|---:|
| critical step mean | `78.756523 ms` |
| critical step median | `76.776031 ms` |
| forward A2A | `12.233350 ms` |
| backward grouped collective | `6.489425 ms` |
| backward fence | `6.376456 ms` |

这说明实现已经从 deadlock 走到可完成，但共享锚点没有带来预期 overlap，且多 collective 启动成本明显。

### loss-anchor + 2 groups 当前边界

- 代码已经实现并通过 Python 语法检查。
- 同一冻结代码的基线：`prb_loss_anchor_g2_v3_b1/`
- 拓扑：`28.59.80.224 + 29.162.245.250`
- B1 critical step mean/median：`71.921121 / 71.703648 ms`
- C1 命令已准备，但未获得同一对节点同时 AVAILABLE 的窗口；不能与其他拓扑的候选结果拼接。

清理前准备的历史续跑命令（当前已不可直接执行）：

```bash
PRB_MASTER_ADDR=28.59.80.224 \
PRB_WORKER_ADDR=29.162.245.250 \
PRB_REVERSE_GROUPS=2 \
bash exp/prb_2n16_20260802/launch_prb_arm.sh \
  prb 29930 exp/prb_2n16_20260802/prb_loss_anchor_g2_v3_c1
```

必须先用 GPU scanner 确认上述**两个指定节点**各 8 卡均为 `AVAILABLE` 且端口 `29930` 未监听；只满足“全清单累计 16 卡”不够。

## 候选二：渲染语义感知通信路由裁剪

### 创新假设

通信路由与 rasterizer 使用同一套保守 support predicate：alpha 阈值为 `1/255`，包含浮点误差保护，非法值 fail-open 回退 legacy。由此只删除在渲染语义上必然贡献为零的行，并保持 SSIM halo atomic-band 到 owner 的映射不变。

离线探针 `/jizhicfs/pkuhetu/luolongzan/probe_route_2026_08_02/route_quant.json`：

- legacy rows：`18,737,489`
- aware rows：`16,610,359`
- 删除：`2,127,130` 行，`11.35%`
- aware mask 是 legacy mask 的严格子集，未观察到 missed legacy rows

### 真实 2×8 结果

冻结拓扑：`28.59.87.74 + 29.162.245.250`。

| 指标 | B1 SAGE | C1 semantic route | 变化 |
|---|---:|---:|---:|
| critical step mean | `74.397768 ms` | `76.815542 ms` | 慢 `3.2498%` |
| rank step mean | `72.584785 ms` | `74.738321 ms` | `+2.153537 ms` |
| forward A2A | `8.888545 ms` | `10.841695 ms` | `+1.953151 ms` |
| local2j route | `3.557467 ms` | `3.696793 ms` | `+0.139326 ms` |
| forward collective | `1.964097 ms` | `3.117126 ms` | `+1.153030 ms` |

这是单轮 B1/C1，不足以分离网络噪声；但它已经失败于最前面的速度门，因此没有继续消耗 16 卡做 C2/B2、PLY 或全 rank gradient gate。结论只能是“本场景未显示加速”，不能声称无损。

## 失败实验与止损

- `prb_imbalance_v1_inside_node_NEGATIVE/`：在单 autograd node 内拆分 collective，没有打破 ready join，反而约慢 `4.6%`。
- `prb_imbalance_v2_DEADLOCK_shared_comm/`：多 node、共享 communicator，同步等待造成跨 rank collective 顺序死锁。
- `prb_imbalance_v3_DEADLOCK_percomm/`：per-group communicator 仍受 autograd ready/order 影响而死锁。
- `prb_async_ordered_smoke_c1/`：首次 2×8 有序异步实现 fail-closed，报缺少未被本地 loss 触达的 group；没有静默产出错误结果。

## 资源与清理边界

本轮始终按 live inventory 复查指定节点。只清理 scanner 明确列出的停滞低利用率进程组，包括 `1476200 / 1545526`（`28.59.80.224`）和 `959702 / 1082055 / 3283368`（`29.162.245.250`）；先 `TERM`，不退出时才对同一精确组 `KILL`。没有 broad kill、GPU reset 或清理正在运行的外部作业。

最后 12 次针对 `28.59.80.224 + 29.162.245.250` 的复查中，两节点从未再次同时 `AVAILABLE`；观察到的 blocker 为真实 compute app 或 SSH timeout，不满足可回收条件。

## 清理前工作树快照和复现注意事项

本轮实验代码未 commit，随后已于 2026-08-03 删除。以下是清理前的 SHA256，仅用于历史定位：

- `arguments/__init__.py`: `3a45ef95d67c2457d89abe6f0d888ef29107ee331a43734d37e7ac2c92291dc3`
- `gaussian_renderer/__init__.py`: `cae4efc08af6be566bcd7a6ac45db346a9f33445cec1979a259a4a4a0468b572`
- `gaussian_renderer/fused_screen_exchange.py`: `0fee92fd348e9c552b8c9587c1f4a4705802d3231f8ab0504f73a5e2896e3d65`
- `train_internal.py`: `a64961a6ab47c444af95c9b226b93c5a75b92e4a5910b8a01a78a63f54a3ac94`
- `utils/profile_phases.py`: `3aa7186783f9e0cc6de869239e8ab77ddc0998a8c592dcde4e5914c15a9b9907`
- `launch_prb_arm.sh`: `d1c52256c3e53a7042204de7e4c19b924a8a492886dcae8d9272ec8a785ee5c1`

若续跑 C1 得到明确加速，下一步才应补同拓扑 C2/B2，再冻结同一候选执行 `B1 -> C1 -> C2 -> B2` 的 loss、PLY、全 rank/field gradient 和 candidate-repeat 门；在此之前不应写“论文级”“无损”或正式 speedup claim。
