# Grendel-GS 2 机 16 卡通信瓶颈与 SAGE 原型实验报告

日期：2026-08-02

## 结论先行

本轮完成了真实 2 机 16 卡 H20 环境上的瓶颈剖析、优化实现、正反向通信单测、四臂性能复验和全秩梯度门禁。

得到的可重复性能结论是：在当前已经包含 `combined_optimizations` 的 `normal dynamic default` 基线上，SAGE 原型把每批次的 16-rank 临界步均值从 `72.498507 ms` 降到 `71.118231 ms`，增量加速 `1.019408x`，等价于吞吐从 `220.694` 提升到 `224.978 images/s`（`+1.9408%`）。候选两次均快于基线两次。其主要机制证据是：

- apparent communication：`14.695427 -> 11.908795 ms`，下降 `18.96%`；
- 前向 screen-space A2A 全段：`8.570709 -> 7.326011 ms`，下降 `1.244698 ms`；
- 打包：`0.818810 -> 0.417135 ms`，下降 `49.06%`；
- 反向 A2A collective：`6.124718 -> 4.582784 ms`，下降 `25.18%`。

但是，**当前结果不能称为“无损”，也还不是可以直接写成论文最终主表的完整结论**。虽然相机顺序一致、loss 的跨臂差异落在基线 repeat 噪声内，但最终 PLY 的 `scale`、`rotation` 超出基线 repeat envelope；更严格的全秩梯度门禁也失败，并且 candidate repeat 自身同样失败。最坏点为 `iteration=993, rank=7, field=scaling, index=[73324, 0]`，跨臂差异为基线 repeat 最大差异的 `359.86165x`。这说明目前只能把 SAGE 视为一个有稳定性能收益、机制证据充分的研究原型，不能宣称严格语义无损。

## 可讲故事的创新点：SAGE

建议名称：**SAGE — Semantic-Asymmetric Gaussian Exchange（语义非对称 Gaussian 交换）**。

核心观察不是笼统的“通信占比高”，而是 screen-space Gaussian 交换具有阶段语义不对称性：

1. 前向渲染需要 11 个 float32 列：9 个可微列 `means2D + rgb + conic_opacity`，以及 2 个只在前向消费的辅助列 `radii + depth`。
2. 反向只需要传回前 9 个梯度列；辅助列不应进入反向负载。
3. 旧路径把前向数据拆成一次可微 A2A 和一次辅助 A2A，且路由、逐 camera gather/cat 和 collective launch 都位于临界路径。
4. 当一张 camera 只有一个 owner 时，rasterizer preprocess 已经生成了与 image-overlap 一致的 `radii > 0` 可见性不变量，无需再次执行 rectangle-route 判断。

SAGE 原型因此包含三个互相配合的设计：

- **stage-asymmetric schema**：前向合并并发送 11 列，反向只发送 9 列；不剪行、不量化、不改 dtype；
- **peer-major coalescing**：每个 peer 只打包一次，在 source/peer/camera 内保持旧路径的稳定行序；
- **visibility-invariant route reuse**：单 owner camera 直接复用 `radii > 0`，删除冗余路由 kernel。

这个故事比“把两个 collective 合并”更完整：优化对象是由 autograd 语义、数据生命周期和 rasterizer 不变量共同定义的分布式临界路径。当前性能数据支持这个机制，但严格正确性数据同时限定了论文主张的边界。

## 实验合同

| 项目 | 值 |
|---|---|
| 拓扑 | `2 nodes x 8 GPUs = world_size 16` |
| 节点 | `28.49.39.244`, `29.162.234.163` |
| GPU | 每节点 `8 x NVIDIA H20` |
| 网络 | `bond1`, `mlx5_bond_1..8`, RDMA enabled |
| 场景 | DL3DV `032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7` |
| 初始化 | `.../trained_3dgs/dl3dv/032dee9f_30k/point_cloud/iteration_30000` |
| 训练合同 | `iterations=1024`, `bsz=16`, `num_train_cameras=64`, `disable_auto_densification` |
| 基线 | `--combined_optimizations`，保留 `normal dynamic default` |
| 候选 | 基线 + `--fused_screen_exchange --compact_single_owner_route` |
| 性能采样 | warmup 20 batches，随后 40 batches；每批取 16 ranks 最大 step time |
| 正式顺序 | `B1 -> C1 -> C2 -> B2` |
| 梯度快照 | iteration `1, 513, 993, 1009`；16 ranks；6 个 Gaussian 参数域 |
| Git HEAD | `f5789c08d6a5ad996a2658579530dc60f94997ec` |
| gpu-list SHA256 | `72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37` |

节点来自每次 launch 前的只读并发扫描；两台节点当时各有 8 张 clean GPU。没有清理或终止任何其他用户进程。`gpu-list.txt` 被当作实时清单，所有正式 arm 绑定到上表 SHA256。

正式性能四臂使用相同 Python 源码与同一个 rasterizer 二进制：

| 对象 | SHA256 |
|---|---|
| `arguments/__init__.py` | `b9d4d656d8cbb4b10efbcbd451d91d08d09025b67f3cdeaa4a34896c19033b20` |
| `utils/profile_phases.py` | `7af915687616aa25e917c4154c77c99ffe50a06aa88e227161802e1974dc8a93` |
| `gaussian_renderer/__init__.py` | `a28031b627048ed53cef343a712aa7cbecfb42596cb4d2c5c5cb0400379bc48c` |
| `gaussian_renderer/workload_division.py` | `beb063f6408b446b09dea0ac7dd29f9a8ccd1d0e2bf00e8fd4fb4bee637232e0` |
| `gaussian_renderer/fused_screen_exchange.py` | `0385f90cac48a67f0f8257538b2383939b8fb645d180d565615db4f74b714b57` |
| rasterizer `.so` | `163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212` |

梯度诊断是在性能四臂之后加入的 default-off 观测钩子；通信候选源码和 rasterizer 未变。诊断附加源码哈希为：

- `train_internal.py`: `90afe2ab90102c285ad5d98b74d9db3beb1e252040a3003d79263624bf310786`
- `utils/gaussian_gradient_snapshot.py`: `45add454012639dfbf33bdf60806d97764f2ff8f5b8f8ec765c2ba826ed1e1ef`

## Profile：通信时间究竟花在哪里

普通 phase profile 给出的基线 apparent communication 约为 `15.29 ms/step`，约占 `72.99 ms` 临界步的 `21%`。这里的 apparent communication 不是纯网络传输，而是 `route + size exchange + pack + collective + unpack + backward A2A` 的组合。

为了把“等待慢 rank”与“实际 collective”拆开，在 diagnostic-only 的 `--profile_imbalance` 模式中，在前向和反向 A2A 入口增加了 barrier：

| diagnostic phase | baseline (ms) | fused (ms) | 解释 |
|---|---:|---:|---|
| forward arrival wait | 0.472647 | 0.271323 | 前向到达偏斜较小 |
| forward collective | 2.027418 | 1.997205 | 11 列融合后的前向传输近似不变 |
| backward arrival wait | 4.798672 | 4.816417 | 最大等待没有被 payload 优化解决 |
| backward collective | 3.639879 | 1.941168 | 自定义反向 9 列交换显著下降 |
| local route | 3.903712 | 3.869062 | fused 本身不解决路由 |
| pack | 0.862251 | 0.445717 | peer-major 打包几乎减半 |

反向 arrival wait 与前向 render 的 rank 相关系数约为 `-0.9529`：较早完成 render 的 rank 会在反向 A2A 前等待约 7 ms。因而原始“通信瓶颈”可分成三类：

- 网络/collective 数据移动；
- route、gather、cat 等通信编排；
- render 引起的 rank arrival skew。

本轮 SAGE 解决了前两类中可由数据语义消除的部分；约 `4.8 ms` 的反向等待仍是后续 critical-path scheduling 的空间。

GPU kernel profile 会扰动步时，因此只用于结构归因，不参与正式加速比。不同 rank 上的 GPU self-time 组成大致为：rasterizer render `38%–42%`、SSIM convolution `16%–17%`、NCCL/communication `13%–17%`、gather/cat/copy `5%–6%`。这与 phase 结论一致：下一个大问题是渲染负载偏斜，而不是继续无条件压缩网络字节。

## 正式性能结果

临界步定义：对每个采样 batch，取 16 个 rank 的 step time 最大值，再对 40 个 batch 统计。它反映同步训练真实关键路径，不用 rank-average 掩盖 straggler。

| arm | role | port | critical mean (ms) | median (ms) | p90 (ms) | max (ms) |
|---|---|---:|---:|---:|---:|---:|
| B1 | normal | 29840 | 72.442801 | 72.086643 | 73.957734 | 75.851360 |
| C1 | fused_route | 29841 | 70.966619 | 70.729233 | 72.733563 | 74.818690 |
| C2 | fused_route | 29842 | 71.269843 | 70.997326 | 73.290368 | 75.448870 |
| B2 | normal | 29843 | 72.554213 | 72.362930 | 74.126402 | 82.310050 |

聚合合同和结论：

- denominator 是 `mean(B1, B2)`，即当前优化基线，不是历史原始仓库；
- mean：`72.498507 -> 71.118231 ms`，`1.019408x`；
- median：`72.224787 -> 70.863279 ms`，`1.019213x`；
- `max(C1_mean, C2_mean) < min(B1_mean, B2_mean)`，两次候选与两次基线均不重叠；
- 由 critical mean 换算的批吞吐：`220.694 -> 224.978 images/s`。

40-batch quick makespan 的 arm 平均为 `6.5410 -> 6.0115 s`，约 `1.0881x`；它包含初始化/收尾且样本短、波动大，只作为次级观察，不作为主加速比。

### 正式 phase 均值

| phase | baseline avg (ms) | candidate avg (ms) | delta | 相对变化 |
|---|---:|---:|---:|---:|
| full forward A2A span | 8.570709 | 7.326011 | -1.244698 | -14.52% |
| local2j route | 3.803407 | 3.585333 | -0.218074 | -5.73% |
| pack | 0.818810 | 0.417135 | -0.401675 | -49.06% |
| forward collective | 2.137187 | 1.992349 | -0.144838 | -6.78% |
| backward collective | 6.124718 | 4.582784 | -1.541934 | -25.18% |
| apparent communication | 14.695427 | 11.908795 | -2.786632 | -18.96% |

phase 的下降大于端到端 `1.380276 ms`，说明被减少的通信时间有一部分与其他 GPU 工作重叠，或者暴露为新的同步等待；这也是必须以 16-rank critical step 为主指标的原因。

## 正确性与失败边界

### Camera 与 loss

- 四臂的 1024-camera 顺序完全一致；
- baseline repeat `B1/B2`：loss mean abs `1.62207e-5`，max abs `7.86e-4`；
- candidate repeat `C1/C2`：mean abs `7.73145e-6`，max abs `2.69e-4`；
- `B1/C1`：mean abs `1.32373e-5`，max abs `2.77e-4`；
- `B2/C2`：mean abs `1.95391e-5`，max abs `6.84e-4`。

因此 loss-only envelope gate 通过，但这不足以称为无损。

### 最终 PLY

每个 pair 比较 16 ranks、总计 `1,505,936` vertices，并按 `xyz/f_dc/f_rest/opacity/scale/rotation` 聚合。

严格 envelope gate 失败：

- `scale`：baseline repeat max `0.83599663`，cross-arm max `0.83924484`；最坏位置 `B1/C1 rank=4, field=scale_1, row=90910`；
- `rotation`：baseline repeat max `0.22865896`，cross-arm max `0.24248408`；最坏位置 `B1/C1 rank=6, field=rot_2, row=31686`；
- candidate repeat 也在 `f_dc` 和 `opacity` 超出 baseline repeat，分别为 `0.4903779 > 0.4868581` 和 `8.1413729 > 8.0546768`。

### 全秩梯度

梯度在 batch-size normalization 之后、optimizer step 之前抓取。每个 pair 比较 `4 iterations x 16 ranks x 6 fields = 384` 个 topology-matched keys；门限是同一 iteration/rank/field 的 `B1/B2` 最大绝对差异。

| gate | 结果 |
|---|---|
| exact-equal keys | 所有 pair 均为 `0/384`，基线本身不是 bitwise deterministic |
| cross-arm within baseline repeat envelope | FAIL，两个 cross pair 合计 `489` 个失败 key |
| candidate repeat within baseline repeat envelope | FAIL，`262/384` 个失败 key |
| strict all-rank gradient gate | **FAIL** |

最坏 cross-arm 失败：

| iteration | rank | field/index | observed max abs | baseline repeat max abs | ratio |
|---:|---:|---|---:|---:|---:|
| 993 | 7 | `scaling[73324,0]` | 6.3159257e-4 | 1.7550983e-6 | 359.86165x |
| 993 | 7 | `rotation[73324,0]` | 1.2473266e-3 | 9.3269900e-6 | 133.733x |
| 993 | 8 | `scaling[11951,1]` | 2.3807036e-4 | 2.1827181e-6 | 109.071x |
| 993 | 7 | `xyz[73324,*]` | 1.4268385e-3 | 1.7263781e-5 | 82.649x |
| 513 | 4 | `rotation[47833,0]` | 2.2728655e-4 | 1.1029028e-5 | 20.608x |

candidate repeat 的最坏项同样出现在 `iteration=993, rank=7, scaling[73324,0]`，ratio `359.651x`。因此目前无法把差异简单归因于一个固定的跨臂语义错误；候选执行路径还放大了数值调度非确定性。无论原因是哪一种，严格门禁的客观结论都是失败。

## 负结果与被否决方向

| 方向 | 结果 | 结论 |
|---|---|---|
| 初版 `all_to_all_single` 融合 | critical mean `83.46 ms` | 明显更慢，否决 |
| list A2A 但保留全局 cat | `78.48 ms` | 打包仍在临界路径，否决 |
| 强制 dynamic camera split (`elastic_c1`) | `73.035 ms` vs 邻近 normal `72.434 ms` | `0.83%` 更慢；size exchange 和 halo 成本上升 |
| `fused_elastic_c1` | `71.670 ms` | 与 fused 候选接近，未得到额外收益 |
| 仅 visibility route reuse | `72.073 ms` vs `72.434 ms` | 只有约 `0.5%`，适合作为组合微优化 |
| Python batched `nonzero` | local2j `3.555 ms` vs `3.519 ms` | 无收益，回退 |
| native CUB compaction | local2j `3.577 ms`，critical `71.447 ms` | 无收益，源码已回退 |

`fused_list_c2` 因 tuple/list 接口错误而失败，修复后才进入后续候选；`fused_route_native_dev1` 因 Python `NameError` 在全部 ranks 同构失败，没有性能数据。失败产物被保留，native C++/CUDA 源码已完全回滚，submodule source tree 当前为 clean。

## 历史总加速的正确口径

仓库已有一组独立的历史 true-original 对比：原始 worktree `168.229673 ms`，当时的 current combined candidate `76.186809 ms`，critical mean 为 `2.20812x`。该证据位于：

`../original_to_combined_quick_2n16_20260801_234210/RESULTS.md`

它是旧的、独立的 performance-only paired contract，且严格无损门禁失败。本轮 `1.019408x` 的 denominator 是当前 combined baseline，节点/二进制/冻结合同也不同。因此：

- 可以分别报告“历史 original-to-combined `2.20812x`”和“本轮 SAGE-over-combined `1.019408x`”；
- 不能直接相乘并把结果称为本轮验证过的 total speedup；
- 两组结果都不能据此宣称无损。

## 代码与观测工具

主要实现：

- `gaussian_renderer/fused_screen_exchange.py`：自定义 autograd，forward 11 列、backward 9 列；
- `gaussian_renderer/__init__.py`：peer-major pack、一次 fused forward exchange、按 source/camera 稳定解包；
- `gaussian_renderer/workload_division.py`：单 owner 的 preprocess visibility invariant reuse；
- `utils/profile_phases.py`：前/反向 wait 与 collective 拆分；
- `utils/gaussian_gradient_snapshot.py`：default-off 的全参数梯度 dump/hash；
- `train_internal.py`：在 `post_bsz_pre_step` 位置接入快照；
- `tests/test_fused_screen_exchange_distributed.py`：2-GPU NCCL 前向值与反向 9/11 梯度合同；
- `tests/test_combined_optimizations.py`：默认关闭、参数依赖和 route invariant 单测。

SAGE 与梯度快照均为 opt-in；`--combined_optimizations` 本身没有偷偷启用候选。`--no_heuristics_update` 没有用于正式基线或候选。

## 复现命令与产物

GPU 扫描：

```bash
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python -P \
  /root/.codex/skills/find-available-gpus/scripts/scan_gpu_list.py \
  --ports 29840,29841,29842,29843
```

正式性能序列：

```bash
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh normal 29840 \
  exp/comm_bottleneck_2n16_20260802/formal_b1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh fused_route 29841 \
  exp/comm_bottleneck_2n16_20260802/formal_c1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh fused_route 29842 \
  exp/comm_bottleneck_2n16_20260802/formal_c2
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh normal 29843 \
  exp/comm_bottleneck_2n16_20260802/formal_b2
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_2n16_20260802/analyze_formal.py
```

正式梯度序列：

```bash
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh grad_normal 29844 \
  exp/comm_bottleneck_2n16_20260802/grad_b1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh grad_fused_route 29845 \
  exp/comm_bottleneck_2n16_20260802/grad_c1
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh grad_fused_route 29846 \
  exp/comm_bottleneck_2n16_20260802/grad_c2
bash exp/comm_bottleneck_2n16_20260802/launch_profile_arm.sh grad_normal 29847 \
  exp/comm_bottleneck_2n16_20260802/grad_b2
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_2n16_20260802/analyze_gradients.py
```

注意：上面是已经执行过的原始命令。重新执行时应使用新的端口和新的输出目录，避免与冻结产物混写；每个 launch 前都要重新读取并扫描 live `gpu-list.txt`。

关键证据目录：

- `formal_b1/`, `formal_c1/`, `formal_c2/`, `formal_b2/`：每臂 16 个 phase JSON、16 个 rank log 和 16 个最终 PLY；
- `grad_b1/`, `grad_c1/`, `grad_c2/`, `grad_b2/`：每臂 64 个 `.pt` 与 64 个 manifest；
- `imbalance_both/`, `fused_imbalance/`：wait/collective 拆分；
- `kernels/`：16-rank kernel profile；
- `elastic_c1/`, `fused_elastic_c1/`, `route_c1/`：算法消融；
- `fused_route_batched_dev1/`, `fused_route_native_dev1/`, `fused_route_native_dev2/`：路由压缩开发边界；
- `analyze_formal.py`, `analyze_gradients.py`：拓扑匹配的分析程序；
- 每个成功正式 arm 的两个 `launcher_logs/node_rank*.status` 都为 `0`。

## 距离论文级完整成果还差什么

### 2026-08-03 fused-only 因果复验

后续复验剥离了 `--compact_single_owner_route`，只保留
`--fused_screen_exchange`，并重新完成 `B1 -> C1 -> C2 -> B2`。结果为：

- critical-step mean `72.472211 -> 72.285099 ms`，仅 `1.002589x`，arm 区间重叠；
- apparent communication `14.787019 -> 12.626737 ms`，下降 `14.61%`；
- pack 下降 `48.84%`，backward collective 下降 `27.37%`；
- fused-only candidate-repeat 梯度失败 key 从完整候选的 `262` 降到 `205`，最坏 ratio
  从 `359.65x` 降到 `24.06x`，但严格门仍失败。

这项消融说明：纯 collective/schema fusion 能减少通信 phase，却不足以稳定缩短
critical path；完整 SAGE 的 visibility-invariant route reuse 是将 phase 节省转化为
端到端收益的协同部分，同时也是当前数值离群需要继续定位的边界。完整证据和复现命令见
`exp/comm_bottleneck_2n16_20260803/RESULTS.md`。

当前已经具备可写成论文方法节和机制实验的原型：明确的问题分解、SAGE 方法、端到端稳定正收益、通信 phase 的显著下降、正负消融和严格失败边界。但要成为论文主结论，至少还需要：

1. 找到 candidate repeat 在 `iteration=993, rank=7, row=73324` 放大分歧的根因，修复后重新完成同一 frozen `B1 -> C1 -> C2 -> B2` 和全秩梯度门禁；
2. 在保留 `normal dynamic default` 的完整训练合同上验证，而不是只用 1024-iteration/no-densification quick contract；
3. 扩展到多场景和至少两个多机拓扑，报告 critical-step、吞吐、质量和显存；
4. 针对仍存在的约 `4.8 ms` backward arrival skew，设计由可预测 render cost 驱动的 critical-path scheduler，而不是已经证伪的无条件 camera split。

因此本轮最准确的状态是：**通信瓶颈已被定量分解，SAGE 原型已实现并获得稳定的 `1.019408x` 增量加速，但严格无损和论文最终证据尚未通过。**
