# Grendel-GS 通信瓶颈定量判断报告

日期：2026-08-04

## 1. 结论

如果“通信是瓶颈”被定义为“通信占据系统训练步时的大头，或超过总时间的 50%”，那么这个判断在当前测试合同下**不成立**。

当前数据支持的准确结论是：

> 在 DL3DV032、2 机 16 卡 H20 的当前优化基线上，screen-space Gaussian 通信相关路径约占稳态训练步的 `21%`，是重要的次级瓶颈，但不是占大头的主导瓶颈。GPU kernel 归因中，rasterizer render 平均占 `41.225%`，明显高于 NCCL/communication 的 `13.421%`。同时，通信 span 中还包含由 rank 渲染负载不均引起的等待，因此不能把测到的全部通信相关时间解释成纯网络传输。

从下一步优化优先级看，应把当前系统描述为“渲染计算、rank 负载偏斜和通信编排共同构成的混合瓶颈”，而不是“网络通信占大头”。

## 2. 实验合同

| 项目 | 配置 |
|---|---|
| 拓扑 | `2 nodes x 8 GPUs = world_size 16` |
| GPU | 每节点 `8 x NVIDIA H20` |
| 节点 | `28.49.39.244`, `29.162.234.163` |
| 网络 | `bond1`, `mlx5_bond_1..8`, RDMA enabled |
| 场景 | DL3DV `032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7` |
| 初始化 | `trained_3dgs/dl3dv/032dee9f_30k/point_cloud/iteration_30000` |
| 训练长度 | `1024 iterations` |
| Batch size | `16` |
| 训练相机 | `64` |
| Densification | 关闭 |
| 被测基线 | `--combined_optimizations`，保留 `normal dynamic default` |
| 明确未启用 | `--no_heuristics_update` |
| Phase profile | warmup 20 batches，随后采样 40 batches |
| 临界步定义 | 每个 batch 取 16 ranks 的最大 step time，再对 40 batches 求均值 |

这里的基线是当前已经优化过的 combined baseline，不是历史原始仓库。因此，本报告回答的是“当前 2 机 16 卡系统中通信是否占大头”，不能直接外推为历史原始版本或其他拓扑的结论。

## 3. 测量方法与口径

本次判断使用三种互补口径：

1. **普通 phase profile**：使用互斥的顶层训练阶段统计总步时，并在前向和反向中记录嵌套通信 span。该模式不在训练步内部插入额外同步，用于正式时间占比。
2. **barrier imbalance profile**：在 collective 入口前插入 barrier，把 arrival wait 和 collective 数据移动近似拆开。该模式会改变原始调度，只用于诊断，不能用于正式加速比。
3. **GPU kernel profile**：按 rasterizer、SSIM、NCCL 等功能组统计 GPU self-time，用于结构归因。由于 kernel 可重叠且 profiler 会扰动运行，self-time 百分比不是端到端 wall-time 百分比。

普通 profile 中的 apparent communication 定义为：

```text
apparent communication
    = forward A2A 完整阶段
    + backward A2A span
```

其中不仅包含 NCCL collective，还包含 route、size exchange、gather、pack、unpack，以及 collective 入口前因慢 rank 产生的等待。

## 4. 普通运行的具体数据

16 个 rank 的原始 phase JSON 重新聚合结果如下：

| 指标 | 实测值 |
|---|---:|
| 16-rank critical-step mean | `72.993080 ms` |
| 16-rank rank-average step mean | `72.685572 ms` |
| apparent communication | `15.291849 ms` |
| apparent communication / critical step | `20.9497%` |
| apparent communication / rank-average step | `21.0384%` |

因此，无论采用 critical-step denominator 还是 rank-average denominator，通信相关路径都约为 `21%`，远未达到“占大头”所要求的 50% 以上。

### 4.1 顶层训练阶段

| 阶段 | rank-average 时间 | 相对 critical-step 的参考比例 | 说明 |
|---|---:|---:|---|
| forward preprocess | `2.540293 ms` | `3.48%` | Gaussian 预处理 |
| forward A2A | `8.686473 ms` | `11.90%` | 包含通信编排和 collective |
| forward render | `14.589197 ms` | `19.99%` | 仅前向渲染，不含反向 rasterizer |
| loss | `9.013196 ms` | `12.35%` | 主要包括 SSIM 等计算 |
| backward | `33.527259 ms` | `45.93%` | 包含反向渲染、loss backward 和反向 A2A |
| finish strategy | `1.350733 ms` | `1.85%` | 策略收尾与控制路径 |

注意：`backward` 已经包含下面单独列出的 `backward A2A span`，不能把两者再次相加。

### 4.2 screen-space 通信路径细分

| 子阶段 | 时间 | 性质 |
|---|---:|---|
| local2j route | `3.833252 ms` | 路由和 destination mask 计算 |
| size exchange | `0.934457 ms` | 大小矩阵交换及相关等待 |
| gather + pack | `0.832637 ms` | 本地数据重排与打包 |
| forward collective | `2.174239 ms` | 前向 A2A span |
| unpack | `0.187855 ms` | 接收数据拆分和拼接 |
| backward A2A span | `6.605376 ms` | 包含反向 collective 及 arrival skew |
| apparent communication 合计 | `15.291849 ms` | 约占训练步 `21%` |

这张表说明，把 `15.291849 ms` 全部称为“网络传输”是不准确的。仅前向 route、size、pack、unpack 就已经占据数毫秒；正常模式下的反向 A2A span 还会吸收慢 rank 到达前的等待。

## 5. 纯 collective 与 arrival skew 的诊断

在 diagnostic-only 的 barrier profile 中，基线结果为：

| 诊断项 | 16-rank 平均时间 | rank 范围 |
|---|---:|---:|
| forward arrival wait | `0.472647 ms` | `0.366690–0.643698 ms` |
| forward collective | `2.027418 ms` | `1.858870–2.224861 ms` |
| backward arrival wait | `4.798672 ms` | `3.812058–7.090702 ms` |
| backward collective | `3.639879 ms` | `3.326890–3.994294 ms` |
| local route | `3.903712 ms` | `3.801416–4.005961 ms` |
| pack | `0.862251 ms` | `0.778094–0.977764 ms` |

由此可得到两个重要观察：

- barrier 后测得的前后向 collective 合计约为 `5.667297 ms`。若仅用于量级参考，相当于普通 `72.993080 ms` 临界步的约 `7.76%`，明显低于 apparent communication 的 `21%`。
- 前后向 arrival wait 合计约为 `5.271320 ms`，其中 backward arrival wait 为 `4.798672 ms`，部分 rank 达到 `7.090702 ms`。

前向 render 时间和 backward arrival wait 的 rank 相关系数约为 `-0.9529`：较早完成 render 的 rank 会在反向 collective 前等待慢 rank。因此，这部分表面上的“通信时间”实际上主要来自渲染负载偏斜。

barrier profile 的 critical-step mean 为 `76.365579 ms`，高于普通 profile 的 `72.993080 ms`。这也直接说明 barrier 改变并扰动了系统调度，所以这里只用它拆分机制，不用它建立正式时间占比或加速比。

## 6. GPU kernel 归因

对 16 个 rank 的 kernel profile 文本重新聚合，得到：

| GPU self-time 功能组 | 16-rank 平均时间 | 平均占比 | rank 占比范围 |
|---|---:|---:|---:|
| rasterizer render | `56.253875 ms/step` | `41.225%` | `37.95%–45.51%` |
| SSIM convolutions | `23.572563 ms/step` | `17.271%` | `16.09%–18.43%` |
| NCCL/communication | `18.393625 ms/step` | `13.421%` | `9.46%–16.97%` |
| gather/cat/copy | `8.368438 ms/step` | `6.132%` | `4.91%–6.68%` |
| elementwise/reduce | `6.432500 ms/step` | `4.713%` | `4.39%–4.95%` |
| rasterizer preprocess | `2.557875 ms/step` | `1.872%` | `1.51%–2.20%` |

GPU self-time 可以因为并行 stream、嵌套事件和 profiler 扰动而大于 wall-clock step，因此不能把这里的毫秒数直接与 `72.993080 ms` 相加。这里最有价值的是同一口径下的组成关系：

```text
rasterizer render 41.225%
    > SSIM 17.271%
    > NCCL/communication 13.421%
```

所以，从 GPU kernel 结构看，当前最大的功能组是 rasterizer render，而不是 NCCL。

## 7. 通信优化的因果消融

为了验证“通信降低是否会直接转化为端到端收益”，进一步运行了只保留 `--fused_screen_exchange` 的 fused-only 四臂实验。

### 7.1 fused-only 正式性能

| arm | role | critical mean |
|---|---|---:|
| B1 | normal | `72.532970 ms` |
| C1 | fused-only | `72.698053 ms` |
| C2 | fused-only | `71.872145 ms` |
| B2 | normal | `72.411452 ms` |

聚合结果：

| 指标 | 基线 | fused-only | 变化 |
|---|---:|---:|---:|
| apparent communication | `14.787019 ms` | `12.626737 ms` | `-2.160282 ms`, `-14.61%` |
| critical-step mean | `72.472211 ms` | `72.285099 ms` | `-0.187112 ms` |
| 端到端 speedup | — | `1.002589x` | 两次 arm mean 区间重叠 |

通信 phase 减少了 `2.160282 ms`，但 critical step 只减少 `0.187112 ms`，约有 `91.3%` 的 phase 节省没有转化为临界路径缩短。原因包括与其他 GPU 工作重叠、未解决的 route/size 开销，以及 render skew 暴露出的同步等待。

这是一条很强的反证：如果纯通信真是当前系统的主导瓶颈，那么显著降低通信 phase 后，应当看到更稳定、更接近相同比例的端到端收益；实际结果并非如此。

### 7.2 完整 SAGE 的对照

完整 SAGE 同时包含 fused schema、peer-major coalescing 和 visibility-invariant route reuse：

| 指标 | combined baseline | 完整 SAGE | 变化 |
|---|---:|---:|---:|
| apparent communication | `14.695427 ms` | `11.908795 ms` | `-18.96%` |
| pack | `0.818810 ms` | `0.417135 ms` | `-49.06%` |
| backward collective | `6.124718 ms` | `4.582784 ms` | `-25.18%` |
| critical-step mean | `72.498507 ms` | `71.118231 ms` | `1.019408x` |

完整路径能得到稳定的约 `1.94%` 端到端增益，而 fused-only 只有不稳定的约 `0.26%`。这说明端到端收益来自通信 schema、路由和调度路径的协同，而不是单纯减少网络传输。

完整 SAGE 的严格全秩梯度和最终 PLY 门禁尚未通过。因此，上述结果只能作为性能和机制证据，不能据此宣称该候选严格无损。

## 8. 最终判断

| 待判断命题 | 结论 | 证据 |
|---|---|---|
| “通信占训练时间的大头” | **不成立** | apparent communication 约为 `21%`，不是多数 |
| “纯网络传输是第一瓶颈” | **不成立** | barrier 诊断 collective 约 `5.67 ms`；GPU NCCL 平均约 `13.42%` |
| “通信是值得优化的重要部分” | **成立** | 通信相关路径约 `15.29 ms/step`，存在明确优化空间 |
| “当前最大 GPU 功能组是渲染” | **成立** | rasterizer render 平均占 GPU self-time `41.225%` |
| “负载不均被误算成了部分通信时间” | **成立** | backward arrival wait 平均 `4.798672 ms`，与 render 的 rank 相关系数约 `-0.9529` |
| “只降低通信就能显著加速系统” | **不成立** | fused-only 通信下降 `14.61%`，端到端仅 `1.002589x` 且 arm 区间重叠 |

推荐在报告或论文中使用以下表述：

> On the evaluated 2-node, 16-GPU H20 setup, screen-space Gaussian exchange accounts for approximately 21% of the steady-state training step. Communication is therefore a substantial optimization target, but it is not the dominant majority cost. Kernel attribution and barrier-based diagnostics identify rasterization and render-induced rank skew as larger critical-path factors.

对应中文表述：

> 在测试的 2 机 16 卡 H20 环境中，screen-space Gaussian 交换约占稳态训练步的 21%。因此通信是重要的优化对象，但并非占大头的主导成本；kernel 归因和 barrier 诊断进一步表明，rasterizer 渲染以及渲染负载不均导致的 rank 等待是更主要的临界路径因素。

不应使用“通信占系统绝大部分时间”或“当前系统是纯通信瓶颈”这样的表述。

## 9. 适用边界

本结论只对以下合同成立：

- 单一 DL3DV032 场景；
- 当前 combined optimized baseline；
- `2 x 8 H20` 拓扑；
- 1024-iteration、关闭 densification 的 quick contract；
- warmup 20、测量 40 batches 的稳态窗口。

尚未证明的范围包括：完整 30k 训练、多场景、1 机或 3/4 机拓扑、densification 活跃阶段，以及历史 true-original 版本。若要形成论文主结论，需要在这些范围上重新建立相同口径的 phase、kernel 和因果消融证据。

## 10. 证据路径

- 主实验报告：`exp/comm_bottleneck_2n16_20260802/RESULTS.md`
- 普通 phase 原始数据：`exp/comm_bottleneck_2n16_20260802/normal/phase_profile_ws=16_rk=*.json`
- barrier 诊断数据：`exp/comm_bottleneck_2n16_20260802/imbalance_both/phase_profile_ws=16_rk=*.json`
- kernel profile：`exp/comm_bottleneck_2n16_20260802/kernels/kernel_profile_ws=16_rk=*.txt`
- 正式四臂数据：`exp/comm_bottleneck_2n16_20260802/formal_{b1,c1,c2,b2}/`
- fused-only 因果复验：`exp/comm_bottleneck_2n16_20260803/RESULTS.md`
- phase profiler 定义：`utils/profile_phases.py`
- 正式分析程序：`exp/comm_bottleneck_2n16_20260802/analyze_formal.py`
