# SAGE：面向 3DGS 的前后向语义非对称通信

## 一句话说明

SAGE（Semantic-Asymmetric Gaussian Exchange）的核心思想是：**根据数据在前向和反向中的真实生命周期设计不同的通信载荷，而不是让反向机械地复用前向的数据格式。**

## 问题

在多机 3D Gaussian Splatting 中，不同 GPU 需要交换 screen-space Gaussian。当前路径包含两类数据：

- 9 个可微列：`means2D + rgb + conic_opacity`；
- 2 个仅供前向渲染使用的辅助列：`radii + depth`。

前向渲染需要全部 11 列，但反向传播只需要前 9 列的梯度。原实现分别交换可微数据和辅助数据，同时逐 camera 进行 gather/cat，造成多次 collective、较多 kernel launch 和额外的打包开销。在 2 机 16 卡上，这一整段位于同步训练的临界路径。

## 核心观察

将单行通信数据写成：

\[
X_{fwd}=[X_{diff},X_{aux}],\qquad |X_{diff}|=9,\ |X_{aux}|=2
\]

其中 `X_diff` 参与 autograd，`X_aux` 只影响前向渲染。因此反向所需载荷为：

\[
G_{bwd}=\frac{\partial L}{\partial X_{diff}}
\]

而不需要传输 `X_aux` 对应的梯度。也就是说，正确的通信 schema 天然是：

- forward：11 列；
- backward：9 列。

这种不对称性来自计算图语义，不依赖经验阈值，也不需要剪枝、量化或改变数值类型。

## 方法

SAGE 使用一个自定义 autograd all-to-all：

1. 按目标 peer 聚合所有 camera 的 Gaussian 行，并保持原有的 source/peer/camera 行序；
2. 将 9 个可微列和 2 个辅助列合并成一次 11-column forward all-to-all；
3. 接收端恢复各 camera 的数据，辅助列在前向消费后 detach；
4. backward 只提取前 9 列梯度，并执行一次 9-column reverse all-to-all；
5. 不删除任何 Gaussian 行，不改变值、dtype 或训练目标。

旧路径与 SAGE 的区别可以概括为：

```text
旧路径：forward A2A(9列) + forward A2A(2列) + backward A2A(9列)
SAGE ：forward A2A(11列)                  + backward A2A(9列)
```

它优化的不只是网络字节，还包括逐 camera gather/cat、collective 启动和 autograd 通信编排，因此更适合通信频繁、world size 较大的 3DGS 训练。

## 为什么适合作为论文优化点

这个点具有清晰的“观察—设计—收益”链条：

- 观察：3DGS 的交换张量中混合了可微状态与 forward-only 状态；
- 设计：根据 autograd liveness 构造前后向不对称的通信 schema；
- 特点：不依赖有损压缩，且能够保持前向输入的行和值不变；
- 收益：同时减少 collective 数量和 Python/CUDA 通信编排开销；
- 推广性：同样适用于包含 differentiable state 与 auxiliary metadata 的其他分布式渲染或稀疏训练系统。

它比“把两个通信操作合并”更有研究含义：**SAGE 将通信格式从固定张量布局提升为由计算阶段和梯度依赖共同决定的系统设计。**

## 当前实验结果

实验使用 2 台机器、每台 8 张 NVIDIA H20，`world_size=16`。相对于已经包含 `combined_optimizations` 的 `normal dynamic default` 基线：

| 指标 | baseline | SAGE | 变化 |
|---|---:|---:|---:|
| 16-rank critical step mean | 72.498507 ms | 71.118231 ms | `1.019408x` |
| apparent communication | 14.695427 ms | 11.908795 ms | `-18.96%` |
| forward pack | 0.818810 ms | 0.417135 ms | `-49.06%` |
| backward A2A collective | 6.124718 ms | 4.582784 ms | `-25.18%` |

正式顺序为 `B1 -> C1 -> C2 -> B2`，两个 SAGE arm 均快于两个 baseline arm。因此可以写成“在当前 2n16 quick contract 下获得稳定的增量性能收益”。

## 可直接用于论文的方法描述

> We observe that screen-space Gaussian exchange exhibits asymmetric data liveness across training stages: forward rendering consumes both differentiable Gaussian states and auxiliary visibility metadata, whereas backward propagation only requires gradients of the differentiable states. Based on this observation, we propose SAGE, a semantic-asymmetric exchange primitive that coalesces all forward states into a single peer-major all-to-all while projecting the reverse communication onto the differentiable subspace. SAGE preserves the original forward values and row order without pruning or quantization, and reduces both collective orchestration and backward communication overhead.

对应的中文表述：

> 我们发现，screen-space Gaussian 交换在训练的前向与反向阶段具有不同的数据存活语义：前向渲染同时依赖可微 Gaussian 状态和辅助可见性元数据，而反向传播只需要可微状态的梯度。基于这一观察，我们提出 SAGE，将所有前向状态按 peer 合并为一次 all-to-all，并将反向通信投影到可微子空间。SAGE 不进行剪枝或量化，保持前向数值和行序不变，同时降低 collective 编排和反向通信开销。

## 当前论文表述边界

目前可以写：

- SAGE 的动机、设计和通信复杂度；
- 2n16 上通信阶段下降 `18.96%`；
- 相对当前 combined baseline 的稳定增量加速 `1.019408x`。

目前不能写：

- “严格无损”或“与基线数值等价”；
- 把历史 original-to-combined 的 `2.20812x` 与本轮 `1.019408x` 直接相乘；
- 将单场景、1024 iteration、关闭 densification 的结果当成完整论文主表。

原因是当前全秩梯度和最终 PLY 的 baseline-repeat envelope 门禁尚未通过。方法点本身已经成立，但最终论文 claim 仍需完成数值稳定性修复、完整训练和多场景验证。

## fused-only 因果消融（2026-08-03）

为了验证收益究竟来自普通 collective fusion，还是来自完整语义路径，后续剥离了
visibility-invariant route reuse，只保留 forward 11 列、backward 9 列的 fused schema，
并重新执行 2x8 H20 `B1 -> C1 -> C2 -> B2`：

| 候选 | critical mean | speedup | apparent communication | 是否两次均快于基线 |
|---|---:|---:|---:|---|
| 完整 SAGE | 71.118231 ms | 1.019408x | -18.96% | 是 |
| fused-only | 72.285099 ms | 1.002589x | -14.61% | 否 |

fused-only 的 pack 下降 `48.84%`、backward collective 下降 `27.37%`，但大部分 phase
收益被 route、size/arrival wait 与 render skew 遮蔽。这项负消融反而强化了论文机制：
SAGE 不是普通的“两次通信合成一次”，而是由 autograd liveness、peer-major layout 和
rasterizer visibility invariant 共同定义的临界路径重构。

同时，fused-only 的严格梯度门仍失败；去掉 route reuse 后 candidate-repeat 最坏 ratio
从 `359.65x` 降到 `24.06x`，但仍有 `205/384` 个 key 超出 baseline-repeat envelope。
因此这项消融不能解除上面的严格正确性边界。

## 实现与完整证据

- 核心实现：`gaussian_renderer/fused_screen_exchange.py`
- 集成位置：`gaussian_renderer/__init__.py`
- 分布式合同测试：`tests/test_fused_screen_exchange_distributed.py`
- 完整 2n16 报告：`exp/comm_bottleneck_2n16_20260802/RESULTS.md`
- fused-only 因果复验：`exp/comm_bottleneck_2n16_20260803/RESULTS.md`
