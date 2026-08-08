# Grendel-GS 融合优化：公开实现与合并指南

> **English summary.** This fork publishes a composable Python/CUDA
> optimization stack for Grendel-GS. The headline quick-paired result is
> `2.20812x` critical-step-mean speedup on 2 nodes / 16 H20 GPUs. It is not a
> strict lossless claim. Python integration lives on `main`; the customized
> rasterizer history is published in the same repository on the `rasterizer`
> branch and is checked out through the submodule pointer.

## 1. 这个仓库公开了什么

这不是只保留一个“最快命令”的结果仓库，而是把融合思路拆成可独立阅读、
测试和合并的边界：

| 层次 | 主要内容 | 入口 |
|---|---|---|
| Python 组合开关 | 统一启用互补优化，保持 normal-dynamic 负载反馈 | `--combined_optimizations` |
| 分布式渲染/通信 | SSIM halo、空 A2A 边界、fused screen exchange、路由合约 | `gaussian_renderer/` |
| 稀疏反传 | warp backward、opacity support cull、contribution bitset、active compaction | `submodules/diff-gaussian-rasterization/` |
| densification | clone/split transaction、single prune、index-select 复用、统计快路径 | `scene/gaussian_model.py` |
| 证据与门禁 | phase profiler、全秩梯度快照、B1-C1-C2-B2 分析 | `utils/`、`tests/`、`exp/` |

主融合候选不默认引入 NVSHMEM/private transport、block backward、
screen-token feedback 等尚未建立同等正确性合约的路径。设计原因见
[`combined-optimization-candidate.md`](combined-optimization-candidate.md)。

## 2. 性能结果与 claim 边界

冻结的 quick-paired 合同为：DL3DV032、64 个训练相机、相同 30k PLY、
2 节点 x 8 H20、`world_size=16`、`bsz=16`、1024 iterations、
normal-dynamic wall-time feedback，并关闭自动 densification。

| 指标 | 冻结历史原版 | 融合候选 | 加速比 |
|---|---:|---:|---:|
| critical-step mean | 168.229673 ms | 76.186809 ms | **2.20812x** |
| critical-step median | 166.019867 ms | 72.529854 ms | **2.28899x** |
| 稳态吞吐 | 95.108073 images/s | 210.010108 images/s | **2.20812x** |
| 1024-iteration makespan | 13.061 s | 7.528 s | **1.73499x** |

完整证据与原版冻结方式在
[`../exp/original_to_combined_quick_2n16_20260801_234210/RESULTS.md`](../exp/original_to_combined_quick_2n16_20260801_234210/RESULTS.md)。

这个结果只支持“已完成的性能 quick result”，不支持“严格无损”：

- 只有一次固定顺序的 original -> combined paired run；
- 两臂关闭 densification；
- epoch-16 loss 为 `0.0310979318 -> 0.0311482009`；
- 尚未完成完整训练、全秩全字段梯度门、PSNR/最终 PLY 质量门与多次交错重复。

因此合并新优化时，不能把这里的 `2.20812x` 与另一个不同分母的
增量加速相乘。

## 3. 获取完整 Python + CUDA 实现

```bash
git clone --recursive https://github.com/LuoLongZan/g1.git
cd g1
git submodule status
```

`main` 保存 Grendel-GS 主仓历史和 Python 集成；自定义
`diff-gaussian-rasterization` 提交保存在同一 GitHub 仓库的
`rasterizer` 分支。`.gitmodules` 与 gitlink 会让 `--recursive` 直接检出正确的
CUDA 提交，不依赖不可访问的本地对象。

构建时请根据本机 CUDA/PyTorch 版本设置架构：

```bash
python -m pip install --no-build-isolation --no-deps \
  ./submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation --no-deps \
  ./submodules/simple-knn
```

启动融合候选：

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 train.py \
  --bsz 8 -s <COLMAP_DATASET> -m <OUTPUT> --eval \
  --combined_optimizations
```

多机时使用标准 `torchrun --nnodes --node-rank --master-addr --master-port`
参数，并保持 `bsz=world_size`。不要直接复制实验脚本里的集群路径、端口或主机名。

## 4. 与独立优化合并

推荐把合并分成两条独立轴，避免 Python 语义和 CUDA ABI 一次性混在一个大 diff 中。

### 4.1 Python/训练系统轴

```bash
git remote add g1 https://github.com/LuoLongZan/g1.git
git fetch g1 main
git diff 6e50e9a..g1/main -- \
  arguments gaussian_renderer scene train.py train_internal.py utils tests
```

优先对齐以下冲突点：

1. `arguments/__init__.py` 中的开关归一化与默认值；
2. `gaussian_renderer/__init__.py` 中的 screen exchange 列布局和 autograd 生命周期；
3. `gaussian_renderer/loss_distribution.py` 中的 SSIM halo 边界语义；
4. `scene/gaussian_model.py` 中 densification 的顺序、RNG 和 optimizer state；
5. `utils/profile_phases.py` 的计时边界，不要用 profiler 结果代替无插桩性能结论。

### 4.2 CUDA rasterizer 轴

```bash
git -C submodules/diff-gaussian-rasterization fetch origin rasterizer
git -C submodules/diff-gaussian-rasterization diff \
  053e6a5906c5344493d52c22fe1d0008c76f5a41..df8bde57f8e747d49d7d53206ab1a1e9ba5a9985
```

与其他 CUDA 优化合并时，先保留 Python 侧期待的 ABI 和空输入语义，再逐项合并
warp reduction、support cull、bitset、active compaction 与 timer fast path。
若 ABI 符号缺失，`--combined_optimizations` 应 fail closed，不应静默回退成
部分开启的候选。

## 5. 合并后的最小验证

```bash
python -m unittest \
  tests.test_combined_optimizations \
  tests.test_camera_utils \
  tests.test_profile_phases_transport
python -m py_compile \
  arguments/__init__.py \
  gaussian_renderer/__init__.py \
  gaussian_renderer/loss_distribution.py \
  gaussian_renderer/workload_division.py \
  scene/gaussian_model.py \
  utils/profile_phases.py
git diff --check
```

正式性能/正确性结论必须使用同一拓扑、数据、PLY、迭代顺序和冻结候选，
完成 `B1 -> C1 -> C2 -> B2`。至少同时检查：

- 所有 rank 完成、无 NCCL/OOM/NaN/Inf；
- critical-rank step mean/median/p90、makespan 和峰值显存；
- loss/PSNR、Gaussian 数量和最终 PLY；
- 冻结迭代上所有 rank 的 `xyz/f_dc/f_rest/opacity/scaling/rotation` 梯度；
- baseline repeat envelope 与 candidate repeat envelope。

## 6. 主要证据索引

- 融合设计：[`combined-optimization-candidate.md`](combined-optimization-candidate.md)
- 原版 -> 融合版：[`../exp/original_to_combined_quick_2n16_20260801_234210/RESULTS.md`](../exp/original_to_combined_quick_2n16_20260801_234210/RESULTS.md)
- 已优化 baseline -> 融合版消融：[`../exp/combined_quick_2n16_20260801_190346/RESULTS.md`](../exp/combined_quick_2n16_20260801_190346/RESULTS.md)
- SAGE 通信原型与严格失败边界：[`SAGE_PAPER_OPTIMIZATION_ZH.md`](SAGE_PAPER_OPTIMIZATION_ZH.md)
- 多机 profile 方法：[`multi-node-profiling-and-optimization.md`](multi-node-profiling-and-optimization.md)

仓库保留 Grendel-GS 与上游 3DGS 实现的原许可证和引用信息。如果将本分支的
优化并入其他工作，请同时保留上游引用与本仓库实现来源。
