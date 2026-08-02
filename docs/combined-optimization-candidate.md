# 本地与 RDMA 优化融合候选版

## 当前结论

当前仓库已经实现一套可直接启动的融合候选版：保留本地分支已经验证过的
warp backward、可分离 SSIM、空 A2A 跳过和 phase/kernel profiler，再选择性移植
`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623` 中与当前瓶颈互补、且能够
建立正确性合约的优化。

截至 2026-08-01，最终原生扩展已完成 SM90 编译和共享虚拟环境安装，9 个 CPU/ABI
合约测试全部通过；融合候选也已在 2 机 16 卡 H20 quick paired run 中端到端跑通。

相对隔离 worktree 中的真正原版，稳态 16-rank critical step mean 为
`168.230 ms -> 76.187 ms`（`2.20812x`），median 为
`166.020 ms -> 72.530 ms`（`2.28899x`），1024-iteration makespan 为
`13.061 s -> 7.528 s`（`1.73499x`）。完整总加速结果见
`exp/original_to_combined_quick_2n16_20260801_234210/RESULTS.md`。

此前 `110.469 ms -> 72.546 ms`（`1.52275x`）是“已经包含本地优化的 baseline
继续叠加 RDMA 路径”的增量加速，见
`exp/combined_quick_2n16_20260801_190346/RESULTS.md`，不是相对原版的总加速。

该 quick run 的 loss 很接近但不完全相同，且未执行重复、严格梯度门或测试集质量评估，
因此仍称为“融合候选版”，不称“严格无损版”或“全局稳定最优版”。

## 一键候选开关

训练命令增加：

```bash
--combined_optimizations
```

该开关会展开并记录为以下显式参数：

- `--normal_dynamic_ssim_halo`：动态 tile-row 边界携带完整 11x11 SSIM 上下文；
- `--rasterizer_backward_mode warp`：保留本地固定 32-lane warp 归约与 ballot；
- `--rasterizer_opacity_aware_support_cull`；
- `--rasterizer_contribution_bitset`；
- `--rasterizer_active_intersection_compaction`；
- `--rasterizer_timer_fast_path`；
- `--rasterizer_skip_unused_output_stats`；
- `--fused_densify_clone_split_transaction`；
- `--fused_densify_single_prune_transaction`；
- `--densify_selection_index_select`；
- `--densify_prune_index_select`；
- `--skip_unused_densification_stats`；
- `--skip_densify_empty_cache`。

融合开关**不会**改变 `strategy_feedback_mode=wall_time`，也不会打开
`skip_unused_strategy_stats`。因此主候选仍使用 `normal dynamic default` 的历史动态
负载反馈，不使用 `--no_heuristics_update`。单 rank 启动时会自动关闭只对分布式边界
有意义的 SSIM halo，其余融合优化继续生效。

## 融合内容

本地分支已有、并作为两臂共同基础的优化：

- backward 固定 warp 归约和空贡献 ballot；
- 可分离 SSIM、窗口缓存和全 1 mask 消除；
- A2A 空 peer-camera gather/cat 跳过；
- loss CUDA event 延迟解析；
- 非重叠 phase profiler 和 kernel profiler。

从 RDMA 分支融合的互补路径：

- normal-dynamic SSIM halo；
- opacity support cull、贡献 bitset 和稳定 active-intersection compaction；
- rasterizer 低开销计时与无用输出统计跳过；
- 保持克隆/分裂顺序的融合 densification transaction、单次 prune、index-select；
- 跳过不再消费的 densification 统计和同步 `empty_cache()`。

同时修复了两个空数据边界：全空 A2A 仍保持 collective/autograd 合约；某相机的所有
路由均为空时，densification 将缺失的 retained gradient 精确视为零，同时保留原有
`denom` 更新。

## 有意没有合入默认候选的路径

- NVSHMEM/private transport：已有剖析显示当前 fabric 不是主瓶颈，且 RDMA 分支尚无
  完整严格正确性证据；
- block backward reduction：保留为单独实验模式，不替换本地 warp 主路径；
- screen-token feedback：它会改变后续 `division_pos` 演化，不适合作为主候选的默认；
- opacity-aware A2A route/owner-tile route：原生 ABI 已保留，但生产 A2A 尚未接线；
- `backward_active_intersection_skip`、octagon/polytope、exact-tile/row-span：仅保留
  dormant native 实验实现，当前参数链与候选均未启用；
- 自定义 CUDA stream：当前 legacy rasterizer 仍按 default stream 使用，不能据此声称
  支持任意 PyTorch 自定义 stream。

贡献 bitset 的额外显存约为 `32 * R` bytes（`R` 为重复后的 Gaussian-tile
intersection 数）；正式运行必须记录实际 `R` 和峰值显存。

## 构建与安装

本机使用的最终命令：

```bash
cd /jizhicfs/pkuhetu/luolongzan/Grendel-GS/submodules/diff-gaussian-rasterization
GCC13_BIN=/opt/rh/gcc-toolset-13/root/usr/bin

PATH="$GCC13_BIN:$PATH" CC="$GCC13_BIN/gcc" CXX="$GCC13_BIN/g++" \
CPATH=/jizhicfs/johnnyslin/anaconda3/include/python3.11 \
MAX_JOBS=8 TORCH_CUDA_ARCH_LIST=9.0 \
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python setup.py build_ext --inplace

cd /jizhicfs/pkuhetu/luolongzan/Grendel-GS

PATH="$GCC13_BIN:$PATH" CC="$GCC13_BIN/gcc" CXX="$GCC13_BIN/g++" \
CPATH=/jizhicfs/johnnyslin/anaconda3/include/python3.11 \
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=8 \
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python -m pip install \
  --no-build-isolation --no-deps --force-reinstall \
  ./submodules/diff-gaussian-rasterization
```

安装前的共享环境包已备份到：

```text
/jizhicfs/pkuhetu/luolongzan/grendel-venv/lib64/python3.11/site-packages/diff_gaussian_rasterization.pre_combined_20260801
/jizhicfs/pkuhetu/luolongzan/grendel-venv/lib64/python3.11/site-packages/diff_gaussian_rasterization-0.0.0.dist-info.pre_combined_20260801
```

最终本地与已安装 `_C` 的 SHA256 均为：

```text
07bff194659f5bd28a5075c8f85988264e867141583c359499effc4064ca37f2
```

## 启动模板

每个节点设置一致的 `MASTER_ADDR`、`MASTER_PORT`，并分别设置 `NODE_RANK=0/1`：

```bash
cd /jizhicfs/pkuhetu/luolongzan/Grendel-GS

MASTER_ADDR=<node0-ip>
MASTER_PORT=<free-port>
NODE_RANK=<0-or-1>

/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/torchrun \
  --nnodes=2 --nproc-per-node=8 \
  --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  train.py \
  --bsz 16 \
  -s <DL3DV032_COLMAP_PATH> \
  -m <OUTPUT_PATH> \
  --eval \
  --combined_optimizations
```

显式最大吞吐变体为：

```bash
--combined_optimizations \
--strategy_feedback_mode screen_tokens \
--skip_unused_strategy_stats
```

该变体属于 partition-feedback 消融，不是主正确性候选。

## 公平基线与正式验证门

公平基线必须来自**同一份融合代码树和同一份原生扩展**，仅不加
`--combined_optimizations`，并显式加 `--normal_dynamic_ssim_halo`。这样本地已有优化、
SSIM 边界语义和 loss event 计时在 B/C 两臂完全相同。候选再加
`--combined_optimizations`；两臂都保持 `normal dynamic default`，不加
`--no_heuristics_update`。

正式结论需要冻结同一个 candidate，按 `B1 -> C1 -> C2 -> B2` 在同一拓扑完成：

1. 完整训练 loss/PSNR、最终 Gaussian 数和 topology 一致性；
2. 在冻结目标迭代 `1,513,993,1009` 保存所有 rank 的完整梯度；
3. 检查 `xyz/features_dc/features_rest/opacity/scaling/rotation` 全字段，而非只看 loss；
4. 至少两次 candidate repeat，并同时报告 step 中位数、均值、尾延迟和显存峰值；
5. 任一 rank、字段或元素不通过，必须保留精确位置并停止使用“无损”表述。

当前已完成的非 GPU 验证：

- `tests/test_combined_optimizations.py`：9/9 通过；
- normal-dynamic halo 的 CPU loss/gradient 与整图目标匹配；
- densification 四种实现组合在 CPU fixture 上参数、优化器状态和 RNG 逐位一致；
- 空 A2A autograd、空 halo、单 rank 参数归一化和 None-gradient densification 合约通过；
- 最终 SM90 原生扩展 ABI/符号和 `get_block_XY() == (16,16,256)` 通过；
- 不设置临时 `PYTHONPATH` 的 `python train.py --help` 通过。

本轮已按 quick-run 范围完成一次 2 机 16 卡 paired A/B；上述正式重复与严格梯度门未执行。
