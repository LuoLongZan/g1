# 多机多卡训练的性能剖析与优化方法

本文记录在 2 机 16 卡（H20 + RoCE）上剖析 Grendel-GS 训练瓶颈并优化的**方法**。
重点是每一步为什么这么测、怎么判定结论、以及踩过的坑。结果只给数字。

**历史结果：step 中位数加速 2.05x；test PSNR delta 为 -0.036 dB，处于当时
baseline 重复波动范围，但这不是严格逐梯度“无损”结论。**

> 本文记录的是本地优化线的历史性能实验。文中引用的 `exp2n16/` 原始产物当前
> 不在本 checkout 内；融合候选的当前状态与正式验证门以
> `docs/combined-optimization-candidate.md` 为准。

测量配置：`world_size=16`（2 机 × 8 H20），`--bsz 16`，DL3DV 032dee9f
（319 张 3828×2141），7000 迭代，`backend=default`
（`diff_gaussian_rasterization`），`image_distribution_mode=final`。

---

## 1. 为什么需要一个新的 profiler

仓库自带 `utils/timer.py`，但它不能用来做时间归因：

- 只在 `log_interval` 的迭代上触发，采样不到稳态；
- 计时键是嵌套的（`loss_computation` 包含 `local_loss_computation`），
  把它们相加会重复计数；
- `start`/`stop` 内部调用 `torch.cuda.synchronize()`，把它想测量的重叠
  给串行化掉了。

因此新增 `utils/profile_phases.py`（`--profile_phases`）：

- 每个 step 记录一组**互斥、平坦**的阶段划分，所以各阶段之和等于实测 step 时间，
  差值作为 `residual` 显式报出而不是藏起来；
- 用 CUDA event 计时，**不在 step 内部插入 synchronize**，每步只在读取 event
  时同步一次；
- backward 内部也有 all-to-all（走 `torch.distributed.nn.functional`），用一个
  identity autograd op（`_BwdSpan`）把它括起来，否则这部分通信会被算进
  `backward` 而看不见；
- 只在 `--profile_warmup_batches`（默认 20）之后开始记录，避免数据集分页、
  cuDNN/NCCL autotuning、strategy 预热污染稳态。

配套 `exp2n16/aggregate_profiles.py` 汇总 16 个 rank：单个 rank 的表分不清
「这个阶段本身贵」和「这个阶段在等慢的 rank」，所以它按阶段报跨 rank 的
min/mean/max/spread。

---

## 2. 关键方法：把「等待」从「通信」里剥出来

初始假设是「通信占比大」。但一个集合通信的耗时**同时包含**了等最慢 rank 的空转，
单看这个数字无法判断成本来自网络还是负载不均。

判定办法（`utils/profile_phases.py:239` `barrier_to_split_wait`，
开关 `--profile_imbalance`）：在 forward 集合通信**之前**插入一个计时 barrier。
barrier 吸收掉倾斜，之后集合通信报出的就是纯传输。这会改变调度（破坏重叠），
所以它是诊断手段，不是训练配置。

判定标准：如果耗时只是从集合通信**搬到**了 barrier 而阶段总时间不变，
那这部分成本原本就是空等。

实测（16 rank 中位数，ms）：

| 嵌套区间 | 基线 | 加 barrier |
|---|---|---|
| fwd_a2a（阶段总计） | 10.71 | 10.73 |
| fwd_a2a_collective | 1.82 | **0.74** |
| fwd_a2a_wait（barrier） | — | 0.58 |

阶段总时间没动 → 移出的 1.1 ms 是空等。10.7 ms 里真正过网只有 0.74 ms。

**独立佐证**：`exp2n16/a2a_bench.py` 直接压测同一条链路（每 rank 发等量数据，
每次计时前 barrier，所以测的是纯线上时间）。在训练实际的消息尺寸下跨节点
all_to_all 仅需 0.21 ms（2.7 MB/rank），峰值约 35 GB/s（节点内约 157 GB/s）。
整步 a2a 上限约 34 MB/rank。**fabric 比需要的快约 40 倍——不要优化线上传输。**

---

## 3. 从阶段下沉到 kernel

阶段表说 backward 占 60–80%，但说不出是哪个 kernel。于是给训练循环加
`--profile_kernels N`（`train_internal.py`）：在 profiler 预热之后 trace N 个
稳态 step，按 self time 输出 top kernel，并按功能分组（rasterizer 前/后向、
SSIM 卷积、NCCL、sort/scan、elementwise 等）。分组是为了让「该重写什么」
一眼可见。

首次结果（GPU self time 537 ms/step）：

- `renderCUDA` **backward 203.5 ms（37.9%）** ——单个最大 kernel
- rasterizer render 合计 80.4%，NCCL 7.7%，SSIM 卷积 4.3%

结论：通信不是主战场，rasterizer 才是。

---

## 4. 优化一：render backward 的原子加（主要贡献）

`cuda_rasterizer/backward.cu` 的 `renderCUDA` 对每个「高斯 × 像素」对发
**7 次全局 `atomicAdd`**（3 颜色 + 2 mean2D + 3 conic + 1 opacity）。
`j` 循环对整个 block 是统一的，即一个 warp 的所有 lane 都在处理**同一个高斯**，
于是 32 个 lane 打同一批地址并串行化。而一个高斯会被它覆盖的每个 tile 的
每个像素触碰。

### 4.1 warp 内归约

先在 warp 内求和，再由 lane 0 发一次原子加。每地址 32 次冲突原子 → 1 次。

**一个必须避开的陷阱**：不要用 `cg::coalesced_threads()`。循环里那三个
`continue` 是逐像素分支，lane 会发散；在独立线程调度下，CUDA **不保证**
发散后重新汇聚的位置，因此 `continue` 之后形成的 coalesced group
不保证其 lane 都停在同一个高斯上——一旦不是，归约就会把**不同高斯**的梯度
加到同一个地址，静默产生错误梯度。

正确做法：
1. 让 `j` 循环对整块统一——从循环条件里去掉 `!done`
   （`done` 就是 `!inside`，本 kernel 内不再赋值；这类像素
   `last_contributor == 0` 而 `contributor` 不会为负，第一个 guard 已经排除它）；
2. 每个 `continue` 改为只清一个 `valid` 谓词（`backward.cu:530`），
   无效 lane 贡献精确的 0；
3. 在循环**之前**声明固定的 `cg::tiled_partition<32>`（`backward.cu:470`），
   在它上面归约。

### 4.2 弹票提前跳过

归约后每次迭代仍要付 9 次 `cg::reduce`（约 45 轮 shuffle）+ 7 次原子，
无论是否真有 lane 贡献。而这个循环会走过 tile range 内**所有**高斯，
单个像素只对其 last contributor 之前的高斯累积，alpha guard 又滤掉更多——
绝大多数「warp × 高斯」对根本没有有效 lane。

`if (!warp32.any(valid)) continue;`（`backward.cu:610`）：一次 ballot，
在归约和原子**本来全加 0** 的情况下整段跳过。

效果：203.5 → 55.4（归约）→ **26.9 ms**（弹票）。

补丁按顺序放在 `exp2n16/patch_backward.py`、`patch_backward2.py`、
`patch_backward3.py`（幂等，重复执行会自行跳过）。

---

## 5. 优化二：可分离 SSIM

`utils/loss_utils.py` 的 SSIM 用 11×11 窗做 5 次 `F.conv2d`。该窗是两个 1D
高斯的外积，可拆成横、纵两次 1D 卷积：每输出像素 11+11=22 taps 而非 121，
约 5.5 倍算力差，且 forward 与 backward 都受益（backward 更贵）。

- `get_separable_windows`（`loss_utils.py:54`）按
  `(window_size, channel, device, dtype)` 缓存 1D 窗；原实现每次调用都在
  host 上重建窗口。
- `final` 路径的 mask 由 `torch.ones` 构造（`loss_distribution.py:2554` 处原代码），
  恒为全 1，因此改为传 `None`：省掉一次 (H,W) 分配、一次逐元素乘、
  以及 backward 图里的一个广播节点（`loss_utils.py:121,133`）。

**等价性验证**（`exp2n16/verify_loss_equiv.py`，三种分辨率）：L1 完全精确
（差值 0），SSIM 及其梯度最大相对误差 ~1.9e-6，属 fp32 重结合，
不是结构性差异。

---

## 6. 优化三：all-to-all 的空 pair 跳过

`all_to_all_communication_final` 的 pack 循环对每个 peer × 每个相机做一次
索引 gather，然后 cat。

先用 `exp2n16/probe_strategy_shape.py` 实测划分形状（不靠推断）：
`start_strategy_final` 把 `TILE_Y * bsz` 个 tile 行切给各 rank，
当 `bsz == world_size` 时**每个相机恰好落在 1 张卡上**
（实测 `world_size per camera` 全为 1）。于是 256 个 (peer, camera) 对里
只有 16 个非空，其余 240 个 gather 作用在空索引上——纯 kernel launch 开销，
两次 a2a 合计每步 480 次无效 launch。

改法：查已在 host 上的发送计数（`__init__.py:599,620`）跳过空 pair；
`cat` 在 0/1 个贡献者时退化，直接省掉拷贝。unpack 侧对称处理
（`__init__.py:679`）——空切片本来也不携带梯度，跳过不会 detach 任何东西。

这一条也修正了我早期的一个误判：我曾以为 `get_local2j_ids` 里的
`nonzero()` 每步调用 256 次，实测是 16 次，同步开销很小；
真正的成本是那个 256 次迭代的 Python 循环。**先探测再优化。**

---

## 7. 优化四：loss 计时的同步

`final_system_loss_computation` 原本用两次裸 `torch.cuda.synchronize()`
夹住 loss 区间，只为用 `time.time()` 量一个喂给负载均衡启发式的数字。
改为 CUDA event 记录（`loss_distribution.py:2572-2586`），
在 `finish_strategy_final`（`workload_division.py:958`）解析——那里在
backward 之后、且紧接一个本来就会同步的 all_gather，读取不增加额外开销。

---

## 8. 正确性验证方法

kernel 重写必须证明梯度等价，否则速度没有意义。

`exp2n16/verify_backward_equiv.py`：新旧 `.so` 不能同进程导入（模块名相同），
所以脚本每次只加载一个 `.so`（`--so`）、跑同一组固定输入、把梯度存成 `.npz`，
再用 `--compare` 比对。要点：

- 输入让 tile 内有大量重叠 splat，正是原子竞争的工况；
- 反传权重用 `torch.linspace` 而非 `.sum()`，否则不同像素梯度相同会掩盖
  累加顺序的影响；
- 判据是**相对**误差（阈值 1e-4，远松于观测值但远严于真实差异），
  因为归约改变的是 fp32 求和顺序，不应期望逐位相同。

结果：前向图像与 `n_render` **逐位相同**，全部梯度相对误差 ≤1.9e-6。

---

## 9. 基准测量方法（容易做错的部分）

1. **基线必须在同一对节点上重跑。** 同样的代码，用另一对节点取的基线给出
   1.93x，同节点给出 2.05x。这个池子是共享的，节点间差异有几个百分点。
2. **交错两臂。** `exp2n16/run_replicates.sh` 交替跑 baseline / optimized，
   让节点状态漂移平摊到两臂，而不是全记在一臂上。
3. **两臂必须同时切换 Python 改动和 `.so`。** 我第一次写这个脚本时
   `git stash` 在错误的目录下执行（脚本 `cd` 到了 `exp2n16`），
   导致「baseline」臂静默保留了优化后的 Python，产出的目录只能作废。
   现在脚本 `cd` 到仓库根，并在恢复后用 `grep` 断言优化代码已回位，
   否则直接退出。
4. **核对工作量等价。** 比对最终高斯数（本次每卡 49094 vs 49087，−0.0%）。
   高斯变少会让 step 变快但不是真加速。
5. **报离散度，不报单次。** `exp2n16/summarize_speedup.py` 输出每次重复的
   step 时间、区间、吞吐、PSNR 和高斯数。判据是两臂区间**不重叠**。
6. **质量差异要和重复波动比。** 本次 PSNR −0.036 dB，而 baseline 自身三次重复
   跨 0.14 dB；这支持“未观察到显著 PSNR 回归”，但不能代替完整训练梯度和
   topology 的严格无损门。

---

## 10. 在本机群重建 rasterizer

改 CUDA 需要重编译 submodule，这个池子上有三个坑：

1. **默认 gcc 8.5，torch 要求 ≥9。** 用 `/opt/rh/gcc-toolset-12/root/usr/bin`
   （另有 13/14/15），并设 `CC`/`CXX`。
2. **所有节点都没装 `python3-devel`，缺 `Python.h`，且无外网**
   （pip download 不可用）。做法：从共享盘上另一个 Python 3.11 包
   复制 include 目录，再用系统的 `pyconfig-64.h` 覆盖、令 `pyconfig.h`
   只做 `#include <pyconfig-64.h>`（系统装的是 multilib shim）。
   成品留在 `exp2n16/py311_include`，通过
   `CPATH`/`CFLAGS`/`CXXFLAGS` 传入。
3. **venv 在共享存储上**，所以 `.so` 装一次全节点可见，不必逐机安装。

改 `config.h` 里的 block size 时，构建系统察觉不到头文件变化，必须
`rm -rf build` 全量重编（该文件自带注释说明）。

回滚：原始 `.so` 保留为
`site-packages/diff_gaussian_rasterization/_C.cpython-311-x86_64-linux-gnu.so.orig`。

---

## 11. 数字

3 组交错重复，同一对节点：

| 指标 | 基线 | 优化后 | 加速比 |
|---|---|---|---|
| step 中位数 | 184.65 ms | 89.96 ms | **2.053x** |
| step 均值 | 200.73 ms | 109.57 ms | 1.832x |
| 端到端吞吐 | 76.91 it/s | 143.53 it/s | 1.866x |

阶段分解（中位数 ms）：backward 118.9 → 39.1（3.04x）、loss 15.5 → 9.3、
finish_strategy 7.2 → 3.8、fwd_a2a 9.8 → 7.3、fwd_a2a_pack 3.56 → 1.01。

test PSNR 26.408 → 26.372（噪声内）。每卡高斯数 49094 vs 49087。

均值增益低于中位数，是因为 densification 的尖峰（中位 5.3 ms，最高约 235 ms）
未优化，同时存在于两臂的长尾。

---

## 12. 后续方向

- **`fwd_render` 15.6 ms 未改善，现为第二大 kernel。** 它没有原子操作，
  是纯逐像素串行混合，warp 归约不适用。曾评估把颜色暂存到 shared memory
  （backward 已这么做），但会使 shared 用量 7 → 10 KiB、
  occupancy 从 32 降到 22 blocks/SM，风险大于收益，未采纳。
- `bwd_a2a_collective` 6.6 ms。
- densification 的尖峰（影响均值与尾延迟）。
- `radii` 在源头是 int32（`rasterize_points.cu:96`）却被加宽成 fp32 传输，
  占辅助 a2a 一半的量。因为该 a2a 已不是瓶颈，收益有限。

## 相关文件

剖析与验证工具：`utils/profile_phases.py`、`train_internal.py`
（`--profile_kernels`）、`exp2n16/` 下的 `aggregate_profiles.py`、
`a2a_bench.py`、`probe_strategy_shape.py`、`verify_loss_equiv.py`、
`verify_backward_equiv.py`、`run_replicates.sh`、`summarize_speedup.py`、
`patch_backward{,2,3}.py`。
