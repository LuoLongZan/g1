# 旧 Campus 4–32 卡通信占比数据审计报告

日期：2026-08-04

## 1. 审计问题

旧报告给出了以下 RDMA 弱扩展数据：

| GPUs | img/s | 相对 8 卡 speedup | step ms | 旧 comm% |
|---:|---:|---:|---:|---:|
| 4 | `84.97` | `0.56x` | `47.1` | `13.1%` |
| 8 | `152.41` | `1.00x` | `52.5` | `24.6%` |
| 16 | `193.32` | `1.27x` | `82.8` | `60.4%` |
| 32 | `233.42` | `1.53x` | `137.1` | `63.4%` |

这些数字似乎与当前 DL3DV032、2 机 16 卡 profile 得到的约 `21%` apparent communication 冲突。本报告回答三个问题：

1. 旧表是否存在数据抄写或计算错误？
2. 旧 `comm%` 是否能够解释成纯网络传输占比？
3. 为什么旧 16/32 卡结果会显著高于当前 2 机 16 卡结果？

## 2. 结论先行

旧表不是简单的数据抄写错误。保存的原始 timer 日志仍然完整，使用旧分析器可以精确复算出：

- 4 卡：`13.0621%`；
- 8 卡：`24.6392%`；
- 16 卡：`60.3978%`；
- 24 卡：`64.3614%`；
- 32 卡：`63.4217%`。

但是，旧表中的 `comm%` **不能解释为纯网络传输占总步时的比例**。它更接近：

> 在旧 Campus workload、旧代码和强同步计时器下，被 communication-associated timer spans 覆盖的暴露时间占比。

旧结果偏大的原因同时来自实验对象和测量方法：

1. 旧实验是 H3DGS Campus 30k，不是 DL3DV032；Campus 有 `4,826,131` 个 Gaussian，而当前 DL3DV032 有 `1,505,936` 个，前者约为后者的 `3.2047x`。
2. 旧实验运行在 2026-06-26 的旧通信路径上；当前测试使用包含 `combined_optimizations` 的新基线，二者不是同一个系统版本。
3. 旧 `Timer` 在每个 timer 的 `start()` 和 `stop()` 都执行 `torch.cuda.synchronize()`。每个 rank-step 输出 33 个 timer key，即至少 66 个同步边界，重复子 span 还会继续增加同步次数。这会串行化 GPU 工作并改变 rank arrival skew。
4. 旧 `comm%` 把 forward A2A umbrella、backward A2A、GT scatter 和 loss all-reduce 相加。其中 forward umbrella 包含 route、size exchange、pack、collective、unpack 和未细分等待，不是纯 NCCL。
5. 旧分析器每一步分别取 `max_rank_comm_ms` 和 `max_rank_train_step_ms`，这两个最大值通常来自不同 rank。16/24/32 卡的 rank 不一致比例分别达到 `88.33%/95.00%/96.67%`。
6. collective timer 会把“等待其他 rank 到达 collective”的时间算入通信。它无法区分实际网络搬运与由前序计算负载不均引起的 rendezvous wait。

因此应同时保留两个判断：

- **旧数据在旧计时合同下是真实可复算的，不应直接删除。**
- **旧报告把该指标简称为通信占比，容易被误读成纯网络占比；该解释需要修正。**

即使修正不同-rank max 聚合，16/24/32 卡的 critical-rank communication-associated ratio 仍分别约为 `49.03%/53.72%/55.19%`。所以旧结果也不能全部归因于分析器错误：旧 Campus 系统在多节点规模上确实存在严重的暴露同步等待，只是这些等待不等于网络数据传输。

## 3. 原始数据来源与实验合同

旧表来源：

```text
/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/
  docs/archive/legacy_202606_202607/
    RDMA_CAMPUS_4_32_THROUGHPUT_REPORT_20260626.md
```

最终汇总：

```text
exp/campus30k_rdma_compare_20260626_141316.json
exp/campus30k_rdma_compare_20260626_141316.csv
```

RDMA 原始 run：

```text
exp/campus30k_rdma_compare_20260626_141316_rdma_4gpu/
exp/campus30k_rdma_compare_20260626_141316_rdma_8gpu/
exp/campus30k_rdma_compare_20260626_141316_rdma_16gpu/
exp/campus30k_rdma_compare_20260626_141316_rdma_24gpu/
exp/campus30k_rdma_compare_20260626_141316_rdma_32gpu/
```

旧实验合同：

| 项目 | 配置 |
|---|---|
| 场景 | H3DGS Campus aligned dataset |
| 初始化 Gaussian | Campus 30k PLY，`4,826,131` vertices |
| 扩展类型 | 弱扩展 |
| Batch size | `BSZ = WORLD_SIZE` |
| 4/8 卡 | 单节点 |
| 16/24/32 卡 | 2/3/4 节点，每节点 8 卡 |
| 每个点的 global steps | 64 |
| warmup | 丢弃前 4 个 timer steps |
| 保留样本 | 每个点 60 个 global steps |
| RDMA | `NCCL_IB_DISABLE=0` |
| image distribution | `final` |
| distributed dataset storage | `true` |
| image preload | `false` |
| Python timer | `enable_timer=true`, `log_interval=1` |
| dynamic heuristic | 正常默认，`no_heuristics_update=false` |

当前 `21%` 结果的合同则是：

| 项目 | 当前测试 |
|---|---|
| 场景 | DL3DV032 |
| 初始化 Gaussian | `1,505,936` vertices |
| 拓扑 | 固定 2 节点 16 卡 H20 |
| Batch size | `16` |
| 基线 | 当前 `--combined_optimizations` |
| image preload | `true` |
| phase timer | CUDA event、阶段内部不插入 synchronize、每步末统一同步 |
| 样本 | warmup 20，保留 40 batches |

这两个实验只在“16 卡、bsz 16、64 个 train cameras、关闭 densification”上部分相似；场景规模、代码版本、数据加载和计时方法均不同，不能把 `60.4%` 与 `21%` 当作同一系统的重复测量。

## 4. 旧 comm% 的精确定义

旧 `tools/analyze_scaling.py` 对每个 rank、每个 step 计算：

```text
comm_ms(rank, step)
  = forward_all_to_all_communication
  + backward_all_to_all_communication_nccl
  + scatter_gt_image
  + sync_loss_and_log_all_reduce
```

然后对每个 global step 分别计算：

```text
max_step_ms = max_rank(train_step_ms)
max_comm_ms = max_rank(comm_ms)
old_comm_ratio(step) = max_comm_ms / max_step_ms
```

最终旧表的 `comm%` 是 60 个 steady-state steps 的 `old_comm_ratio(step)` 均值。

这里存在两个语义问题。

### 4.1 分子和分母不保证来自同一个 rank

正确的同步训练临界 rank 口径应先找：

```text
r*(step) = argmax_rank(train_step_ms)
```

再计算：

```text
critical_rank_comm_ratio(step)
  = comm_ms(r*, step) / train_step_ms(r*, step)
```

旧公式则可能用 rank A 的最大 comm 除以 rank B 的最大 step。它不是任何真实 rank 的时间分解，也不能严格解释为临界路径组成。

### 4.2 timer 名为 communication，不代表纯网络

`forward_all_to_all_communication` 是一个 umbrella span。它从进入整个 screen-space exchange 路径开始，到完成输出解包后结束，覆盖：

```text
routing
size exchange
local gather/cat/pack
collective
unpack
unprofiled residual and waits
```

因此旧 `comm%` 实际上是广义通信路径时间，而不是 wire/network time。

## 5. 从原始日志重算的审计结果

### 5.1 修正不同-rank max 后的结果

| GPUs | 旧 comm% | critical-rank ratio | 旧口径高出 | mean-rank ratio | max-comm/max-step rank 不同 |
|---:|---:|---:|---:|---:|---:|
| 4 | `13.0621%` | `11.6934%` | `1.3686 pp` | `10.3994%` | `53.33%` steps |
| 8 | `24.6392%` | `19.7004%` | `4.9388 pp` | `18.4513%` | `40.00%` steps |
| 16 | `60.3978%` | `49.0292%` | `11.3686 pp` | `46.9499%` | `88.33%` steps |
| 24 | `64.3614%` | `53.7206%` | `10.6408 pp` | `52.5169%` | `95.00%` steps |
| 32 | `63.4217%` | `55.1944%` | `8.2273 pp` | `54.4818%` | `96.67%` steps |

结论：旧 max/max 聚合确实系统性抬高了 16–32 卡的“临界路径通信比例”，抬高约 8–11 个百分点；但修正后仍接近或超过 50%，说明不能把全部高占比归因于这一处分析器问题。

### 5.2 旧指标的分布

| GPUs | step mean | step median | old comm% mean | old comm% median | old comm% p90 | old comm% max |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | `47.077 ms` | `41.942 ms` | `13.062%` | `10.688%` | `14.916%` | `88.169%` |
| 8 | `52.490 ms` | `42.756 ms` | `24.639%` | `20.162%` | `26.325%` | `84.585%` |
| 16 | `82.765 ms` | `63.440 ms` | `60.398%` | `55.895%` | `75.852%` | `93.609%` |
| 24 | `125.595 ms` | `90.304 ms` | `64.361%` | `60.816%` | `83.729%` | `97.226%` |
| 32 | `137.090 ms` | `121.704 ms` | `63.422%` | `62.392%` | `78.718%` | `88.346%` |

4/8 卡的均值受到少数严重异常步影响。例如 4 卡 iteration 225 的 step 为 `295.04 ms`，旧 comm 为 `260.13 ms`，单步 ratio 达到 `88.17%`。但是 16/24/32 卡的 median 已经达到 `55.90%/60.82%/62.39%`，说明多节点高值不是单个坏点造成的，而是持续存在的同步暴露。

### 5.3 旧 max-comm rank 上的组成

下面对每个 step 先选择旧公式的 max-comm rank，再对 60 steps 求均值：

| GPUs | max-step mean | old comm span | forward umbrella | backward A2A | GT scatter | loss all-reduce |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | `47.077 ms` | `9.368 ms` | `6.965 ms` | `0.171 ms` | `1.605 ms` | `0.627 ms` |
| 8 | `52.490 ms` | `17.904 ms` | `13.349 ms` | `0.194 ms` | `2.931 ms` | `1.430 ms` |
| 16 | `82.765 ms` | `55.911 ms` | `33.877 ms` | `13.903 ms` | `3.538 ms` | `4.593 ms` |
| 24 | `125.595 ms` | `91.323 ms` | `59.071 ms` | `20.232 ms` | `4.265 ms` | `7.755 ms` |
| 32 | `137.090 ms` | `90.048 ms` | `53.979 ms` | `21.795 ms` | `4.084 ms` | `10.190 ms` |

该表进一步说明旧 `comm%` 不只是 screen-space A2A：32 卡中仅 GT scatter 与 loss all-reduce 就合计约 `14.274 ms`。

### 5.4 forward umbrella 的细分

| GPUs | forward umbrella | routing | size exchange | pack | collective span | unpack | residual |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | `6.965` | `0.262` | `0.480` | `0.465` | `0.226` | `0.156` | `5.376 ms` |
| 8 | `13.349` | `0.383` | `0.930` | `1.230` | `0.257` | `4.141` | `6.409 ms` |
| 16 | `33.877` | `0.774` | `4.811` | `4.010` | `22.702` | `0.591` | `0.988 ms` |
| 24 | `59.071` | `2.798` | `5.296` | `8.526` | `39.944` | `1.162` | `1.344 ms` |
| 32 | `53.979` | `4.296` | `6.405` | `14.927` | `23.140` | `3.530` | `1.680 ms` |

4/8 卡的 forward umbrella 有很大的未细分 residual，主要由异常步和细粒度 timer 外的工作/等待造成；16–32 卡则主要表现为 collective span 变大。但 collective span 仍然包含 arrival wait，不能直接当作网络搬运时间。

## 6. 旧 Timer 为什么会改变系统行为

旧 `utils/timer.py` 的核心逻辑是：

```python
def start(self, key):
    torch.cuda.synchronize()
    self.timers[key]["start_time"] = time.time()

def stop(self, key):
    torch.cuda.synchronize()
    duration = time.time() - self.timers[key]["start_time"]
```

一个 16 卡稳态 step 的原始日志包含 33 个 timer key。每个 key 至少有一次 start/stop，因此至少引入 66 次 `torch.cuda.synchronize()`；`a2a_fwd_pack/collective/unpack` 等 key 每步执行两次，实际同步次数更高。

这种计时方式有三个后果：

1. 原本可重叠的 GPU compute、copy 和 NCCL 工作被强制分段完成。
2. 较快 rank 更早进入 collective，并把等待慢 rank 的时间记录在 collective span 中。
3. timer 越细，插入的同步越多，测到的已经不是未插桩生产路径。

因此，旧 step time 和旧 comm% 描述的是“强同步 profile 模式下的执行”，不应被当成未插桩生产性能或纯网络带宽占比。

当前 `utils/profile_phases.py` 已改为 CUDA events：阶段内部不调用 `cuda.synchronize()`，只在每个 step 结束时统一同步一次。这是当前约 `21%` 结果比旧数据更可信的主要方法学原因之一。

## 7. A2A 矩阵给出的额外证据

旧 RDMA run 保存了 `a2a_matrix_rk0.log`。所有已保存样本均记录：

```text
inter_frac=0.000
self_frac=1.000
screen_a2a_bypass_self=0
```

样本数分别为：

| GPUs | 保存的矩阵样本 | mean inter fraction | mean self fraction |
|---:|---:|---:|---:|
| 4 | 16 | `0.000` | `1.000` |
| 8 | 16 | `0.000` | `1.000` |
| 16 | 32 | `0.000` | `1.000` |
| 24 | 48 | `0.000` | `1.000` |
| 32 | 64 | `0.000` | `1.000` |

如果该矩阵 logger 的 source/destination 语义正确，那么 screen-space payload 在这些采样点全部是 self rows，并没有跨节点有效载荷；代码仍调用全局 all-to-all，因而 collective span 主要反映全局 rendezvous、零长度 peer 编排和 rank arrival skew，而不是跨节点 payload 传输。

这条证据与“60% 是纯 RDMA 网络传输”的解释直接冲突。由于旧产物没有保存足够的独立 payload/pcap/NCCL trace 来验证矩阵 logger，本报告将其作为强诊断证据，而不把“实际跨节点字节严格为零”升级为最终事实。

## 8. 为什么旧结果与当前 21% 不矛盾

### 8.1 Workload 不同

```text
Campus Gaussian count = 4,826,131
DL3DV032 Gaussian count = 1,505,936
Campus / DL3DV032      = 3.204738x
```

screen-space routing、pack 和交换量与可见 Gaussian 数强相关。仅初始化规模就相差约 3.2 倍，不能期待通信占比一致。

### 8.2 代码代际不同

旧 Campus run 位于 2026-06-26 的 RDMA checkout 和旧通信路径；当前 DL3DV032 run 的 Git HEAD 为 `00cc3017ddab82831ea15c80b3ad80d16153ceb1`，基线包含 `combined_optimizations`，包括后续的 rasterizer、SSIM halo、通信编排和策略反馈等优化。

旧 run 产物没有记录 Git HEAD。根据原始文件时间、提交历史和 timer key，可以把它定位到 2026-06-26 当时、与 `1d1b8ea0a077cec5f3bd7d779ef7d73ffa4d1849` 相符的实现，但缺少 run 内 HEAD 字段本身就是一项 provenance 缺陷。

### 8.3 计时方法不同

| 旧 Campus timer | 当前 phase profiler |
|---|---|
| Python wall clock | CUDA event |
| 每个 span 前后同步 CUDA | span 内不同步 |
| 每步至少数十次同步 | 每步末一次同步 |
| umbrella 与 nested timers 混合 | 顶层阶段互斥、nested 不重复加总 |
| collective 包含 arrival wait | barrier 诊断单独拆 wait |
| `max(comm)/max(step)` | critical step 与 rank-average phase 分开报告 |

### 8.4 指标语义不同

旧表应该改名为：

```text
legacy synchronized communication-associated span ratio
```

当前约 `21%` 应称为：

```text
apparent screen-exchange communication-path share
```

二者都不是纯网络占比，但当前指标的非侵入性、阶段互斥性和等待诊断更完整。

## 9. 对旧结论的裁决

| 旧结论或解释 | 审计裁决 |
|---|---|
| “旧表数字算错了” | **否**。原始日志可以精确复算。 |
| “16/32 卡发生严重扩展退化” | **是**。step time 和吞吐数据明确支持。 |
| “旧系统出现很大的通信相关同步暴露” | **是**。修正同 rank 后仍约 `49%–55%`。 |
| “60%–63% 就是纯网络传输时间” | **否**。指标包含本地编排、同步和 arrival wait。 |
| “旧结果可以直接反驳当前约 21%” | **否**。workload、代码版本和 profiler 均不同。 |
| “当前系统通信完全不重要” | **否**。当前约 21% 仍是重要优化对象。 |

最准确的一句话结论是：

> 旧 Campus 4–32 卡实验真实测到了随 world size 增长而急剧放大的 communication-associated synchronized spans，但旧 `comm%` 同时受到强同步插桩、不同-rank max 聚合和 arrival wait 的影响，不能解释成纯网络时间；当前 DL3DV032 combined baseline 的约 21% 是另一个 workload、代码代际和测量合同下的结果，两者不构成数据矛盾。

## 10. 建议的正式复验

若要最终回答 Campus 和 DL3DV032 在 4–32 卡上的通信占比，应重新运行同一套冻结合同。

### 10.1 实验矩阵

对 Campus 与 DL3DV032 分别运行：

```text
GPU count: 4, 8, 16, 24, 32
mode: normal phase / barrier diagnostic / kernel profile
repeat: B1 -> B2 -> B3
```

固定：

- 同一当前 Git commit 和 rasterizer binary；
- `normal dynamic default`；
- 不使用 `--no_heuristics_update` 作为主结论；
- `BSZ = WORLD_SIZE` 做弱扩展，同时补充固定 `BSZ=16` 的强对照；
- 相同 camera sequence、Gaussian 初始化和 densification 合同；
- 每个 arm warmup 后至少保留 100 个稳态 batches；
- 每个 arm 启动前记录节点、GPU、端口、NCCL 环境和代码哈希。

### 10.2 必须同时报告的四个指标

```text
critical_step_ms(t) = max_rank step_ms(rank, t)

critical_rank_comm_ratio(t)
  = comm_ms(argmax_rank(step), t) / critical_step_ms(t)

rank_average_apparent_comm_ms(t)
  = mean_rank apparent_comm_ms(rank, t)

arrival_wait_ms / collective_ms
  = barrier diagnostic 中分别记录
```

禁止继续使用分子、分母来自不同 rank 的：

```text
max_rank(comm_ms) / max_rank(step_ms)
```

### 10.3 必须增加的验证

1. 运行无 profiler 的 production arm，量化 phase profiler 自身 slowdown。
2. 保存每步、每 rank 的 source/destination rows 和实际字节数，分别统计 intra-node、inter-node 和 self payload。
3. 保存 NCCL algorithm、transport 和 HCA 选择；诊断 arm 使用 `NCCL_DEBUG=INFO` 与 `NCCL_DEBUG_SUBSYS=INIT,NET,COLL`。
4. 单独运行 topology-matched all-to-all microbenchmark，分离网络能力与训练 arrival skew。
5. 对 collective 入口记录 arrival wait，避免再次把慢 rank 等待全部归入网络。
6. kernel profile 必须作为独立 arm；不能用被 profiler 扰动的 step time 建立正式加速比。

## 11. 证据路径

- 旧原始报告：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/docs/archive/legacy_202606_202607/RDMA_CAMPUS_4_32_THROUGHPUT_REPORT_20260626.md`
- 旧汇总 JSON：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/exp/campus30k_rdma_compare_20260626_141316.json`
- 旧分析器：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/tools/analyze_scaling.py`
- 旧同步 Timer：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/utils/timer.py`
- 旧 RDMA 原始 logs：`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/exp/campus30k_rdma_compare_20260626_141316_rdma_{4,8,16,24,32}gpu/`
- 当前 2n16 主报告：`exp/comm_bottleneck_2n16_20260802/RESULTS.md`
- 当前 phase profiler：`utils/profile_phases.py`
- 当前通信瓶颈判断报告：`docs/COMMUNICATION_BOTTLENECK_ASSESSMENT_ZH.md`
