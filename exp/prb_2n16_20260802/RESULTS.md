# 2 机 16 卡 Grendel-GS：反向 all-to-all 是 fan-in join —— 定位结论与三次实现失败

> **归档状态（2026-08-03）**：相关失败候选源码、测试、启动/分析脚本和原始运行目录已从工作区清理；本文仅保留历史结论与失败边界。文中的产物路径和复现命令不再保证在当前工作树中存在，当前代码已恢复到 SAGE 基线提交 `00cc301`。

日期：2026-08-02
状态：**瓶颈定位成立；三个实现版本全部失败；无可报告的加速比**

---

## 结论先行

本轮做了两件事，一件成功一件失败，必须分开陈述。

**成功的部分（定位）。** 把"通信占比 21%"这个笼统说法拆开后，确认了一个此前被
误记在"通信"账上的成本：**反向 all-to-all 的代价主要是依赖图上的 fan-in join，
不是网络字节，也不是负载不均衡。** 这个结论有三条互相独立的证据支撑（见下）。

**失败的部分（实现）。** 为消除该 join 实现了三个版本，全部失败：

| 版本 | 做法 | 结果 |
|---|---|---|
| v1 | 在单个 autograd 节点的 `backward` 内部按组循环 | **慢 4.6%**，等待地板不降 |
| v2 | 前向按组多次 `apply()`，共用一个 communicator | **16 rank 死锁**（同一 SeqNum，组不匹配） |
| v3 | 前向按组 + 每组独立 communicator | **仍然死锁**（不同 SeqNum，rank 分裂在两个深度） |

因此：**本轮没有任何性能改进可以写入论文**。可以写的是瓶颈的重新归因、
以及三条"为什么这样做不行"的机制性结论——后者对方法论有价值，但不是加速结果。

数值门禁本身是过的（v2/v3 的分组交换与整批交换梯度**逐位相同**，rtol=0/atol=0），
但门禁通过不代表方案可用——它在真实 16 卡上跑不起来。

---

## 一、瓶颈定位（这部分成立）

### 实验合同

| 项目 | 值 |
|---|---|
| 拓扑 | 2 nodes x 8 NVIDIA H20 = world_size 16 |
| 节点 | `28.49.39.244` + `29.162.234.163`（定位所用的同节点对） |
| 场景 | DL3DV `032dee9f...04ec7`，319 张 3828x2141 |
| 初始化 | `trained_3dgs/dl3dv/032dee9f_30k/.../iteration_30000`（1,505,936 gaussians） |
| 训练合同 | `iterations=1024`, `bsz=16`, `num_train_cameras=64`, `disable_auto_densification` |
| 基线 | `--combined_optimizations --fused_screen_exchange --compact_single_owner_route`（上一轮的 SAGE） |
| 采样 | warmup 20 batches，随后 40 batches |
| rasterizer `.so` | `163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212`（与上一轮一致，本轮纯 Python 改动） |

### 证据 1：等待有一个"地板"，不是等最慢的 rank

`--profile_imbalance` 在前/反向 collective 前各插一个计时 barrier，把等待与传输剥离。
SAGE 基线臂（`sage_imbalance_oldnodepair_244_163`），16 rank：

| span | min | mean | max |
|---|---:|---:|---:|
| `fwd_a2a_wait` | 0.153 | 0.218 | — |
| `bwd_a2a_wait` | **3.559** | **4.726** | 6.966 |
| `bwd_a2a_collective`（纯传输） | — | 1.948 | — |

关键在 **min = 3.559 ms 而不是 0**。如果这纯粹是"等最慢的 rank"，那么最后到达的
那个 rank 本身不需要等任何人，min 应当接近 0。实测 min 占 mean 的 75%，
所以可归因于 straggler 的部分最多 `mean − min = 1.17 ms`，其余是**每个 rank 都付的
结构性成本**。

### 证据 2：负载其实已经均衡了

| 量 | 秩间跨度 | max/min |
|---|---:|---:|
| `bwd_local`（= backward − wait − collective） | 1.66 ms | 1.058 |
| `fwd_render + backward` | 1.34 ms | — |

负载均衡度在 5% 内，无法解释 3.56 ms 的等待。所以"改进划分启发式"不是这个问题的解。
（顺带否证了上一轮报告里"约 4.8ms 反向等待属于 render 引起的 arrival skew"的表述：
`corr(fwd_render, bwd_a2a_wait) = -0.9648` 确实很强，但相关不等于该项可通过
均衡 render 消除——地板的存在说明它不能。）

### 证据 3：同一原语，前向 0.15 ms，反向 3.56 ms

前向 barrier 只吸 0.153 ms，反向吸 3.559 ms，**同样的字节、同样的
`dist.all_to_all`**，差 23 倍。差异只能来自它在依赖图中的位置。

### 根因（代码级）

`gaussian_renderer/__init__.py` 的打包是 peer-major：`send_fused_by_peer[peer]`
把**全部 16 台相机**发往该 peer 的行拼成一个缓冲区。于是：

- **前向是 fan-out**：collective 发生在 16 次 render **之前**，之后 16 次 render
  背靠背填满 GPU，没有人等它。
- **反向是 fan-in**：那一次 collective 的输入梯度要等到**最后一台**相机的
  render backward + SSIM backward 写完才齐。每个 rank 从"第一台相机 backward 完成"
  到"第 16 台完成"之间，反向通信链路完全空闲。

这就是那 3.56 ms 的来源，也是本轮唯一站得住的新结论。

---

## 二、三次实现失败（机制性结论）

### v1：在单个 autograd 节点内部拆分 —— 证伪，慢 4.6%

第一版把分组循环放进 `_FusedScreenAllToAll.backward`。同节点对对照实测：

| 量 | SAGE | PRB v1 | delta |
|---|---:|---:|---:|
| 反向等待 min | 3.559 | 3.730 | +0.171 |
| 反向等待 mean | 4.726 | 6.151 | +1.426 |
| backward | 36.018 | 38.787 | +2.769 |
| fwd_a2a | 7.597 | 8.359 | +0.762 |
| step | 74.010 | 77.626 | +3.615 |
| 16-rank critical step | 74.2787 | 77.8987 | **0.9535x（更慢）** |

**为什么必然失败：** 一次 `apply()` 只产生**一个** autograd 节点。而 autograd 节点
只有在它**全部输出梯度都就绪后**才会被调用——这是反向图的定义。也就是说，
进入 `backward` 的那一刻，join 已经付完了。在节点内部怎么拆都挽回不了重叠，
只多出 3 次 collective 启动开销。

**推论：拆分必须发生在前向图里**，每组一次 `apply()`，才能得到 N 个各自独立就绪的节点。

### v2：前向分组 + 共用 communicator —— 死锁

改成前向分组后，16 rank 全部卡死。诊断（`prb_imbalance_v2_DEADLOCK_shared_comm`）：

- 全部 rank 停在 `SeqNum=9`，`last completed work: 8`；前向 4 组占 seq 5–8，
  所以 seq 9 是**反向第一组**。
- 卡住的 `NumelIn`/`NumelOut` 都能被 9 整除、**不能**被 11 整除 → 确认是反向 9 列交换
  （前向是 11 列）。
- 各 rank 的 in/out 尺寸互不匹配 → **不同 rank 进入了不同组的反向 collective**。

**根因：** 独立 autograd 节点的就绪顺序由各 rank 的核函数完成时间决定，天生不一致；
NCCL 要求同一 communicator 上所有 rank 以**相同顺序**进入 collective。这不是可调的竞态，
是必然冲突。

### v3：前向分组 + 每组独立 communicator —— 仍然死锁

给每个相机组一个 `dist.new_group`（组 0 复用父通信器），使每个通信器每步只承载
一个 collective，理论上组间不存在需要一致的顺序。实测仍然死锁
（`prb_imbalance_v3_DEADLOCK_percomm`），但**失败形态变了**：

| rank | 卡住的 SeqNum |
|---|---|
| 0–3 | 6 |
| 4–15 | 2 |

全部 16 rank 的 `NumelIn % 9 == 0`（都是反向交换），但**停在两个不同的深度**。
这说明每组独立通信器只是把"同一 seq 上组不匹配"换成了"rank 分裂在不同 seq"：
rank 之间在各自通信器上推进到了不同进度，仍然互相等待。

现象补充：死锁时 16 张卡 GPU 利用率显示 **100%**（NCCL 忙等自旋），日志 0 字节且
不增长。**不能用 GPU 利用率判断是否在真正计算**——这一点值得记住。

---

## 三、次级量化（正交，已完成，可作为消融项）

opacity-aware 路由收缩：`get_local2j_ids_bool_opacity_aware` 内核**已编译**
（`rasterize_points.cu:537-660`，数学在 `exact_support.h:47-162`），但**生产 A2A
路径从未调用它**——Python 侧只有 `arguments/__init__.py:382` 和测试里的
`hasattr` 存在性断言。`conic_opacity` 在路由调用点（`__init__.py:608`）已经解包在手边。

离线用真实 PLY 量化（`/jizhicfs/pkuhetu/luolongzan/probe_route_2026_08_02/`，
1,505,936 gaussians，16 相机，ws=16 均匀切分）：

| 量 | 值 |
|---|---:|
| legacy 跨 GPU 行数 | 18,737,489 |
| opacity-aware 行数 | 16,610,359 |
| 减少 | **11.35%** |
| aware 保留但 legacy 丢弃的行（必须为 0） | **0** |
| opacity < 1/255 的 gaussian | 58,342 / 1,505,936 |

严格子集，数学上保守安全（非正定/非有限一律回退 legacy）。**但前向纯传输只有
1.95 ms**，11% 字节折算端到端约 0.2–0.4 ms，不足以支撑主创新点。

另有一个副产物观察：均匀切分下各 owner 收到的行数相差 **4.2 倍**
（min 522,210，max 2,203,827）。但正式基线并非均匀切分——`finish_strategy_final`
的 wall-time 反馈在本配置下**是活跃的**（两个分辨率抑制条件在 3828x2141 下均为假，
warmup 64 iteration 后每步更新），实测负载已均衡到 5% 内，所以这个 4.2 倍不是
线上问题。

---

## 四、代码状态

本轮改动全部为 Python，rasterizer `.so` 未改（哈希与上一轮一致）：

```
arguments/__init__.py                            +27   新增 2 个 opt-in 参数与校验
gaussian_renderer/__init__.py                   +159   前向分组打包/解包
gaussian_renderer/fused_screen_exchange.py      +124   分组交换 + 每组通信器
tests/test_combined_optimizations.py             +88   参数默认关闭、边界校验
tests/test_fused_screen_exchange_distributed.py +282   梯度逐位等价门禁
utils/profile_phases.py                          +18   分组可观测性
```

新增参数 `--pipelined_reverse_exchange`、`--reverse_exchange_groups`，
**默认关闭**，且校验要求 `--fused_screen_exchange` 同时开启。
不开启这两个参数时，代码路径与上一轮 SAGE 完全一致。

### 已过的门禁

- `tests/test_combined_optimizations.py`：14 项全过（含新增的参数与分组边界测试）。
- `tests/test_fused_screen_exchange_distributed.py`（2/4 GPU NCCL）：
  分组交换与整批交换的**梯度逐元素相同**（rtol=0, atol=0），
  4 种分组方式（含逐相机）均通过，辅助列梯度保持精确零。

### 一个必须记录的测试局限

那个"各 rank 反向顺序不同"的契约测试**不是死锁回归防护**。我实测验证过：
在 4 GPU、小张量下，即使强制所有组共用一个 communicator，也**不会**死锁。
真正复现需要 16 rank 的真实核函数时间差异。所以该测试只证明接线可用。

---

## 五、清理与节点状态（如实记录）

- v2 死锁后，我 kill 了自己在 `28.49.39.244` + `29.162.234.163` 上 29912 端口的
  16 个 `train.py`，GPU 显存已确认全部释放，未触碰其他租户进程。
- v3 死锁后，在 `29.162.234.163` 清理成功；但在 `28.59.87.74` 上，8 个进程
  `kill -9` 后 `ps` 已查不到，`nvidia-smi` 仍报持有约 8.9 GB 显存
  （GPU 上下文未回收的僵死状态，进程 unkillable）。我没有在共享节点上继续强制操作。
  **该节点目前仍被我这次失败的运行占着 8 张卡的显存，需要驱动层清理或等待自行释放。**
- 节点池易失：本轮期间节点对变更过两次（`28.49.39.244` 被抢占，
  `28.59.80.224`/`28.59.87.74` 状态反复）。任何跨臂对比都必须在同一节点对上重测。

## 六、产物

```
exp/prb_2n16_20260802/
├── launch_prb_arm.sh                        # role: sage|prb|*_imbalance|grad_*
├── analyze_mechanism.py                     # 等待地板对比
├── analyze_formal.py, analyze_gradients.py  # 复制自上一轮，臂目录已对齐
├── sage_imbalance_oldnodepair_244_163/      # 定位基线（16 phase JSON）
├── prb_imbalance_v1_inside_node_NEGATIVE/   # v1：慢 4.6%
├── prb_imbalance_v2_DEADLOCK_shared_comm/   # v2：死锁，同 seq 组不匹配
└── prb_imbalance_v3_DEADLOCK_percomm/       # v3：死锁，rank 分裂在两个 seq
/jizhicfs/pkuhetu/luolongzan/probe_route_2026_08_02/
├── quantify_route.py                        # 只读离线路由量化
└── route_quant.json                         # 11.35% 结果
```

---

## 七、下一步该怎么做（如果继续）

按可行性排序：

1. **异步 collective 而非拆分。** 用 `dist.all_to_all` 的异步版本
   （`async_op=True`）配合 side stream 与 event，让**一次**反向 collective 与
   剩余 backward 重叠，而不是拆成 N 次。这样只有一个 autograd 节点、
   一个 communicator，绕开了 v1–v3 的全部三个失败原因。这是我认为最可能成功的方向。
2. **在前向图里强制组间顺序。** 让第 g+1 组的输出对第 g 组有一条人造依赖边，
   使反向顺序确定；代价是部分串行化，收益上限低于理想流水但可能仍为正。
3. 若上述均不成立，则本轮的诚实产出就只有**瓶颈重新归因 + 三条负结论**，
   应当把 opacity-aware 路由接线（11.35% 字节，约 0.2–0.4 ms）作为一个小的
   确定性收益单独完成，而不要再宣称流水化。

**目前不能写入论文的内容：** 任何 PRB 加速比、任何"消除了 3.56 ms 等待"的说法。
**可以写入的内容：** 反向 a2a 是 fan-in join 的定位与三条证据、
三种实现路径失败的机制性原因、opacity-aware 路由的离线量化。
