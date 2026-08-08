# H3DGS Campus 30k 4 机 32 卡：3.0x profile 与加速实验

本目录的唯一主目标是：在 `4 nodes x 8 H20`、`world_size=32` 上，以隔离的
historical-algorithm reference 为总加速分母，先完成 normal / imbalance / kernel profile，
再针对实测主瓶颈实现候选，并用同一冻结合同验证稳态 critical-step 总加速
`>= 3.0x`。相对 current combined 的增量加速必须单独报告，不能与不同分母的数字相乘。

## 冻结合同

- 场景：H3DGS Campus 30k，固定 `scene_id=h3dgs_campus_30k`。
- COLMAP source：`/jizhicfs/pkuhetu/luolongzan/data/h3dgs/campus/campus/camera_calibration/aligned`；
  `images.bin` raw camera count 固定为 `22042`。`source_train_camera_count=64` 和
  `--num_train_cameras 64` 表示本短跑实际选择的 camera 数，不得用 raw count 替换；
  Campus 主合同固定 `eval=false`、`num_test_cameras=0`，不做 LLFF holdout。
- 图像：启动命令在本地与四个远端都使用绝对参数
  `--images /jizhicfs/pkuhetu/luolongzan/campus_flat_images`；该目录固定为
  `22042` 个无断链 symlink，并绑定轻量的 `name -> target` manifest SHA256，
  不读取或 hash 约 13GB 的图像内容。
- 初始化 PLY：`/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/h3dgs/campus_30k/point_cloud/iteration_30000`；
  固定 `4,826,131` vertices，并绑定 `point_cloud.ply` SHA256。
- 拓扑：4 台机器，每台 8 张 H20；`bsz=32`。
- 短跑：2048 images / 64 optimizer steps；前 20 steps warmup，随后 40 steps profile。
- 训练语义：`normal dynamic default`；不启用 `--no_heuristics_update`；关闭 densification。
- historical reference：`Grendel-GS-original-ref-20260801` + 原始 rasterizer。
  其上游算法基线是 `6e50e9a`；工作树固定在 `8802c2e` 并带有使原实现可在
  4n32 正确启动、统一载入同一 PLY、全局 rank 切分及 phase profiling 所必需的
  明示补丁。因此它是 patched historical implementation，不是字节级 untouched
  upstream；报告必须给出 HEAD、tracked diff 和补丁边界，详见
  [HISTORICAL_REFERENCE_PATCH_BOUNDARY.md](HISTORICAL_REFERENCE_PATCH_BOUNDARY.md)。
- current baseline：本工作树的 `--combined_optimizations`。
- 每个 arm 创建前都由 live scanner 验证四台节点为 `AVAILABLE 0..7`，同时验证
  rendezvous port；扫描 JSON、inventory SHA256、逐卡 UUID、源码哈希和 rasterizer
  哈希写入 arm，并在远端启动前再次核对逐卡 UUID、显存/利用率与 compute-app
  状态；tracked diff 内容和启动器本身也有独立 SHA256。
- 启动器拒绝覆盖已有输出目录。

## 当前证据边界

本目录下 `PRE_PROFILE_READINESS_REPORT.md`、`RESOURCE_GATE.md` 和两个
`negative_*_20260803_1500` 目录是 **2026-08-03 的旧 DL3DV032 基础设施/资源门禁快照**。
它们证明旧 harness 当时在资源不足时没有越过训练边界，但不是 Campus profile、
Campus correctness 或 Campus 性能结果；其中记录的旧 launcher hashes 在本次迁移后
也不再是当前身份。当前 Campus launcher 仍未产生 4n32 实跑证据，不能把旧 PRE、
RESOURCE_GATE、2n16 DL3DV032 profile 或历史 speedup 写成 Campus 当前结论。

## Profile 顺序

1. `original`：patched historical algorithm 的总加速分母。
2. `combined`：当前 normal-default 基线与无扰动 phase profile。
3. `combined_imbalance`：barrier 消融，只用于拆分 arrival skew / transfer。
4. `combined_kernels`：5 个稳态 step 的 kernel 聚合。
5. 根据前三项证据选择候选；`fused`、`route`、`sage` 仅作为已有机制消融入口。

启动示例（四台节点必须来自紧邻本次运行的 live scan）：

```bash
bash exp/comm_bottleneck_4n32_20260803/launch_profile_arm.sh \
  combined 30728 exp/comm_bottleneck_4n32_20260803/combined_normal \
  NODE0 NODE1 NODE2 NODE3
```

完整 profile 序列使用四个连续端口，并在每个 arm 前重新扫描：

```bash
bash exp/comm_bottleneck_4n32_20260803/run_profile_sequence.sh \
  profile1_YYYYMMDD_HHMM 30728 NODE0 NODE1 NODE2 NODE3
```

profile 与 correctness launcher 共用物理 GPU UUID lease namespace；四个
persistent SSH child 必须全部完成 contract-bound 远端复核并写入 ready marker，
parent 才会原子释放 start gate。任一节点预检或运行失败都会定向终止并等待其余
children。单次 40-step profile 的 `claim_eligible` 固定为 `false`；它只用于定位
瓶颈和性能门禁，最终论文速度结论还需要无 profile-instrumentation 的配对重复。

分析示例：

```bash
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_4n32_20260803/analyze_profiles.py \
  --baseline original \
  --arm original=exp/comm_bottleneck_4n32_20260803/original_normal \
  --arm combined=exp/comm_bottleneck_4n32_20260803/combined_normal \
  --arm combined_imbalance=exp/comm_bottleneck_4n32_20260803/combined_imbalance \
  --output exp/comm_bottleneck_4n32_20260803/profile_analysis.json
```

`combined_imbalance` 会改变调度，不能进入正式性能表。严格论文结论仍需完整的
`B1 -> C1 -> C2 -> B2`、全秩/全字段梯度、candidate repeat、最终 PLY/质量门禁。
4n32 的 `bsz=32` 梯度快照固定为合法 step 起点 `1,513,993,1025`；旧 2n16
`bsz=16` 合同中的 `1009` 在这里不可达，不能照搬。

候选冻结后，四个独立 arm 的梯度门禁使用：

```bash
bash exp/comm_bottleneck_4n32_20260803/run_correctness_sequence.sh \
  sage strict4n32_YYYYMMDD_HHMM corr1_YYYYMMDD_HHMM 30740 \
  NODE0 NODE1 NODE2 NODE3

CUDA_VISIBLE_DEVICES='' /jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python \
  exp/comm_bottleneck_4n32_20260803/analyze_correctness.py \
  --b1 exp/comm_bottleneck_4n32_20260803/corr1_YYYYMMDD_HHMM_B1 \
  --c1 exp/comm_bottleneck_4n32_20260803/corr1_YYYYMMDD_HHMM_C1 \
  --c2 exp/comm_bottleneck_4n32_20260803/corr1_YYYYMMDD_HHMM_C2 \
  --b2 exp/comm_bottleneck_4n32_20260803/corr1_YYYYMMDD_HHMM_B2 \
  --output exp/comm_bottleneck_4n32_20260803/correctness_analysis.json
```

`run_correctness_sequence.sh` 的 candidate 只能是 `fused`、`route` 或 `sage`；
它固定执行 `B1(combined) -> C1(candidate) -> C2(candidate) -> B2(combined)`。
每个 arm 为 `1056 images / 33 optimizer steps`，只在合法 step 起点保存梯度，
不把 correctness 短跑混入 2048-image profile 性能表。启动器在 live scan 后按
32 个物理 GPU UUID 获取共享原子租约，并在远端启动前再次复核；profile 与
correctness launcher 必须共用同一 lease namespace。收到 `HUP/INT/TERM` 时只会
定向终止自身的 SSH children、等待退出后释放租约。`SIGKILL` 可能留下 fail-closed
的 stale lease；只有在人工确认相应 GPU 上没有残留作业后才可精确移除，不能自动回收。
极端情况下若已登记 child 的 `/proc` 身份在清理时不可读取，launcher 会优先保留
lease 或阻塞等待，而不是猜测 PID 后误杀；SSH/sshd 异常断链后的远端回收仍必须
用 live GPU scan 复核，不能仅凭本地 launcher 退出推断。

分析器要求 `32 ranks x 4 iterations x 6 fields` 的 manifest 与 tensor dump 全部
存在，并要求每个 arm 带有不可变的
`launcher_logs/correctness_launch_contract.json`。v2 launch contract 冻结四节点、
Campus source/images/PLY、raw/effective camera count、精确 vertex count、源码与
rasterizer 哈希、role flags、normal-default 语义、运行顺序和实现指纹；同一
`sequence_id` 下的四个 `run_id` 必须唯一，`B1/B2` 与 `C1/C2` 各自实现指纹必须
一致，baseline 与 candidate 指纹必须不同。每份 snapshot 还要绑定 arm role、run、
implementation 与 launch-contract SHA256，跨 arm hardlink 复用会被拒绝。

除此之外，所有快照的 shape、`torch.float32` dtype、Gaussian 字段尾维、字段间
Gaussian 数、跨冻结 iteration 点数、metadata SHA256 和数值有限性必须一致；
重复 JSON key 与 `bool/int` 嵌套类型混淆也会 fail closed。cross-arm
`B1-C1/B2-C2` 与 candidate-repeat `C1-C2` 分开报告，并以逐键 `B1-B2 max_abs`
作为 envelope。退出码 `0/1/2` 分别表示梯度门禁通过、数值门禁失败、产物合同
无效。它不覆盖 loss trajectory、最终 PLY 或 render quality，单独通过不能称为
“严格无损”。旧 2n16 快照或手工复制的四目录没有这些身份字段，不能被此 4n32
分析器接受。

`finish_stats_allgather` 是包含 `finish_stats_tensorize`、
`finish_stats_collective`、`finish_stats_d2h` 的父 span，不能与三个子 span 相加；
normal profile 中的 collective 时长包含到达偏斜，纯传输解释必须参考 imbalance 消融。
任何时刻不足四台整机 `AVAILABLE` 时，启动器都会在训练边界之前失败；为保留
可审计的资源证据，失败的 arm 目录只允许包含 `launcher_logs/gpu_scan.json`；
`RECLAIMABLE` 节点只有在得到明确授权、精确清理对应进程组并复扫为
`AVAILABLE` 后才可使用。

分析器固定接受 `4x8 / ws32 / 40 batches`，并要求 arm label 与启动器记录的
`role` 完全一致。它还会复核 original/current repo 身份、rasterizer、源码与 dirty
diff 哈希、arm-local live scan、四个 node status、逐卡 UUID，以及所有 phase/nested
数值的有限性；缺字段、`2x16` 冒充 ws32、失败 rank 或跨 arm phase schema 漂移均
直接退出非零。
