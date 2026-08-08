#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "usage: bash launch_profile_arm.sh normal|fused|route|fused_route|elastic|fused_elastic|imbalance|fused_imbalance|kernels|grad_normal|grad_fused|grad_fused_route PORT OUTPUT" >&2
  exit 2
fi

ROLE=$1
MASTER_PORT=$2
OUT=$3
REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS
SOURCE=/jizhicfs/pkuhetu/luolongzan/data/dl3dv/032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7/gaussian_splat
PLY=/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/dl3dv/032dee9f_30k/point_cloud/iteration_30000
MASTER_ADDR=28.49.39.244
NODES=(28.49.39.244 29.162.234.163)
GPU_LIST_SHA256=72e57236b2b33fbe4f06a38544b44a57beb8de2c47c8143f33321f478cdf4e37
EXPECTED_RASTERIZER_SHA256=163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212

case "$ROLE" in
  normal|fused|route|fused_route|elastic|fused_elastic|imbalance|fused_imbalance|kernels|grad_normal|grad_fused|grad_fused_route) ;;
  *) echo "invalid role: $ROLE" >&2; exit 2 ;;
esac

mkdir -p "$OUT/launcher_logs"
printf '%s\n' \
  "role=$ROLE" \
  "repo=$REPO" \
  "repo_head=$(git -C "$REPO" rev-parse HEAD)" \
  "arguments_sha256=$(sha256sum "$REPO/arguments/__init__.py" | cut -d ' ' -f 1)" \
  "phase_profiler_sha256=$(sha256sum "$REPO/utils/profile_phases.py" | cut -d ' ' -f 1)" \
  "gradient_snapshot_sha256=$(sha256sum "$REPO/utils/gaussian_gradient_snapshot.py" | cut -d ' ' -f 1)" \
  "train_internal_sha256=$(sha256sum "$REPO/train_internal.py" | cut -d ' ' -f 1)" \
  "renderer_python_sha256=$(sha256sum "$REPO/gaussian_renderer/__init__.py" | cut -d ' ' -f 1)" \
  "workload_division_sha256=$(sha256sum "$REPO/gaussian_renderer/workload_division.py" | cut -d ' ' -f 1)" \
  "fused_exchange_sha256=$(sha256sum "$REPO/gaussian_renderer/fused_screen_exchange.py" | cut -d ' ' -f 1)" \
  "master_addr=$MASTER_ADDR" \
  "master_port=$MASTER_PORT" \
  "nodes=${NODES[*]}" \
  "gpu_list_sha256=$GPU_LIST_SHA256" \
  "rasterizer_sha256=$EXPECTED_RASTERIZER_SHA256" \
  "source=$SOURCE" \
  "load_ply_path=$PLY" \
  "iterations=1024" \
  "bsz=16" \
  "candidate=combined_optimizations" \
  > "$OUT/launcher_logs/launch_contract.txt"

pids=()
for node_rank in 0 1; do
  host=${NODES[$node_rank]}
  log="$OUT/launcher_logs/node_rank${node_rank}_${host}.log"
  status="$OUT/launcher_logs/node_rank${node_rank}.status"
  (
    set +e
    ssh -p 36000 -o BatchMode=yes -o ConnectTimeout=10 \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
      "$host" /bin/bash -s -- \
      "$node_rank" "$MASTER_ADDR" "$MASTER_PORT" "$OUT" "$ROLE" \
      "$REPO" "$SOURCE" "$PLY" "$EXPECTED_RASTERIZER_SHA256" > "$log" 2>&1 <<'REMOTE'
set -euo pipefail
NODE_RANK=$1
MASTER_ADDR=$2
MASTER_PORT=$3
OUT=$4
ROLE=$5
REPO=$6
SOURCE=$7
PLY=$8
EXPECTED_RASTERIZER_SHA256=$9

cd "$REPO"
export PATH=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin:/usr/local/cuda/bin:/opt/rh/gcc-toolset-13/root/usr/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO/submodules/diff-gaussian-rasterization:$REPO"
HOSTNAME_OVERRIDE=/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/tools/libgrendel_hostname_override.so
RASTERIZER_SO="$REPO/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/_C.cpython-311-x86_64-linux-gnu.so"
test -r "$HOSTNAME_OVERRIDE"
test "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" = "$EXPECTED_RASTERIZER_SHA256"
export GRENDEL_UNIQUE_HOSTNAME="grendel-comm-profile-n${NODE_RANK}"
export LD_PRELOAD="$HOSTNAME_OVERRIDE${LD_PRELOAD:+:$LD_PRELOAD}"
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=bond1
export GLOO_SOCKET_IFNAME=bond1
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
export NCCL_IB_GID_INDEX=3
export NCCL_IB_SL=3
export NCCL_IB_TC=160
export NCCL_IB_TIMEOUT=22
export NCCL_DMABUF_ENABLE=0
export NCCL_NET_GDR_LEVEL=0

diagnostic_args=()
profile_args=(--profile_phases --profile_warmup_batches 20 --profile_max_batches 40)
if [[ "$ROLE" == fused || "$ROLE" == fused_route || "$ROLE" == fused_elastic || "$ROLE" == fused_imbalance || "$ROLE" == grad_fused || "$ROLE" == grad_fused_route ]]; then
  diagnostic_args+=(--fused_screen_exchange)
fi
if [[ "$ROLE" == route || "$ROLE" == fused_route || "$ROLE" == grad_fused_route ]]; then
  diagnostic_args+=(--compact_single_owner_route)
fi
if [[ "$ROLE" == elastic || "$ROLE" == fused_elastic ]]; then
  diagnostic_args+=(--critical_path_elastic_routing --save_strategy_history)
fi
if [[ "$ROLE" == imbalance || "$ROLE" == fused_imbalance ]]; then
  diagnostic_args+=(--profile_imbalance)
elif [[ "$ROLE" == kernels ]]; then
  diagnostic_args+=(--profile_kernels 5)
fi
if [[ "$ROLE" == grad_normal || "$ROLE" == grad_fused || "$ROLE" == grad_fused_route ]]; then
  export GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS=1,513,993,1009
  export GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE=dump
  profile_args=()
fi

exec /jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/torchrun \
  --nnodes=2 --nproc-per-node=8 \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --max_restarts=0 \
  "$REPO/train.py" \
  -s "$SOURCE" -m "$OUT" --images images \
  --eval --llffhold 8 --backend default \
  --bsz 16 --iterations 1024 \
  --load_ply_path "$PLY" \
  --num_train_cameras 64 --num_test_cameras 0 \
  --preload_dataset_to_gpu --preload_dataset_to_gpu_threshold 0 \
  --distributed_save --disable_auto_densification \
  "${profile_args[@]}" \
  --log_interval 250 \
  --test_iterations 100000000 \
  --save_iterations 100000000 \
  --checkpoint_iterations 100000000 \
  --combined_optimizations \
  "${diagnostic_args[@]}"
REMOTE
    rc=$?
    printf '%s\n' "$rc" > "$status"
    exit "$rc"
  ) &
  pids+=("$!")
done

rc=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    rc=1
  fi
done

if [[ "$rc" -ne 0 ]]; then
  echo "$ROLE failed; inspect $OUT/launcher_logs" >&2
  exit "$rc"
fi
echo "$ROLE complete: $OUT"
