#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "usage: bash launch_arm.sh original|combined PORT OUTPUT" >&2
  exit 2
fi

ROLE=$1
MASTER_PORT=$2
OUT=$3
CURRENT_REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS
ORIGINAL_REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801
SOURCE=/jizhicfs/pkuhetu/luolongzan/data/dl3dv/032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7/gaussian_splat
PLY=/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/dl3dv/032dee9f_30k/point_cloud/iteration_30000
MASTER_ADDR=28.59.80.224
NODES=(28.59.80.224 28.59.87.74)

case "$ROLE" in
  original) REPO=$ORIGINAL_REPO ;;
  combined) REPO=$CURRENT_REPO ;;
  *) echo "invalid role: $ROLE" >&2; exit 2 ;;
esac

mkdir -p "$OUT/launcher_logs"
printf '%s\n' \
  "role=$ROLE" \
  "repo=$REPO" \
  "master_addr=$MASTER_ADDR" \
  "master_port=$MASTER_PORT" \
  "nodes=${NODES[*]}" \
  "source=$SOURCE" \
  "load_ply_path=$PLY" \
  "iterations=1024" \
  "bsz=16" \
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
      "$REPO" "$SOURCE" "$PLY" > "$log" 2>&1 <<'REMOTE'
set -euo pipefail
NODE_RANK=$1
MASTER_ADDR=$2
MASTER_PORT=$3
OUT=$4
ROLE=$5
REPO=$6
SOURCE=$7
PLY=$8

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
test -r "$HOSTNAME_OVERRIDE"
export GRENDEL_UNIQUE_HOSTNAME="grendel-total-n${NODE_RANK}"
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

extra_args=()
if [[ "$ROLE" == combined ]]; then
  extra_args+=(--combined_optimizations)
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
  --profile_phases --profile_warmup_batches 20 --profile_max_batches 40 \
  --log_interval 250 \
  --test_iterations 100000000 \
  --save_iterations 100000000 \
  --checkpoint_iterations 100000000 \
  "${extra_args[@]}"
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
