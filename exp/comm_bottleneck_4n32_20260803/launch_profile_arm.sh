#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 7 ]]; then
  echo "usage: bash launch_profile_arm.sh ROLE PORT OUTPUT NODE0 NODE1 NODE2 NODE3" >&2
  echo "roles: original combined fused route sage combined_imbalance sage_imbalance combined_kernels sage_kernels" >&2
  exit 2
fi

ROLE=$1
MASTER_PORT=$2
OUT_TEXT=$3
NODES=("$4" "$5" "$6" "$7")
MASTER_ADDR=${NODES[0]}

CURRENT_REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS
ORIGINAL_REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801
SCENE_ID=h3dgs_campus_30k
SOURCE=/jizhicfs/pkuhetu/luolongzan/data/h3dgs/campus/campus/camera_calibration/aligned
IMAGES=/jizhicfs/pkuhetu/luolongzan/campus_flat_images
PLY=/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/h3dgs/campus_30k/point_cloud/iteration_30000
GPU_LIST=/jizhicfs/pkuhetu/luolongzan/gpu-list.txt
PYTHON=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python
TORCHRUN=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/torchrun
GPU_SCANNER=/root/.codex/skills/find-available-gpus/scripts/scan_gpu_list.py
HOSTNAME_OVERRIDE=/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/tools/libgrendel_hostname_override.so
CURRENT_RASTERIZER_SHA256=163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212
ORIGINAL_RASTERIZER_SHA256=5d191e657c52106115ecb7f81c1e0e262a5c8d98beff8767253b93f7b09fa166
EXPECTED_SOURCE_IMAGES_BIN_SHA256=e19990bffd334fa7924a4fab4323d3a4fb013a130cdc026836245bb82f1e90a2
EXPECTED_SOURCE_CAMERAS_BIN_SHA256=c76cf7d3f40cd5598016980144fbe3ad3066cb9d6c9b83a11303fc7515b2a229
EXPECTED_RAW_SOURCE_CAMERA_COUNT=22042
EXPECTED_IMAGE_ENTRY_COUNT=22042
EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256=ee6b2e5b955b24161e605711fdb92c0c3d526d13851fff2642c2ed320ce85f4a
EXPECTED_LOAD_PLY_SHA256=f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e
EXPECTED_LOAD_PLY_VERTEX_COUNT=4826131

case "$ROLE" in
  original)
    REPO=$ORIGINAL_REPO
    EXPECTED_RASTERIZER_SHA256=$ORIGINAL_RASTERIZER_SHA256
    ;;
  combined|fused|route|sage|combined_imbalance|sage_imbalance|combined_kernels|sage_kernels)
    REPO=$CURRENT_REPO
    EXPECTED_RASTERIZER_SHA256=$CURRENT_RASTERIZER_SHA256
    ;;
  *)
    echo "invalid role: $ROLE" >&2
    exit 2
    ;;
esac

COMBINED_OPTIMIZATIONS=true
FUSED_SCREEN_EXCHANGE=false
COMPACT_SINGLE_OWNER_ROUTE=false
PROFILE_IMBALANCE=false
PROFILE_KERNELS=0
if [[ "$ROLE" == original ]]; then
  COMBINED_OPTIMIZATIONS=false
elif [[ "$ROLE" == fused ]]; then
  FUSED_SCREEN_EXCHANGE=true
elif [[ "$ROLE" == route ]]; then
  COMPACT_SINGLE_OWNER_ROUTE=true
elif [[ "$ROLE" == sage || "$ROLE" == sage_imbalance || "$ROLE" == sage_kernels ]]; then
  FUSED_SCREEN_EXCHANGE=true
  COMPACT_SINGLE_OWNER_ROUTE=true
fi
if [[ "$ROLE" == combined_imbalance || "$ROLE" == sage_imbalance ]]; then
  PROFILE_IMBALANCE=true
elif [[ "$ROLE" == combined_kernels || "$ROLE" == sage_kernels ]]; then
  PROFILE_KERNELS=5
fi

if [[ -e "$OUT_TEXT" || -L "$OUT_TEXT" ]]; then
  echo "refusing to overwrite existing output: $OUT_TEXT" >&2
  exit 2
fi
OUT=$(realpath -m -- "$OUT_TEXT")
if [[ -e "$OUT" || -L "$OUT" ]]; then
  echo "refusing to overwrite existing output: $OUT" >&2
  exit 2
fi
if [[ "${NODES[0]}" == "${NODES[1]}" || "${NODES[0]}" == "${NODES[2]}" || \
      "${NODES[0]}" == "${NODES[3]}" || "${NODES[1]}" == "${NODES[2]}" || \
      "${NODES[1]}" == "${NODES[3]}" || "${NODES[2]}" == "${NODES[3]}" ]]; then
  echo "the four requested nodes must be unique" >&2
  exit 2
fi
if [[ ! "$MASTER_PORT" =~ ^[0-9]+$ ]] || (( MASTER_PORT < 1024 || MASTER_PORT > 65535 )); then
  echo "invalid rendezvous port: $MASTER_PORT" >&2
  exit 2
fi
for host in "${NODES[@]}"; do
  resolved_ssh_port=$(/usr/bin/ssh -G "$host" 2>/dev/null | awk '$1 == "port" {print $2; exit}')
  if [[ "$resolved_ssh_port" != 36000 ]]; then
    echo "live scanner SSH config for $host resolves port $resolved_ssh_port, expected 36000" >&2
    exit 2
  fi
done

OUT_PARENT=$(dirname -- "$OUT")
mkdir -p "$OUT_PARENT"
if ! mkdir -- "$OUT"; then
  echo "failed to atomically reserve new output: $OUT" >&2
  exit 2
fi
mkdir -- "$OUT/launcher_logs"
SCAN_TMP=$(mktemp -p "$OUT/launcher_logs" ".gpu_scan_${ROLE}.XXXXXX.json")
cleanup_scan_tmp() {
  if [[ -f "$SCAN_TMP" ]]; then
    rm -f -- "$SCAN_TMP"
  fi
}
trap cleanup_scan_tmp EXIT
"$PYTHON" -P "$GPU_SCANNER" --json --gpu-list "$GPU_LIST" \
  --ports "$MASTER_PORT" --expected-gpus 8 --samples 3 --sample-interval 2 \
  > "$SCAN_TMP"

SCAN_PATH="$OUT/launcher_logs/gpu_scan.json"
mv -- "$SCAN_TMP" "$SCAN_PATH"
trap - EXIT

# A successful scanner invocation is evidence even when the requested hosts are
# BUSY.  Publish the raw arm-local JSON before applying selection policy.
"$PYTHON" -P - "$SCAN_PATH" "${NODES[@]}" <<'PY'
import json
import sys

scan_path, *requested = sys.argv[1:]
payload = json.load(open(scan_path, encoding="utf-8"))
if len(requested) != 4 or len(set(requested)) != 4:
    raise SystemExit("exactly four unique nodes are required")
by_host = {item["host"]: item for item in payload["results"]}
expected = list(range(8))
failures = []
selected_uuids = []
for host in requested:
    item = by_host.get(host)
    if item is None:
        failures.append(f"{host}: absent from live gpu-list inventory")
        continue
    safe = item.get("safe_gpu_indices", [])
    if item.get("status") != "AVAILABLE" or safe != expected:
        failures.append(
            f"{host}: status={item.get('status')} safe={safe}; need AVAILABLE 0..7"
        )
    if item.get("listener_ports"):
        failures.append(f"{host}: requested rendezvous port already has a listener")
    gpus = sorted(item.get("gpus", []), key=lambda gpu: int(gpu["index"]))
    if [int(gpu["index"]) for gpu in gpus] != expected:
        failures.append(f"{host}: invalid GPU index inventory")
    else:
        selected_uuids.extend(gpu.get("uuid") for gpu in gpus)
if len(selected_uuids) != 32 or len(set(selected_uuids)) != 32:
    failures.append(
        f"selected GPU UUIDs are not globally unique: total={len(selected_uuids)} "
        f"unique={len(set(selected_uuids))}; host aliases may overlap"
    )
if failures:
    raise SystemExit("4n32 live preflight failed:\n" + "\n".join(failures))
print(
    "4n32 live preflight passed: inventory_sha256={} hosts={}".format(
        payload["gpu_list_sha256"], ",".join(requested)
    )
)
PY

readarray -t SCAN_CONTRACT < <("$PYTHON" -P - "$SCAN_PATH" "${NODES[@]}" <<'PY'
import hashlib
import json
import sys

scan_path, *requested = sys.argv[1:]
payload = json.load(open(scan_path, encoding="utf-8"))
by_host = {item["host"]: item for item in payload["results"]}
rows = []
for host in requested:
    for gpu in sorted(by_host[host]["gpus"], key=lambda item: int(item["index"])):
        rows.append(f"{host}:{int(gpu['index'])}:{gpu['uuid']}")
serialized = "|".join(rows)
print(payload["gpu_list_sha256"])
print(hashlib.sha256(serialized.encode("ascii")).hexdigest())
print(serialized)
print(payload["generated_at"])
for host in requested:
    gpus = sorted(by_host[host]["gpus"], key=lambda item: int(item["index"]))
    print(",".join(gpu["uuid"] for gpu in gpus))
PY
)
GPU_LIST_SHA256=${SCAN_CONTRACT[0]}
GPU_UUID_FINGERPRINT=${SCAN_CONTRACT[1]}
SELECTED_GPU_UUIDS=${SCAN_CONTRACT[2]}
GPU_SCAN_GENERATED_AT=${SCAN_CONTRACT[3]}
GPU_SCAN_SHA256=$(sha256sum "$SCAN_PATH" | cut -d ' ' -f 1)
GPU_SCANNER_SHA256=$(sha256sum "$GPU_SCANNER" | cut -d ' ' -f 1)
ACTUAL_GPU_LIST_SHA256=$(sha256sum "$GPU_LIST" | cut -d ' ' -f 1)
if [[ "$ACTUAL_GPU_LIST_SHA256" != "$GPU_LIST_SHA256" ]]; then
  echo "gpu-list.txt changed while the live scan was running" >&2
  exit 2
fi

# Profile and correctness arms share one fail-closed lease namespace.  Each
# physical GPU is reserved independently so overlapping host subsets conflict.
GPU_LEASE_ROOT=/jizhicfs/pkuhetu/luolongzan/.grendel_4n32_gpu_leases
mkdir -p "$GPU_LEASE_ROOT"
if [[ ! -d "$GPU_LEASE_ROOT" || -L "$GPU_LEASE_ROOT" ]]; then
  echo "GPU lease root is not a regular directory: $GPU_LEASE_ROOT" >&2
  exit 2
fi
GPU_LEASE_PATHS=()
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
GPU_LEASE_RELEASE_SAFE=true
pids=()
pid_starttimes=()

# BEGIN PROFILE_CHILD_LIFECYCLE
release_gpu_leases() {
  [[ "$BASHPID" == "$GPU_LEASE_OWNER_BASHPID" ]] || return 0
  if [[ "${GPU_LEASE_RELEASE_SAFE:-true}" != true ]]; then
    echo "warning: preserving GPU leases because a registered child identity remained unknown" >&2
    echo "verify that no owning 4n32 job remains before manually removing these leases" >&2
    return 0
  fi
  local lease_path
  for lease_path in "${GPU_LEASE_PATHS[@]}"; do
    if ! rmdir -- "$lease_path" 2>/dev/null; then
      echo "warning: failed to release owned GPU lease: $lease_path" >&2
    fi
  done
  GPU_LEASE_PATHS=()
}

PROC_IDENTITY_STATE=unknown
PROC_STARTTIME=
read_proc_starttime() {
  local pid=$1 stat_line stat_tail
  local -a stat_fields=()
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
  IFS= read -r stat_line < "/proc/$pid/stat" || return 1
  stat_tail=${stat_line##*) }
  [[ "$stat_tail" != "$stat_line" ]] || return 1
  read -r -a stat_fields <<< "$stat_tail"
  # stat_tail begins at proc field 3; indexes 1 and 19 are PPID/starttime.
  [[ "${#stat_fields[@]}" -ge 20 && \
     "${stat_fields[1]}" == "$GPU_LEASE_OWNER_BASHPID" && \
     "${stat_fields[19]}" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "${stat_fields[19]}"
}

capture_direct_child_identity() {
  local pid=$1 attempt observed
  PROC_IDENTITY_STATE=unknown
  PROC_STARTTIME=
  for attempt in {1..20}; do
    if observed=$(read_proc_starttime "$pid"); then
      PROC_IDENTITY_STATE=running
      PROC_STARTTIME=$observed
      return 0
    fi
    if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      PROC_IDENTITY_STATE=exited
      return 1
    fi
    sleep 0.01
  done
  if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
    PROC_IDENTITY_STATE=exited
    return 1
  fi
  return 2
}

child_pid_identity_matches() {
  local child_index=$1 pid expected_starttime actual_starttime
  pid=${pids[$child_index]:-}
  expected_starttime=${pid_starttimes[$child_index]:-}
  [[ -n "$pid" && -n "$expected_starttime" ]] || return 1
  actual_starttime=$(read_proc_starttime "$pid") || return 1
  [[ "$actual_starttime" == "$expected_starttime" ]]
}

child_job_is_running() {
  local child_index=$1
  # /proc identity is authoritative. `jobs -p` can retain a completed job until
  # wait, while PID alone can be reused by an unrelated process.
  child_pid_identity_matches "$child_index"
}

terminate_local_children() {
  [[ "$BASHPID" == "$GPU_LEASE_OWNER_BASHPID" ]] || return 0
  local child_index pid child_rc status_path
  local -a wait_safe=()
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    [[ -n "$pid" ]] || continue
    wait_safe[$child_index]=true
    if child_job_is_running "$child_index"; then
      kill -TERM "$pid" 2>/dev/null || true
    elif [[ -z "${pid_starttimes[$child_index]:-}" ]]; then
      if capture_direct_child_identity "$pid"; then
        pid_starttimes[$child_index]=$PROC_STARTTIME
        kill -TERM "$pid" 2>/dev/null || true
      elif [[ "$PROC_IDENTITY_STATE" == unknown ]]; then
        # Without either a captured identity or proof of exit, neither signal
        # nor an unbounded wait is safe.
        wait_safe[$child_index]=false
        GPU_LEASE_RELEASE_SAFE=false
        echo "warning: refusing to signal or wait for unverified child pid=$pid" >&2
      fi
    fi
  done
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    [[ -n "$pid" ]] || continue
    if [[ "${wait_safe[$child_index]:-false}" != true ]]; then
      child_rc=125
    elif wait "$pid" 2>/dev/null; then child_rc=0; else child_rc=$?; fi
    status_path="$OUT/launcher_logs/node_rank${child_index}.status"
    [[ -d "$OUT/launcher_logs" ]] && printf '%s\n' "$child_rc" > "$status_path"
    pids[$child_index]=
    pid_starttimes[$child_index]=
  done
  # Clearing the full array after waits prevents a later PID reuse from ever
  # becoming a cleanup target owned by this launcher.
  pids=()
  pid_starttimes=()
}

cleanup_launcher_exit() {
  [[ "$BASHPID" == "$GPU_LEASE_OWNER_BASHPID" ]] || return 0
  trap '' HUP INT TERM
  trap - EXIT
  terminate_local_children
  release_gpu_leases
}

handle_launcher_signal() {
  local exit_code=$1
  if [[ "$BASHPID" != "$GPU_LEASE_OWNER_BASHPID" ]]; then
    exit "$exit_code"
  fi
  if [[ "$GPU_LEASE_CRITICAL" == true || "$CHILD_SPAWN_CRITICAL" == true ]]; then
    GPU_LEASE_PENDING_SIGNAL=$exit_code
    return 0
  fi
  trap '' HUP INT TERM
  trap - EXIT
  terminate_local_children
  release_gpu_leases
  exit "$exit_code"
}

register_ssh_child() {
  local child_index=$1 child_pid=$2 registration_state
  pids[$child_index]=$child_pid
  pid_starttimes[$child_index]=
  if capture_direct_child_identity "$child_pid"; then
    pid_starttimes[$child_index]=$PROC_STARTTIME
    registration_state=running
  else
    registration_state=$PROC_IDENTITY_STATE
  fi
  CHILD_SPAWN_CRITICAL=false
  if [[ -n "$GPU_LEASE_PENDING_SIGNAL" ]]; then
    local pending_signal=$GPU_LEASE_PENDING_SIGNAL
    GPU_LEASE_PENDING_SIGNAL=
    handle_launcher_signal "$pending_signal"
  fi
  if [[ "$registration_state" == unknown ]]; then
    echo "failed to capture direct SSH child identity after retries: rank=$child_index pid=$child_pid" >&2
    return 1
  fi
}

REAPED_ANY=false
REAPED_NONZERO=false
reap_finished_children() {
  REAPED_ANY=false
  REAPED_NONZERO=false
  local child_index pid child_rc status_path
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    if [[ -z "$pid" ]] || child_job_is_running "$child_index"; then continue; fi
    if wait "$pid"; then child_rc=0; else child_rc=$?; fi
    status_path="$OUT/launcher_logs/node_rank${child_index}.status"
    printf '%s\n' "$child_rc" > "$status_path"
    pids[$child_index]=
    pid_starttimes[$child_index]=
    REAPED_ANY=true
    [[ "$child_rc" -eq 0 ]] || REAPED_NONZERO=true
  done
}

registered_child_count() {
  local child_index count=0
  for child_index in "${!pids[@]}"; do
    [[ -n "${pids[$child_index]}" ]] && count=$((count + 1))
  done
  printf '%s\n' "$count"
}
# END PROFILE_CHILD_LIFECYCLE

trap cleanup_launcher_exit EXIT
trap 'handle_launcher_signal 129' HUP
trap 'handle_launcher_signal 130' INT
trap 'handle_launcher_signal 143' TERM

readarray -t SORTED_GPU_UUIDS < <(
  printf '%s\n' "${SCAN_CONTRACT[@]:4:4}" | tr ',' '\n' | LC_ALL=C sort
)
# BEGIN PROFILE_GPU_LEASE_ACQUIRE
acquire_gpu_leases() {
  if [[ "${#SORTED_GPU_UUIDS[@]}" -ne 32 ]]; then
    echo "cannot acquire GPU leases: expected 32 UUIDs, found ${#SORTED_GPU_UUIDS[@]}" >&2
    return 2
  fi
  local gpu_uuid lease_path lease_acquired pending_signal
  for gpu_uuid in "${SORTED_GPU_UUIDS[@]}"; do
    if [[ ! "$gpu_uuid" =~ ^GPU-[0-9A-Fa-f-]+$ ]]; then
      echo "cannot acquire GPU lease for invalid UUID: $gpu_uuid" >&2
      return 2
    fi
    lease_path="$GPU_LEASE_ROOT/$gpu_uuid"
    GPU_LEASE_CRITICAL=true
    lease_acquired=false
    if mkdir -- "$lease_path"; then
      GPU_LEASE_PATHS+=("$lease_path")
      lease_acquired=true
    fi
    GPU_LEASE_CRITICAL=false
    if [[ -n "$GPU_LEASE_PENDING_SIGNAL" ]]; then
      pending_signal=$GPU_LEASE_PENDING_SIGNAL
      GPU_LEASE_PENDING_SIGNAL=
      handle_launcher_signal "$pending_signal"
    fi
    if [[ "$lease_acquired" != true ]]; then
      echo "GPU UUID is already leased by another 4n32 launcher: $gpu_uuid" >&2
      echo "a stale lease may be removed only after verifying that no owning 4n32 job remains: $lease_path" >&2
      return 2
    fi
  done
}
# END PROFILE_GPU_LEASE_ACQUIRE
if ! acquire_gpu_leases; then
  exit 2
fi
echo "acquired ${#GPU_LEASE_PATHS[@]} profile GPU UUID leases"

RASTERIZER_SO="$REPO/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/_C.cpython-311-x86_64-linux-gnu.so"
RASTERIZER_SUBMODULE="$REPO/submodules/diff-gaussian-rasterization"
PLY_FILE="$PLY/point_cloud.ply"
SOURCE_IMAGES_BIN="$SOURCE/sparse/0/images.bin"
SOURCE_CAMERAS_BIN="$SOURCE/sparse/0/cameras.bin"
test -r "$HOSTNAME_OVERRIDE"
test -r "$RASTERIZER_SO"
test -r "$PLY_FILE"
test -r "$SOURCE_IMAGES_BIN"
test -r "$SOURCE_CAMERAS_BIN"
test -d "$IMAGES"
test "$(realpath -- "$SOURCE")" = "$SOURCE"
test "$(realpath -- "$IMAGES")" = "$IMAGES"
test "$(realpath -- "$PLY")" = "$PLY"
test "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" = "$EXPECTED_RASTERIZER_SHA256"

SOURCE_IMAGES_BIN_SHA256=$(sha256sum "$SOURCE_IMAGES_BIN" | cut -d ' ' -f 1)
SOURCE_CAMERAS_BIN_SHA256=$(sha256sum "$SOURCE_CAMERAS_BIN" | cut -d ' ' -f 1)
RAW_SOURCE_CAMERA_COUNT=$("$PYTHON" -P - "$SOURCE_IMAGES_BIN" <<'PY'
import struct
import sys

with open(sys.argv[1], "rb") as handle:
    raw = handle.read(8)
if len(raw) != 8:
    raise SystemExit("COLMAP images.bin is missing its image-count header")
print(struct.unpack("<Q", raw)[0])
PY
)
LOAD_PLY_VERTEX_COUNT=$("$PYTHON" -P - "$PLY_FILE" <<'PY'
import re
import sys

with open(sys.argv[1], "rb") as handle:
    header = handle.read(4 * 1024 * 1024).replace(b"\r\n", b"\n")
match = re.search(br"(?m)^element vertex ([0-9]+)$", header)
if match is None or b"end_header\n" not in header:
    raise SystemExit("PLY has no bounded valid vertex header")
print(int(match.group(1)))
PY
)
IMAGE_ENTRY_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -printf '.' | wc -c | tr -d '[:space:]')
IMAGE_SYMLINK_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '.' | wc -c | tr -d '[:space:]')
IMAGE_SYMLINK_MANIFEST_SHA256=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l \
  -printf '%f\t%l\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)
BROKEN_IMAGE_SYMLINK=$(find -L "$IMAGES" -mindepth 1 -maxdepth 1 -type l -print -quit)
if [[ "$SOURCE_IMAGES_BIN_SHA256" != "$EXPECTED_SOURCE_IMAGES_BIN_SHA256" || \
      "$SOURCE_CAMERAS_BIN_SHA256" != "$EXPECTED_SOURCE_CAMERAS_BIN_SHA256" || \
      "$RAW_SOURCE_CAMERA_COUNT" != "$EXPECTED_RAW_SOURCE_CAMERA_COUNT" || \
      "$LOAD_PLY_VERTEX_COUNT" != "$EXPECTED_LOAD_PLY_VERTEX_COUNT" || \
      "$IMAGE_ENTRY_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$IMAGE_SYMLINK_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$IMAGE_SYMLINK_MANIFEST_SHA256" != "$EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256" || \
      -n "$BROKEN_IMAGE_SYMLINK" ]]; then
  echo "H3DGS Campus frozen asset contract mismatch" >&2
  exit 2
fi
SOURCE_TRAIN_CAMERA_COUNT=64

UNTRACKED_RUNTIME_CODE=$(git -C "$REPO" ls-files --others --exclude-standard -- \
  train.py train_internal.py arguments gaussian_renderer scene utils)
if [[ -n "$UNTRACKED_RUNTIME_CODE" ]]; then
  echo "untracked runtime source is not bound by git diff HEAD; refusing launch:" >&2
  printf '%s\n' "$UNTRACKED_RUNTIME_CODE" >&2
  exit 2
fi
RASTERIZER_TRACKED_STATUS=$(git -C "$RASTERIZER_SUBMODULE" status --porcelain=v1 --untracked-files=no)
RASTERIZER_UNTRACKED_SOURCE=$(git -C "$RASTERIZER_SUBMODULE" ls-files \
  --others --exclude-standard -- '*.py' '*.cu' '*.cpp' '*.h' '*.hpp')
if [[ -n "$RASTERIZER_TRACKED_STATUS" || -n "$RASTERIZER_UNTRACKED_SOURCE" ]]; then
  echo "rasterizer submodule has unbound tracked or untracked source changes" >&2
  exit 2
fi

STATUS_TEXT=$(git -C "$REPO" status --porcelain=v1 --untracked-files=no)
STATUS_SHA256=$(printf '%s' "$STATUS_TEXT" | sha256sum | cut -d ' ' -f 1)
STATUS_COUNT=$(printf '%s\n' "$STATUS_TEXT" | sed '/^$/d' | wc -l)
REPO_HEAD=$(git -C "$REPO" rev-parse HEAD)
TRACKED_DIFF_SHA256=$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)
LAUNCHER_PATH=$(realpath -- "${BASH_SOURCE[0]}")
LAUNCHER_SHA256=$(sha256sum "$LAUNCHER_PATH" | cut -d ' ' -f 1)
HOSTNAME_OVERRIDE_SHA256=$(sha256sum "$HOSTNAME_OVERRIDE" | cut -d ' ' -f 1)
PYTHON_PATH=$(realpath -- "$PYTHON")
PYTHON_SHA256=$(sha256sum "$PYTHON_PATH" | cut -d ' ' -f 1)
TORCHRUN_PATH=$(realpath -- "$TORCHRUN")
TORCHRUN_SHA256=$(sha256sum "$TORCHRUN_PATH" | cut -d ' ' -f 1)
PLY_SHA256=$(sha256sum "$PLY_FILE" | cut -d ' ' -f 1)
if [[ "$PLY_SHA256" != "$EXPECTED_LOAD_PLY_SHA256" ]]; then
  echo "H3DGS Campus frozen PLY SHA256 mismatch" >&2
  exit 2
fi
RUNTIME_JSON=$("$PYTHON" -P -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}, sort_keys=True, separators=(",", ":"), allow_nan=False))')
RUNTIME_SHA256=$(printf '%s' "$RUNTIME_JSON" | sha256sum | cut -d ' ' -f 1)
RASTERIZER_SUBMODULE_HEAD=$(git -C "$RASTERIZER_SUBMODULE" rev-parse HEAD)

file_sha256_or_missing() {
  if [[ -f "$1" ]]; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    printf 'MISSING\n'
  fi
}

CONTRACT_PATH="$OUT/launcher_logs/launch_contract.txt"
CONTRACT_TMP=$(mktemp -p "$OUT/launcher_logs" ".launch_contract.XXXXXX")
printf '%s\n' \
  "role=$ROLE" \
  "repo=$REPO" \
  "repo_head=$REPO_HEAD" \
  "repo_tracked_status_count=$STATUS_COUNT" \
  "repo_tracked_status_sha256=$STATUS_SHA256" \
  "repo_tracked_diff_sha256=$TRACKED_DIFF_SHA256" \
  "runtime_untracked_count=0" \
  "launcher_sha256=$LAUNCHER_SHA256" \
  "arguments_sha256=$(sha256sum "$REPO/arguments/__init__.py" | cut -d ' ' -f 1)" \
  "phase_profiler_sha256=$(sha256sum "$REPO/utils/profile_phases.py" | cut -d ' ' -f 1)" \
  "general_utils_sha256=$(sha256sum "$REPO/utils/general_utils.py" | cut -d ' ' -f 1)" \
  "train_internal_sha256=$(sha256sum "$REPO/train_internal.py" | cut -d ' ' -f 1)" \
  "renderer_python_sha256=$(file_sha256_or_missing "$REPO/gaussian_renderer/__init__.py")" \
  "workload_division_sha256=$(file_sha256_or_missing "$REPO/gaussian_renderer/workload_division.py")" \
  "fused_exchange_sha256=$(file_sha256_or_missing "$REPO/gaussian_renderer/fused_screen_exchange.py")" \
  "gradient_snapshot_sha256=$(file_sha256_or_missing "$REPO/utils/gaussian_gradient_snapshot.py")" \
  "scene_init_sha256=$(file_sha256_or_missing "$REPO/scene/__init__.py")" \
  "gaussian_model_sha256=$(file_sha256_or_missing "$REPO/scene/gaussian_model.py")" \
  "rasterizer_sha256=$EXPECTED_RASTERIZER_SHA256" \
  "rasterizer_submodule_head=$RASTERIZER_SUBMODULE_HEAD" \
  "rasterizer_tracked_status_count=0" \
  "rasterizer_untracked_source_count=0" \
  "hostname_override_sha256=$HOSTNAME_OVERRIDE_SHA256" \
  "python_sha256=$PYTHON_SHA256" \
  "torchrun_sha256=$TORCHRUN_SHA256" \
  "runtime=$RUNTIME_JSON" \
  "runtime_sha256=$RUNTIME_SHA256" \
  "ssh_port=36000" \
  "master_addr=$MASTER_ADDR" \
  "master_port=$MASTER_PORT" \
  "nodes=${NODES[*]}" \
  "nnodes=4" \
  "nproc_per_node=8" \
  "world_size=32" \
  "gpu_list_sha256=$GPU_LIST_SHA256" \
  "gpu_scan_sha256=$GPU_SCAN_SHA256" \
  "gpu_scanner_sha256=$GPU_SCANNER_SHA256" \
  "gpu_scanner_expected_gpus=8" \
  "gpu_scanner_samples=3" \
  "gpu_scanner_sample_interval=2" \
  "gpu_scan_generated_at=$GPU_SCAN_GENERATED_AT" \
  "gpu_uuid_fingerprint=$GPU_UUID_FINGERPRINT" \
  "selected_gpu_uuids=$SELECTED_GPU_UUIDS" \
	  "gpu_scan=$SCAN_PATH" \
	  "scene_id=$SCENE_ID" \
	  "source=$SOURCE" \
	  "source_images_bin_sha256=$SOURCE_IMAGES_BIN_SHA256" \
	  "source_cameras_bin_sha256=$SOURCE_CAMERAS_BIN_SHA256" \
	  "raw_source_camera_count=$RAW_SOURCE_CAMERA_COUNT" \
	  "images=$IMAGES" \
	  "images_entry_count=$IMAGE_ENTRY_COUNT" \
	  "images_symlink_manifest_sha256=$IMAGE_SYMLINK_MANIFEST_SHA256" \
	  "load_ply_path=$PLY" \
	  "load_ply_sha256=$PLY_SHA256" \
	  "load_ply_vertex_count=$LOAD_PLY_VERTEX_COUNT" \
	  "iterations=2048" \
	  "bsz=32" \
	  "num_train_cameras=$SOURCE_TRAIN_CAMERA_COUNT" \
	  "num_test_cameras=0" \
	  "eval=false" \
  "profile_warmup_batches=20" \
  "profile_max_batches=40" \
  "normal_dynamic_default=true" \
  "no_heuristics_update=false" \
  "combined_optimizations=$COMBINED_OPTIMIZATIONS" \
  "fused_screen_exchange=$FUSED_SCREEN_EXCHANGE" \
  "compact_single_owner_route=$COMPACT_SINGLE_OWNER_ROUTE" \
  "profile_imbalance=$PROFILE_IMBALANCE" \
  "profile_kernels=$PROFILE_KERNELS" \
  > "$CONTRACT_TMP"
mv -- "$CONTRACT_TMP" "$CONTRACT_PATH"
LAUNCH_CONTRACT_SHA256=$(sha256sum "$CONTRACT_PATH" | cut -d ' ' -f 1)

for node_rank in 0 1 2 3; do
  host=${NODES[$node_rank]}
  log="$OUT/launcher_logs/node_rank${node_rank}_${host}.log"
  CHILD_SPAWN_CRITICAL=true
  /usr/bin/ssh -p 36000 -o BatchMode=yes -o ConnectTimeout=10 \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
	      "$host" /bin/bash -s -- \
	      "$node_rank" "$MASTER_ADDR" "$MASTER_PORT" "$OUT" "$ROLE" \
	      "$REPO" "$SOURCE" "$IMAGES" "$PLY" "$EXPECTED_RASTERIZER_SHA256" \
	      "$HOSTNAME_OVERRIDE" "$HOSTNAME_OVERRIDE_SHA256" \
	      "$TORCHRUN_PATH" "$TORCHRUN_SHA256" "$PYTHON" "$PYTHON_PATH" \
	      "$PYTHON_SHA256" "${SCAN_CONTRACT[$((4 + node_rank))]}" \
	      "$RUNTIME_SHA256" "$LAUNCH_CONTRACT_SHA256" "$GPU_SCAN_SHA256" \
	      "$REPO_HEAD" "$TRACKED_DIFF_SHA256" "$PLY_SHA256" \
	      "$LAUNCHER_PATH" "$LAUNCHER_SHA256" "$RASTERIZER_SUBMODULE_HEAD" \
	      "$SOURCE_IMAGES_BIN_SHA256" "$SOURCE_CAMERAS_BIN_SHA256" \
	      "$RAW_SOURCE_CAMERA_COUNT" "$IMAGE_ENTRY_COUNT" \
	      "$IMAGE_SYMLINK_MANIFEST_SHA256" "$LOAD_PLY_VERTEX_COUNT" \
      > "$log" 2>&1 <<'REMOTE' &
set -euo pipefail
NODE_RANK=$1
MASTER_ADDR=$2
MASTER_PORT=$3
OUT=$4
ROLE=$5
REPO=$6
SOURCE=$7
IMAGES=$8
PLY=$9
EXPECTED_RASTERIZER_SHA256=${10}
HOSTNAME_OVERRIDE=${11}
EXPECTED_HOSTNAME_OVERRIDE_SHA256=${12}
TORCHRUN=${13}
EXPECTED_TORCHRUN_SHA256=${14}
PYTHON=${15}
EXPECTED_PYTHON_PATH=${16}
EXPECTED_PYTHON_SHA256=${17}
EXPECTED_GPU_UUIDS=${18}
EXPECTED_RUNTIME_SHA256=${19}
LAUNCH_CONTRACT_SHA256=${20}
GPU_SCAN_SHA256=${21}
EXPECTED_REPO_HEAD=${22}
EXPECTED_GIT_DIFF_SHA256=${23}
EXPECTED_LOAD_PLY_SHA256=${24}
LAUNCHER_PATH=${25}
EXPECTED_LAUNCHER_SHA256=${26}
EXPECTED_RASTERIZER_SUBMODULE_HEAD=${27}
EXPECTED_SOURCE_IMAGES_BIN_SHA256=${28}
EXPECTED_SOURCE_CAMERAS_BIN_SHA256=${29}
EXPECTED_RAW_SOURCE_CAMERA_COUNT=${30}
EXPECTED_IMAGE_ENTRY_COUNT=${31}
EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256=${32}
EXPECTED_LOAD_PLY_VERTEX_COUNT=${33}

cd "$REPO"
test "$(pwd -P)" = "$(realpath -- "$REPO")"
export PATH=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin:/usr/local/cuda/bin:/opt/rh/gcc-toolset-13/root/usr/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$REPO/submodules/diff-gaussian-rasterization:$REPO"
RASTERIZER_SO="$REPO/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/_C.cpython-311-x86_64-linux-gnu.so"
RASTERIZER_SUBMODULE="$REPO/submodules/diff-gaussian-rasterization"
test -r "$HOSTNAME_OVERRIDE"
test "$(sha256sum "$HOSTNAME_OVERRIDE" | cut -d ' ' -f 1)" = "$EXPECTED_HOSTNAME_OVERRIDE_SHA256"
test "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" = "$EXPECTED_RASTERIZER_SHA256"
test "$(sha256sum "$TORCHRUN" | cut -d ' ' -f 1)" = "$EXPECTED_TORCHRUN_SHA256"
test "$(realpath -- "$PYTHON")" = "$EXPECTED_PYTHON_PATH"
test "$(sha256sum "$EXPECTED_PYTHON_PATH" | cut -d ' ' -f 1)" = "$EXPECTED_PYTHON_SHA256"
test "$(sha256sum "$OUT/launcher_logs/launch_contract.txt" | cut -d ' ' -f 1)" = "$LAUNCH_CONTRACT_SHA256"
test "$(sha256sum "$OUT/launcher_logs/gpu_scan.json" | cut -d ' ' -f 1)" = "$GPU_SCAN_SHA256"
test "$(git -C "$REPO" rev-parse HEAD)" = "$EXPECTED_REPO_HEAD"
test "$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)" = "$EXPECTED_GIT_DIFF_SHA256"
test "$(sha256sum "$PLY/point_cloud.ply" | cut -d ' ' -f 1)" = "$EXPECTED_LOAD_PLY_SHA256"
test -d "$IMAGES"
test "$(realpath -- "$SOURCE")" = "$SOURCE"
test "$(realpath -- "$IMAGES")" = "$IMAGES"
test "$(realpath -- "$PLY")" = "$PLY"
test "$(sha256sum "$SOURCE/sparse/0/images.bin" | cut -d ' ' -f 1)" = "$EXPECTED_SOURCE_IMAGES_BIN_SHA256"
test "$(sha256sum "$SOURCE/sparse/0/cameras.bin" | cut -d ' ' -f 1)" = "$EXPECTED_SOURCE_CAMERAS_BIN_SHA256"
ACTUAL_RAW_SOURCE_CAMERA_COUNT=$("$PYTHON" -P -c 'import struct,sys; raw=open(sys.argv[1],"rb").read(8); print(struct.unpack("<Q",raw)[0]) if len(raw)==8 else sys.exit(24)' "$SOURCE/sparse/0/images.bin")
ACTUAL_IMAGE_ENTRY_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -printf '.' | wc -c | tr -d '[:space:]')
ACTUAL_IMAGE_SYMLINK_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '.' | wc -c | tr -d '[:space:]')
ACTUAL_IMAGE_SYMLINK_MANIFEST_SHA256=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '%f\t%l\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)
ACTUAL_BROKEN_IMAGE_SYMLINK=$(find -L "$IMAGES" -mindepth 1 -maxdepth 1 -type l -print -quit)
ACTUAL_LOAD_PLY_VERTEX_COUNT=$("$PYTHON" -P -c 'import re,sys; h=open(sys.argv[1],"rb").read(4194304).replace(b"\r\n",b"\n"); m=re.search(br"(?m)^element vertex ([0-9]+)$",h); print(int(m.group(1))) if m and b"end_header\n" in h else sys.exit(24)' "$PLY/point_cloud.ply")
if [[ "$ACTUAL_RAW_SOURCE_CAMERA_COUNT" != "$EXPECTED_RAW_SOURCE_CAMERA_COUNT" || \
      "$ACTUAL_IMAGE_ENTRY_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$ACTUAL_IMAGE_SYMLINK_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$ACTUAL_IMAGE_SYMLINK_MANIFEST_SHA256" != "$EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256" || \
      -n "$ACTUAL_BROKEN_IMAGE_SYMLINK" || \
      "$ACTUAL_LOAD_PLY_VERTEX_COUNT" != "$EXPECTED_LOAD_PLY_VERTEX_COUNT" ]]; then
  echo "remote H3DGS Campus frozen asset contract mismatch" >&2
  exit 24
fi
printf 'CAMPUS_ASSET_CONTRACT source=%s images=%s image_entries=%s raw_source_camera_count=%s load_ply_path=%s load_ply_vertex_count=%s\n' \
  "$SOURCE" "$IMAGES" "$ACTUAL_IMAGE_ENTRY_COUNT" "$ACTUAL_RAW_SOURCE_CAMERA_COUNT" \
  "$PLY" "$ACTUAL_LOAD_PLY_VERTEX_COUNT"
test "$(sha256sum "$LAUNCHER_PATH" | cut -d ' ' -f 1)" = "$EXPECTED_LAUNCHER_SHA256"
test "$(git -C "$RASTERIZER_SUBMODULE" rev-parse HEAD)" = "$EXPECTED_RASTERIZER_SUBMODULE_HEAD"
UNTRACKED_RUNTIME_CODE=$(git -C "$REPO" ls-files --others --exclude-standard -- \
  train.py train_internal.py arguments gaussian_renderer scene utils)
if [[ -n "$UNTRACKED_RUNTIME_CODE" ]]; then
  echo "untracked runtime source appeared after provenance capture:" >&2
  printf '%s\n' "$UNTRACKED_RUNTIME_CODE" >&2
  exit 24
fi
RASTERIZER_TRACKED_STATUS=$(git -C "$RASTERIZER_SUBMODULE" status --porcelain=v1 --untracked-files=no)
RASTERIZER_UNTRACKED_SOURCE=$(git -C "$RASTERIZER_SUBMODULE" ls-files \
  --others --exclude-standard -- '*.py' '*.cu' '*.cpp' '*.h' '*.hpp')
if [[ -n "$RASTERIZER_TRACKED_STATUS" || -n "$RASTERIZER_UNTRACKED_SOURCE" ]]; then
  echo "rasterizer submodule source changed after provenance capture" >&2
  exit 24
fi
mapfile -t GPU_CONTRACT < <(nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader,nounits)
if [[ "${#GPU_CONTRACT[@]}" -ne 8 ]]; then
  echo "expected 8 GPUs, found ${#GPU_CONTRACT[@]}" >&2
  exit 24
fi
for row in "${GPU_CONTRACT[@]}"; do
  if [[ "$row" != *,\ NVIDIA\ H20,* ]]; then
    echo "non-H20 device in hardware contract: $row" >&2
    exit 24
  fi
done
ACTUAL_GPU_UUIDS=$(printf '%s\n' "${GPU_CONTRACT[@]}" | \
  awk -F',[[:space:]]*' '{print $3}' | paste -sd, -)
if [[ "$ACTUAL_GPU_UUIDS" != "$EXPECTED_GPU_UUIDS" ]]; then
  echo "GPU UUID contract changed after live scan" >&2
  echo "expected=$EXPECTED_GPU_UUIDS" >&2
  echo "actual=$ACTUAL_GPU_UUIDS" >&2
  exit 24
fi
while IFS=',' read -r memory_mib util_percent; do
  memory_mib=${memory_mib//[[:space:]]/}
  util_percent=${util_percent//[[:space:]]/}
  if (( memory_mib > 100 || util_percent > 5 )); then
    echo "GPU became busy after live scan: memory_mib=$memory_mib util_percent=$util_percent" >&2
    exit 24
  fi
done < <(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
COMPUTE_APPS=$(nvidia-smi \
  --query-compute-apps=gpu_uuid,pid,used_memory \
  --format=csv,noheader,nounits)
if [[ -n "$COMPUTE_APPS" ]]; then
  echo "GPU compute process appeared after live scan:" >&2
  printf '%s\n' "$COMPUTE_APPS" >&2
  exit 24
fi
test "$(cat /sys/class/net/bond1/operstate)" = up
for hca in mlx5_bond_1 mlx5_bond_2 mlx5_bond_3 mlx5_bond_4 mlx5_bond_5 mlx5_bond_6 mlx5_bond_7 mlx5_bond_8; do
  test -d "/sys/class/infiniband/$hca"
done
printf 'HARDWARE_CONTRACT node_rank=%s host=%s\n' "$NODE_RANK" "$(hostname)"
printf '%s\n' "${GPU_CONTRACT[@]}"
ACTUAL_RUNTIME_JSON=$("$PYTHON" -P -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}, sort_keys=True, separators=(",", ":"), allow_nan=False))')
ACTUAL_RUNTIME_SHA256=$(printf '%s' "$ACTUAL_RUNTIME_JSON" | sha256sum | cut -d ' ' -f 1)
if [[ "$ACTUAL_RUNTIME_SHA256" != "$EXPECTED_RUNTIME_SHA256" ]]; then
  echo "runtime contract changed after local provenance capture" >&2
  exit 24
fi
printf 'RUNTIME_CONTRACT %s\n' "$ACTUAL_RUNTIME_JSON"

READY_PATH="$OUT/launcher_logs/node_rank${NODE_RANK}.ready"
READY_TMP="$READY_PATH.tmp.$$"
START_GATE_PATH="$OUT/launcher_logs/profile_start_gate"
if [[ -e "$READY_PATH" || -L "$READY_PATH" || -e "$READY_TMP" || -L "$READY_TMP" ]]; then
  echo "refusing an existing profile ready marker" >&2
  exit 24
fi
printf '%s\n' "$LAUNCH_CONTRACT_SHA256" > "$READY_TMP"
mv -- "$READY_TMP" "$READY_PATH"
gate_deadline=$((SECONDS + 180))
while true; do
  if [[ -L "$START_GATE_PATH" ]]; then
    echo "profile start gate must not be a symlink" >&2
    exit 24
  fi
  if [[ -f "$START_GATE_PATH" ]]; then
    if [[ "$(cat "$START_GATE_PATH")" != "$LAUNCH_CONTRACT_SHA256" ]]; then
      echo "profile start gate does not bind the launch contract" >&2
      exit 24
    fi
    break
  fi
  if (( SECONDS >= gate_deadline )); then
    echo "timed out waiting for the parent profile start gate" >&2
    exit 24
  fi
  sleep 0.2
done
export GRENDEL_UNIQUE_HOSTNAME="grendel-4n32-${ROLE}-n${NODE_RANK}"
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
if [[ "$ROLE" != original ]]; then
  extra_args+=(--combined_optimizations)
fi
if [[ "$ROLE" == fused ]]; then
  extra_args+=(--fused_screen_exchange)
elif [[ "$ROLE" == route ]]; then
  extra_args+=(--compact_single_owner_route)
elif [[ "$ROLE" == sage || "$ROLE" == sage_imbalance || "$ROLE" == sage_kernels ]]; then
  extra_args+=(--fused_screen_exchange --compact_single_owner_route)
fi
if [[ "$ROLE" == combined_imbalance || "$ROLE" == sage_imbalance ]]; then
  extra_args+=(--profile_imbalance)
elif [[ "$ROLE" == combined_kernels || "$ROLE" == sage_kernels ]]; then
  extra_args+=(--profile_kernels 5)
fi

# BEGIN PROFILE_REMOTE_CHILD_LIFECYCLE
# SSH teardown boundary: a normal connection close delivers HUP/TERM to this
# supervisor, which verifies, terminates, and waits torchrun.  If /proc identity
# remains unknowable, the supervisor deliberately stays attached and waits so
# the parent keeps all UUID leases.  SIGKILL/network loss cannot provide that
# acknowledgement; the parent's stale leases then remain fail-closed and must
# be removed only after an operator verifies that no remote job survived.
REMOTE_OWNER_BASHPID=$BASHPID
REMOTE_IDENTITY_STATE=unknown
REMOTE_PROCESS_STARTTIME=
remote_torchrun_pid=
remote_torchrun_starttime=
remote_spawn_critical=false
remote_pending_signal=
read_remote_child_starttime() {
  local pid=$1 stat_line stat_tail
  local -a stat_fields=()
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
  IFS= read -r stat_line < "/proc/$pid/stat" || return 1
  stat_tail=${stat_line##*) }
  [[ "$stat_tail" != "$stat_line" ]] || return 1
  read -r -a stat_fields <<< "$stat_tail"
  [[ "${#stat_fields[@]}" -ge 20 && \
     "${stat_fields[1]}" == "$REMOTE_OWNER_BASHPID" && \
     "${stat_fields[19]}" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "${stat_fields[19]}"
}
capture_remote_child_identity() {
  local pid=$1 attempt observed
  REMOTE_IDENTITY_STATE=unknown
  REMOTE_PROCESS_STARTTIME=
  for attempt in {1..20}; do
    if observed=$(read_remote_child_starttime "$pid"); then
      REMOTE_IDENTITY_STATE=running
      REMOTE_PROCESS_STARTTIME=$observed
      return 0
    fi
    if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      REMOTE_IDENTITY_STATE=exited
      return 1
    fi
    sleep 0.01
  done
  if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
    REMOTE_IDENTITY_STATE=exited
    return 1
  fi
  return 2
}
remote_child_identity_matches() {
  local observed
  [[ -n "$remote_torchrun_pid" && "$remote_torchrun_starttime" =~ ^[0-9]+$ ]] || return 1
  observed=$(read_remote_child_starttime "$remote_torchrun_pid") || return 1
  [[ "$observed" == "$remote_torchrun_starttime" ]]
}
terminate_remote_torchrun() {
  local exit_code=$1 wait_safe=true
  trap '' HUP INT TERM
  trap - EXIT
  if remote_child_identity_matches; then
    kill -TERM "$remote_torchrun_pid" 2>/dev/null || true
  elif [[ -n "$remote_torchrun_pid" && -z "$remote_torchrun_starttime" ]]; then
    if capture_remote_child_identity "$remote_torchrun_pid"; then
      remote_torchrun_starttime=$REMOTE_PROCESS_STARTTIME
      kill -TERM "$remote_torchrun_pid" 2>/dev/null || true
    elif [[ "$REMOTE_IDENTITY_STATE" == unknown ]]; then
      wait_safe=false
      echo "remote torchrun identity remains unknown; retaining the SSH supervisor and waiting fail-closed" >&2
    fi
  fi
  if [[ -n "$remote_torchrun_pid" ]]; then
    # An unknown live identity is deliberately waited without signalling so
    # the SSH session and the parent's GPU leases remain held fail-closed.
    if wait "$remote_torchrun_pid" 2>/dev/null; then :; else :; fi
  fi
  remote_torchrun_pid=
  remote_torchrun_starttime=
  [[ "$wait_safe" == true ]] || echo "remote unknown-identity child eventually exited" >&2
  exit "$exit_code"
}
handle_remote_signal() {
  local exit_code=$1
  if [[ "$remote_spawn_critical" == true ]]; then
    remote_pending_signal=$exit_code
    return 0
  fi
  terminate_remote_torchrun "$exit_code"
}
trap 'handle_remote_signal 129' HUP
trap 'handle_remote_signal 130' INT
trap 'handle_remote_signal 143' TERM
# END PROFILE_REMOTE_CHILD_LIFECYCLE

remote_spawn_critical=true
"$TORCHRUN" \
  --nnodes=4 --nproc-per-node=8 \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --max_restarts=0 \
  "$REPO/train.py" \
	  -s "$SOURCE" -m "$OUT" --images "$IMAGES" \
	  --backend default \
  --bsz 32 --iterations 2048 \
  --load_ply_path "$PLY" \
  --num_train_cameras 64 --num_test_cameras 0 \
  --preload_dataset_to_gpu --preload_dataset_to_gpu_threshold 0 \
  --distributed_save --disable_auto_densification \
  --profile_phases --profile_warmup_batches 20 --profile_max_batches 40 \
  --log_interval 500 \
  --test_iterations 100000000 \
  --save_iterations 100000000 \
  --checkpoint_iterations 100000000 \
  "${extra_args[@]}" &
remote_torchrun_pid=$!
remote_registration_state=unknown
if capture_remote_child_identity "$remote_torchrun_pid"; then
  remote_torchrun_starttime=$REMOTE_PROCESS_STARTTIME
  remote_registration_state=running
else
  remote_registration_state=$REMOTE_IDENTITY_STATE
fi
remote_spawn_critical=false
if [[ -n "$remote_pending_signal" ]]; then
  pending_remote_signal=$remote_pending_signal
  remote_pending_signal=
  terminate_remote_torchrun "$pending_remote_signal"
fi
if wait "$remote_torchrun_pid"; then remote_rc=0; else remote_rc=$?; fi
remote_torchrun_pid=
remote_torchrun_starttime=
if [[ "$remote_registration_state" == unknown ]]; then
  echo "remote torchrun identity was never verified; rejecting the arm after fail-closed wait" >&2
  exit 125
fi
exit "$remote_rc"
REMOTE
  spawned_ssh_pid=$!
  register_ssh_child "$node_rank" "$spawned_ssh_pid"
done

# No node may enter torchrun until every persistent direct-SSH child has passed
# the same contract-bound preflight and remains live.
# BEGIN PROFILE_ALL_READY_PARENT
ready_deadline=$((SECONDS + 180))
preflight_failed=false
while true; do
  reap_finished_children
  if [[ "$REAPED_ANY" == true ]]; then
    preflight_failed=true
    echo "a profile SSH child exited before the all-ready start gate" >&2
    break
  fi
  ready_count=0
  ready_invalid=false
  for node_rank in 0 1 2 3; do
    ready_path="$OUT/launcher_logs/node_rank${node_rank}.ready"
    if [[ -L "$ready_path" || ( -e "$ready_path" && ! -f "$ready_path" ) ]]; then
      ready_invalid=true
      echo "invalid profile ready marker: $ready_path" >&2
      break
    fi
    if [[ -f "$ready_path" ]]; then
      if [[ "$(cat "$ready_path")" != "$LAUNCH_CONTRACT_SHA256" ]]; then
        ready_invalid=true
        echo "profile ready marker does not bind the launch contract: $ready_path" >&2
        break
      fi
      ready_count=$((ready_count + 1))
    fi
  done
  if [[ "$ready_invalid" == true ]]; then
    preflight_failed=true
    break
  fi
  all_children_running=true
  for node_rank in 0 1 2 3; do
    if [[ -z "${pids[$node_rank]:-}" ]] || ! child_job_is_running "$node_rank"; then
      all_children_running=false
      break
    fi
  done
  if [[ "$ready_count" -eq 4 && "$all_children_running" == true ]]; then break; fi
  if (( SECONDS >= ready_deadline )); then
    preflight_failed=true
    echo "timed out waiting for four persistent profile SSH ready markers" >&2
    break
  fi
  sleep 0.2
done
if [[ "$preflight_failed" == true ]]; then
  terminate_local_children
  echo "$ROLE preflight failed; no profile start gate was released" >&2
  exit 1
fi

START_GATE_PATH="$OUT/launcher_logs/profile_start_gate"
if [[ -e "$START_GATE_PATH" || -L "$START_GATE_PATH" ]]; then
  terminate_local_children
  echo "refusing an existing profile start gate: $START_GATE_PATH" >&2
  exit 2
fi
START_GATE_TMP=$(mktemp -p "$OUT/launcher_logs" ".profile_start_gate.XXXXXX")
printf '%s\n' "$LAUNCH_CONTRACT_SHA256" > "$START_GATE_TMP"
mv -- "$START_GATE_TMP" "$START_GATE_PATH"
echo "released profile all-ready start gate: $START_GATE_PATH"

runtime_failed=false
while [[ "$(registered_child_count)" -gt 0 ]]; do
  reap_finished_children
  if [[ "$REAPED_NONZERO" == true ]]; then
    runtime_failed=true
    echo "a profile SSH child failed; terminating remaining registered children" >&2
    terminate_local_children
    break
  fi
  if [[ "$(registered_child_count)" -gt 0 ]]; then sleep 0.2; fi
done
# Every direct child has now been waited.  Do not retain dead PIDs.
pids=()
pid_starttimes=()

if [[ "$runtime_failed" == true ]]; then
  echo "$ROLE failed; inspect $OUT/launcher_logs" >&2
  exit 1
fi
# END PROFILE_ALL_READY_PARENT

# Completion is a third provenance observation, after local capture and the
# four remote preflights.  Any TOCTOU drift makes the arm ineligible.
if [[ "$(git -C "$REPO" rev-parse HEAD)" != "$REPO_HEAD" || \
      "$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)" != "$TRACKED_DIFF_SHA256" || \
	      "$(git -C "$RASTERIZER_SUBMODULE" rev-parse HEAD)" != "$RASTERIZER_SUBMODULE_HEAD" || \
	      "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" != "$EXPECTED_RASTERIZER_SHA256" || \
	      "$(sha256sum "$SOURCE_IMAGES_BIN" | cut -d ' ' -f 1)" != "$SOURCE_IMAGES_BIN_SHA256" || \
	      "$(sha256sum "$SOURCE_CAMERAS_BIN" | cut -d ' ' -f 1)" != "$SOURCE_CAMERAS_BIN_SHA256" || \
	      "$(find "$IMAGES" -mindepth 1 -maxdepth 1 -printf '.' | wc -c | tr -d '[:space:]')" != "$IMAGE_ENTRY_COUNT" || \
	      "$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '%f\t%l\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)" != "$IMAGE_SYMLINK_MANIFEST_SHA256" || \
	      "$(sha256sum "$PLY_FILE" | cut -d ' ' -f 1)" != "$PLY_SHA256" || \
      "$(realpath -- "$PYTHON")" != "$PYTHON_PATH" || \
      "$(sha256sum "$PYTHON_PATH" | cut -d ' ' -f 1)" != "$PYTHON_SHA256" || \
      "$(realpath -- "$TORCHRUN")" != "$TORCHRUN_PATH" || \
      "$(sha256sum "$TORCHRUN_PATH" | cut -d ' ' -f 1)" != "$TORCHRUN_SHA256" || \
      "$(sha256sum "$LAUNCHER_PATH" | cut -d ' ' -f 1)" != "$LAUNCHER_SHA256" || \
      "$(sha256sum "$SCAN_PATH" | cut -d ' ' -f 1)" != "$GPU_SCAN_SHA256" || \
      "$(sha256sum "$CONTRACT_PATH" | cut -d ' ' -f 1)" != "$LAUNCH_CONTRACT_SHA256" ]]; then
  echo "profile provenance changed while $ROLE was running; refusing completion" >&2
  exit 2
fi
UNTRACKED_RUNTIME_CODE=$(git -C "$REPO" ls-files --others --exclude-standard -- \
  train.py train_internal.py arguments gaussian_renderer scene utils)
RASTERIZER_TRACKED_STATUS=$(git -C "$RASTERIZER_SUBMODULE" status --porcelain=v1 --untracked-files=no)
RASTERIZER_UNTRACKED_SOURCE=$(git -C "$RASTERIZER_SUBMODULE" ls-files \
  --others --exclude-standard -- '*.py' '*.cu' '*.cpp' '*.h' '*.hpp')
ACTUAL_RUNTIME_JSON=$("$PYTHON" -P -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}, sort_keys=True, separators=(",", ":"), allow_nan=False))')
ACTUAL_RUNTIME_SHA256=$(printf '%s' "$ACTUAL_RUNTIME_JSON" | sha256sum | cut -d ' ' -f 1)
if [[ -n "$UNTRACKED_RUNTIME_CODE" || -n "$RASTERIZER_TRACKED_STATUS" || \
      -n "$RASTERIZER_UNTRACKED_SOURCE" || "$ACTUAL_RUNTIME_SHA256" != "$RUNTIME_SHA256" ]]; then
  echo "runtime or source cleanliness changed while $ROLE was running; refusing completion" >&2
  exit 2
fi

COMPLETION_PATH="$OUT/launcher_logs/profile_completion.json"
"$PYTHON" -P - "$COMPLETION_PATH" "$ROLE" "$LAUNCH_CONTRACT_SHA256" \
  "$GPU_SCAN_SHA256" "$REPO_HEAD" "$TRACKED_DIFF_SHA256" "$RUNTIME_SHA256" <<'PY'
import json
import os
import sys

output, role, contract_sha, scan_sha, repo_head, diff_sha, runtime_sha = sys.argv[1:]
payload = {
    "schema": "grendel.comm_bottleneck_4n32.profile_completion.v1",
    "role": role,
    "launch_contract_sha256": contract_sha,
    "gpu_scan_sha256": scan_sha,
    "repo_head": repo_head,
    "repo_tracked_diff_sha256": diff_sha,
    "runtime_sha256": runtime_sha,
    "node_statuses": [0, 0, 0, 0],
}
temporary = f"{output}.tmp.{os.getpid()}"
with open(temporary, "x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
try:
    os.link(temporary, output)
finally:
    os.unlink(temporary)
PY
echo "$ROLE complete: $OUT"
