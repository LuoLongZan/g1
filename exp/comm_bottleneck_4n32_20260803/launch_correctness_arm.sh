#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 9 ]]; then
  echo "usage: bash launch_correctness_arm.sh ROLE IMPLEMENTATION SEQUENCE_ID PORT OUTPUT NODE0 NODE1 NODE2 NODE3" >&2
  echo "roles: B1 C1 C2 B2; B roles require combined; C roles require fused, route, or sage" >&2
  exit 2
fi

ROLE=$1
IMPLEMENTATION=$2
SEQUENCE_ID=$3
MASTER_PORT_TEXT=$4
OUT_TEXT=$5
NODES=("$6" "$7" "$8" "$9")
MASTER_ADDR=${NODES[0]}

REPO=/jizhicfs/pkuhetu/luolongzan/Grendel-GS
SCENE_ID=h3dgs_campus_30k
SOURCE=/jizhicfs/pkuhetu/luolongzan/data/h3dgs/campus/campus/camera_calibration/aligned
IMAGES=/jizhicfs/pkuhetu/luolongzan/campus_flat_images
PLY=/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/h3dgs/campus_30k/point_cloud/iteration_30000
GPU_LIST=/jizhicfs/pkuhetu/luolongzan/gpu-list.txt
PYTHON_BIN=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python
TORCHRUN_BIN=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/torchrun
GPU_SCANNER=/root/.codex/skills/find-available-gpus/scripts/scan_gpu_list.py
HOSTNAME_OVERRIDE=/jizhicfs/pkuhetu/luolongzan/Grendel-GS-rdma-20260623/tools/libgrendel_hostname_override.so
EXPECTED_RASTERIZER_SHA256=163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212
EXPECTED_SOURCE_IMAGES_BIN_SHA256=e19990bffd334fa7924a4fab4323d3a4fb013a130cdc026836245bb82f1e90a2
EXPECTED_SOURCE_CAMERAS_BIN_SHA256=c76cf7d3f40cd5598016980144fbe3ad3066cb9d6c9b83a11303fc7515b2a229
EXPECTED_RAW_SOURCE_CAMERA_COUNT=22042
EXPECTED_IMAGE_ENTRY_COUNT=22042
EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256=ee6b2e5b955b24161e605711fdb92c0c3d526d13851fff2642c2ed320ce85f4a
EXPECTED_LOAD_PLY_SHA256=f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e
EXPECTED_LOAD_PLY_VERTEX_COUNT=4826131
ZERO_SHA256=0000000000000000000000000000000000000000000000000000000000000000

case "$ROLE" in
  B1) SEQUENCE_INDEX=0 ;;
  C1) SEQUENCE_INDEX=1 ;;
  C2) SEQUENCE_INDEX=2 ;;
  B2) SEQUENCE_INDEX=3 ;;
  *)
    echo "invalid correctness arm role: $ROLE" >&2
    exit 2
    ;;
esac

case "$IMPLEMENTATION" in
  combined)
    FUSED_SCREEN_EXCHANGE=false
    COMPACT_SINGLE_OWNER_ROUTE=false
    ;;
  fused)
    FUSED_SCREEN_EXCHANGE=true
    COMPACT_SINGLE_OWNER_ROUTE=false
    ;;
  route)
    FUSED_SCREEN_EXCHANGE=false
    COMPACT_SINGLE_OWNER_ROUTE=true
    ;;
  sage)
    FUSED_SCREEN_EXCHANGE=true
    COMPACT_SINGLE_OWNER_ROUTE=true
    ;;
  *)
    echo "invalid correctness implementation: $IMPLEMENTATION" >&2
    exit 2
    ;;
esac
if [[ "$ROLE" == B1 || "$ROLE" == B2 ]]; then
  if [[ "$IMPLEMENTATION" != combined ]]; then
    echo "$ROLE requires implementation=combined" >&2
    exit 2
  fi
elif [[ "$IMPLEMENTATION" == combined ]]; then
  echo "$ROLE requires candidate implementation=fused, route, or sage" >&2
  exit 2
fi

if [[ ! "$SEQUENCE_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  echo "invalid sequence id: $SEQUENCE_ID" >&2
  exit 2
fi
if [[ ! "$MASTER_PORT_TEXT" =~ ^[0-9]{1,5}$ ]]; then
  echo "invalid rendezvous port: $MASTER_PORT_TEXT" >&2
  exit 2
fi
MASTER_PORT=$((10#$MASTER_PORT_TEXT))
if (( MASTER_PORT < 1024 || MASTER_PORT > 65535 )); then
  echo "invalid rendezvous port: $MASTER_PORT_TEXT" >&2
  exit 2
fi
for ((i = 0; i < ${#NODES[@]}; i++)); do
  if [[ -z "${NODES[$i]}" ]]; then
    echo "node names must not be empty" >&2
    exit 2
  fi
  for ((j = i + 1; j < ${#NODES[@]}; j++)); do
    if [[ "${NODES[$i]}" == "${NODES[$j]}" ]]; then
      echo "the four requested nodes must be unique: ${NODES[$i]} is repeated" >&2
      exit 2
    fi
  done
done

PREVIOUS_ARM_COMPLETION_SHA256=${GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256:-}
if [[ "$ROLE" == B1 ]]; then
  if [[ -n "$PREVIOUS_ARM_COMPLETION_SHA256" && "$PREVIOUS_ARM_COMPLETION_SHA256" != "$ZERO_SHA256" ]]; then
    echo "B1 must start with an all-zero previous completion SHA256" >&2
    exit 2
  fi
  PREVIOUS_ARM_COMPLETION_SHA256=$ZERO_SHA256
else
  if [[ ! "$PREVIOUS_ARM_COMPLETION_SHA256" =~ ^[0-9a-f]{64}$ || "$PREVIOUS_ARM_COMPLETION_SHA256" == "$ZERO_SHA256" ]]; then
    echo "$ROLE requires GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256 from the immediately preceding arm" >&2
    exit 2
  fi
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
OUT_PARENT=$(dirname -- "$OUT")
mkdir -p "$OUT_PARENT"
if ! mkdir -- "$OUT"; then
  echo "failed to atomically reserve new output: $OUT" >&2
  exit 2
fi
mkdir -- "$OUT/launcher_logs"
for host in "${NODES[@]}"; do
  resolved_ssh_port=$(/usr/bin/ssh -G "$host" 2>/dev/null | awk '$1 == "port" {print $2; exit}')
  if [[ "$resolved_ssh_port" != 36000 ]]; then
    echo "live scanner SSH config for $host resolves port $resolved_ssh_port, expected 36000" >&2
    exit 2
  fi
done

SCAN_TMP=$(mktemp -p "$OUT/launcher_logs" ".gpu_scan_correctness_${ROLE}.XXXXXX.json")
cleanup_scan_tmp() {
  if [[ -f "$SCAN_TMP" ]]; then
    rm -f -- "$SCAN_TMP"
  fi
}
trap cleanup_scan_tmp EXIT
"$PYTHON_BIN" -P "$GPU_SCANNER" --json --gpu-list "$GPU_LIST" \
  --ports "$MASTER_PORT" --expected-gpus 8 --samples 3 --sample-interval 2 \
  > "$SCAN_TMP"

SCAN_PATH="$OUT/launcher_logs/gpu_scan.json"
mv -- "$SCAN_TMP" "$SCAN_PATH"
trap - EXIT

"$PYTHON_BIN" -P - "$SCAN_PATH" "${NODES[@]}" <<'PY'
import json
import sys

scan_path, *requested = sys.argv[1:]
with open(scan_path, encoding="utf-8") as handle:
    payload = json.load(handle)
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
if len(selected_uuids) != 32 or any(not value for value in selected_uuids):
    failures.append(f"selected GPU UUID inventory is incomplete: total={len(selected_uuids)}")
elif len(set(selected_uuids)) != 32:
    failures.append(
        "selected GPU UUIDs are not globally unique: "
        f"total={len(selected_uuids)} unique={len(set(selected_uuids))}; "
        "host aliases may overlap"
    )
if failures:
    raise SystemExit("4n32 correctness live preflight failed:\n" + "\n".join(failures))
print(
    "4n32 correctness live preflight passed: inventory_sha256={} hosts={}".format(
        payload["gpu_list_sha256"], ",".join(requested)
    )
)
PY

readarray -t SCAN_CONTRACT < <("$PYTHON_BIN" -P - "$SCAN_PATH" "${NODES[@]}" <<'PY'
import hashlib
import json
import sys

scan_path, *requested = sys.argv[1:]
with open(scan_path, encoding="utf-8") as handle:
    payload = json.load(handle)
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
GPU_UUID_FINGERPRINT_SHA256=${SCAN_CONTRACT[1]}
SELECTED_GPU_UUID_ROWS=${SCAN_CONTRACT[2]}
GPU_SCAN_GENERATED_AT=${SCAN_CONTRACT[3]}
GPU_SCAN_SHA256=$(sha256sum "$SCAN_PATH" | cut -d ' ' -f 1)
ACTUAL_GPU_LIST_SHA256=$(sha256sum "$GPU_LIST" | cut -d ' ' -f 1)
if [[ "$ACTUAL_GPU_LIST_SHA256" != "$GPU_LIST_SHA256" ]]; then
  echo "gpu-list.txt changed while the live scan was running" >&2
  exit 2
fi

# The live scanner cannot reserve devices. Cooperating correctness launchers
# therefore acquire one shared, atomic directory lease per physical GPU UUID.
# Sorted acquisition plus immediate rollback prevents overlap between distinct
# 4-node selections as well as identical selections launched with other tags.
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
pids=()
pid_start_times=()
pid_identity_states=()
LEASE_RELEASE_SAFE=true
DIRECT_JOB_SNAPSHOT="$OUT/launcher_logs/.direct_jobs.$BASHPID"
# BEGIN CORRECTNESS_CHILD_LIFECYCLE
PROCESS_START_TIME=
read_direct_child_start_time() {
  local expected_pid=$1
  local stat_line stat_tail
  local -a stat_fields=()
  PROCESS_START_TIME=
  if [[ ! "$expected_pid" =~ ^[1-9][0-9]*$ ]] || \
      ! IFS= read -r stat_line < "/proc/$expected_pid/stat"; then
    return 1
  fi
  stat_tail=${stat_line##*) }
  if [[ "$stat_tail" == "$stat_line" ]]; then
    return 1
  fi
  read -r -a stat_fields <<< "$stat_tail"
  # stat_tail starts at proc field 3: index 1 is PPID and index 19 is starttime.
  if [[ "${#stat_fields[@]}" -lt 20 || \
        "${stat_fields[1]}" != "$GPU_LEASE_OWNER_BASHPID" || \
        ! "${stat_fields[19]}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  PROCESS_START_TIME=${stat_fields[19]}
}
current_shell_job_has_pid() {
  local expected_pid=$1
  local state_filter=$2
  local jobs_option=-p
  local running_pid found=false
  if [[ "$state_filter" == running ]]; then
    jobs_option=-pr
  fi
  : > "$DIRECT_JOB_SNAPSHOT"
  jobs "$jobs_option" > "$DIRECT_JOB_SNAPSHOT" 2>/dev/null || true
  while IFS= read -r running_pid; do
    if [[ "$running_pid" == "$expected_pid" ]]; then
      found=true
      break
    fi
  done < "$DIRECT_JOB_SNAPSHOT"
  rm -f -- "$DIRECT_JOB_SNAPSHOT"
  [[ "$found" == true ]]
}
release_gpu_leases() {
  if [[ "$BASHPID" != "$GPU_LEASE_OWNER_BASHPID" ]]; then
    return 0
  fi
  rm -f -- "$DIRECT_JOB_SNAPSHOT"
  local unsafe_rank unsafe_marker
  for unsafe_rank in 0 1 2 3; do
    unsafe_marker="$OUT/launcher_logs/node_rank${unsafe_rank}.unsafe_child_identity"
    if [[ -e "$unsafe_marker" || -L "$unsafe_marker" ]]; then
      LEASE_RELEASE_SAFE=false
    fi
  done
  if [[ "$LEASE_RELEASE_SAFE" != true ]]; then
    echo "retaining GPU UUID leases because a direct SSH child identity could not be safely reaped" >&2
    echo "verify that no owning 4n32 job remains before manually removing the retained lease directories" >&2
    return 0
  fi
  local lease_path
  for lease_path in "${GPU_LEASE_PATHS[@]}"; do
    if ! rmdir -- "$lease_path" 2>/dev/null; then
      echo "warning: failed to release owned GPU lease: $lease_path" >&2
    fi
  done
}
terminate_local_children() {
  if [[ "$BASHPID" != "$GPU_LEASE_OWNER_BASHPID" ]]; then
    return 0
  fi
  local child_index pid child_rc status_path identity_state
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    if [[ -z "$pid" ]]; then
      continue
    fi
    if child_job_can_be_terminated \
        "$pid" "${pid_start_times[$child_index]:-}" \
        "${pid_identity_states[$child_index]:-unknown}"; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    if [[ -z "$pid" ]]; then
      continue
    fi
    identity_state=${pid_identity_states[$child_index]:-unknown}
    if [[ "$identity_state" == unknown ]] && \
        ! current_shell_job_has_pid "$pid" active && \
        kill -0 "$pid" 2>/dev/null; then
      LEASE_RELEASE_SAFE=false
      echo "refusing to signal or wait for unverified live PID $pid (rank $child_index)" >&2
      pids[$child_index]=
      pid_start_times[$child_index]=
      pid_identity_states[$child_index]=
      continue
    fi
    if wait "$pid" 2>/dev/null; then
      child_rc=0
    else
      child_rc=$?
    fi
    status_path="$OUT/launcher_logs/node_rank${child_index}.status"
    if [[ -d "$OUT/launcher_logs" ]]; then
      printf '%s\n' "$child_rc" > "$status_path"
    fi
    pids[$child_index]=
    pid_start_times[$child_index]=
    pid_identity_states[$child_index]=
  done
  pids=()
  pid_start_times=()
  pid_identity_states=()
}
cleanup_launcher_exit() {
  if [[ "$BASHPID" != "$GPU_LEASE_OWNER_BASHPID" ]]; then
    return 0
  fi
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
    if [[ -z "$GPU_LEASE_PENDING_SIGNAL" ]]; then
      GPU_LEASE_PENDING_SIGNAL=$exit_code
    fi
    return 0
  fi
  trap '' HUP INT TERM
  trap - EXIT
  terminate_local_children
  release_gpu_leases
  exit "$exit_code"
}
register_ssh_child() {
  local child_index=$1
  local child_pid=$2
  local registration_ok=false attempt
  pids[$child_index]=$child_pid
  pid_start_times[$child_index]=
  pid_identity_states[$child_index]=unknown
  for attempt in {1..20}; do
    if read_direct_child_start_time "$child_pid"; then
      pid_start_times[$child_index]=$PROCESS_START_TIME
      pid_identity_states[$child_index]=verified
      registration_ok=true
      break
    fi
    if ! kill -0 "$child_pid" 2>/dev/null; then
      pid_identity_states[$child_index]=already_exited
      registration_ok=true
      break
    fi
    sleep 0.01 || :
  done
  if [[ "$registration_ok" != true ]] && \
      current_shell_job_has_pid "$child_pid" active; then
    pid_identity_states[$child_index]=job_verified
    registration_ok=true
  fi
  CHILD_SPAWN_CRITICAL=false
  if [[ -n "$GPU_LEASE_PENDING_SIGNAL" ]]; then
    local pending_signal=$GPU_LEASE_PENDING_SIGNAL
    GPU_LEASE_PENDING_SIGNAL=
    handle_launcher_signal "$pending_signal"
  fi
  if [[ "$registration_ok" != true ]]; then
    echo "failed to register direct SSH child identity: rank=$child_index pid=$child_pid" >&2
    return 1
  fi
}
child_job_is_running() {
  local expected_pid=$1
  local expected_start_time=$2
  local identity_state=$3
  if [[ "$identity_state" == verified && \
        "$expected_start_time" =~ ^[0-9]+$ ]]; then
    if read_direct_child_start_time "$expected_pid"; then
      if [[ "$PROCESS_START_TIME" == "$expected_start_time" ]]; then
        return 0
      fi
      return 1
    fi
    if current_shell_job_has_pid "$expected_pid" running; then
      return 0
    fi
    return 1
  fi
  if [[ "$identity_state" == job_verified || "$identity_state" == unknown ]]; then
    if current_shell_job_has_pid "$expected_pid" running; then
      return 0
    fi
    return 1
  fi
  return 1
}
child_job_can_be_terminated() {
  local expected_pid=$1
  local expected_start_time=$2
  local identity_state=$3
  if [[ "$identity_state" == verified && \
        "$expected_start_time" =~ ^[0-9]+$ ]]; then
    if read_direct_child_start_time "$expected_pid"; then
      if [[ "$PROCESS_START_TIME" == "$expected_start_time" ]]; then
        return 0
      fi
      return 1
    fi
    if current_shell_job_has_pid "$expected_pid" active; then
      return 0
    fi
    return 1
  fi
  if [[ "$identity_state" == job_verified || "$identity_state" == unknown ]]; then
    if current_shell_job_has_pid "$expected_pid" active; then
      return 0
    fi
    return 1
  fi
  return 1
}
REAPED_ANY=false
REAPED_NONZERO=false
reap_finished_children() {
  REAPED_ANY=false
  REAPED_NONZERO=false
  local child_index pid child_rc status_path
  for child_index in "${!pids[@]}"; do
    pid=${pids[$child_index]}
    if [[ -z "$pid" ]] || \
        child_job_is_running \
          "$pid" "${pid_start_times[$child_index]:-}" \
          "${pid_identity_states[$child_index]:-unknown}"; then
      continue
    fi
    if wait "$pid"; then
      child_rc=0
    else
      child_rc=$?
    fi
    status_path="$OUT/launcher_logs/node_rank${child_index}.status"
    printf '%s\n' "$child_rc" > "$status_path"
    pids[$child_index]=
    pid_start_times[$child_index]=
    pid_identity_states[$child_index]=
    REAPED_ANY=true
    if [[ "$child_rc" -ne 0 ]]; then
      REAPED_NONZERO=true
    fi
  done
}
registered_child_count() {
  local child_index count=0
  for child_index in "${!pids[@]}"; do
    if [[ -n "${pids[$child_index]}" ]]; then
      count=$((count + 1))
    fi
  done
  printf '%s\n' "$count"
}
# END CORRECTNESS_CHILD_LIFECYCLE
trap cleanup_launcher_exit EXIT
trap 'handle_launcher_signal 129' HUP
trap 'handle_launcher_signal 130' INT
trap 'handle_launcher_signal 143' TERM
readarray -t SORTED_GPU_UUIDS < <(
  printf '%s\n' "${SCAN_CONTRACT[@]:4:4}" | tr ',' '\n' | LC_ALL=C sort
)
if [[ "${#SORTED_GPU_UUIDS[@]}" -ne 32 ]]; then
  echo "cannot acquire GPU leases: expected 32 UUIDs, found ${#SORTED_GPU_UUIDS[@]}" >&2
  exit 2
fi
for gpu_uuid in "${SORTED_GPU_UUIDS[@]}"; do
  if [[ ! "$gpu_uuid" =~ ^GPU-[0-9A-Fa-f-]+$ ]]; then
    echo "cannot acquire GPU lease for invalid UUID: $gpu_uuid" >&2
    release_gpu_leases
    exit 2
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
    echo "GPU UUID is already leased by another correctness launcher: $gpu_uuid" >&2
    echo "a stale lease may be removed only after verifying that no owning 4n32 job remains: $lease_path" >&2
    exit 2
  fi
done
echo "acquired ${#GPU_LEASE_PATHS[@]} correctness GPU UUID leases"

RASTERIZER_SO="$REPO/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/_C.cpython-311-x86_64-linux-gnu.so"
RASTERIZER_SUBMODULE="$REPO/submodules/diff-gaussian-rasterization"
GRADIENT_SNAPSHOT_PY="$REPO/utils/gaussian_gradient_snapshot.py"
TRAIN_INTERNAL_PY="$REPO/train_internal.py"
PLY_FILE="$PLY/point_cloud.ply"
SOURCE_IMAGES_BIN="$SOURCE/sparse/0/images.bin"
SOURCE_CAMERAS_BIN="$SOURCE/sparse/0/cameras.bin"
test -r "$HOSTNAME_OVERRIDE"
test -r "$RASTERIZER_SO"
test -r "$GRADIENT_SNAPSHOT_PY"
test -r "$TRAIN_INTERNAL_PY"
test -r "$PLY_FILE"
test -r "$SOURCE_IMAGES_BIN"
test -r "$SOURCE_CAMERAS_BIN"
test -d "$IMAGES"
test "$(realpath -- "$SOURCE")" = "$SOURCE"
test "$(realpath -- "$IMAGES")" = "$IMAGES"
test "$(realpath -- "$PLY")" = "$PLY"
test "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" = "$EXPECTED_RASTERIZER_SHA256"
RASTERIZER_TRACKED_STATUS=$(git -C "$RASTERIZER_SUBMODULE" status --porcelain=v1 --untracked-files=no)
RASTERIZER_UNTRACKED_SOURCE=$(git -C "$RASTERIZER_SUBMODULE" ls-files \
  --others --exclude-standard -- '*.py' '*.cu' '*.cpp' '*.h' '*.hpp')
if [[ -n "$RASTERIZER_TRACKED_STATUS" || -n "$RASTERIZER_UNTRACKED_SOURCE" ]]; then
  echo "rasterizer submodule has unbound tracked or untracked source changes" >&2
  exit 2
fi

REPO_PATH=$(realpath -- "$REPO")
REPO_HEAD=$(git -C "$REPO" rev-parse HEAD)
UNTRACKED_RUNTIME_CODE=$(git -C "$REPO" ls-files --others --exclude-standard -- \
  train.py train_internal.py arguments gaussian_renderer scene utils)
if [[ -n "$UNTRACKED_RUNTIME_CODE" ]]; then
  echo "untracked runtime source is not bound by git diff HEAD; refusing launch:" >&2
  printf '%s\n' "$UNTRACKED_RUNTIME_CODE" >&2
  exit 2
fi
GIT_DIFF_SHA256=$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)
RASTERIZER_SHA256=$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)
GRADIENT_SNAPSHOT_SHA256=$(sha256sum "$GRADIENT_SNAPSHOT_PY" | cut -d ' ' -f 1)
TRAIN_INTERNAL_SHA256=$(sha256sum "$TRAIN_INTERNAL_PY" | cut -d ' ' -f 1)
LAUNCHER_SHA256=$(sha256sum "${BASH_SOURCE[0]}" | cut -d ' ' -f 1)
LOAD_PLY_SHA256=$(sha256sum "$PLY_FILE" | cut -d ' ' -f 1)
if [[ "$LOAD_PLY_SHA256" != "$EXPECTED_LOAD_PLY_SHA256" ]]; then
  echo "H3DGS Campus frozen PLY SHA256 mismatch" >&2
  exit 2
fi
SOURCE_IMAGES_BIN_SHA256=$(sha256sum "$SOURCE_IMAGES_BIN" | cut -d ' ' -f 1)
SOURCE_CAMERAS_BIN_SHA256=$(sha256sum "$SOURCE_CAMERAS_BIN" | cut -d ' ' -f 1)
HOSTNAME_OVERRIDE_PATH=$(realpath -- "$HOSTNAME_OVERRIDE")
HOSTNAME_OVERRIDE_SHA256=$(sha256sum "$HOSTNAME_OVERRIDE_PATH" | cut -d ' ' -f 1)
PYTHON_PATH=$(realpath -- "$PYTHON_BIN")
PYTHON_SHA256=$(sha256sum "$PYTHON_PATH" | cut -d ' ' -f 1)
TORCHRUN_PATH=$(realpath -- "$TORCHRUN_BIN")
TORCHRUN_SHA256=$(sha256sum "$TORCHRUN_PATH" | cut -d ' ' -f 1)
RASTERIZER_PATH=$(realpath -- "$RASTERIZER_SO")

LOAD_PLY_VERTEX_COUNT=$("$PYTHON_BIN" -P - "$PLY_FILE" <<'PY'
import re
import sys

path = sys.argv[1]
vertex_count = None
with open(path, "rb") as handle:
    for raw_line in handle:
        try:
            line = raw_line.decode("ascii").strip()
        except UnicodeDecodeError as error:
            raise SystemExit(f"PLY header is not ASCII before end_header: {error}")
        match = re.fullmatch(r"element vertex ([0-9]+)", line)
        if match:
            vertex_count = int(match.group(1))
        if line == "end_header":
            break
    else:
        raise SystemExit("PLY is missing end_header")
if vertex_count is None or vertex_count <= 0:
    raise SystemExit("PLY has no positive element vertex declaration")
print(vertex_count)
PY
)
if [[ "$LOAD_PLY_VERTEX_COUNT" != "$EXPECTED_LOAD_PLY_VERTEX_COUNT" ]]; then
  echo "Campus PLY vertex count is not $EXPECTED_LOAD_PLY_VERTEX_COUNT" >&2
  exit 2
fi

RAW_SOURCE_CAMERA_COUNT=$("$PYTHON_BIN" -P - "$SOURCE_IMAGES_BIN" <<'PY'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as handle:
    raw = handle.read(8)
if len(raw) != 8:
    raise SystemExit("COLMAP images.bin is missing its image-count header")
source_camera_count = struct.unpack("<Q", raw)[0]
print(source_camera_count)
PY
)
SOURCE_TRAIN_CAMERA_COUNT=$("$PYTHON_BIN" -P - "$SOURCE_IMAGES_BIN" <<'PY'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as handle:
    raw = handle.read(8)
if len(raw) != 8:
    raise SystemExit("COLMAP images.bin is missing its image-count header")
source_camera_count = struct.unpack("<Q", raw)[0]
if source_camera_count < 64:
    raise SystemExit(
        f"source has only {source_camera_count} raw training cameras; need 64"
    )
print(64)
PY
)
if [[ "$SOURCE_TRAIN_CAMERA_COUNT" != 64 ]]; then
  echo "effective source training camera count is not 64" >&2
  exit 2
fi
IMAGE_ENTRY_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -printf '.' | wc -c | tr -d '[:space:]')
IMAGE_SYMLINK_COUNT=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '.' | wc -c | tr -d '[:space:]')
IMAGE_SYMLINK_MANIFEST_SHA256=$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l \
  -printf '%f\t%l\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)
BROKEN_IMAGE_SYMLINK=$(find -L "$IMAGES" -mindepth 1 -maxdepth 1 -type l -print -quit)
if [[ "$SOURCE_IMAGES_BIN_SHA256" != "$EXPECTED_SOURCE_IMAGES_BIN_SHA256" || \
      "$SOURCE_CAMERAS_BIN_SHA256" != "$EXPECTED_SOURCE_CAMERAS_BIN_SHA256" || \
      "$RAW_SOURCE_CAMERA_COUNT" != "$EXPECTED_RAW_SOURCE_CAMERA_COUNT" || \
      "$IMAGE_ENTRY_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$IMAGE_SYMLINK_COUNT" != "$EXPECTED_IMAGE_ENTRY_COUNT" || \
      "$IMAGE_SYMLINK_MANIFEST_SHA256" != "$EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256" || \
      -n "$BROKEN_IMAGE_SYMLINK" ]]; then
  echo "H3DGS Campus frozen asset contract mismatch" >&2
  exit 2
fi

STARTED_AT_UTC=$("$PYTHON_BIN" -P -c 'from datetime import datetime, timezone; print(datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"))')
RUN_ID=$("$PYTHON_BIN" -P - "$ROLE" <<'PY'
import secrets
import sys

print(f"{sys.argv[1].lower()}-{secrets.token_hex(20)}")
PY
)
RUNTIME_JSON=$("$PYTHON_BIN" -P -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}, sort_keys=True, separators=(",", ":"), allow_nan=False))')
RUNTIME_SHA256=$(printf '%s' "$RUNTIME_JSON" | sha256sum | cut -d ' ' -f 1)

RUNTIME_PROVENANCE_PATH="$OUT/launcher_logs/correctness_runtime_provenance.json"
"$PYTHON_BIN" -P - \
  "$RUNTIME_PROVENANCE_PATH" "$MASTER_ADDR" "$MASTER_PORT" \
  "$GPU_LIST" "$GPU_LIST_SHA256" "$SCAN_PATH" "$GPU_SCAN_SHA256" \
  "$GPU_SCAN_GENERATED_AT" "$SELECTED_GPU_UUID_ROWS" \
  "$GPU_UUID_FINGERPRINT_SHA256" "$REPO_PATH" "$RASTERIZER_PATH" \
  "$RASTERIZER_SHA256" "$HOSTNAME_OVERRIDE_PATH" "$HOSTNAME_OVERRIDE_SHA256" \
  "$PYTHON_PATH" "$PYTHON_SHA256" "$TORCHRUN_PATH" "$TORCHRUN_SHA256" \
  "$RUNTIME_JSON" "${NODES[@]}" <<'PY'
import json
import os
import sys

(
    output,
    master_addr,
    master_port,
    gpu_list_path,
    gpu_list_sha256,
    gpu_scan_path,
    gpu_scan_sha256,
    gpu_scan_generated_at,
    selected_rows,
    gpu_uuid_fingerprint_sha256,
    repo_path,
    rasterizer_path,
    rasterizer_sha256,
    hostname_override_path,
    hostname_override_sha256,
    python_path,
    python_sha256,
    torchrun_path,
    torchrun_sha256,
    runtime_json,
    *nodes,
) = sys.argv[1:]
if len(nodes) != 4:
    raise SystemExit("runtime provenance requires exactly four nodes")
payload = {
    "schema": "grendel.comm_bottleneck_4n32.correctness_runtime_provenance.v1",
    "master_addr": master_addr,
    "master_port": int(master_port),
    "ssh_port": 36000,
    "nodes": nodes,
    "gpu_list_path": os.path.realpath(gpu_list_path),
    "gpu_list_sha256": gpu_list_sha256,
    "gpu_scan_path": os.path.realpath(gpu_scan_path),
    "gpu_scan_sha256": gpu_scan_sha256,
    "gpu_scan_generated_at": gpu_scan_generated_at,
    "selected_gpu_uuid_rows": selected_rows.split("|"),
    "gpu_uuid_fingerprint_sha256": gpu_uuid_fingerprint_sha256,
    "repo_path": repo_path,
    "rasterizer_path": rasterizer_path,
    "rasterizer_sha256": rasterizer_sha256,
    "hostname_override_path": hostname_override_path,
    "hostname_override_sha256": hostname_override_sha256,
    "python_path": python_path,
    "python_sha256": python_sha256,
    "torchrun_path": torchrun_path,
    "torchrun_sha256": torchrun_sha256,
    "runtime": json.loads(runtime_json),
}
temporary = f"{output}.tmp.{os.getpid()}"
with open(temporary, "x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
os.replace(temporary, output)
PY
RUNTIME_PROVENANCE_SHA256=$(sha256sum "$RUNTIME_PROVENANCE_PATH" | cut -d ' ' -f 1)

case "$IMPLEMENTATION" in
  combined) ROLE_FLAGS_JSON='{"combined_optimizations":true,"fused_screen_exchange":false,"compact_single_owner_route":false}' ;;
  fused) ROLE_FLAGS_JSON='{"combined_optimizations":true,"fused_screen_exchange":true,"compact_single_owner_route":false}' ;;
  route) ROLE_FLAGS_JSON='{"combined_optimizations":true,"fused_screen_exchange":false,"compact_single_owner_route":true}' ;;
  sage) ROLE_FLAGS_JSON='{"combined_optimizations":true,"fused_screen_exchange":true,"compact_single_owner_route":true}' ;;
esac

CONTRACT_PATH="$OUT/launcher_logs/correctness_launch_contract.json"
"$PYTHON_BIN" -P - \
  "$CONTRACT_PATH" "$SEQUENCE_ID" "$SEQUENCE_INDEX" "$ROLE" "$RUN_ID" \
  "$REPO_PATH" "$REPO_HEAD" "$GIT_DIFF_SHA256" "$RASTERIZER_SHA256" \
	  "$GRADIENT_SNAPSHOT_SHA256" "$TRAIN_INTERNAL_SHA256" "$LAUNCHER_SHA256" \
	  "$IMPLEMENTATION" "$ROLE_FLAGS_JSON" "$SCENE_ID" "$SOURCE" \
	  "$SOURCE_IMAGES_BIN_SHA256" "$SOURCE_CAMERAS_BIN_SHA256" \
	  "$RAW_SOURCE_CAMERA_COUNT" "$IMAGES" "$IMAGE_ENTRY_COUNT" \
	  "$IMAGE_SYMLINK_MANIFEST_SHA256" "$PLY" \
	  "$LOAD_PLY_SHA256" "$LOAD_PLY_VERTEX_COUNT" "$SOURCE_TRAIN_CAMERA_COUNT" \
  "$GPU_SCAN_SHA256" "$GPU_UUID_FINGERPRINT_SHA256" "$STARTED_AT_UTC" \
  "$PREVIOUS_ARM_COMPLETION_SHA256" "$RUNTIME_PROVENANCE_SHA256" \
  "${NODES[@]}" <<'PY'
import hashlib
import json
import os
import sys

(
    output,
    sequence_id,
    sequence_index,
    arm_role,
    run_id,
    repo_path,
    repo_head,
    git_diff_sha256,
    rasterizer_sha256,
    gradient_snapshot_sha256,
    train_internal_sha256,
    launcher_sha256,
	    implementation,
	    role_flags_json,
	    scene_id,
	    source,
	    source_images_bin_sha256,
	    source_cameras_bin_sha256,
	    raw_source_camera_count,
	    images,
	    images_entry_count,
	    images_symlink_manifest_sha256,
	    load_ply_path,
    load_ply_sha256,
    load_ply_vertex_count,
    source_train_camera_count,
    gpu_scan_sha256,
    gpu_uuid_fingerprint_sha256,
    started_at_utc,
    previous_arm_completion_sha256,
    runtime_provenance_sha256,
    *nodes,
) = sys.argv[1:]
if len(nodes) != 4:
    raise SystemExit("correctness launch contract requires exactly four nodes")
role_flags = json.loads(role_flags_json)
implementation_payload = {
    "repo_head": repo_head,
    "git_diff_sha256": git_diff_sha256,
    "rasterizer_sha256": rasterizer_sha256,
    "gradient_snapshot_sha256": gradient_snapshot_sha256,
    "train_internal_sha256": train_internal_sha256,
    "implementation": implementation,
    "role_flags": role_flags,
}
rendered = json.dumps(
    implementation_payload,
    sort_keys=True,
    separators=(",", ":"),
    ensure_ascii=True,
    allow_nan=False,
).encode("utf-8")
payload = {
	    "schema": "grendel.comm_bottleneck_4n32.correctness_launch.v2",
    "sequence_id": sequence_id,
    "sequence_index": int(sequence_index),
    "arm_role": arm_role,
    "run_id": run_id,
    "repo_path": repo_path,
    **implementation_payload,
	    "launcher_sha256": launcher_sha256,
	    "implementation_sha256": hashlib.sha256(rendered).hexdigest(),
	    "scene_id": scene_id,
	    "source": os.path.realpath(source),
	    "source_images_bin_sha256": source_images_bin_sha256,
	    "source_cameras_bin_sha256": source_cameras_bin_sha256,
	    "raw_source_camera_count": int(raw_source_camera_count),
	    "images": os.path.realpath(images),
	    "images_entry_count": int(images_entry_count),
	    "images_symlink_manifest_sha256": images_symlink_manifest_sha256,
    "load_ply_path": os.path.realpath(load_ply_path),
    "load_ply_sha256": load_ply_sha256,
    "load_ply_vertex_count": int(load_ply_vertex_count),
	    "source_train_camera_count": int(source_train_camera_count),
	    "eval": False,
	    "num_test_cameras": 0,
    "gpu_scan_sha256": gpu_scan_sha256,
    "gpu_uuid_fingerprint_sha256": gpu_uuid_fingerprint_sha256,
    "runtime_provenance_sha256": runtime_provenance_sha256,
    "started_at_utc": started_at_utc,
    "previous_arm_completion_sha256": previous_arm_completion_sha256,
    "world_size": 32,
    "nodes": nodes,
    "gpus_per_node": 8,
    "batch_size": 32,
    "snapshot_iterations": [1, 513, 993, 1025],
    "snapshot_mode": "dump",
    "snapshot_stage": "post_bsz_pre_step",
    "fields": ["xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation"],
    "dtype": "torch.float32",
    "field_suffixes": {
        "xyz": [3],
        "f_dc": [1, 3],
        "f_rest": [15, 3],
        "opacity": [1],
        "scaling": [3],
        "rotation": [4],
    },
    "normal_dynamic_default": True,
    "no_heuristics_update": False,
    "disable_auto_densification": True,
}
temporary = f"{output}.tmp.{os.getpid()}"
with open(temporary, "x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
os.replace(temporary, output)
PY
LAUNCH_CONTRACT_SHA256=$(sha256sum "$CONTRACT_PATH" | cut -d ' ' -f 1)
IMPLEMENTATION_SHA256=$("$PYTHON_BIN" -P - "$CONTRACT_PATH" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle)["implementation_sha256"])
PY
)

for node_rank in 0 1 2 3; do
  host=${NODES[$node_rank]}
  log="$OUT/launcher_logs/node_rank${node_rank}_${host}.log"
  CHILD_SPAWN_CRITICAL=true
  /usr/bin/ssh -p 36000 -o BatchMode=yes -o ConnectTimeout=10 \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
	      "$host" /bin/bash -s -- \
	      "$node_rank" "$MASTER_ADDR" "$MASTER_PORT" "$OUT" "$ROLE" \
	      "$IMPLEMENTATION" "$REPO_PATH" "$SOURCE" "$IMAGES" "$PLY" \
      "$EXPECTED_RASTERIZER_SHA256" "$HOSTNAME_OVERRIDE_PATH" \
      "$HOSTNAME_OVERRIDE_SHA256" "$TORCHRUN_PATH" "$TORCHRUN_SHA256" \
      "$PYTHON_BIN" "$PYTHON_PATH" "$PYTHON_SHA256" \
      "${SCAN_CONTRACT[$((4 + node_rank))]}" \
      "$RUNTIME_SHA256" "$SEQUENCE_ID" "$RUN_ID" \
      "$IMPLEMENTATION_SHA256" "$LAUNCH_CONTRACT_SHA256" \
      "$RUNTIME_PROVENANCE_SHA256" "$REPO_HEAD" "$GIT_DIFF_SHA256" \
      "$GRADIENT_SNAPSHOT_SHA256" "$TRAIN_INTERNAL_SHA256" \
	      "$LOAD_PLY_SHA256" "$SOURCE_IMAGES_BIN_SHA256" \
	      "$SOURCE_CAMERAS_BIN_SHA256" "$RAW_SOURCE_CAMERA_COUNT" \
	      "$IMAGE_ENTRY_COUNT" "$IMAGE_SYMLINK_MANIFEST_SHA256" \
	      "$LOAD_PLY_VERTEX_COUNT" \
      > "$log" 2>&1 <<'REMOTE' &
set -euo pipefail
NODE_RANK=$1
MASTER_ADDR=$2
MASTER_PORT=$3
OUT=$4
ROLE=$5
IMPLEMENTATION=$6
REPO=$7
SOURCE=$8
IMAGES=$9
PLY=${10}
EXPECTED_RASTERIZER_SHA256=${11}
HOSTNAME_OVERRIDE=${12}
EXPECTED_HOSTNAME_OVERRIDE_SHA256=${13}
TORCHRUN=${14}
EXPECTED_TORCHRUN_SHA256=${15}
PYTHON=${16}
EXPECTED_PYTHON_PATH=${17}
EXPECTED_PYTHON_SHA256=${18}
EXPECTED_GPU_UUIDS=${19}
EXPECTED_RUNTIME_SHA256=${20}
SEQUENCE_ID=${21}
RUN_ID=${22}
IMPLEMENTATION_SHA256=${23}
LAUNCH_CONTRACT_SHA256=${24}
RUNTIME_PROVENANCE_SHA256=${25}
EXPECTED_REPO_HEAD=${26}
EXPECTED_GIT_DIFF_SHA256=${27}
EXPECTED_GRADIENT_SNAPSHOT_SHA256=${28}
EXPECTED_TRAIN_INTERNAL_SHA256=${29}
EXPECTED_LOAD_PLY_SHA256=${30}
EXPECTED_SOURCE_IMAGES_BIN_SHA256=${31}
EXPECTED_SOURCE_CAMERAS_BIN_SHA256=${32}
EXPECTED_RAW_SOURCE_CAMERA_COUNT=${33}
EXPECTED_IMAGE_ENTRY_COUNT=${34}
EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256=${35}
EXPECTED_LOAD_PLY_VERTEX_COUNT=${36}

cd "$REPO"
test "$(pwd -P)" = "$REPO"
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
test "$(sha256sum "$OUT/launcher_logs/correctness_launch_contract.json" | cut -d ' ' -f 1)" = "$LAUNCH_CONTRACT_SHA256"
test "$(sha256sum "$OUT/launcher_logs/correctness_runtime_provenance.json" | cut -d ' ' -f 1)" = "$RUNTIME_PROVENANCE_SHA256"
test "$(git -C "$REPO" rev-parse HEAD)" = "$EXPECTED_REPO_HEAD"
test "$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)" = "$EXPECTED_GIT_DIFF_SHA256"
test "$(sha256sum "$REPO/utils/gaussian_gradient_snapshot.py" | cut -d ' ' -f 1)" = "$EXPECTED_GRADIENT_SNAPSHOT_SHA256"
test "$(sha256sum "$REPO/train_internal.py" | cut -d ' ' -f 1)" = "$EXPECTED_TRAIN_INTERNAL_SHA256"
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
COMPUTE_APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
if [[ -n "$COMPUTE_APPS" ]]; then
  echo "GPU compute process appeared after live scan:" >&2
  printf '%s\n' "$COMPUTE_APPS" >&2
  exit 24
fi
test "$(cat /sys/class/net/bond1/operstate)" = up
for hca in mlx5_bond_1 mlx5_bond_2 mlx5_bond_3 mlx5_bond_4 mlx5_bond_5 mlx5_bond_6 mlx5_bond_7 mlx5_bond_8; do
  test -d "/sys/class/infiniband/$hca"
done
ACTUAL_RUNTIME_JSON=$("$PYTHON" -P -c 'import json, platform, torch; print(json.dumps({"python": platform.python_version(), "torch": torch.__version__, "torch_cuda": torch.version.cuda}, sort_keys=True, separators=(",", ":"), allow_nan=False))')
ACTUAL_RUNTIME_SHA256=$(printf '%s' "$ACTUAL_RUNTIME_JSON" | sha256sum | cut -d ' ' -f 1)
if [[ "$ACTUAL_RUNTIME_SHA256" != "$EXPECTED_RUNTIME_SHA256" ]]; then
  echo "runtime contract changed after local provenance capture" >&2
  exit 24
fi
printf 'HARDWARE_CONTRACT node_rank=%s host=%s\n' "$NODE_RANK" "$(hostname)"
printf '%s\n' "${GPU_CONTRACT[@]}"
printf 'RUNTIME_CONTRACT %s\n' "$ACTUAL_RUNTIME_JSON"

READY_PATH="$OUT/launcher_logs/node_rank${NODE_RANK}.ready"
READY_TMP="$READY_PATH.tmp.$$"
START_GATE_PATH="$OUT/launcher_logs/correctness_start_gate"
if [[ -e "$READY_PATH" || -L "$READY_PATH" || -e "$READY_TMP" || -L "$READY_TMP" ]]; then
  echo "refusing an existing correctness ready marker" >&2
  exit 24
fi
printf '%s\n' "$LAUNCH_CONTRACT_SHA256" > "$READY_TMP"
mv -- "$READY_TMP" "$READY_PATH"
gate_deadline=$((SECONDS + 180))
while true; do
  if [[ -L "$START_GATE_PATH" ]]; then
    echo "correctness start gate must not be a symlink" >&2
    exit 24
  fi
  if [[ -f "$START_GATE_PATH" ]]; then
    if [[ "$(cat "$START_GATE_PATH")" != "$LAUNCH_CONTRACT_SHA256" ]]; then
      echo "correctness start gate does not bind the launch contract" >&2
      exit 24
    fi
    break
  fi
  if (( SECONDS >= gate_deadline )); then
    echo "timed out waiting for the parent correctness start gate" >&2
    exit 24
  fi
  sleep 0.2
done

export GRENDEL_UNIQUE_HOSTNAME="grendel-4n32-correctness-${ROLE}-n${NODE_RANK}"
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
export GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS=1,513,993,1025
export GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE=dump
export GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID="$SEQUENCE_ID"
export GRENDEL_GAUSSIAN_GRAD_ARM_ROLE="$ROLE"
export GRENDEL_GAUSSIAN_GRAD_RUN_ID="$RUN_ID"
export GRENDEL_GAUSSIAN_GRAD_IMPLEMENTATION_SHA256="$IMPLEMENTATION_SHA256"
export GRENDEL_GAUSSIAN_GRAD_LAUNCH_CONTRACT_SHA256="$LAUNCH_CONTRACT_SHA256"

extra_args=(--combined_optimizations)
if [[ "$IMPLEMENTATION" == fused ]]; then
  extra_args+=(--fused_screen_exchange)
elif [[ "$IMPLEMENTATION" == route ]]; then
  extra_args+=(--compact_single_owner_route)
elif [[ "$IMPLEMENTATION" == sage ]]; then
  extra_args+=(--fused_screen_exchange --compact_single_owner_route)
fi

# Keep a remote shell supervisor alive so sshd disconnect/HUP has an explicit
# TERM+wait path for the direct torchrun child instead of relying on exec-chain
# signal behavior alone.
# BEGIN REMOTE_TORCHRUN_SUPERVISOR
REMOTE_OWNER_BASHPID=$BASHPID
REMOTE_TORCHRUN_PID=
REMOTE_TORCHRUN_START_TIME=
REMOTE_TORCHRUN_IDENTITY_STATE=none
REMOTE_SPAWN_CRITICAL=false
REMOTE_PENDING_SIGNAL=
REMOTE_PROCESS_START_TIME=
REMOTE_JOB_SNAPSHOT="$OUT/launcher_logs/.remote_jobs.${NODE_RANK}.$BASHPID"
read_remote_child_start_time() {
  local expected_pid=$1
  local stat_line stat_tail
  local -a stat_fields=()
  REMOTE_PROCESS_START_TIME=
  if [[ ! "$expected_pid" =~ ^[1-9][0-9]*$ ]] || \
      ! IFS= read -r stat_line < "/proc/$expected_pid/stat"; then
    return 1
  fi
  stat_tail=${stat_line##*) }
  if [[ "$stat_tail" == "$stat_line" ]]; then
    return 1
  fi
  read -r -a stat_fields <<< "$stat_tail"
  if [[ "${#stat_fields[@]}" -lt 20 || \
        "${stat_fields[1]}" != "$REMOTE_OWNER_BASHPID" || \
        ! "${stat_fields[19]}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  REMOTE_PROCESS_START_TIME=${stat_fields[19]}
}
current_remote_shell_job_has_pid() {
  local expected_pid=$1
  local job_pid found=false
  : > "$REMOTE_JOB_SNAPSHOT"
  jobs -p > "$REMOTE_JOB_SNAPSHOT" 2>/dev/null || true
  while IFS= read -r job_pid; do
    if [[ "$job_pid" == "$expected_pid" ]]; then
      found=true
      break
    fi
  done < "$REMOTE_JOB_SNAPSHOT"
  rm -f -- "$REMOTE_JOB_SNAPSHOT"
  [[ "$found" == true ]]
}
remote_torchrun_is_same_process() {
  if [[ "$REMOTE_TORCHRUN_IDENTITY_STATE" == verified && \
        "$REMOTE_TORCHRUN_START_TIME" =~ ^[0-9]+$ ]]; then
    if read_remote_child_start_time "$REMOTE_TORCHRUN_PID"; then
      if [[ "$REMOTE_PROCESS_START_TIME" == "$REMOTE_TORCHRUN_START_TIME" ]]; then
        return 0
      fi
      return 1
    fi
    if current_remote_shell_job_has_pid "$REMOTE_TORCHRUN_PID"; then
      return 0
    fi
    return 1
  fi
  if [[ "$REMOTE_TORCHRUN_IDENTITY_STATE" == job_verified || \
        "$REMOTE_TORCHRUN_IDENTITY_STATE" == unknown ]]; then
    if current_remote_shell_job_has_pid "$REMOTE_TORCHRUN_PID"; then
      return 0
    fi
    return 1
  fi
  return 1
}
terminate_remote_torchrun() {
  local child_rc
  if [[ -z "$REMOTE_TORCHRUN_PID" ]]; then
    return 0
  fi
  if remote_torchrun_is_same_process; then
    kill -TERM "$REMOTE_TORCHRUN_PID" 2>/dev/null || true
  elif [[ "$REMOTE_TORCHRUN_IDENTITY_STATE" == unknown ]] && \
      kill -0 "$REMOTE_TORCHRUN_PID" 2>/dev/null; then
    echo "refusing to signal or wait for unverified live torchrun PID $REMOTE_TORCHRUN_PID" >&2
    unsafe_path="$OUT/launcher_logs/node_rank${NODE_RANK}.unsafe_child_identity"
    unsafe_tmp="$unsafe_path.tmp.$$"
    printf '%s\n' "$LAUNCH_CONTRACT_SHA256" > "$unsafe_tmp"
    mv -- "$unsafe_tmp" "$unsafe_path"
    REMOTE_TORCHRUN_PID=
    REMOTE_TORCHRUN_START_TIME=
    REMOTE_TORCHRUN_IDENTITY_STATE=none
    rm -f -- "$REMOTE_JOB_SNAPSHOT"
    return 0
  fi
  if wait "$REMOTE_TORCHRUN_PID" 2>/dev/null; then
    child_rc=0
  else
    child_rc=$?
  fi
  REMOTE_TORCHRUN_PID=
  REMOTE_TORCHRUN_START_TIME=
  REMOTE_TORCHRUN_IDENTITY_STATE=none
  rm -f -- "$REMOTE_JOB_SNAPSHOT"
  return 0
}
cleanup_remote_exit() {
  trap '' HUP INT TERM
  trap - EXIT
  terminate_remote_torchrun
}
handle_remote_signal() {
  local exit_code=$1
  if [[ "$BASHPID" != "$REMOTE_OWNER_BASHPID" ]]; then
    exit "$exit_code"
  fi
  if [[ "$REMOTE_SPAWN_CRITICAL" == true ]]; then
    if [[ -z "$REMOTE_PENDING_SIGNAL" ]]; then
      REMOTE_PENDING_SIGNAL=$exit_code
    fi
    return 0
  fi
  trap '' HUP INT TERM
  trap - EXIT
  terminate_remote_torchrun
  exit "$exit_code"
}
trap cleanup_remote_exit EXIT
trap 'handle_remote_signal 129' HUP
trap 'handle_remote_signal 130' INT
trap 'handle_remote_signal 143' TERM
REMOTE_SPAWN_CRITICAL=true
"$TORCHRUN" \
  --nnodes=4 --nproc-per-node=8 \
  --node_rank="$NODE_RANK" \
  --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  --max_restarts=0 \
  "$REPO/train.py" \
	  -s "$SOURCE" -m "$OUT" --images "$IMAGES" \
	  --backend default \
  --bsz 32 --iterations 1056 \
  --load_ply_path "$PLY" \
  --num_train_cameras 64 --num_test_cameras 0 \
  --preload_dataset_to_gpu --preload_dataset_to_gpu_threshold 0 \
  --distributed_save --disable_auto_densification \
  --log_interval 500 \
  --test_iterations 100000000 \
  --save_iterations 100000000 \
  --checkpoint_iterations 100000000 \
  "${extra_args[@]}" &
REMOTE_TORCHRUN_PID=$!
remote_registration_ok=false
for attempt in {1..20}; do
  if read_remote_child_start_time "$REMOTE_TORCHRUN_PID"; then
    REMOTE_TORCHRUN_START_TIME=$REMOTE_PROCESS_START_TIME
    REMOTE_TORCHRUN_IDENTITY_STATE=verified
    remote_registration_ok=true
    break
  fi
  if ! kill -0 "$REMOTE_TORCHRUN_PID" 2>/dev/null; then
    REMOTE_TORCHRUN_IDENTITY_STATE=already_exited
    remote_registration_ok=true
    break
  fi
  sleep 0.01 || :
done
if [[ "$remote_registration_ok" != true ]] && \
    current_remote_shell_job_has_pid "$REMOTE_TORCHRUN_PID"; then
  REMOTE_TORCHRUN_IDENTITY_STATE=job_verified
  remote_registration_ok=true
fi
REMOTE_SPAWN_CRITICAL=false
if [[ -n "$REMOTE_PENDING_SIGNAL" ]]; then
  pending_signal=$REMOTE_PENDING_SIGNAL
  REMOTE_PENDING_SIGNAL=
  handle_remote_signal "$pending_signal"
fi
if [[ "$remote_registration_ok" != true ]]; then
  echo "failed to register direct torchrun child identity: pid=$REMOTE_TORCHRUN_PID" >&2
  exit 24
fi
if wait "$REMOTE_TORCHRUN_PID"; then
  remote_rc=0
else
  remote_rc=$?
fi
REMOTE_TORCHRUN_PID=
REMOTE_TORCHRUN_START_TIME=
REMOTE_TORCHRUN_IDENTITY_STATE=none
rm -f -- "$REMOTE_JOB_SNAPSHOT"
trap - HUP INT TERM EXIT
exit "$remote_rc"
# END REMOTE_TORCHRUN_SUPERVISOR
REMOTE
  spawned_ssh_pid=$!
  register_ssh_child "$node_rank" "$spawned_ssh_pid"
done

# BEGIN CORRECTNESS_ALL_READY_PARENT
ready_deadline=$((SECONDS + 180))
preflight_failed=false
while true; do
  reap_finished_children
  if [[ "$REAPED_ANY" == true ]]; then
    preflight_failed=true
    echo "a correctness SSH child exited before the all-ready start gate" >&2
    break
  fi
  ready_count=0
  ready_invalid=false
  for node_rank in 0 1 2 3; do
    ready_path="$OUT/launcher_logs/node_rank${node_rank}.ready"
    if [[ -L "$ready_path" || ( -e "$ready_path" && ! -f "$ready_path" ) ]]; then
      ready_invalid=true
      echo "invalid correctness ready marker: $ready_path" >&2
      break
    fi
    if [[ -f "$ready_path" ]]; then
      if [[ "$(cat "$ready_path")" != "$LAUNCH_CONTRACT_SHA256" ]]; then
        ready_invalid=true
        echo "correctness ready marker does not bind the launch contract: $ready_path" >&2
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
    if [[ -z "${pids[$node_rank]:-}" ]] || \
        ! child_job_is_running \
          "${pids[$node_rank]}" "${pid_start_times[$node_rank]:-}" \
          "${pid_identity_states[$node_rank]:-unknown}"; then
      all_children_running=false
      break
    fi
  done
  if [[ "$ready_count" -eq 4 && "$all_children_running" == true ]]; then
    break
  fi
  if (( SECONDS >= ready_deadline )); then
    preflight_failed=true
    echo "timed out waiting for four persistent correctness SSH ready markers" >&2
    break
  fi
  sleep 0.2
done
if [[ "$preflight_failed" == true ]]; then
  terminate_local_children
  echo "$ROLE preflight failed; no correctness start gate was released" >&2
  exit 1
fi

START_GATE_PATH="$OUT/launcher_logs/correctness_start_gate"
if [[ -e "$START_GATE_PATH" || -L "$START_GATE_PATH" ]]; then
  terminate_local_children
  echo "refusing an existing correctness start gate: $START_GATE_PATH" >&2
  exit 2
fi
START_GATE_TMP=$(mktemp -p "$OUT/launcher_logs" ".correctness_start_gate.XXXXXX")
printf '%s\n' "$LAUNCH_CONTRACT_SHA256" > "$START_GATE_TMP"
mv -- "$START_GATE_TMP" "$START_GATE_PATH"
echo "released correctness all-ready start gate: $START_GATE_PATH"

runtime_failed=false
while [[ "$(registered_child_count)" -gt 0 ]]; do
  reap_finished_children
  if [[ "$REAPED_NONZERO" == true ]]; then
    runtime_failed=true
    echo "a correctness SSH child failed; terminating remaining registered children" >&2
    terminate_local_children
    break
  fi
  if [[ "$(registered_child_count)" -gt 0 ]]; then
    sleep 0.2
  fi
done
pids=()
pid_start_times=()
pid_identity_states=()
if [[ "$runtime_failed" == true ]]; then
  echo "$ROLE failed; inspect $OUT/launcher_logs" >&2
  exit 1
fi
# END CORRECTNESS_ALL_READY_PARENT

if [[ "$(git -C "$REPO" rev-parse HEAD)" != "$REPO_HEAD" || \
      "$(git -C "$REPO" diff HEAD --binary | sha256sum | cut -d ' ' -f 1)" != "$GIT_DIFF_SHA256" || \
      "$(sha256sum "$GRADIENT_SNAPSHOT_PY" | cut -d ' ' -f 1)" != "$GRADIENT_SNAPSHOT_SHA256" || \
	      "$(sha256sum "$TRAIN_INTERNAL_PY" | cut -d ' ' -f 1)" != "$TRAIN_INTERNAL_SHA256" || \
	      "$(sha256sum "$RASTERIZER_SO" | cut -d ' ' -f 1)" != "$RASTERIZER_SHA256" || \
	      "$(sha256sum "$SOURCE_IMAGES_BIN" | cut -d ' ' -f 1)" != "$SOURCE_IMAGES_BIN_SHA256" || \
	      "$(sha256sum "$SOURCE_CAMERAS_BIN" | cut -d ' ' -f 1)" != "$SOURCE_CAMERAS_BIN_SHA256" || \
	      "$(find "$IMAGES" -mindepth 1 -maxdepth 1 -printf '.' | wc -c | tr -d '[:space:]')" != "$IMAGE_ENTRY_COUNT" || \
	      "$(find "$IMAGES" -mindepth 1 -maxdepth 1 -type l -printf '%f\t%l\n' | LC_ALL=C sort | sha256sum | cut -d ' ' -f 1)" != "$IMAGE_SYMLINK_MANIFEST_SHA256" || \
	      "$(sha256sum "$PLY_FILE" | cut -d ' ' -f 1)" != "$LOAD_PLY_SHA256" || \
      "$(sha256sum "${BASH_SOURCE[0]}" | cut -d ' ' -f 1)" != "$LAUNCHER_SHA256" ]]; then
  echo "repository or launcher provenance changed while $ROLE was running; refusing completion" >&2
  exit 2
fi
UNTRACKED_RUNTIME_CODE=$(git -C "$REPO" ls-files --others --exclude-standard -- \
  train.py train_internal.py arguments gaussian_renderer scene utils)
if [[ -n "$UNTRACKED_RUNTIME_CODE" ]]; then
  echo "untracked runtime source appeared while $ROLE was running; refusing completion" >&2
  exit 2
fi
RASTERIZER_TRACKED_STATUS=$(git -C "$RASTERIZER_SUBMODULE" status --porcelain=v1 --untracked-files=no)
RASTERIZER_UNTRACKED_SOURCE=$(git -C "$RASTERIZER_SUBMODULE" ls-files \
  --others --exclude-standard -- '*.py' '*.cu' '*.cpp' '*.h' '*.hpp')
if [[ -n "$RASTERIZER_TRACKED_STATUS" || -n "$RASTERIZER_UNTRACKED_SOURCE" ]]; then
  echo "rasterizer submodule source changed while $ROLE was running; refusing completion" >&2
  exit 2
fi

COMPLETION_PATH="$OUT/launcher_logs/correctness_completion.json"
"$PYTHON_BIN" -P - \
  "$OUT" "$CONTRACT_PATH" "$LAUNCH_CONTRACT_SHA256" \
  "$RUNTIME_PROVENANCE_PATH" "$RUNTIME_PROVENANCE_SHA256" \
  "$COMPLETION_PATH" <<'PY'
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    out_text,
    contract_text,
    expected_contract_sha256,
    runtime_text,
    expected_runtime_sha256,
    completion_text,
) = sys.argv[1:]
out = Path(out_text)
contract_path = Path(contract_text)
runtime_path = Path(runtime_text)
completion_path = Path(completion_text)

def raw_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if raw_sha256(contract_path) != expected_contract_sha256:
    raise SystemExit("correctness launch contract changed during the arm")
if raw_sha256(runtime_path) != expected_runtime_sha256:
    raise SystemExit("runtime provenance changed during the arm")
with contract_path.open(encoding="utf-8") as handle:
    contract = json.load(handle)

statuses = []
for node_rank in range(4):
    status_path = out / "launcher_logs" / f"node_rank{node_rank}.status"
    info = status_path.lstat()
    if not stat.S_ISREG(info.st_mode) or status_path.is_symlink():
        raise SystemExit(f"node status is not a regular file: {status_path}")
    text = status_path.read_text(encoding="ascii")
    if text != "0\n":
        raise SystemExit(f"node status is not exact zero: {status_path}: {text!r}")
    statuses.append(0)

iterations = (1, 513, 993, 1025)
root = out / "gradient_snapshots"
if not root.is_dir() or root.is_symlink():
    raise SystemExit(f"missing regular gradient snapshot root: {root}")
expected_directories = {f"iteration_{iteration:07d}" for iteration in iterations}
actual_directories = {entry.name for entry in root.iterdir()}
if actual_directories != expected_directories:
    raise SystemExit(
        "gradient snapshot directory set mismatch: "
        f"missing={sorted(expected_directories - actual_directories)} "
        f"extra={sorted(actual_directories - expected_directories)}"
    )
manifest_count = 0
tensor_count = 0
for iteration in iterations:
    directory = root / f"iteration_{iteration:07d}"
    if not directory.is_dir() or directory.is_symlink():
        raise SystemExit(f"snapshot iteration is not a regular directory: {directory}")
    expected_names = set()
    for rank in range(32):
        expected_names.add(f"rank_{rank:05d}.json")
        expected_names.add(f"rank_{rank:05d}.pt")
    actual_names = {entry.name for entry in directory.iterdir()}
    if actual_names != expected_names:
        raise SystemExit(
            f"snapshot artifact set mismatch at iteration {iteration}: "
            f"missing={sorted(expected_names - actual_names)[:8]} "
            f"extra={sorted(actual_names - expected_names)[:8]}"
        )
    for name in expected_names:
        path = directory / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or path.is_symlink():
            raise SystemExit(f"snapshot artifact is not a regular file: {path}")
        if name.endswith(".json"):
            manifest_count += 1
        else:
            tensor_count += 1
if manifest_count != 128 or tensor_count != 128:
    raise SystemExit(
        f"snapshot count mismatch: manifests={manifest_count} tensors={tensor_count}"
    )
if completion_path.exists() or completion_path.is_symlink():
    raise SystemExit(f"refusing to overwrite completion: {completion_path}")
payload = {
    "schema": "grendel.comm_bottleneck_4n32.correctness_completion.v1",
    "sequence_id": contract["sequence_id"],
    "sequence_index": contract["sequence_index"],
    "arm_role": contract["arm_role"],
    "run_id": contract["run_id"],
    "launch_contract_sha256": expected_contract_sha256,
    "previous_arm_completion_sha256": contract["previous_arm_completion_sha256"],
    "started_at_utc": contract["started_at_utc"],
    "completed_at_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
    "node_statuses": statuses,
    "world_size": 32,
    "snapshot_manifest_count": manifest_count,
    "snapshot_tensor_count": tensor_count,
}
temporary = completion_path.with_name(
    f"{completion_path.name}.tmp.{os.getpid()}"
)
with temporary.open("x", encoding="utf-8") as handle:
    json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
    handle.write("\n")
os.replace(temporary, completion_path)
PY

echo "$ROLE complete: $OUT"
