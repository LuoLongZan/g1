#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 8 ]]; then
  echo "usage: bash run_correctness_sequence.sh CANDIDATE SEQUENCE_ID OUTPUT_TAG BASE_PORT NODE0 NODE1 NODE2 NODE3" >&2
  echo "candidate: fused, route, or sage; runs: B1(combined) -> C1(candidate) -> C2(candidate) -> B2(combined)" >&2
  exit 2
fi

CANDIDATE=$1
SEQUENCE_ID=$2
OUTPUT_TAG=$3
BASE_PORT_TEXT=$4
NODES=("$5" "$6" "$7" "$8")

case "$CANDIDATE" in
  fused|route|sage) ;;
  *)
    echo "invalid correctness candidate: $CANDIDATE" >&2
    exit 2
    ;;
esac
if [[ ! "$SEQUENCE_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ ]]; then
  echo "invalid sequence id: $SEQUENCE_ID" >&2
  exit 2
fi
if [[ ! "$OUTPUT_TAG" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  echo "invalid output tag: $OUTPUT_TAG" >&2
  echo "use only letters, digits, dot, underscore, and hyphen; start with a letter or digit" >&2
  exit 2
fi
if [[ ! "$BASE_PORT_TEXT" =~ ^[0-9]{1,5}$ ]]; then
  echo "invalid base rendezvous port: $BASE_PORT_TEXT" >&2
  exit 2
fi
BASE_PORT=$((10#$BASE_PORT_TEXT))
ROLES=(B1 C1 C2 B2)
IMPLEMENTATIONS=(combined "$CANDIDATE" "$CANDIDATE" combined)
LAST_PORT=$((BASE_PORT + ${#ROLES[@]} - 1))
if (( BASE_PORT < 1024 || LAST_PORT > 65535 )); then
  echo "invalid rendezvous port range: ${BASE_PORT}-${LAST_PORT}; expected 1024..65535" >&2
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

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
LAUNCHER="$SCRIPT_DIR/launch_correctness_arm.sh"
PYTHON_BIN=/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python
if [[ ! -r "$LAUNCHER" ]]; then
  echo "correctness arm launcher is not readable: $LAUNCHER" >&2
  exit 2
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "correctness contract Python is not executable: $PYTHON_BIN" >&2
  exit 2
fi

SEQUENCE_OWNER_BASHPID=$BASHPID
ACTIVE_ARM_PID=
ACTIVE_ARM_START_TIME=
ACTIVE_ARM_IDENTITY_STATE=none
ARM_SPAWN_CRITICAL=false
PENDING_SEQUENCE_SIGNAL=
SEQUENCE_PROCESS_START_TIME=
SEQUENCE_JOB_SNAPSHOT=/tmp/grendel_correctness_sequence_jobs.$BASHPID
# BEGIN CORRECTNESS_SEQUENCE_CHILD_LIFECYCLE
read_active_arm_start_time() {
  local expected_pid=$1
  local stat_line stat_tail
  local -a stat_fields=()
  SEQUENCE_PROCESS_START_TIME=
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
        "${stat_fields[1]}" != "$SEQUENCE_OWNER_BASHPID" || \
        ! "${stat_fields[19]}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  SEQUENCE_PROCESS_START_TIME=${stat_fields[19]}
}
current_shell_arm_job_has_pid() {
  local expected_pid=$1
  local jobs_option=${2:--p}
  local job_pid found=false
  : > "$SEQUENCE_JOB_SNAPSHOT"
  jobs "$jobs_option" > "$SEQUENCE_JOB_SNAPSHOT" 2>/dev/null || true
  while IFS= read -r job_pid; do
    if [[ "$job_pid" == "$expected_pid" ]]; then
      found=true
      break
    fi
  done < "$SEQUENCE_JOB_SNAPSHOT"
  rm -f -- "$SEQUENCE_JOB_SNAPSHOT"
  [[ "$found" == true ]]
}
active_arm_is_same_process() {
  if [[ -z "$ACTIVE_ARM_PID" ]]; then
    return 1
  fi
  if [[ "$ACTIVE_ARM_IDENTITY_STATE" == verified && \
        "$ACTIVE_ARM_START_TIME" =~ ^[0-9]+$ ]]; then
    if read_active_arm_start_time "$ACTIVE_ARM_PID"; then
      if [[ "$SEQUENCE_PROCESS_START_TIME" == "$ACTIVE_ARM_START_TIME" ]]; then
        return 0
      fi
      return 1
    fi
    if current_shell_arm_job_has_pid "$ACTIVE_ARM_PID" -p; then
      return 0
    fi
    return 1
  fi
  if [[ "$ACTIVE_ARM_IDENTITY_STATE" == job_verified || \
        "$ACTIVE_ARM_IDENTITY_STATE" == unknown ]]; then
    if current_shell_arm_job_has_pid "$ACTIVE_ARM_PID" -p; then
      return 0
    fi
    return 1
  fi
  return 1
}
terminate_active_arm() {
  if [[ "$BASHPID" != "$SEQUENCE_OWNER_BASHPID" || -z "$ACTIVE_ARM_PID" ]]; then
    return 0
  fi
  local active_pid=$ACTIVE_ARM_PID
  local child_rc
  if active_arm_is_same_process; then
    kill -TERM "$active_pid" 2>/dev/null || true
  elif [[ "$ACTIVE_ARM_IDENTITY_STATE" == unknown ]] && \
      kill -0 "$active_pid" 2>/dev/null; then
    echo "refusing to signal or wait for unverified live arm PID $active_pid" >&2
    ACTIVE_ARM_PID=
    ACTIVE_ARM_START_TIME=
    ACTIVE_ARM_IDENTITY_STATE=none
    rm -f -- "$SEQUENCE_JOB_SNAPSHOT"
    return 0
  fi
  if wait "$active_pid" 2>/dev/null; then
    child_rc=0
  else
    child_rc=$?
  fi
  ACTIVE_ARM_PID=
  ACTIVE_ARM_START_TIME=
  ACTIVE_ARM_IDENTITY_STATE=none
  rm -f -- "$SEQUENCE_JOB_SNAPSHOT"
  return 0
}
cleanup_sequence_exit() {
  if [[ "$BASHPID" == "$SEQUENCE_OWNER_BASHPID" ]]; then
    trap '' HUP INT TERM
    trap - EXIT
    terminate_active_arm
  fi
}
handle_sequence_signal() {
  local exit_code=$1
  if [[ "$BASHPID" != "$SEQUENCE_OWNER_BASHPID" ]]; then
    exit "$exit_code"
  fi
  if [[ "$ARM_SPAWN_CRITICAL" == true ]]; then
    if [[ -z "$PENDING_SEQUENCE_SIGNAL" ]]; then
      PENDING_SEQUENCE_SIGNAL=$exit_code
    fi
    return 0
  fi
  trap '' HUP INT TERM
  trap - EXIT
  terminate_active_arm
  exit "$exit_code"
}
register_active_arm() {
  local child_pid=$1
  local registration_ok=false attempt
  ACTIVE_ARM_PID=$child_pid
  ACTIVE_ARM_START_TIME=
  ACTIVE_ARM_IDENTITY_STATE=unknown
  for attempt in {1..20}; do
    if read_active_arm_start_time "$child_pid"; then
      ACTIVE_ARM_START_TIME=$SEQUENCE_PROCESS_START_TIME
      ACTIVE_ARM_IDENTITY_STATE=verified
      registration_ok=true
      break
    fi
    if ! kill -0 "$child_pid" 2>/dev/null; then
      ACTIVE_ARM_IDENTITY_STATE=already_exited
      registration_ok=true
      break
    fi
    sleep 0.01 || :
  done
  if [[ "$registration_ok" != true ]] && \
      current_shell_arm_job_has_pid "$child_pid" -p; then
    ACTIVE_ARM_IDENTITY_STATE=job_verified
    registration_ok=true
  fi
  ARM_SPAWN_CRITICAL=false
  if [[ -n "$PENDING_SEQUENCE_SIGNAL" ]]; then
    local pending_signal=$PENDING_SEQUENCE_SIGNAL
    PENDING_SEQUENCE_SIGNAL=
    handle_sequence_signal "$pending_signal"
  fi
  [[ "$registration_ok" == true ]]
}
# END CORRECTNESS_SEQUENCE_CHILD_LIFECYCLE
trap cleanup_sequence_exit EXIT
trap 'handle_sequence_signal 129' HUP
trap 'handle_sequence_signal 130' INT
trap 'handle_sequence_signal 143' TERM

OUTPUTS=()
for role in "${ROLES[@]}"; do
  OUTPUTS+=("$SCRIPT_DIR/${OUTPUT_TAG}_${role}")
done

# Refuse the entire sandwich before the first live scan. A retry must never
# combine old or partial arms with newly launched evidence.
for output in "${OUTPUTS[@]}"; do
  if [[ -e "$output" || -L "$output" ]]; then
    echo "refusing to start because target already exists: $output" >&2
    exit 2
  fi
done

previous_completion_sha256=0000000000000000000000000000000000000000000000000000000000000000
for ((i = 0; i < ${#ROLES[@]}; i++)); do
  role=${ROLES[$i]}
  implementation=${IMPLEMENTATIONS[$i]}
  port=$((BASE_PORT + i))
  output=${OUTPUTS[$i]}
  printf 'starting correctness arm %d/%d: role=%s implementation=%s port=%d output=%s previous=%s\n' \
    "$((i + 1))" "${#ROLES[@]}" "$role" "$implementation" "$port" \
    "$output" "$previous_completion_sha256"
  ARM_SPAWN_CRITICAL=true
  GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256="$previous_completion_sha256" \
    bash "$LAUNCHER" "$role" "$implementation" "$SEQUENCE_ID" \
      "$port" "$output" "${NODES[@]}" &
  spawned_arm_pid=$!
  if register_active_arm "$spawned_arm_pid"; then
    registration_failed=false
  else
    registration_failed=true
  fi
  if wait "$spawned_arm_pid"; then
    rc=0
  else
    rc=$?
  fi
  ACTIVE_ARM_PID=
  ACTIVE_ARM_START_TIME=
  ACTIVE_ARM_IDENTITY_STATE=none
  if [[ "$registration_failed" == true ]]; then
    echo "failed to register direct correctness arm identity: role=$role pid=$spawned_arm_pid" >&2
    if [[ "$rc" -eq 0 ]]; then
      rc=2
    fi
  fi
  if [[ "$rc" -ne 0 ]]; then
    echo "correctness sequence stopped after $role failed with exit code $rc" >&2
    echo "completed-arm and failed-arm evidence has been preserved under $SCRIPT_DIR" >&2
    exit "$rc"
  fi

  completion_path="$output/launcher_logs/correctness_completion.json"
  contract_path="$output/launcher_logs/correctness_launch_contract.json"
  previous_completion_sha256=$("$PYTHON_BIN" -P - \
    "$completion_path" "$contract_path" "$SEQUENCE_ID" "$i" "$role" \
    "$previous_completion_sha256" <<'PY'
import hashlib
import json
import stat
import sys
from pathlib import Path

(
    completion_text,
    contract_text,
    expected_sequence_id,
    expected_index,
    expected_role,
    expected_previous,
) = sys.argv[1:]
completion_path = Path(completion_text)
contract_path = Path(contract_text)
expected_index = int(expected_index)

def regular_bytes(path, description):
    try:
        info = path.lstat()
    except OSError as error:
        raise SystemExit(f"missing {description}: {path}: {error}")
    if not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise SystemExit(f"{description} is not a regular file: {path}")
    return path.read_bytes()

contract_raw = regular_bytes(contract_path, "correctness launch contract")
completion_raw = regular_bytes(completion_path, "correctness completion")
def reject_constant(value):
    raise ValueError(f"non-standard JSON constant {value!r}")

def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result

try:
    contract = json.loads(
        contract_raw.decode("utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=strict_object,
    )
    completion = json.loads(
        completion_raw.decode("utf-8"),
        parse_constant=reject_constant,
        object_pairs_hook=strict_object,
    )
except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
    raise SystemExit(f"invalid correctness chain JSON: {error}")
expected_completion_keys = {
    "schema",
    "sequence_id",
    "sequence_index",
    "arm_role",
    "run_id",
    "launch_contract_sha256",
    "previous_arm_completion_sha256",
    "started_at_utc",
    "completed_at_utc",
    "node_statuses",
    "world_size",
    "snapshot_manifest_count",
    "snapshot_tensor_count",
}
if set(completion) != expected_completion_keys:
    raise SystemExit("correctness completion key set mismatch")
if completion["schema"] != "grendel.comm_bottleneck_4n32.correctness_completion.v1":
    raise SystemExit("correctness completion schema mismatch")
for key, expected in (
    ("sequence_id", expected_sequence_id),
    ("sequence_index", expected_index),
    ("arm_role", expected_role),
    ("previous_arm_completion_sha256", expected_previous),
):
    if type(completion.get(key)) is not type(expected) or completion.get(key) != expected:
        raise SystemExit(f"correctness completion mismatch for {key}")
for key in ("sequence_id", "sequence_index", "arm_role", "run_id", "previous_arm_completion_sha256", "started_at_utc"):
    if type(completion.get(key)) is not type(contract.get(key)) or completion.get(key) != contract.get(key):
        raise SystemExit(f"completion does not match launch contract for {key}")
if type(completion.get("run_id")) is not str or not completion["run_id"]:
    raise SystemExit("completion run_id is not a non-empty string")
contract_sha256 = hashlib.sha256(contract_raw).hexdigest()
if completion.get("launch_contract_sha256") != contract_sha256:
    raise SystemExit("completion launch contract SHA256 mismatch")
statuses = completion.get("node_statuses")
if not (
    type(statuses) is list
    and len(statuses) == 4
    and all(type(status) is int and status == 0 for status in statuses)
):
    raise SystemExit("completion node statuses are not four zeros")
for key, expected in (
    ("world_size", 32),
    ("snapshot_manifest_count", 128),
    ("snapshot_tensor_count", 128),
):
    if type(completion.get(key)) is not int or completion.get(key) != expected:
        raise SystemExit(f"completion mismatch for {key}")
print(hashlib.sha256(completion_raw).hexdigest())
PY
  )
  if [[ ! "$previous_completion_sha256" =~ ^[0-9a-f]{64}$ ]]; then
    echo "invalid completion SHA256 returned for $role" >&2
    exit 2
  fi
  printf 'finished correctness arm %d/%d: role=%s output=%s completion_sha256=%s\n' \
    "$((i + 1))" "${#ROLES[@]}" "$role" "$output" \
    "$previous_completion_sha256"
done

echo "correctness sequence complete: candidate=$CANDIDATE sequence_id=$SEQUENCE_ID tag=$OUTPUT_TAG ports=${BASE_PORT}-${LAST_PORT} final_completion_sha256=$previous_completion_sha256"
