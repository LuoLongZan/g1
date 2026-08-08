#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 6 ]]; then
  echo "usage: bash run_profile_sequence.sh OUTPUT_TAG BASE_PORT NODE0 NODE1 NODE2 NODE3" >&2
  echo "runs: original -> combined -> combined_imbalance -> combined_kernels" >&2
  exit 2
fi

OUTPUT_TAG=$1
BASE_PORT_TEXT=$2
NODES=("$3" "$4" "$5" "$6")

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
ROLES=(original combined combined_imbalance combined_kernels)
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
LAUNCHER="$SCRIPT_DIR/launch_profile_arm.sh"
if [[ ! -r "$LAUNCHER" ]]; then
  echo "profile arm launcher is not readable: $LAUNCHER" >&2
  exit 2
fi

OUTPUTS=()
for role in "${ROLES[@]}"; do
  OUTPUTS+=("$SCRIPT_DIR/${OUTPUT_TAG}_${role}")
done

# Refuse the whole sequence before launching any arm. This keeps a retry from
# mixing new measurements with evidence from an earlier or partial sequence.
for output in "${OUTPUTS[@]}"; do
  if [[ -e "$output" || -L "$output" ]]; then
    echo "refusing to start because target already exists: $output" >&2
    exit 2
  fi
done

ACTIVE_ARM_PID=
ACTIVE_ARM_STARTTIME=
ACTIVE_ARM_SPAWN_CRITICAL=false
ACTIVE_ARM_PENDING_SIGNAL=
SEQUENCE_OWNER_BASHPID=$BASHPID

# BEGIN PROFILE_SEQUENCE_CHILD_LIFECYCLE
SEQUENCE_IDENTITY_STATE=unknown
SEQUENCE_PROCESS_STARTTIME=
read_proc_starttime() {
  local pid=$1 stat_line stat_tail
  local -a stat_fields=()
  [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/stat" ]] || return 1
  IFS= read -r stat_line < "/proc/$pid/stat" || return 1
  stat_tail=${stat_line##*) }
  [[ "$stat_tail" != "$stat_line" ]] || return 1
  read -r -a stat_fields <<< "$stat_tail"
  [[ "${#stat_fields[@]}" -ge 20 && \
     "${stat_fields[1]}" == "$SEQUENCE_OWNER_BASHPID" && \
     "${stat_fields[19]}" =~ ^[0-9]+$ ]] || return 1
  printf '%s\n' "${stat_fields[19]}"
}

capture_active_arm_identity() {
  local pid=$1 attempt observed
  SEQUENCE_IDENTITY_STATE=unknown
  SEQUENCE_PROCESS_STARTTIME=
  for attempt in {1..20}; do
    if observed=$(read_proc_starttime "$pid"); then
      SEQUENCE_IDENTITY_STATE=running
      SEQUENCE_PROCESS_STARTTIME=$observed
      return 0
    fi
    if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
      SEQUENCE_IDENTITY_STATE=exited
      return 1
    fi
    sleep 0.01
  done
  if [[ ! -e "/proc/$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
    SEQUENCE_IDENTITY_STATE=exited
    return 1
  fi
  return 2
}

active_arm_identity_matches() {
  local actual_starttime
  [[ -n "$ACTIVE_ARM_PID" && -n "$ACTIVE_ARM_STARTTIME" ]] || return 1
  actual_starttime=$(read_proc_starttime "$ACTIVE_ARM_PID") || return 1
  [[ "$actual_starttime" == "$ACTIVE_ARM_STARTTIME" ]]
}

clear_active_arm() {
  ACTIVE_ARM_PID=
  ACTIVE_ARM_STARTTIME=
}

terminate_and_wait_active_arm() {
  local signal_name=${1:-TERM} arm_rc wait_safe=true
  if active_arm_identity_matches; then
    kill -s "$signal_name" "$ACTIVE_ARM_PID" 2>/dev/null || true
  elif [[ -n "$ACTIVE_ARM_PID" && -z "$ACTIVE_ARM_STARTTIME" ]]; then
    if capture_active_arm_identity "$ACTIVE_ARM_PID"; then
      ACTIVE_ARM_STARTTIME=$SEQUENCE_PROCESS_STARTTIME
      kill -s "$signal_name" "$ACTIVE_ARM_PID" 2>/dev/null || true
    elif [[ "$SEQUENCE_IDENTITY_STATE" == unknown ]]; then
      wait_safe=false
      echo "warning: refusing to signal or wait for unverified active arm pid=$ACTIVE_ARM_PID" >&2
    fi
  fi
  if [[ -n "$ACTIVE_ARM_PID" && "$wait_safe" == true ]]; then
    if wait "$ACTIVE_ARM_PID" 2>/dev/null; then arm_rc=0; else arm_rc=$?; fi
  fi
  clear_active_arm
}

cleanup_sequence_exit() {
  trap '' HUP INT TERM
  trap - EXIT
  terminate_and_wait_active_arm TERM
}

handle_sequence_signal() {
  local signal_name=$1 exit_code=$2
  if [[ "$ACTIVE_ARM_SPAWN_CRITICAL" == true ]]; then
    ACTIVE_ARM_PENDING_SIGNAL="$signal_name:$exit_code"
    return 0
  fi
  trap '' HUP INT TERM
  trap - EXIT
  terminate_and_wait_active_arm "$signal_name"
  exit "$exit_code"
}

register_active_arm() {
  local child_pid=$1 registration_state
  ACTIVE_ARM_PID=$child_pid
  ACTIVE_ARM_STARTTIME=
  if capture_active_arm_identity "$child_pid"; then
    ACTIVE_ARM_STARTTIME=$SEQUENCE_PROCESS_STARTTIME
    registration_state=running
  else
    registration_state=$SEQUENCE_IDENTITY_STATE
  fi
  ACTIVE_ARM_SPAWN_CRITICAL=false
  if [[ -n "$ACTIVE_ARM_PENDING_SIGNAL" ]]; then
    local signal_name=${ACTIVE_ARM_PENDING_SIGNAL%%:*}
    local exit_code=${ACTIVE_ARM_PENDING_SIGNAL##*:}
    ACTIVE_ARM_PENDING_SIGNAL=
    handle_sequence_signal "$signal_name" "$exit_code"
  fi
  if [[ "$registration_state" == unknown ]]; then
    echo "failed to capture active profile arm identity after retries: pid=$child_pid" >&2
    return 1
  fi
}
# END PROFILE_SEQUENCE_CHILD_LIFECYCLE

trap cleanup_sequence_exit EXIT
trap 'handle_sequence_signal HUP 129' HUP
trap 'handle_sequence_signal INT 130' INT
trap 'handle_sequence_signal TERM 143' TERM

for ((i = 0; i < ${#ROLES[@]}; i++)); do
  role=${ROLES[$i]}
  port=$((BASE_PORT + i))
  output=${OUTPUTS[$i]}
  printf 'starting profile arm %d/%d: role=%s port=%d output=%s\n' \
    "$((i + 1))" "${#ROLES[@]}" "$role" "$port" "$output"
  ACTIVE_ARM_SPAWN_CRITICAL=true
  bash "$LAUNCHER" "$role" "$port" "$output" "${NODES[@]}" &
  register_active_arm "$!"
  if wait "$ACTIVE_ARM_PID"; then
    arm_rc=0
  else
    arm_rc=$?
  fi
  # Never retain a waited PID: it may be reused before a later signal arrives.
  clear_active_arm
  if [[ "$arm_rc" -eq 0 ]]; then
    printf 'finished profile arm %d/%d: role=%s output=%s\n' \
      "$((i + 1))" "${#ROLES[@]}" "$role" "$output"
  else
    echo "profile sequence stopped after $role failed with exit code $arm_rc" >&2
    echo "completed-arm and failed-arm evidence has been preserved under $SCRIPT_DIR" >&2
    exit "$arm_rc"
  fi
done

echo "profile sequence complete: tag=$OUTPUT_TAG ports=${BASE_PORT}-${LAST_PORT}"
