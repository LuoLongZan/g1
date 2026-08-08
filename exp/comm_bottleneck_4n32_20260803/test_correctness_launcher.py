#!/usr/bin/env python3
"""CPU-only static and fail-closed tests for the 4n32 correctness launcher."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import signal
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / "launch_correctness_arm.sh"
SEQUENCE = HERE / "run_correctness_sequence.sh"
ANALYZER = HERE / "analyze_correctness.py"
NODES = ("node-a", "node-b", "node-c", "node-d")
ZERO_SHA256 = "0" * 64
NONZERO_SHA256 = "a" * 64


def run_bash(
    script: Path,
    *args: object,
    env_overrides: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(env_overrides or {})
    return subprocess.run(
        ["bash", str(script), *(str(arg) for arg in args)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
        timeout=15,
    )


def launcher_args(output: Path, *, role: str = "B1", implementation: str = "combined") -> tuple[object, ...]:
    return (
        role,
        implementation,
        "sequence-test",
        31000,
        output,
        *NODES,
    )


class CorrectnessArmLauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = LAUNCHER.read_text(encoding="utf-8")

    def test_shell_syntax(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(LAUNCHER)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_usage_fails_before_external_work(self) -> None:
        result = run_bash(LAUNCHER)
        self.assertEqual(result.returncode, 2)
        self.assertIn(
            "ROLE IMPLEMENTATION SEQUENCE_ID PORT OUTPUT NODE0 NODE1 NODE2 NODE3",
            result.stderr,
        )

    def test_role_and_implementation_pairing_is_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = (
                ("bad", "combined", "invalid correctness arm role"),
                ("B1", "sage", "B1 requires implementation=combined"),
                ("B2", "route", "B2 requires implementation=combined"),
                ("C1", "combined", "C1 requires candidate implementation"),
                ("C2", "combined", "C2 requires candidate implementation"),
                ("C1", "bad", "invalid correctness implementation"),
            )
            for index, (role, implementation, message) in enumerate(cases):
                with self.subTest(role=role, implementation=implementation):
                    result = run_bash(
                        LAUNCHER,
                        *launcher_args(
                            root / f"arm-{index}",
                            role=role,
                            implementation=implementation,
                        ),
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(message, result.stderr)

    def test_invalid_ids_ports_and_duplicate_nodes_fail_before_ssh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_bash(
                LAUNCHER,
                "B1",
                "combined",
                "bad/id",
                31000,
                root / "bad-id",
                *NODES,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid sequence id", result.stderr)

            result = run_bash(
                LAUNCHER,
                "B1",
                "combined",
                "sequence-test",
                65536,
                root / "bad-port",
                *NODES,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid rendezvous port", result.stderr)

            result = run_bash(
                LAUNCHER,
                "B1",
                "combined",
                "sequence-test",
                31000,
                root / "duplicate-node",
                NODES[0],
                NODES[1],
                NODES[1],
                NODES[3],
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("must be unique", result.stderr)

    def test_completion_chain_input_is_role_aware(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_bash(
                LAUNCHER,
                *launcher_args(root / "c1", role="C1", implementation="sage"),
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256", result.stderr)

            result = run_bash(
                LAUNCHER,
                *launcher_args(root / "c2", role="C2", implementation="sage"),
                env_overrides={"GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256": ZERO_SHA256},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256", result.stderr)

            result = run_bash(
                LAUNCHER,
                *launcher_args(root / "b1"),
                env_overrides={"GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256": NONZERO_SHA256},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("B1 must start", result.stderr)

    def test_existing_directory_and_dangling_symlink_are_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "existing"
            existing.mkdir()
            result = run_bash(LAUNCHER, *launcher_args(existing))
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing to overwrite", result.stderr)

            dangling = root / "dangling"
            dangling.symlink_to(root / "missing-target", target_is_directory=True)
            result = run_bash(LAUNCHER, *launcher_args(dangling))
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertTrue(dangling.is_symlink())

    def test_frozen_training_and_snapshot_contract_is_literal(self) -> None:
        text = self.text
        for required in (
            "--nnodes=4 --nproc-per-node=8",
            "--bsz 32 --iterations 1056",
	            "--num_train_cameras 64 --num_test_cameras 0",
	            '--images "$IMAGES"',
            "--disable_auto_densification",
            "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS=1,513,993,1025",
            "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE=dump",
            "GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID",
            "GRENDEL_GAUSSIAN_GRAD_ARM_ROLE",
            "GRENDEL_GAUSSIAN_GRAD_RUN_ID",
            "GRENDEL_GAUSSIAN_GRAD_IMPLEMENTATION_SHA256",
            "GRENDEL_GAUSSIAN_GRAD_LAUNCH_CONTRACT_SHA256",
        ):
            self.assertIn(required, text)
        self.assertIsNone(
            re.search(r"(?:^|\s)--no_heuristics_update(?:\s|$)", text, re.MULTILINE)
        )
        self.assertNotIn("--eval", text)
        self.assertNotIn("--llffhold", text)
        self.assertIsNone(re.search(r"(?:^|\s)--profile_", text, re.MULTILINE))

    def test_live_scan_and_remote_toctou_checks_are_literal(self) -> None:
        text = self.text
        for required in (
            '"$GPU_SCANNER" --json --gpu-list "$GPU_LIST"',
            "--expected-gpus 8 --samples 3 --sample-interval 2",
            'item.get("status") != "AVAILABLE" or safe != expected',
            "len(set(selected_uuids)) != 32",
            "listener_ports",
            "GPU UUID contract changed after live scan",
            "NVIDIA\\ H20",
            "memory_mib > 100 || util_percent > 5",
            "--query-compute-apps",
            "/sys/class/net/bond1/operstate",
            "runtime contract changed after local provenance capture",
            "expected 36000",
        ):
            self.assertIn(required, text)
        scan_finished = text.index('> "$SCAN_TMP"')
        scan_preserved = text.index('mv -- "$SCAN_TMP" "$SCAN_PATH"')
        requested_nodes_validated = text.index(
            '"$PYTHON_BIN" -P - "$SCAN_PATH" "${NODES[@]}"'
        )
        self.assertLess(scan_finished, scan_preserved)
        self.assertLess(scan_preserved, requested_nodes_validated)
        self.assertLess(
            text.index("trap - EXIT", scan_preserved), requested_nodes_validated
        )

    def test_contract_binds_actual_provenance_and_precedes_ssh_launch(self) -> None:
        text = self.text
        for required in (
            'LOAD_PLY_SHA256=$(sha256sum "$PLY_FILE"',
            "EXPECTED_LOAD_PLY_SHA256=f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e",
            'if [[ "$LOAD_PLY_SHA256" != "$EXPECTED_LOAD_PLY_SHA256" ]]',
            'GPU_SCAN_SHA256=$(sha256sum "$SCAN_PATH"',
            'GIT_DIFF_SHA256=$(git -C "$REPO" diff HEAD --binary | sha256sum',
            'GRADIENT_SNAPSHOT_SHA256=$(sha256sum "$GRADIENT_SNAPSHOT_PY"',
            'TRAIN_INTERNAL_SHA256=$(sha256sum "$TRAIN_INTERNAL_PY"',
            'RUNTIME_PROVENANCE_SHA256=$(sha256sum "$RUNTIME_PROVENANCE_PATH"',
            'LAUNCH_CONTRACT_SHA256=$(sha256sum "$CONTRACT_PATH"',
            '"runtime_provenance_sha256": runtime_provenance_sha256',
            '"load_ply_vertex_count": int(load_ply_vertex_count)',
	            '"source_train_camera_count": int(source_train_camera_count)',
	            '"raw_source_camera_count": int(raw_source_camera_count)',
	            '"images_entry_count": int(images_entry_count)',
            '"gpu_uuid_fingerprint_sha256": gpu_uuid_fingerprint_sha256',
            '"previous_arm_completion_sha256": previous_arm_completion_sha256',
            '"$PYTHON_BIN" "$PYTHON_PATH" "$PYTHON_SHA256"',
            'test "$(realpath -- "$PYTHON")" = "$EXPECTED_PYTHON_PATH"',
	            'EXPECTED_GRADIENT_SNAPSHOT_SHA256=${28}',
	            'EXPECTED_TRAIN_INTERNAL_SHA256=${29}',
	            'EXPECTED_LOAD_PLY_SHA256=${30}',
            'test "$(sha256sum "$PLY/point_cloud.ply"',
            "untracked runtime source is not bound by git diff HEAD",
            "rasterizer submodule has unbound tracked or untracked source changes",
        ):
            self.assertIn(required, text)
        self.assertLess(
            text.index('if [[ "$LOAD_PLY_SHA256" != "$EXPECTED_LOAD_PLY_SHA256" ]]'),
            text.index('CONTRACT_PATH="$OUT/launcher_logs/correctness_launch_contract.json"'),
        )
        self.assertLess(
            text.index('RUNTIME_PROVENANCE_SHA256=$(sha256sum'),
            text.index('CONTRACT_PATH="$OUT/launcher_logs/correctness_launch_contract.json"'),
        )
        self.assertLess(
            text.index('LAUNCH_CONTRACT_SHA256=$(sha256sum'),
            text.index("for node_rank in 0 1 2 3"),
        )

    def test_atomic_output_and_gpu_uuid_lease_lifecycle_is_literal(self) -> None:
        text = self.text
        for required in (
            'if ! mkdir -- "$OUT"; then',
            "failed to atomically reserve new output",
            "GPU_LEASE_ROOT=/jizhicfs/pkuhetu/luolongzan/.grendel_4n32_gpu_leases",
            'readarray -t SORTED_GPU_UUIDS',
            'if mkdir -- "$lease_path"; then',
            "GPU UUID is already leased by another correctness launcher",
            "trap cleanup_launcher_exit EXIT",
            "trap 'handle_launcher_signal 129' HUP",
            "trap 'handle_launcher_signal 130' INT",
            "trap 'handle_launcher_signal 143' TERM",
            'kill -TERM "$pid"',
            'wait "$pid"',
            'GPU_LEASE_OWNER_BASHPID=$BASHPID',
            "GPU_LEASE_CRITICAL=false",
            "CHILD_SPAWN_CRITICAL=false",
            "register_ssh_child",
            "read_direct_child_start_time",
            "pid_identity_states",
            "LEASE_RELEASE_SAFE",
            "current_shell_job_has_pid",
            '"${stat_fields[1]}" != "$GPU_LEASE_OWNER_BASHPID"',
            "/usr/bin/ssh -p 36000",
            "a stale lease may be removed only after verifying",
        ):
            self.assertIn(required, text)
        self.assertLess(
            text.index('if ! mkdir -- "$OUT"; then'),
            text.index('"$GPU_SCANNER" --json'),
        )
        self.assertLess(
            text.index("trap cleanup_launcher_exit EXIT"),
            text.index('if mkdir -- "$lease_path"; then'),
        )
        self.assertLess(
            text.index("trap cleanup_launcher_exit EXIT"),
            text.index("for node_rank in 0 1 2 3"),
        )
        self.assertIn(
            'pids=()\npid_start_times=()\npid_identity_states=()\nif [[ "$runtime_failed" == true ]]',
            text,
        )
        self.assertNotIn("forward_ssh_signal", text)
        self.assertNotIn("rm -rf", text)

    def test_direct_child_signal_waits_before_releasing_lease(self) -> None:
        start_marker = "# BEGIN CORRECTNESS_CHILD_LIFECYCLE\n"
        end_marker = "# END CORRECTNESS_CHILD_LIFECYCLE"
        lifecycle = self.text.split(start_marker, 1)[1].split(end_marker, 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            harness = root / "signal_harness.sh"
            fake_child = root / "fake_child.sh"
            event = root / "event"
            output = root / "output"
            fake_child.write_text(
                r'''#!/usr/bin/env bash
set -u
lease=$1
event=$2
on_term() {
  if [[ -d "$lease" ]]; then
    echo lease_held > "$event.child_term"
  else
    echo released_early > "$event.child_term"
  fi
  touch "$event.child_term_started"
  sleep 0.3
  exit 143
}
trap on_term TERM
echo $$ > "$event.child_pid"
touch "$event.child_started"
while true; do
  sleep 1
done
''',
                encoding="utf-8",
            )
            script = f'''#!/usr/bin/env bash
set -uo pipefail
OUT=$1
EVENT=$2
FAKE_CHILD=$3
mkdir -p "$OUT/launcher_logs" "$OUT/leases"
lease_path="$OUT/leases/GPU-fake"
mkdir -- "$lease_path"
GPU_LEASE_PATHS=("$lease_path")
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_start_times=()
pid_identity_states=()
LEASE_RELEASE_SAFE=true
DIRECT_JOB_SNAPSHOT="$OUT/launcher_logs/.direct_jobs.$BASHPID"
{lifecycle}
eval "$(declare -f read_direct_child_start_time | sed '1s/read_direct_child_start_time/read_direct_child_start_time_real/')"
identity_probe_calls=0
read_direct_child_start_time() {{
  identity_probe_calls=$((identity_probe_calls + 1))
  if [[ "$identity_probe_calls" -eq 1 ]]; then
    touch "$EVENT.identity_probe_failed_once"
    return 1
  fi
  read_direct_child_start_time_real "$@"
}}
trap cleanup_launcher_exit EXIT
trap 'handle_launcher_signal 129' HUP
trap 'handle_launcher_signal 130' INT
trap 'handle_launcher_signal 143' TERM
CHILD_SPAWN_CRITICAL=true
bash "$FAKE_CHILD" "$lease_path" "$EVENT" &
spawned_pid=$!
touch "$EVENT.unregistered"
sleep 0.5 || :
register_ssh_child 0 "$spawned_pid"
while true; do sleep 1; done
'''
            harness.write_text(script, encoding="utf-8")
            process = subprocess.Popen(
                ["bash", str(harness), str(output), str(event), str(fake_child)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            deadline = time.monotonic() + 5
            while not Path(f"{event}.unregistered").exists():
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(f"signal harness exited early: {stdout}\n{stderr}")
                if time.monotonic() >= deadline:
                    process.kill()
                    self.fail("signal harness did not enter the unregistered child window")
                time.sleep(0.01)
            os.kill(process.pid, signal.SIGHUP)
            term_deadline = time.monotonic() + 5
            while not Path(f"{event}.child_term_started").exists():
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(
                        f"signal harness exited before child cleanup: {stdout}\n{stderr}"
                    )
                if time.monotonic() >= term_deadline:
                    process.kill()
                    self.fail("direct child did not begin TERM cleanup")
                time.sleep(0.01)
            self.assertTrue((output / "leases" / "GPU-fake").is_dir())
            os.kill(process.pid, signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 129, f"{stdout}\n{stderr}")
            self.assertEqual(
                Path(f"{event}.child_term").read_text(encoding="utf-8").strip(),
                "lease_held",
            )
            self.assertFalse((output / "leases" / "GPU-fake").exists())
            self.assertEqual(
                (output / "launcher_logs" / "node_rank0.status")
                .read_text(encoding="ascii")
                .strip(),
                "143",
            )
            self.assertTrue(Path(f"{event}.identity_probe_failed_once").exists())
            child_pid = int(Path(f"{event}.child_pid").read_text(encoding="ascii"))
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_unknown_live_identity_retains_gpu_lease_without_signalling(self) -> None:
        lifecycle = self.text.split(
            "# BEGIN CORRECTNESS_CHILD_LIFECYCLE\n", 1
        )[1].split("# END CORRECTNESS_CHILD_LIFECYCLE", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            event = root / "unknown-event"
            fake_child = root / "unknown_child.sh"
            harness = root / "unknown_harness.sh"
            fake_child.write_text(
                r'''#!/usr/bin/env bash
set -u
event=$1
trap 'echo term > "$event.term"; exit 143' TERM
echo $$ > "$event.pid"
touch "$event.started"
sleep 0.5
''',
                encoding="utf-8",
            )
            harness.write_text(
                '''#!/usr/bin/env bash
set -uo pipefail
OUT=$1
EVENT=$2
FAKE_CHILD=$3
mkdir -p "$OUT/launcher_logs" "$OUT/leases/GPU-fake"
GPU_LEASE_PATHS=("$OUT/leases/GPU-fake")
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_start_times=()
pid_identity_states=()
LEASE_RELEASE_SAFE=true
DIRECT_JOB_SNAPSHOT="$OUT/launcher_logs/.direct_jobs.$BASHPID"
'''
                + lifecycle
                + r'''
current_shell_job_has_pid() { return 1; }
bash "$FAKE_CHILD" "$EVENT" &
pids[0]=$!
pid_start_times[0]=
pid_identity_states[0]=unknown
while [[ ! -f "$EVENT.started" ]]; do sleep 0.01; done
cleanup_launcher_exit
''',
                encoding="utf-8",
            )
            result = run_bash(harness, output, event, fake_child)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("retaining GPU UUID leases", result.stderr)
            self.assertTrue((output / "leases" / "GPU-fake").is_dir())
            self.assertFalse(Path(f"{event}.term").exists())
            self.assertFalse(
                (output / "launcher_logs" / "node_rank0.status").exists()
            )

    def test_finished_unwaited_child_is_reaped_without_waiting_for_deadline(self) -> None:
        start_marker = "# BEGIN CORRECTNESS_CHILD_LIFECYCLE\n"
        end_marker = "# END CORRECTNESS_CHILD_LIFECYCLE"
        lifecycle = self.text.split(start_marker, 1)[1].split(end_marker, 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            harness = root / "reap_harness.sh"
            harness.write_text(
                '''#!/usr/bin/env bash
set -uo pipefail
OUT=$1
mkdir -p "$OUT/launcher_logs"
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
'''
                + lifecycle
                + r'''
CHILD_SPAWN_CRITICAL=true
bash -c 'sleep 0.05; exit 37' &
spawned_pid=$!
register_ssh_child 0 "$spawned_pid"
sleep 0.15
if child_job_is_running \
    "$spawned_pid" "${pid_start_times[0]}" "${pid_identity_states[0]}"; then
  echo "completed job was incorrectly reported as running" >&2
  exit 90
fi
reap_finished_children
printf '%s %s %s\n' "$REAPED_ANY" "$REAPED_NONZERO" "$(registered_child_count)"
''',
                encoding="utf-8",
            )
            started = time.monotonic()
            result = run_bash(harness, output)
            elapsed = time.monotonic() - started
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "true true 0")
            self.assertEqual(
                (output / "launcher_logs" / "node_rank0.status")
                .read_text(encoding="ascii")
                .strip(),
                "37",
            )
            self.assertLess(elapsed, 2.0)

    def test_changed_start_time_is_never_signalled_as_the_registered_child(self) -> None:
        lifecycle = self.text.split(
            "# BEGIN CORRECTNESS_CHILD_LIFECYCLE\n", 1
        )[1].split("# END CORRECTNESS_CHILD_LIFECYCLE", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            event = root / "event"
            fake_child = root / "natural_exit_child.sh"
            harness = root / "identity_harness.sh"
            fake_child.write_text(
                r'''#!/usr/bin/env bash
set -u
event=$1
trap 'echo term > "$event.term"; exit 143' TERM
echo $$ > "$event.pid"
touch "$event.started"
sleep 0.3
exit 42
''',
                encoding="utf-8",
            )
            harness.write_text(
                '''#!/usr/bin/env bash
set -uo pipefail
OUT=$1
EVENT=$2
FAKE_CHILD=$3
mkdir -p "$OUT/launcher_logs"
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
'''
                + lifecycle
                + r'''
CHILD_SPAWN_CRITICAL=true
bash "$FAKE_CHILD" "$EVENT" &
spawned_pid=$!
register_ssh_child 0 "$spawned_pid"
pid_start_times[0]="${pid_start_times[0]}9"
if child_job_is_running \
    "$spawned_pid" "${pid_start_times[0]}" "${pid_identity_states[0]}"; then
  echo "forged starttime was accepted" >&2
  exit 90
fi
terminate_local_children
''',
                encoding="utf-8",
            )
            result = run_bash(harness, output, event, fake_child)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(Path(f"{event}.term").exists())
            self.assertEqual(
                (output / "launcher_logs" / "node_rank0.status")
                .read_text(encoding="ascii")
                .strip(),
                "42",
            )
            child_pid = int(Path(f"{event}.pid").read_text(encoding="ascii"))
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_fake_children_enforce_all_ready_and_first_failure_barriers(self) -> None:
        lifecycle = self.text.split(
            "# BEGIN CORRECTNESS_CHILD_LIFECYCLE\n", 1
        )[1].split("# END CORRECTNESS_CHILD_LIFECYCLE", 1)[0]
        parent_gate = self.text.split(
            "# BEGIN CORRECTNESS_ALL_READY_PARENT\n", 1
        )[1].split("# END CORRECTNESS_ALL_READY_PARENT", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_child = root / "fake_ready_child.sh"
            harness = root / "ready_harness.sh"
            fake_child.write_text(
                r'''#!/usr/bin/env bash
set -u
rank=$1
mode=$2
out=$3
contract_sha=$4
trap 'exit 143' TERM
if [[ "$mode" == preflight_failure && "$rank" -eq 2 ]]; then
  exit 23
fi
ready_path="$out/launcher_logs/node_rank${rank}.ready"
ready_tmp="$ready_path.tmp.$$"
printf '%s\n' "$contract_sha" > "$ready_tmp"
mv -- "$ready_tmp" "$ready_path"
while [[ ! -f "$out/launcher_logs/correctness_start_gate" ]]; do
  sleep 0.02
done
if [[ "$mode" == runtime_failure && "$rank" -eq 2 ]]; then
  exit 37
fi
if [[ "$mode" == runtime_failure ]]; then
  while true; do sleep 1; done
fi
exit 0
''',
                encoding="utf-8",
            )
            harness.write_text(
                '''#!/usr/bin/env bash
set -uo pipefail
OUT=$1
MODE=$2
FAKE_CHILD=$3
mkdir -p "$OUT/launcher_logs" "$OUT/leases/GPU-fake"
GPU_LEASE_PATHS=("$OUT/leases/GPU-fake")
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_start_times=()
pid_identity_states=()
LEASE_RELEASE_SAFE=true
DIRECT_JOB_SNAPSHOT="$OUT/launcher_logs/.direct_jobs.$BASHPID"
'''
                + lifecycle
                + r'''
trap cleanup_launcher_exit EXIT
trap 'handle_launcher_signal 129' HUP
trap 'handle_launcher_signal 130' INT
trap 'handle_launcher_signal 143' TERM
ROLE=FAKE
LAUNCH_CONTRACT_SHA256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
for node_rank in 0 1 2 3; do
  CHILD_SPAWN_CRITICAL=true
  bash "$FAKE_CHILD" "$node_rank" "$MODE" "$OUT" "$LAUNCH_CONTRACT_SHA256" &
  spawned_ssh_pid=$!
  register_ssh_child "$node_rank" "$spawned_ssh_pid"
done
'''
                + parent_gate
                + "\n",
                encoding="utf-8",
            )

            cases = (
                ("success", 0, True, 0),
                ("preflight_failure", 1, False, 23),
                ("runtime_failure", 1, True, 37),
            )
            for mode, expected_rc, expect_gate, expected_status in cases:
                with self.subTest(mode=mode):
                    output = root / mode
                    result = run_bash(harness, output, mode, fake_child)
                    self.assertEqual(result.returncode, expected_rc, result.stderr)
                    self.assertEqual(
                        (output / "launcher_logs" / "correctness_start_gate").exists(),
                        expect_gate,
                    )
                    statuses = [
                        int(
                            (output / "launcher_logs" / f"node_rank{rank}.status")
                            .read_text(encoding="ascii")
                            .strip()
                        )
                        for rank in range(4)
                    ]
                    if mode == "success":
                        self.assertEqual(statuses, [0, 0, 0, 0])
                    else:
                        self.assertIn(expected_status, statuses)
                    self.assertFalse((output / "leases" / "GPU-fake").exists())

    def test_all_ready_gate_and_runtime_fail_fast_are_literal(self) -> None:
        text = self.text
        for required in (
            'READY_PATH="$OUT/launcher_logs/node_rank${NODE_RANK}.ready"',
            'mv -- "$READY_TMP" "$READY_PATH"',
            'START_GATE_PATH="$OUT/launcher_logs/correctness_start_gate"',
            "timed out waiting for the parent correctness start gate",
            "timed out waiting for four persistent correctness SSH ready markers",
            "gate_deadline=$((SECONDS + 180))",
            "ready_deadline=$((SECONDS + 180))",
            'if [[ "$ready_count" -eq 4 && "$all_children_running" == true ]]',
            'mv -- "$START_GATE_TMP" "$START_GATE_PATH"',
            "released correctness all-ready start gate",
            'if [[ "$REAPED_NONZERO" == true ]]',
            "terminating remaining registered children",
            "# BEGIN REMOTE_TORCHRUN_SUPERVISOR",
            "trap 'handle_remote_signal 129' HUP",
            "terminate_remote_torchrun",
            "trap '' HUP INT TERM",
        ):
            self.assertIn(required, text)
        self.assertLess(
            text.index('mv -- "$READY_TMP" "$READY_PATH"'),
            text.index("# BEGIN REMOTE_TORCHRUN_SUPERVISOR"),
        )
        self.assertLess(
            text.index('if [[ "$ready_count" -eq 4'),
            text.index('mv -- "$START_GATE_TMP" "$START_GATE_PATH"'),
        )

    def test_implementation_fingerprint_uses_analyzer_canonical_payload(self) -> None:
        text = self.text
        for key in (
            "repo_head",
            "git_diff_sha256",
            "rasterizer_sha256",
            "gradient_snapshot_sha256",
            "train_internal_sha256",
            "implementation",
            "role_flags",
        ):
            self.assertIn(f'"{key}":', text)
        self.assertIn('sort_keys=True,\n    separators=(",", ":"),', text)
        self.assertIn('"combined_optimizations":true', text)
        self.assertIn('"fused_screen_exchange":true', text)
        self.assertIn('"compact_single_owner_route":true', text)

    def test_emitted_json_key_sets_match_current_analyzer_exactly(self) -> None:
        analyzer_tree = ast.parse(ANALYZER.read_text(encoding="utf-8"))

        def analyzer_expected_keys(function_name: str) -> set[str]:
            function = next(
                node
                for node in analyzer_tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == function_name
            )
            assignment = next(
                node
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "expected_keys"
                    for target in node.targets
                )
            )
            value = ast.literal_eval(assignment.value)
            self.assertIsInstance(value, set)
            return value

        emitted: dict[str, set[str]] = {}
        for fragment in re.findall(r"<<'PY'\n(.*?)\nPY", self.text, re.DOTALL):
            tree = ast.parse(fragment)
            named_dicts: dict[str, ast.Dict] = {}
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Dict)
                ):
                    named_dicts[node.targets[0].id] = node.value
            payload = named_dicts.get("payload")
            if payload is None:
                continue
            keys: set[str] = set()
            schema = None
            for key, value in zip(payload.keys, payload.values):
                if key is None:
                    if isinstance(value, ast.Name) and value.id in named_dicts:
                        keys.update(
                            ast.literal_eval(item)
                            for item in named_dicts[value.id].keys
                            if item is not None
                        )
                    continue
                literal_key = ast.literal_eval(key)
                keys.add(literal_key)
                if literal_key == "schema":
                    schema = ast.literal_eval(value)
            if schema is not None:
                emitted[schema] = keys

        self.assertEqual(
	            emitted["grendel.comm_bottleneck_4n32.correctness_launch.v2"],
            analyzer_expected_keys("load_launch_contract"),
        )
        self.assertEqual(
            emitted[
                "grendel.comm_bottleneck_4n32.correctness_runtime_provenance.v1"
            ],
            analyzer_expected_keys("validate_runtime_provenance"),
        )
        self.assertEqual(
            emitted["grendel.comm_bottleneck_4n32.correctness_completion.v1"],
            analyzer_expected_keys("load_completion_contract"),
        )

    def test_completion_is_emitted_only_after_exact_artifact_and_status_checks(self) -> None:
        text = self.text
        for required in (
            'text != "0\\n"',
            "expected_directories",
            "for rank in range(32)",
            "manifest_count != 128 or tensor_count != 128",
            '"schema": "grendel.comm_bottleneck_4n32.correctness_completion.v1"',
            '"node_statuses": statuses',
            '"snapshot_manifest_count": manifest_count',
            '"snapshot_tensor_count": tensor_count',
        ):
            self.assertIn(required, text)
        self.assertLess(
            text.index(
                'pids=()\npid_start_times=()\npid_identity_states=()\nif [[ "$runtime_failed" == true ]]'
            ),
            text.index("COMPLETION_PATH="),
        )


FAKE_LAUNCHER = r'''#!/usr/bin/env bash
set -euo pipefail
ROLE=$1
IMPLEMENTATION=$2
SEQUENCE_ID=$3
PORT=$4
OUT=$5
shift 5
NODES=("$@")
PREVIOUS=${GRENDEL_PREVIOUS_ARM_COMPLETION_SHA256:?}
printf '%s|%s|%s|%s|%s|%s|%s\n' \
  "$ROLE" "$IMPLEMENTATION" "$SEQUENCE_ID" "$PORT" "$OUT" "$PREVIOUS" \
  "${NODES[*]}" >> "${FAKE_LAUNCH_LOG:?}"
mkdir -p "$OUT/launcher_logs"
/jizhicfs/pkuhetu/luolongzan/grendel-venv/bin/python -P - \
  "$OUT" "$ROLE" "$SEQUENCE_ID" "$PREVIOUS" "${FAKE_BAD_ROLE:-}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

out_text, role, sequence_id, previous, bad_role = sys.argv[1:]
out = Path(out_text)
roles = ("B1", "C1", "C2", "B2")
index = roles.index(role)
started = f"2026-08-03T00:00:0{index}Z"
contract = {
    "sequence_id": sequence_id,
    "sequence_index": index,
    "arm_role": role,
    "run_id": f"run-{role.lower()}",
    "previous_arm_completion_sha256": previous,
    "started_at_utc": started,
}
contract_path = out / "launcher_logs" / "correctness_launch_contract.json"
contract_path.write_text(json.dumps(contract, sort_keys=True) + "\n", encoding="utf-8")
contract_sha256 = hashlib.sha256(contract_path.read_bytes()).hexdigest()
completion = {
    "schema": "grendel.comm_bottleneck_4n32.correctness_completion.v1",
    **contract,
    "launch_contract_sha256": contract_sha256,
    "completed_at_utc": f"2026-08-03T00:01:0{index}Z",
    "node_statuses": [0, 0, 0, 1] if role == bad_role else [0, 0, 0, 0],
    "world_size": 32,
    "snapshot_manifest_count": 128,
    "snapshot_tensor_count": 128,
}
completion_path = out / "launcher_logs" / "correctness_completion.json"
completion_path.write_text(json.dumps(completion, sort_keys=True) + "\n", encoding="utf-8")
PY
'''


class CorrectnessSequenceTests(unittest.TestCase):
    def make_fake_sequence(self, root: Path) -> tuple[Path, Path]:
        runner = root / SEQUENCE.name
        launcher = root / LAUNCHER.name
        shutil.copyfile(SEQUENCE, runner)
        launcher.write_text(FAKE_LAUNCHER, encoding="utf-8")
        log = root / "fake-launches.log"
        return runner, log

    def test_shell_syntax(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(SEQUENCE)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_sequence_tracks_and_waits_for_direct_arm_on_targeted_term(self) -> None:
        text = SEQUENCE.read_text(encoding="utf-8")
        for required in (
            "# BEGIN CORRECTNESS_SEQUENCE_CHILD_LIFECYCLE",
            "read_active_arm_start_time",
            '"${stat_fields[1]}" != "$SEQUENCE_OWNER_BASHPID"',
            "ARM_SPAWN_CRITICAL=true",
            "register_active_arm",
            "terminate_active_arm",
            "ACTIVE_ARM_IDENTITY_STATE",
            "current_shell_arm_job_has_pid",
            "trap '' HUP INT TERM",
            "trap 'handle_sequence_signal 143' TERM",
            'kill -TERM "$active_pid"',
            'wait "$active_pid"',
        ):
            self.assertIn(required, text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = root / SEQUENCE.name
            launcher = root / LAUNCHER.name
            event = root / "sequence-event"
            shutil.copyfile(SEQUENCE, runner)
            launcher.write_text(
                r'''#!/usr/bin/env bash
set -u
event=${FAKE_SEQUENCE_EVENT:?}
on_term() {
  echo term > "$event.term"
  touch "$event.term_started"
  sleep 0.3
  exit 143
}
trap on_term TERM
echo $$ > "$event.child_pid"
touch "$event.child_started"
while true; do sleep 1; done
''',
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update(
                {
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "FAKE_SEQUENCE_EVENT": str(event),
                }
            )
            process = subprocess.Popen(
                [
                    "bash",
                    str(runner),
                    "sage",
                    "sequence-signal",
                    "signal",
                    "31400",
                    *NODES,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            deadline = time.monotonic() + 5
            while not Path(f"{event}.child_started").exists():
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(f"sequence exited before fake arm started: {stdout}\n{stderr}")
                if time.monotonic() >= deadline:
                    process.kill()
                    self.fail("sequence did not start the fake direct arm")
                time.sleep(0.01)
            process.terminate()
            term_deadline = time.monotonic() + 5
            while not Path(f"{event}.term_started").exists():
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                    self.fail(f"sequence exited before arm cleanup: {stdout}\n{stderr}")
                if time.monotonic() >= term_deadline:
                    child_pid = int(
                        Path(f"{event}.child_pid").read_text(encoding="ascii").strip()
                    )
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.kill()
                    stdout, stderr = process.communicate(timeout=5)
                    self.fail(
                        "fake arm did not begin TERM cleanup:\n"
                        f"stdout={stdout}\nstderr={stderr}"
                    )
                time.sleep(0.01)
            os.kill(process.pid, signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 143, f"{stdout}\n{stderr}")
            self.assertEqual(
                Path(f"{event}.term").read_text(encoding="ascii").strip(), "term"
            )
            child_pid = int(
                Path(f"{event}.child_pid").read_text(encoding="ascii").strip()
            )
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_strict_order_fixed_candidate_ports_and_hash_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, log = self.make_fake_sequence(root)
            result = run_bash(
                runner,
                "sage",
                "sequence-fixed",
                "sandwich",
                31000,
                *NODES,
                env_overrides={"FAKE_LAUNCH_LOG": str(log)},
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [line.split("|") for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row[0] for row in rows], ["B1", "C1", "C2", "B2"])
            self.assertEqual([row[1] for row in rows], ["combined", "sage", "sage", "combined"])
            self.assertEqual([int(row[3]) for row in rows], [31000, 31001, 31002, 31003])
            self.assertEqual(rows[0][5], ZERO_SHA256)
            for previous_index in range(3):
                completion = (
                    root
                    / f"sandwich_{('B1', 'C1', 'C2', 'B2')[previous_index]}"
                    / "launcher_logs"
                    / "correctness_completion.json"
                )
                expected = hashlib.sha256(completion.read_bytes()).hexdigest()
                self.assertEqual(rows[previous_index + 1][5], expected)
            self.assertIn("correctness sequence complete", result.stdout)

    def test_bad_completion_stops_before_later_arms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, log = self.make_fake_sequence(root)
            result = run_bash(
                runner,
                "fused",
                "sequence-bad-completion",
                "badcompletion",
                31100,
                *NODES,
                env_overrides={
                    "FAKE_LAUNCH_LOG": str(log),
                    "FAKE_BAD_ROLE": "C1",
                },
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("node statuses", result.stderr)
            roles = [line.split("|", 1)[0] for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(roles, ["B1", "C1"])
            self.assertFalse((root / "badcompletion_C2").exists())

    def test_partial_target_refuses_entire_sequence_before_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, log = self.make_fake_sequence(root)
            (root / "partial_C2").mkdir()
            result = run_bash(
                runner,
                "route",
                "sequence-partial",
                "partial",
                31200,
                *NODES,
                env_overrides={"FAKE_LAUNCH_LOG": str(log)},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("target already exists", result.stderr)
            self.assertFalse(log.exists())
            self.assertFalse((root / "partial_B1").exists())

    def test_invalid_candidate_and_port_range_fail_before_launcher(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner, log = self.make_fake_sequence(root)
            result = run_bash(
                runner,
                "combined",
                "sequence-invalid",
                "invalidcandidate",
                31300,
                *NODES,
                env_overrides={"FAKE_LAUNCH_LOG": str(log)},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid correctness candidate", result.stderr)

            result = run_bash(
                runner,
                "sage",
                "sequence-invalid-port",
                "invalidport",
                65533,
                *NODES,
                env_overrides={"FAKE_LAUNCH_LOG": str(log)},
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("invalid rendezvous port range", result.stderr)
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main()
