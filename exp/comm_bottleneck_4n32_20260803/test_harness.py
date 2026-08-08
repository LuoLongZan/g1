#!/usr/bin/env python3
"""CPU-only fail-closed contract tests for the frozen 4n32 profile harness."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
ANALYZER = HERE / "analyze_profiles.py"
LAUNCHER = HERE / "launch_profile_arm.sh"
SEQUENCE = HERE / "run_profile_sequence.sh"
WORLD_SIZE = 32
BATCHES = 40
NODES = ("node-a", "node-b", "node-c", "node-d")
SCENE_ID = "h3dgs_campus_30k"
SOURCE = (
    "/jizhicfs/pkuhetu/luolongzan/data/h3dgs/campus/campus/"
    "camera_calibration/aligned"
)
IMAGES = "/jizhicfs/pkuhetu/luolongzan/campus_flat_images"
PLY = (
    "/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/h3dgs/"
    "campus_30k/point_cloud/iteration_30000"
)
CURRENT_REPO = "/jizhicfs/pkuhetu/luolongzan/Grendel-GS"
ORIGINAL_REPO = "/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801"
ORIGINAL_HEAD = "8802c2e4878f559dd630e95bc8cb564a064238a9"
CURRENT_RASTERIZER = "163bc1689719e45f31b9aebe243ed82a04ea3add51da54de1ece7e0ff9ea5212"
ORIGINAL_RASTERIZER = "5d191e657c52106115ecb7f81c1e0e262a5c8d98beff8767253b93f7b09fa166"
ORIGINAL_CODE_IDENTITY = {
    "repo_tracked_status_count": "3",
    "repo_tracked_status_sha256": "099a012f4c7edb73b5faaf479e9cc6183dcb8410e6983b7d1a719eefe48d5ad2",
    "repo_tracked_diff_sha256": "79da87c8a0175a9d375cea23d3dfd9397bd7c47810f140689f814d25d57473d3",
    "arguments_sha256": "276efecb38807cecda0d1a3b23820f8eac1ee208fe1849937ecfbf2cc1ec0785",
    "phase_profiler_sha256": "d88df2bbe52b1aa1ef7d474616642e48fa2236f244e109bdc273f8ed4a342319",
    "general_utils_sha256": "834b0ba18d3f5d1b7932af2ab91ffa63e01c55183092fab8ead7368e55323943",
    "train_internal_sha256": "cc5cbb5cfbdfaa3bf7b554a172b057bbeb40cde01d3be3b9d577739fe02cbc18",
    "renderer_python_sha256": "6314fefefc30d827ef5e9ed3d7b1aa9f6bf0538d54c8c7fb86ba10f55a8b5d2a",
    "workload_division_sha256": "bf42ed0ee2c5a482b041422a8d7a58965d447cdc516237d2653c08037935a995",
    "fused_exchange_sha256": "MISSING",
    "gradient_snapshot_sha256": "MISSING",
    "scene_init_sha256": "6221dbde4f5d9ad324b78d15ba9eed8a31ca3f572693c60818eb954e58bd3964",
    "gaussian_model_sha256": "973b030a9cf43f2832d34660252157be5b6b120bb4b704bc2538d4a51238ad04",
    "rasterizer_submodule_head": "053e6a5906c5344493d52c22fe1d0008c76f5a41",
}
PHASES = (
    "sample_cameras",
    "prepare_strategies",
    "load_cameras",
    "fwd_preprocess",
    "fwd_a2a",
    "fwd_render",
    "loss",
    "backward",
    "finish_strategy",
    "sync_loss_log",
    "densification",
    "optimizer_step",
    "evaluation",
)
CORE_NESTED = (
    "fwd_a2a_local2j",
    "fwd_a2a_sizes",
    "fwd_a2a_pack",
    "fwd_a2a_collective",
    "fwd_a2a_unpack",
    "bwd_a2a_collective",
)
FINISH_NESTED = (
    "finish_feedback_prepare",
    "finish_stats_allgather",
    "finish_stats_tensorize",
    "finish_stats_collective",
    "finish_stats_d2h",
    "finish_history_store",
)
TRANSPORT_SCHEMA = {
    "version": 1,
    "scope": "logical_screen_exchange_payload",
    "forward_columns": 11,
    "backward_columns": 9,
    "dtype_bytes": 4,
    "forward_bytes_per_row": 44,
    "backward_bytes_per_row": 36,
    "excludes": [
        "size_exchange_metadata",
        "nccl_protocol_overhead",
        "physical_nic_traffic",
    ],
}
TRANSPORT_TIERS = ("self", "intra_node", "inter_node", "total")
FUSED_TRANSPORT_ROLES = {"fused", "sage", "sage_imbalance", "sage_kernels"}


def shell_block(path: Path, begin: str, end: str) -> str:
    source = path.read_text(encoding="utf-8")
    try:
        return source.split(begin, 1)[1].split(end, 1)[0]
    except IndexError as error:
        raise AssertionError(f"missing shell test block {begin} ... {end}") from error


def wait_for_path(path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out waiting for {path}")


def role_flags(role: str) -> dict[str, str]:
    return {
        "combined_optimizations": "false" if role == "original" else "true",
        "fused_screen_exchange": (
            "true" if role in {"fused", "sage", "sage_imbalance", "sage_kernels"} else "false"
        ),
        "compact_single_owner_route": (
            "true" if role in {"route", "sage", "sage_imbalance", "sage_kernels"} else "false"
        ),
        "profile_imbalance": (
            "true" if role in {"combined_imbalance", "sage_imbalance"} else "false"
        ),
        "profile_kernels": "5" if role in {"combined_kernels", "sage_kernels"} else "0",
    }


def selected_gpu_rows() -> list[str]:
    return [f"{host}:{index}:GPU-{host}-{index}" for host in NODES for index in range(8)]


def complete_contract(role: str, arm: Path, master_port: int = 30728) -> dict[str, str]:
    rows = selected_gpu_rows()
    serialized = "|".join(rows)
    original = role == "original"
    sha = "a" * 64
    runtime = '{"python":"fixture","torch":"fixture","torch_cuda":"fixture"}'
    contract = {
        "role": role,
        "repo": ORIGINAL_REPO if original else CURRENT_REPO,
        "repo_head": ORIGINAL_HEAD if original else "0" * 40,
        "repo_tracked_status_count": "0",
        "repo_tracked_status_sha256": sha,
        "repo_tracked_diff_sha256": sha,
        "runtime_untracked_count": "0",
        "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
        "arguments_sha256": sha,
        "phase_profiler_sha256": sha,
        "general_utils_sha256": sha,
        "train_internal_sha256": sha,
        "renderer_python_sha256": sha,
        "workload_division_sha256": sha,
        "fused_exchange_sha256": "MISSING" if original else sha,
        "gradient_snapshot_sha256": "MISSING" if original else sha,
        "scene_init_sha256": sha,
        "gaussian_model_sha256": sha,
        "rasterizer_sha256": ORIGINAL_RASTERIZER if original else CURRENT_RASTERIZER,
        "rasterizer_submodule_head": "1" * 40 if original else "2" * 40,
        "rasterizer_tracked_status_count": "0",
        "rasterizer_untracked_source_count": "0",
        "hostname_override_sha256": sha,
        "python_sha256": sha,
        "torchrun_sha256": sha,
        "runtime": runtime,
        "runtime_sha256": hashlib.sha256(runtime.encode("utf-8")).hexdigest(),
        "ssh_port": "36000",
        "master_addr": NODES[0],
        "master_port": str(master_port),
        "nodes": " ".join(NODES),
        "nnodes": "4",
        "nproc_per_node": "8",
        "world_size": "32",
        "gpu_list_sha256": "b" * 64,
        "gpu_scan_sha256": "d" * 64,
        "gpu_scanner_sha256": "e" * 64,
        "gpu_scanner_expected_gpus": "8",
        "gpu_scanner_samples": "3",
        "gpu_scanner_sample_interval": "2",
        "gpu_scan_generated_at": "2026-08-03T00:00:00+00:00",
        "gpu_uuid_fingerprint": hashlib.sha256(serialized.encode("ascii")).hexdigest(),
        "selected_gpu_uuids": serialized,
	        "gpu_scan": str((arm / "launcher_logs" / "gpu_scan.json").resolve()),
	        "scene_id": SCENE_ID,
	        "source": SOURCE,
	        "source_images_bin_sha256": "e19990bffd334fa7924a4fab4323d3a4fb013a130cdc026836245bb82f1e90a2",
	        "source_cameras_bin_sha256": "c76cf7d3f40cd5598016980144fbe3ad3066cb9d6c9b83a11303fc7515b2a229",
	        "raw_source_camera_count": "22042",
	        "images": IMAGES,
	        "images_entry_count": "22042",
	        "images_symlink_manifest_sha256": "ee6b2e5b955b24161e605711fdb92c0c3d526d13851fff2642c2ed320ce85f4a",
	        "load_ply_path": PLY,
	        "load_ply_sha256": "f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e",
	        "load_ply_vertex_count": "4826131",
        "iterations": "2048",
        "bsz": "32",
	        "num_train_cameras": "64",
	        "num_test_cameras": "0",
	        "eval": "false",
        "profile_warmup_batches": "20",
        "profile_max_batches": "40",
        "normal_dynamic_default": "true",
        "no_heuristics_update": "false",
    }
    contract.update(role_flags(role))
    if original:
        contract.update(ORIGINAL_CODE_IDENTITY)
    return contract


def summary(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "mean_ms": sum(values) / len(values),
        "median_ms": ordered[len(ordered) // 2],
        "p90_ms": ordered[int(0.9 * len(ordered))],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "n": len(values),
    }


def transport_tiers(values: list[int], rank: int, *, nonzero: bool = False) -> dict[str, int]:
    result = {key: 0 for key in TRANSPORT_TIERS}
    rank_node = rank // 8
    for peer, raw_value in enumerate(values):
        value = int(raw_value > 0) if nonzero else raw_value
        if peer == rank:
            tier = "self"
        elif peer // 8 == rank_node:
            tier = "intra_node"
        else:
            tier = "inter_node"
        result[tier] += value
        result["total"] += value
    return result


def logical_bytes(rows: dict[str, int], bytes_per_row: int) -> dict[str, int]:
    return {key: value * bytes_per_row for key, value in rows.items()}


def make_transport_sample(
    *,
    rank: int,
    batch_slot: int,
    role: str,
    send_rows_by_peer: list[int],
    recv_rows_by_peer: list[int],
) -> dict[str, object]:
    batch_index = 20 + batch_slot
    mode = "fused" if role in FUSED_TRANSPORT_ROLES else "default"
    forward_send = transport_tiers(send_rows_by_peer, rank)
    forward_recv = transport_tiers(recv_rows_by_peer, rank)
    backward_send = dict(forward_recv)
    backward_recv = dict(forward_send)
    return {
        "status": "ok",
        "batch_index": batch_index,
        "iteration": 1 + batch_index * 32,
        "mode": mode,
        "world_size": WORLD_SIZE,
        "ranks_per_node": 8,
        "num_cameras": 32,
        "send_rows_by_peer": list(send_rows_by_peer),
        "recv_rows_by_peer": list(recv_rows_by_peer),
        "forward_send_rows": forward_send,
        "forward_recv_rows": forward_recv,
        "backward_send_rows": backward_send,
        "backward_recv_rows": backward_recv,
        "forward_send_logical_payload_bytes": logical_bytes(forward_send, 44),
        "forward_recv_logical_payload_bytes": logical_bytes(forward_recv, 44),
        "backward_send_logical_payload_bytes": logical_bytes(backward_send, 36),
        "backward_recv_logical_payload_bytes": logical_bytes(backward_recv, 36),
        "nonzero_send_peers": transport_tiers(send_rows_by_peer, rank, nonzero=True),
        "nonzero_recv_peers": transport_tiers(recv_rows_by_peer, rank, nonzero=True),
        "collective_entries": {
            "size_all_gather": 1,
            "forward_payload_all_to_all": 1 if mode == "fused" else 2,
            "backward_payload_all_to_all": 1,
        },
    }


def transport_edge_matrices(pattern: str) -> list[list[list[int]]]:
    result = []
    for batch in range(BATCHES):
        edges = [[0 for _ in range(WORLD_SIZE)] for _ in range(WORLD_SIZE)]
        if pattern == "all_self":
            for rank in range(WORLD_SIZE):
                edges[rank][rank] = 10 + rank + batch
        elif pattern == "known_inter":
            for rank in range(WORLD_SIZE):
                edges[rank][rank] = 5 + batch
                edges[rank][(rank + 8) % WORLD_SIZE] = rank + 1 + batch
        else:
            raise ValueError(f"unknown transport fixture pattern: {pattern}")
        result.append(edges)
    return result


def rewrite_profile(arm: Path, rank: int, mutate) -> None:
    path = arm / f"phase_profile_ws=32_rk={rank}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutate(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def write_arm(
    root: Path,
    role: str,
    *,
    contract_overrides: dict[str, str] | None = None,
    failed_rank: int | None = None,
    phase_nan: bool = False,
    extreme_correlation: bool = False,
    drop_phase: str | None = None,
    extra_phase: str | None = None,
    drop_nested: str | None = None,
    scan_status: str = "AVAILABLE",
    fractional_rank: bool = False,
    boolean_timing: bool = False,
    transport_pattern: str = "all_self",
) -> Path:
    arm = root / role
    logs = arm / "launcher_logs"
    logs.mkdir(parents=True)
    contract = complete_contract(role, arm)
    overrides = contract_overrides or {}
    contract.update(overrides)
    scan = {
        "schema": "codex.find_available_gpus.v1",
        "generated_at": contract["gpu_scan_generated_at"],
        "gpu_list_sha256": contract["gpu_list_sha256"],
        "thresholds": {
            "ports": [int(contract["master_port"])],
            "samples": 3,
            "sample_interval_seconds": 2,
        },
        "results": [
            {
                "host": host,
                "status": scan_status,
                "safe_gpu_indices": list(range(8)) if scan_status == "AVAILABLE" else [],
                "listener_ports": [],
                "gpus": [
                    {"index": index, "uuid": f"GPU-{host}-{index}"}
                    for index in range(8)
                ],
            }
            for host in NODES
        ],
    }
    scan_text = json.dumps(scan)
    (logs / "gpu_scan.json").write_text(scan_text, encoding="utf-8")
    if "gpu_scan_sha256" not in overrides:
        contract["gpu_scan_sha256"] = hashlib.sha256(scan_text.encode("utf-8")).hexdigest()
    contract_path = logs / "launch_contract.txt"
    contract_path.write_text(
        "".join(f"{key}={value}\n" for key, value in contract.items()),
        encoding="utf-8",
    )
    for rank in range(4):
        (logs / f"node_rank{rank}.status").write_text(
            "1\n" if rank == failed_rank else "0\n", encoding="utf-8"
        )
    completion = {
        "schema": "grendel.comm_bottleneck_4n32.profile_completion.v1",
        "role": role,
        "launch_contract_sha256": hashlib.sha256(contract_path.read_bytes()).hexdigest(),
        "gpu_scan_sha256": contract["gpu_scan_sha256"],
        "repo_head": contract["repo_head"],
        "repo_tracked_diff_sha256": contract["repo_tracked_diff_sha256"],
        "runtime_sha256": contract["runtime_sha256"],
        "node_statuses": [0, 0, 0, 0],
    }
    (logs / "profile_completion.json").write_text(
        json.dumps(completion), encoding="utf-8"
    )

    nested_keys = list(CORE_NESTED)
    if role != "original":
        nested_keys.extend(FINISH_NESTED)
    if role.endswith("_imbalance"):
        nested_keys.extend(("fwd_a2a_wait", "bwd_a2a_wait"))
    nested_keys = [key for key in nested_keys if key != drop_nested]
    phase_keys = [key for key in PHASES if key != drop_phase]
    if extra_phase is not None:
        phase_keys.append(extra_phase)
    edge_matrices = (
        None if role == "original" else transport_edge_matrices(transport_pattern)
    )
    for rank in range(WORLD_SIZE):
        steps = [10.0 + 0.1 * batch + 0.01 * rank for batch in range(BATCHES)]
        phase_summaries = {}
        per_batch_phases = {}
        for key in phase_keys:
            value = 1.0 + 0.01 * rank
            if extreme_correlation and key == "fwd_render":
                value = 1e154 if rank % 2 == 0 else 2e154
            per_batch_phases[key] = [value] * BATCHES
            phase_summaries[key] = summary(per_batch_phases[key])
        if phase_nan:
            phase_summaries["fwd_render"]["mean_ms"] = float("nan")
        if boolean_timing and rank == 0:
            phase_summaries["fwd_render"]["mean_ms"] = True
        nested_summaries = {}
        per_batch_nested = {}
        for key in nested_keys:
            value = 0.25 + 0.001 * rank
            if key == "finish_stats_allgather":
                value = 1.0 + 0.003 * rank
            elif key in {
                "finish_stats_tensorize",
                "finish_stats_collective",
                "finish_stats_d2h",
            }:
                value = 0.2 + 0.001 * rank
            elif extreme_correlation and key == "bwd_a2a_collective":
                value = 2e154 if rank % 2 == 0 else 1e154
            per_batch_nested[key] = [value] * BATCHES
            nested_summaries[key] = summary(per_batch_nested[key])
        phase_sum = sum(value["mean_ms"] for value in phase_summaries.values())
        step_summary = summary(steps)
        comm_mean = 1.0 + 0.01 * rank
        profile = {
            "rank": 0.9 if fractional_rank and rank == 0 else rank,
            "world_size": WORLD_SIZE,
            "n_batches_recorded": BATCHES,
            "warmup_batches": 20,
            "drop_first": 0,
            "per_batch_step_ms": steps,
            "step": step_summary,
            "step_wall": summary([value + 0.1 for value in steps]),
            "phases": phase_summaries,
            "nested": nested_summaries,
            "phase_sum_mean_ms": phase_sum,
            "comm_mean_ms": comm_mean,
            "residual_mean_ms": step_summary["mean_ms"] - phase_sum,
            "comm_fraction_of_step": comm_mean / step_summary["mean_ms"],
        }
        if edge_matrices is not None:
            profile.update(
                {
                    "recorded_batch_indices": list(range(20, 20 + BATCHES)),
                    "transport_schema": TRANSPORT_SCHEMA,
                    "per_batch_phase_ms": {
                        **per_batch_phases,
                        **per_batch_nested,
                    },
                    "per_batch_transport": [
                        make_transport_sample(
                            rank=rank,
                            batch_slot=batch,
                            role=role,
                            send_rows_by_peer=edge_matrices[batch][rank],
                            recv_rows_by_peer=[
                                edge_matrices[batch][source][rank]
                                for source in range(WORLD_SIZE)
                            ],
                        )
                        for batch in range(BATCHES)
                    ],
                }
            )
        (arm / f"phase_profile_ws=32_rk={rank}.json").write_text(
            json.dumps(profile), encoding="utf-8"
        )
    return arm


def run_analyzer(*args: object) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(ANALYZER), *(str(arg) for arg in args)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        check=False,
    )


class AnalyzerContractTests(unittest.TestCase):
    def test_exact_4n32_contract_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined")
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["claim_eligible"])
        self.assertFalse(payload["arms"]["combined"]["claim_eligible"])
        self.assertIn("single_profile_arm_no_repeat", payload["claim_blockers"])
        self.assertEqual(payload["contract"]["world_size"], 32)
        self.assertEqual(payload["contract"]["nnodes"], 4)
        self.assertEqual(payload["arms"]["combined"]["critical_step"]["n"], 40)
        self.assertEqual(
            payload["arms"]["combined"]["phase_bottleneck_ranking"][0]["phase"],
            "backward",
        )
        self.assertIsNotNone(payload["arms"]["combined"]["finish_control_plane"])
        transport = payload["arms"]["combined"]["transport"]
        self.assertTrue(transport["available"])
        self.assertTrue(payload["arms"]["combined"]["all_self_every_rank_step"])
        self.assertIn("not_wire_or_nic_bytes", transport["payload_semantics"])
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["match_fraction"], 1.0
        )
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["maximizer_tie_size"][
                "mean"
            ],
            32.0,
        )
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["unique_max_batches"], 0
        )
        self.assertIsNone(
            transport["critical_rank_inter_byte_max_match"]["unique_match_fraction"]
        )

    def test_patched_historical_algorithm_denominator_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = write_arm(root, "original")
            combined = write_arm(root, "combined")
            result = run_analyzer(
                "--arm", f"original={original}",
                "--arm", f"combined={combined}",
                "--baseline", "original",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        comparison = payload["comparisons_to_baseline"]["combined"]
        self.assertEqual(comparison["denominator_role"], "original")
        self.assertEqual(comparison["comparison_scope"], "patched_historical_algorithm_total")
        self.assertFalse(comparison["claim_eligible"])
        self.assertIn("single_profile_arm_no_repeat", comparison["claim_blockers"])
        self.assertEqual(
            payload["contract"]["historical_original_parent_head"],
            "6e50e9a7a542c97520f1b2d35d66b4f7f31d5339",
        )
        self.assertEqual(
            payload["contract"]["original_profile_patch_boundary"][
                "tracked_worktree_patch_files"
            ],
            ["arguments/__init__.py", "scene/__init__.py", "scene/gaussian_model.py"],
        )
        self.assertIn("three_x_target", comparison)
        self.assertFalse(comparison["three_x_target"]["meets_three_x"])
        self.assertFalse(payload["arms"]["original"]["transport"]["available"])
        self.assertIsNone(payload["arms"]["original"]["all_self_every_rank_step"])

    def test_known_inter_transport_correlates_with_critical_rank(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", transport_pattern="known_inter")
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertEqual(result.returncode, 0, result.stderr)
        arm_summary = json.loads(result.stdout)["arms"]["combined"]
        transport = arm_summary["transport"]
        self.assertEqual(arm_summary["critical_rank_histogram"], {"31": 40})
        self.assertFalse(transport["all_self_every_rank_step"])
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["matched_batches"], 40
        )
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["unique_max_batches"], 40
        )
        self.assertEqual(
            transport["critical_rank_inter_byte_max_match"]["unique_match_fraction"],
            1.0,
        )
        self.assertGreater(
            transport["critical_rank_tier_stats"]
            ["bidirectional_endpoint_logical_payload_bytes"]["inter_node"]["mean"],
            0.0,
        )
        self.assertIsNotNone(
            transport["rank_step_pearson_vs_logical_payload_bytes"]["inter_node"]
        )
        self.assertEqual(
            transport["within_batch_pearson_vs_logical_payload_bytes"]["inter_node"][
                "n"
            ],
            40,
        )
        self.assertGreater(
            transport["critical_to_noncritical_logical_payload_byte_ratios"]
            ["inter_node"]["critical_to_noncritical_mean_ratio"],
            1.0,
        )

    def test_transport_tamper_matrix_is_rejected(self) -> None:
        def schema_tamper(profile: dict[str, object]) -> None:
            profile["transport_schema"]["forward_bytes_per_row"] = 45

        def recorded_alignment_tamper(profile: dict[str, object]) -> None:
            profile["recorded_batch_indices"][0] = 19

        def phase_alignment_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_phase_ms"]["fwd_a2a"].pop()

        def phase_content_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_phase_ms"]["fwd_a2a"][0] += 0.5

        def topology_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_transport"][0]["ranks_per_node"] = 16

        def call_count_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_transport"][0]["collective_entries"][
                "forward_payload_all_to_all"
            ] = 1

        def byte_tamper(profile: dict[str, object]) -> None:
            values = profile["per_batch_transport"][0][
                "forward_send_logical_payload_bytes"
            ]
            values["self"] += 1
            values["total"] += 1

        def status_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_transport"][0]["status"] = "invalid"

        def mode_tamper(profile: dict[str, object]) -> None:
            profile["per_batch_transport"][0]["mode"] = "fused"

        cases = (
            ("schema", schema_tamper, "transport schema mismatch"),
            ("recorded_alignment", recorded_alignment_tamper, "recorded batch alignment"),
            ("phase_alignment", phase_alignment_tamper, "per-batch phase alignment"),
            ("phase_content", phase_content_tamper, "raw timing summary mismatch"),
            ("topology", topology_tamper, "transport topology mismatch"),
            ("call_count", call_count_tamper, "collective entry mismatch"),
            ("bytes", byte_tamper, "logical payload byte formula mismatch"),
            ("status", status_tamper, "status is not ok"),
            ("mode", mode_tamper, "transport mode mismatch"),
        )
        for label, mutate, expected_error in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                arm = write_arm(Path(tmp), "combined")
                rewrite_profile(arm, 0, mutate)
                result = run_analyzer(
                    "--arm", f"combined={arm}", "--baseline", "combined"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected_error, result.stderr)

    def test_transport_edge_conservation_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined")

            def mutate(profile: dict[str, object]) -> None:
                old_sample = profile["per_batch_transport"][0]
                send_rows = list(old_sample["send_rows_by_peer"])
                send_rows[8] += 1
                profile["per_batch_transport"][0] = make_transport_sample(
                    rank=0,
                    batch_slot=0,
                    role="combined",
                    send_rows_by_peer=send_rows,
                    recv_rows_by_peer=list(old_sample["recv_rows_by_peer"]),
                )

            rewrite_profile(arm, 0, mutate)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("edge conservation mismatch", result.stderr)

    def test_2x16_masquerading_as_ws32_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(
                Path(tmp),
                "combined",
                contract_overrides={"nnodes": "2", "nproc_per_node": "16"},
            )
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen experiment contract", result.stderr)
        self.assertIn("topology", result.stderr)

    def test_role_masquerade_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined")
            result = run_analyzer("--arm", f"original={arm}", "--baseline", "original")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("contract_role", result.stderr)

    def test_historical_original_dirty_identity_is_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(
                Path(tmp),
                "original",
                contract_overrides={
                    "repo_tracked_status_count": "999",
                    "repo_tracked_status_sha256": "e" * 64,
                    "repo_tracked_diff_sha256": "e" * 64,
                    "train_internal_sha256": "e" * 64,
                },
            )
            result = run_analyzer("--arm", f"original={arm}", "--baseline", "original")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("repo_tracked_status_count", result.stderr)
        self.assertIn("repo_tracked_diff_sha256", result.stderr)

    def test_extreme_finite_rank_metrics_do_not_emit_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", extreme_correlation=True)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("NaN", result.stdout)
        correlation = json.loads(result.stdout)["arms"]["combined"]["rank_correlations"]
        self.assertAlmostEqual(
            correlation["fwd_render_vs_bwd_a2a_collective"], -1.0, places=12
        )

    def test_failed_node_status_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", failed_rank=3)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed node statuses", result.stderr)

    def test_non_available_scan_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", scan_status="BUSY")
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-AVAILABLE host", result.stderr)

    def test_cross_arm_contract_conflict_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_arm(root, "combined")
            candidate = write_arm(
                root, "sage", contract_overrides={"source": "/different/source"}
            )
            result = run_analyzer(
                "--arm", f"combined={baseline}",
                "--arm", f"sage={candidate}",
                "--baseline", "combined",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incompatible experiment contracts", result.stderr)
        self.assertIn('"source"', result.stderr)

    def test_non_finite_phase_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", phase_nan=True)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("non-finite value", result.stderr)
        self.assertIn("fwd_render", result.stderr)

    def test_fractional_rank_is_not_coerced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", fractional_rank=True)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("strict JSON integer", result.stderr)

    def test_boolean_timing_is_not_coerced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", boolean_timing=True)
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("strict JSON number", result.stderr)

    def test_cross_arm_phase_schema_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_arm(root, "combined")
            candidate = write_arm(root, "sage", drop_phase="loss")
            result = run_analyzer(
                "--arm", f"combined={baseline}",
                "--arm", f"sage={candidate}",
                "--baseline", "combined",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incompatible phase schemas", result.stderr)

    def test_common_bogus_phase_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined", extra_phase="bogus_phase")
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid exact phase schema", result.stderr)
        self.assertIn("bogus_phase", result.stderr)

    def test_current_family_code_drift_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_arm(root, "combined")
            candidate = write_arm(
                root, "sage", contract_overrides={"train_internal_sha256": "e" * 64}
            )
            result = run_analyzer(
                "--arm", f"combined={baseline}",
                "--arm", f"sage={candidate}",
                "--baseline", "combined",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("changed code identity", result.stderr)
        self.assertIn("train_internal_sha256", result.stderr)

    def test_missing_contract_field_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined")
            contract_path = arm / "launcher_logs" / "launch_contract.txt"
            contract_path.write_text(
                "".join(
                    line
                    for line in contract_path.read_text(encoding="utf-8").splitlines(True)
                    if not line.startswith("load_ply_sha256=")
                ),
                encoding="utf-8",
            )
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incomplete experiment contracts", result.stderr)
        self.assertIn("load_ply_sha256", result.stderr)

    def test_existing_analysis_output_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = write_arm(root, "combined")
            output = root / "analysis.json"
            output.write_text("sentinel\n", encoding="utf-8")
            result = run_analyzer(
                "--arm", f"combined={arm}", "--baseline", "combined", "--output", output
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing to overwrite analysis output", result.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), "sentinel\n")

    def test_concurrent_analysis_publish_has_exactly_one_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arm = write_arm(root, "combined")
            output = root / "analysis.json"
            command = [
                sys.executable,
                str(ANALYZER),
                "--arm",
                f"combined={arm}",
                "--baseline",
                "combined",
                "--output",
                str(output),
            ]
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            processes = [
                subprocess.Popen(
                    command,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
                for _ in range(2)
            ]
            results = [process.communicate(timeout=20) for process in processes]
            returncodes = [process.returncode for process in processes]
            self.assertEqual(returncodes.count(0), 1, results)
            self.assertEqual(sum(code != 0 for code in returncodes), 1, results)
            json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(list(root.glob(".analysis.json.tmp.*")), [])

    def test_reverse_combined_to_original_comparison_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            combined = write_arm(root, "combined")
            original = write_arm(root, "original")
            result = run_analyzer(
                "--arm",
                f"combined={combined}",
                "--arm",
                f"original={original}",
                "--baseline",
                "combined",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("reverse combined -> original comparisons are forbidden", result.stderr)

    def test_imbalance_requires_both_forward_and_backward_waits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_arm(root, "combined")
            arm = write_arm(
                root, "combined_imbalance", drop_nested="bwd_a2a_wait"
            )
            result = run_analyzer(
                "--arm",
                f"combined={baseline}",
                "--arm",
                f"combined_imbalance={arm}",
                "--baseline",
                "combined",
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("bwd_a2a_wait", result.stderr)

    def test_tampered_raw_scan_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = write_arm(Path(tmp), "combined")
            scan_path = arm / "launcher_logs" / "gpu_scan.json"
            scan_path.write_text(
                scan_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
            )
            result = run_analyzer("--arm", f"combined={arm}", "--baseline", "combined")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("raw gpu scan hash", result.stderr)

    def test_missing_or_tampered_completion_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = write_arm(root / "missing", "combined")
            (missing / "launcher_logs" / "profile_completion.json").unlink()
            missing_result = run_analyzer(
                "--arm", f"combined={missing}", "--baseline", "combined"
            )
            tampered = write_arm(root / "tampered", "combined")
            completion_path = tampered / "launcher_logs" / "profile_completion.json"
            payload = json.loads(completion_path.read_text(encoding="utf-8"))
            payload["launch_contract_sha256"] = "0" * 64
            completion_path.write_text(json.dumps(payload), encoding="utf-8")
            tampered_result = run_analyzer(
                "--arm", f"combined={tampered}", "--baseline", "combined"
            )
        self.assertNotEqual(missing_result.returncode, 0)
        self.assertIn("completion artifact", missing_result.stderr)
        self.assertNotEqual(tampered_result.returncode, 0)
        self.assertIn("completion does not bind", tampered_result.stderr)


class LauncherFakeLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lifecycle = shell_block(
            LAUNCHER,
            "# BEGIN PROFILE_CHILD_LIFECYCLE",
            "# END PROFILE_CHILD_LIFECYCLE",
        )
        cls.lease_acquire = shell_block(
            LAUNCHER,
            "# BEGIN PROFILE_GPU_LEASE_ACQUIRE",
            "# END PROFILE_GPU_LEASE_ACQUIRE",
        )
        cls.ready_parent = shell_block(
            LAUNCHER,
            "# BEGIN PROFILE_ALL_READY_PARENT",
            "# END PROFILE_ALL_READY_PARENT",
        )
        cls.sequence_lifecycle = shell_block(
            SEQUENCE,
            "# BEGIN PROFILE_SEQUENCE_CHILD_LIFECYCLE",
            "# END PROFILE_SEQUENCE_CHILD_LIFECYCLE",
        )
        cls.remote_lifecycle = shell_block(
            LAUNCHER,
            "# BEGIN PROFILE_REMOTE_CHILD_LIFECYCLE",
            "# END PROFILE_REMOTE_CHILD_LIFECYCLE",
        )

    def run_fake_shell(
        self, script: str, *args: object, timeout: float = 10.0
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", script, "fake-profile-test", *(str(arg) for arg in args)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )

    def test_changed_starttime_is_never_sent_term(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = f"""
set -euo pipefail
OUT=$1
mkdir -p "$OUT/launcher_logs"
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=()
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_starttimes=()
{self.lifecycle}
kill() {{ printf '%s\n' "$*" >> "$OUT/kill.log"; builtin kill "$@"; }}
sleep 30 &
owned_pid=$!
register_ssh_child 0 "$owned_pid"
pid_starttimes[0]=$((pid_starttimes[0] + 1))
( sleep 0.1; /bin/kill -TERM "$owned_pid" 2>/dev/null || true ) &
terminate_local_children
[[ ! -e "$OUT/kill.log" ]]
[[ "${{#pids[@]}}" -eq 0 && "${{#pid_starttimes[@]}}" -eq 0 ]]
"""
            result = self.run_fake_shell(script, root)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_first_identity_read_failure_retries_then_terms(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = f"""
set -euo pipefail
OUT=$1
mkdir -p "$OUT/launcher_logs"
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=()
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_starttimes=()
{self.lifecycle}
eval "$(declare -f read_proc_starttime | sed '1s/read_proc_starttime/original_read_proc_starttime/')"
read_proc_starttime() {{
  if [[ ! -e "$OUT/first_read_failed" ]]; then
    touch "$OUT/first_read_failed"
    return 1
  fi
  original_read_proc_starttime "$@"
}}
kill() {{
  if [[ "${{1:-}}" == -TERM ]]; then touch "$OUT/term_sent"; fi
  builtin kill "$@"
}}
sleep 30 &
owned_pid=$!
register_ssh_child 0 "$owned_pid"
terminate_local_children
[[ -e "$OUT/first_read_failed" && -e "$OUT/term_sent" ]]
"""
            result = self.run_fake_shell(script, root)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_unknown_child_identity_preserves_fail_closed_leases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lease = root / "lease"
            lease.mkdir()
            script = f"""
set -euo pipefail
OUT=$1
LEASE=$2
mkdir -p "$OUT/launcher_logs"
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=("$LEASE")
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
GPU_LEASE_RELEASE_SAFE=true
pids=()
pid_starttimes=()
{self.lifecycle}
sleep 30 &
owned_pid=$!
pids[0]=$owned_pid
pid_starttimes[0]=
read_proc_starttime() {{ return 1; }}
terminate_local_children
release_gpu_leases
[[ -d "$LEASE" && "$GPU_LEASE_RELEASE_SAFE" == false ]]
/bin/kill -TERM "$owned_pid" 2>/dev/null || true
wait "$owned_pid" 2>/dev/null || true
rmdir "$LEASE"
"""
            result = self.run_fake_shell(script, root, lease)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_term_signal_cleans_owned_child_and_leases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready = root / "ready"
            child_record = root / "child.pid"
            lease = root / "lease"
            script = f"""
set -euo pipefail
OUT=$1
READY=$2
CHILD_RECORD=$3
LEASE=$4
mkdir -p "$OUT/launcher_logs" "$LEASE"
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=("$LEASE")
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_starttimes=()
{self.lifecycle}
trap cleanup_launcher_exit EXIT
trap 'handle_launcher_signal 129' HUP
trap 'handle_launcher_signal 130' INT
trap 'handle_launcher_signal 143' TERM
CHILD_SPAWN_CRITICAL=true
( trap 'sleep 0.3; exit 143' TERM; while true; do sleep 0.05; done ) &
owned_pid=$!
register_ssh_child 0 "$owned_pid"
printf '%s\n' "$owned_pid" > "$CHILD_RECORD"
touch "$READY"
while true; do sleep 0.1; done
"""
            process = subprocess.Popen(
                ["bash", "-c", script, "fake-profile-test", root, ready, child_record, lease],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_path(ready)
            child_pid = int(child_record.read_text(encoding="utf-8").strip())
            process.send_signal(signal.SIGTERM)
            time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            self.assertFalse(lease.exists())
            self.assertFalse(Path(f"/proc/{child_pid}").exists())

    def test_sequence_term_is_forwarded_and_active_arm_is_waited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready = root / "ready"
            child_record = root / "arm.pid"
            script = f"""
set -euo pipefail
READY=$1
CHILD_RECORD=$2
ACTIVE_ARM_PID=
ACTIVE_ARM_STARTTIME=
ACTIVE_ARM_SPAWN_CRITICAL=false
ACTIVE_ARM_PENDING_SIGNAL=
SEQUENCE_OWNER_BASHPID=$BASHPID
{self.sequence_lifecycle}
trap cleanup_sequence_exit EXIT
trap 'handle_sequence_signal HUP 129' HUP
trap 'handle_sequence_signal INT 130' INT
trap 'handle_sequence_signal TERM 143' TERM
ACTIVE_ARM_SPAWN_CRITICAL=true
( trap 'sleep 0.3; exit 143' TERM; while true; do sleep 0.05; done ) &
register_active_arm "$!"
printf '%s\n' "$ACTIVE_ARM_PID" > "$CHILD_RECORD"
touch "$READY"
while true; do sleep 0.1; done
"""
            process = subprocess.Popen(
                ["bash", "-c", script, "fake-sequence-test", ready, child_record],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_path(ready)
            child_pid = int(child_record.read_text(encoding="utf-8").strip())
            process.send_signal(signal.SIGTERM)
            time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            self.assertFalse(Path(f"/proc/{child_pid}").exists())

    def test_remote_supervisor_retries_identity_and_survives_double_term(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready = root / "ready"
            child_record = root / "torchrun.pid"
            script = f"""
set -euo pipefail
READY=$1
CHILD_RECORD=$2
FAIL_MARK=$3
{self.remote_lifecycle}
eval "$(declare -f read_remote_child_starttime | sed '1s/read_remote_child_starttime/original_read_remote_child_starttime/')"
read_remote_child_starttime() {{
  if [[ ! -e "$FAIL_MARK" ]]; then touch "$FAIL_MARK"; return 1; fi
  original_read_remote_child_starttime "$@"
}}
remote_spawn_critical=true
( trap 'sleep 0.3; exit 143' TERM; while true; do sleep 0.05; done ) &
remote_torchrun_pid=$!
capture_remote_child_identity "$remote_torchrun_pid"
remote_torchrun_starttime=$REMOTE_PROCESS_STARTTIME
remote_spawn_critical=false
printf '%s\n' "$remote_torchrun_pid" > "$CHILD_RECORD"
touch "$READY"
while true; do sleep 0.1; done
"""
            process = subprocess.Popen(
                [
                    "bash",
                    "-c",
                    script,
                    "fake-remote-test",
                    ready,
                    child_record,
                    root / "first.failed",
                ],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_path(ready)
            child_pid = int(child_record.read_text(encoding="utf-8").strip())
            process.send_signal(signal.SIGTERM)
            time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            self.assertTrue((root / "first.failed").is_file())
            self.assertFalse(Path(f"/proc/{child_pid}").exists())

    def test_remote_unknown_identity_keeps_supervisor_until_child_exits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ready = root / "ready"
            script = f"""
set -euo pipefail
READY=$1
{self.remote_lifecycle}
read_remote_child_starttime() {{ return 1; }}
remote_spawn_critical=true
sleep 0.7 &
remote_torchrun_pid=$!
remote_torchrun_starttime=
remote_spawn_critical=false
touch "$READY"
while true; do sleep 0.1; done
"""
            process = subprocess.Popen(
                ["bash", "-c", script, "fake-remote-test", ready],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_path(ready)
            started = time.monotonic()
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=5)
            elapsed = time.monotonic() - started
            self.assertEqual(process.returncode, 143, (stdout, stderr))
            self.assertGreaterEqual(elapsed, 0.4)
            self.assertIn("waiting fail-closed", stderr)

    def test_overlapping_uuid_lease_sets_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lease_root = root / "leases"
            lease_root.mkdir()
            first_ready = root / "first.ready"
            uuids = " ".join(
                f"GPU-00000000-0000-0000-0000-{index:012d}" for index in range(32)
            )
            script = f"""
set -euo pipefail
GPU_LEASE_ROOT=$1
READY=$2
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=()
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_starttimes=()
OUT=$GPU_LEASE_ROOT
SORTED_GPU_UUIDS=({uuids})
{self.lifecycle}
{self.lease_acquire}
trap release_gpu_leases EXIT
trap 'release_gpu_leases; trap - TERM; exit 143' TERM
acquire_gpu_leases
touch "$READY"
while true; do sleep 0.1; done
"""
            first = subprocess.Popen(
                ["bash", "-c", script, "fake-profile-test", lease_root, first_ready],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            wait_for_path(first_ready)
            second = self.run_fake_shell(script, lease_root, root / "second.ready")
            self.assertEqual(second.returncode, 2, second.stderr)
            self.assertIn("already leased", second.stderr)
            self.assertEqual(len(list(lease_root.iterdir())), 32)
            first.send_signal(signal.SIGTERM)
            first.communicate(timeout=5)
            self.assertEqual(list(lease_root.iterdir()), [])

    def test_all_ready_gate_and_preflight_fail_closed(self) -> None:
        def run_mode(root: Path, mode: str) -> subprocess.CompletedProcess[str]:
            script = f"""
set -euo pipefail
OUT=$1
MODE=$2
ROLE=fake
LAUNCH_CONTRACT_SHA256={'a' * 64}
mkdir -p "$OUT/launcher_logs"
GPU_LEASE_OWNER_BASHPID=$BASHPID
GPU_LEASE_PATHS=()
GPU_LEASE_CRITICAL=false
CHILD_SPAWN_CRITICAL=false
GPU_LEASE_PENDING_SIGNAL=
pids=()
pid_starttimes=()
{self.lifecycle}
trap cleanup_launcher_exit EXIT
for node_rank in 0 1 2 3; do
  CHILD_SPAWN_CRITICAL=true
  (
    if [[ "$MODE" == early_exit && "$node_rank" -eq 3 ]]; then exit 7; fi
    sleep 0.05
    marker="$OUT/launcher_logs/node_rank${{node_rank}}.ready"
    value="$LAUNCH_CONTRACT_SHA256"
    if [[ "$MODE" == wrong_sha && "$node_rank" -eq 3 ]]; then value={'b' * 64}; fi
    printf '%s\n' "$value" > "$marker.tmp.$BASHPID"
    mv -- "$marker.tmp.$BASHPID" "$marker"
    while [[ ! -f "$OUT/launcher_logs/profile_start_gate" ]]; do sleep 0.02; done
  ) &
  register_ssh_child "$node_rank" "$!"
done
{self.ready_parent}
"""
            return self.run_fake_shell(script, root, mode)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            success = run_mode(root / "success", "success")
            early = run_mode(root / "early", "early_exit")
            wrong = run_mode(root / "wrong", "wrong_sha")
            self.assertEqual(success.returncode, 0, success.stderr)
            self.assertTrue((root / "success/launcher_logs/profile_start_gate").is_file())
            self.assertNotEqual(early.returncode, 0)
            self.assertFalse((root / "early/launcher_logs/profile_start_gate").exists())
            self.assertNotEqual(wrong.returncode, 0)
            self.assertFalse((root / "wrong/launcher_logs/profile_start_gate").exists())


class LauncherStaticContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = LAUNCHER.read_text(encoding="utf-8")
        cls.sequence = SEQUENCE.read_text(encoding="utf-8")

    def test_shell_syntax(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(LAUNCHER), str(SEQUENCE)],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_frozen_4n32_workload_contract(self) -> None:
        self.assertIn('if [[ "$#" -ne 7 ]]', self.source)
        self.assertIn('NODES=("$4" "$5" "$6" "$7")', self.source)
        self.assertIn('"nnodes=4"', self.source)
        self.assertIn('"nproc_per_node=8"', self.source)
        self.assertIn('"world_size=32"', self.source)
        self.assertIn("--nnodes=4 --nproc-per-node=8", self.source)
        self.assertIn("--bsz 32 --iterations 2048", self.source)
        self.assertIn('--images "$IMAGES"', self.source)
        self.assertNotIn("--eval", self.source)
        self.assertNotIn("--llffhold", self.source)
        self.assertIn('"raw_source_camera_count=$RAW_SOURCE_CAMERA_COUNT"', self.source)
        self.assertIn('"load_ply_vertex_count=$LOAD_PLY_VERTEX_COUNT"', self.source)
        self.assertIn(
            "EXPECTED_LOAD_PLY_SHA256="
            "f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e",
            self.source,
        )
        ply_sha_guard = 'if [[ "$PLY_SHA256" != "$EXPECTED_LOAD_PLY_SHA256" ]]; then'
        remote_spawn = "/usr/bin/ssh -p 36000 -o BatchMode=yes -o ConnectTimeout=10"
        self.assertIn(ply_sha_guard, self.source)
        self.assertIn(remote_spawn, self.source)
        self.assertLess(self.source.index(ply_sha_guard), self.source.index(remote_spawn))
        self.assertIn(
            "--profile_phases --profile_warmup_batches 20 --profile_max_batches 40",
            self.source,
        )

    def test_normal_dynamic_default_contract(self) -> None:
        self.assertIn('"normal_dynamic_default=true"', self.source)
        self.assertIn('"no_heuristics_update=false"', self.source)
        self.assertNotIn("--no_heuristics_update", self.source)

    def test_live_gpu_scanner_and_toctou_checks_are_mandatory(self) -> None:
        self.assertIn("find-available-gpus/scripts/scan_gpu_list.py", self.source)
        self.assertIn('item.get("status") != "AVAILABLE"', self.source)
        self.assertIn('safe != expected', self.source)
        self.assertIn('item.get("listener_ports")', self.source)
        self.assertIn('if [[ "$ACTUAL_GPU_UUIDS" != "$EXPECTED_GPU_UUIDS" ]]', self.source)
        self.assertIn("--query-compute-apps=gpu_uuid,pid,used_memory", self.source)
        self.assertIn("len(set(selected_uuids)) != 32", self.source)

    def test_direct_ssh_is_backgrounded_before_pid_registration(self) -> None:
        heredoc = '> "$log" 2>&1 <<\'REMOTE\' &'
        registration = 'spawned_ssh_pid=$!\n  register_ssh_child "$node_rank" "$spawned_ssh_pid"'
        self.assertEqual(self.source.count(heredoc), 1)
        self.assertIn(registration, self.source)
        self.assertNotIn("(\n    set +e\n    ssh", self.source)

    def test_provenance_captures_dirty_tree_content_and_role_flags(self) -> None:
        self.assertIn('git -C "$REPO" diff HEAD --binary | sha256sum', self.source)
        self.assertIn('"repo_tracked_diff_sha256=$TRACKED_DIFF_SHA256"', self.source)
        self.assertIn('"launcher_sha256=$LAUNCHER_SHA256"', self.source)
        for field in (
            "combined_optimizations",
            "fused_screen_exchange",
            "compact_single_owner_route",
            "profile_imbalance",
            "profile_kernels",
        ):
            self.assertIn(f'"{field}=', self.source)

    def test_launcher_refuses_existing_or_dangling_output(self) -> None:
        refusal = 'if [[ -e "$OUT" || -L "$OUT" ]]'
        creation = 'if ! mkdir -- "$OUT"; then'
        self.assertIn(refusal, self.source)
        self.assertIn(creation, self.source)
        self.assertLess(self.source.index(refusal), self.source.index(creation))

    def test_sequence_is_ordered_and_refuses_partial_reuse(self) -> None:
        self.assertIn(
            "ROLES=(original combined combined_imbalance combined_kernels)",
            self.sequence,
        )
        self.assertIn('if [[ -e "$output" || -L "$output" ]]', self.sequence)


if __name__ == "__main__":
    unittest.main(verbosity=2)
