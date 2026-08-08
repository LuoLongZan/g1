#!/usr/bin/env python3
"""Analyze topology-matched Grendel-GS phase profiles without fixed rank counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean, median


EXPECTED_WORLD_SIZE = 32
EXPECTED_BATCHES = 40
EXPECTED_NNODES = 4
EXPECTED_NPROC_PER_NODE = 8
EXPECTED_SCENE_ID = "h3dgs_campus_30k"
EXPECTED_SOURCE = (
    "/jizhicfs/pkuhetu/luolongzan/data/h3dgs/campus/campus/"
    "camera_calibration/aligned"
)
EXPECTED_IMAGES = "/jizhicfs/pkuhetu/luolongzan/campus_flat_images"
EXPECTED_PLY = (
    "/jizhicfs/pkuhetu/luolongzan/data/trained_3dgs/h3dgs/"
    "campus_30k/point_cloud/iteration_30000"
)
EXPECTED_SOURCE_IMAGES_BIN_SHA256 = "e19990bffd334fa7924a4fab4323d3a4fb013a130cdc026836245bb82f1e90a2"
EXPECTED_SOURCE_CAMERAS_BIN_SHA256 = "c76cf7d3f40cd5598016980144fbe3ad3066cb9d6c9b83a11303fc7515b2a229"
EXPECTED_RAW_SOURCE_CAMERA_COUNT = 22042
EXPECTED_IMAGE_ENTRY_COUNT = 22042
EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256 = "ee6b2e5b955b24161e605711fdb92c0c3d526d13851fff2642c2ed320ce85f4a"
EXPECTED_LOAD_PLY_SHA256 = "f74f73b9602f85ea17ec8b1fcb2ff4d26908adc92a8cea91374055b2bdd3bc8e"
EXPECTED_LOAD_PLY_VERTEX_COUNT = 4826131
CURRENT_REPO = "/jizhicfs/pkuhetu/luolongzan/Grendel-GS"
ORIGINAL_REPO = "/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801"
ORIGINAL_HEAD = "8802c2e4878f559dd630e95bc8cb564a064238a9"
HISTORICAL_ORIGINAL_PARENT_HEAD = "6e50e9a7a542c97520f1b2d35d66b4f7f31d5339"
ORIGINAL_PROFILE_PATCH_BOUNDARY = {
    "historical_parent_head": HISTORICAL_ORIGINAL_PARENT_HEAD,
    "patched_profile_head": ORIGINAL_HEAD,
    "patched_commit_subject": "Fix multi-node training and add a phase profiler",
    "committed_patch_files": [
        "arguments/__init__.py",
        "gaussian_renderer/__init__.py",
        "train_internal.py",
        "utils/camera_utils.py",
        "utils/general_utils.py",
        "utils/profile_phases.py",
    ],
    "tracked_worktree_status_count": 3,
    "tracked_worktree_patch_files": [
        "arguments/__init__.py",
        "scene/__init__.py",
        "scene/gaussian_model.py",
    ],
    "tracked_worktree_diff_sha256": "79da87c8a0175a9d375cea23d3dfd9397bd7c47810f140689f814d25d57473d3",
}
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
ALLOWED_ROLES = {
    "original",
    "combined",
    "fused",
    "route",
    "sage",
    "combined_imbalance",
    "sage_imbalance",
    "combined_kernels",
    "sage_kernels",
}
CORE_PHASES = {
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
}
CORE_NESTED = {
    "fwd_a2a_local2j",
    "fwd_a2a_sizes",
    "fwd_a2a_pack",
    "fwd_a2a_collective",
    "fwd_a2a_unpack",
    "bwd_a2a_collective",
}
FINISH_NESTED_REQUIRED = {
    "finish_feedback_prepare",
    "finish_stats_allgather",
    "finish_stats_tensorize",
    "finish_stats_collective",
    "finish_stats_d2h",
    "finish_history_store",
}
FINISH_NESTED_OPTIONAL = {"finish_heuristic_update"}
WAIT_NESTED = {"fwd_a2a_wait", "bwd_a2a_wait"}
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
TRANSPORT_PROFILE_FIELDS = {
    "transport_schema",
    "recorded_batch_indices",
    "per_batch_transport",
    "per_batch_phase_ms",
}
TRANSPORT_SAMPLE_FIELDS = {
    "status",
    "batch_index",
    "iteration",
    "mode",
    "world_size",
    "ranks_per_node",
    "num_cameras",
    "send_rows_by_peer",
    "recv_rows_by_peer",
    "forward_send_rows",
    "forward_recv_rows",
    "backward_send_rows",
    "backward_recv_rows",
    "forward_send_logical_payload_bytes",
    "forward_recv_logical_payload_bytes",
    "backward_send_logical_payload_bytes",
    "backward_recv_logical_payload_bytes",
    "nonzero_send_peers",
    "nonzero_recv_peers",
    "collective_entries",
}
TRANSPORT_TIERS = ("self", "intra_node", "inter_node", "total")
TRANSPORT_ROW_FIELDS = (
    "forward_send_rows",
    "forward_recv_rows",
    "backward_send_rows",
    "backward_recv_rows",
)
TRANSPORT_BYTE_FIELDS = (
    "forward_send_logical_payload_bytes",
    "forward_recv_logical_payload_bytes",
    "backward_send_logical_payload_bytes",
    "backward_recv_logical_payload_bytes",
)
FUSED_TRANSPORT_ROLES = {"fused", "sage", "sage_imbalance", "sage_kernels"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_HEAD_RE = re.compile(r"^[0-9a-f]{40}$")
LOCAL_LAUNCHER_SHA256 = hashlib.sha256(
    Path(__file__).with_name("launch_profile_arm.sh").read_bytes()
).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="repeat for every arm to summarize",
    )
    parser.add_argument(
        "--baseline",
        required=True,
        choices=("original", "combined"),
        help=(
            "frozen denominator role: patched-historical algorithm total uses original; "
            "incremental uses combined"
        ),
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def parse_arm(value):
    label, sep, path = value.partition("=")
    if not sep or not label or not path:
        raise ValueError(f"invalid --arm {value!r}; expected LABEL=PATH")
    return label, Path(path).resolve()


def percentile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot summarize an empty sample")
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def stats(values):
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value <= 0.0 for value in values):
        raise RuntimeError(f"invalid positive timing samples: {values}")
    return {
        "mean_ms": mean(values),
        "median_ms": median(values),
        "p90_ms": percentile(values, 90),
        "min_ms": min(values),
        "max_ms": max(values),
        "n": len(values),
    }


def strict_json_int(value, *, context):
    if type(value) is not int:
        raise RuntimeError(f"expected strict JSON integer at {context}: {value!r}")
    return value


def finite_number(value, *, context, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"expected strict JSON number at {context}: {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise RuntimeError(f"non-finite value at {context}: {value!r}")
    if positive and result <= 0.0:
        raise RuntimeError(f"expected positive value at {context}: {result}")
    if nonnegative and result < 0.0:
        raise RuntimeError(f"expected nonnegative value at {context}: {result}")
    return result


def validate_timing_summary(summary, *, context, positive=False):
    required = ("mean_ms", "median_ms", "p90_ms", "min_ms", "max_ms", "n")
    missing = [key for key in required if key not in summary]
    if missing:
        raise RuntimeError(f"missing timing fields at {context}: {missing}")
    values = {
        key: finite_number(
            summary[key],
            context=f"{context}.{key}",
            positive=positive,
            nonnegative=not positive,
        )
        for key in required[:-1]
    }
    if strict_json_int(summary["n"], context=f"{context}.n") != EXPECTED_BATCHES:
        raise RuntimeError(
            f"unexpected timing sample count at {context}: {summary['n']}"
        )
    tolerance = 1e-9 * max(1.0, abs(values["min_ms"]), abs(values["max_ms"]))
    if not all(
        values["min_ms"] - tolerance <= values[key] <= values["max_ms"] + tolerance
        for key in ("mean_ms", "median_ms", "p90_ms")
    ):
        raise RuntimeError(f"inconsistent timing summary at {context}: {summary}")


def validate_raw_timing_summary(values, summary, *, context):
    """Recompute the exact order statistics emitted by PhaseProfiler.stats."""
    ordered = sorted(float(value) for value in values)
    if len(ordered) != EXPECTED_BATCHES:
        raise RuntimeError(f"raw timing sample count mismatch at {context}")
    expected = {
        "mean_ms": sum(ordered) / len(ordered),
        "median_ms": ordered[len(ordered) // 2],
        "p90_ms": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "n": len(ordered),
    }
    for key, expected_value in expected.items():
        actual = summary[key]
        if key == "n":
            if type(actual) is not int or actual != expected_value:
                raise RuntimeError(
                    f"raw timing summary mismatch at {context}.{key}: "
                    f"expected={expected_value} actual={actual!r}"
                )
            continue
        actual_value = finite_number(actual, context=f"{context}.{key}")
        tolerance = 1e-9 * max(1.0, abs(expected_value), abs(actual_value))
        if abs(actual_value - expected_value) > tolerance:
            raise RuntimeError(
                f"raw timing summary mismatch at {context}.{key}: "
                f"expected={expected_value} actual={actual_value}"
            )


def parse_contract(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split("=", 1)
        if key in result:
            raise RuntimeError(f"duplicate contract field {key!r}: {path}")
        result[key] = value
    return result


def pearson(lhs, rhs):
    if len(lhs) != len(rhs) or len(lhs) < 2:
        return None
    lhs_mean = mean(lhs)
    rhs_mean = mean(rhs)
    lhs_centered = [x - lhs_mean for x in lhs]
    rhs_centered = [y - rhs_mean for y in rhs]
    lhs_scale = max(abs(value) for value in lhs_centered)
    rhs_scale = max(abs(value) for value in rhs_centered)
    if lhs_scale == 0.0 or rhs_scale == 0.0:
        return None
    lhs_scaled = [value / lhs_scale for value in lhs_centered]
    rhs_scaled = [value / rhs_scale for value in rhs_centered]
    numerator = sum(x * y for x, y in zip(lhs_scaled, rhs_scaled))
    denominator = math.sqrt(
        sum(value * value for value in lhs_scaled)
        * sum(value * value for value in rhs_scaled)
    )
    result = numerator / denominator if denominator else None
    if result is not None and not math.isfinite(result):
        raise RuntimeError("non-finite Pearson correlation after stable scaling")
    return result


def strict_nonnegative_int(value, *, context):
    result = strict_json_int(value, context=context)
    if result < 0:
        raise RuntimeError(f"expected non-negative integer at {context}: {result}")
    return result


def strict_nonnegative_int_vector(value, *, context, expected_length):
    if type(value) is not list or len(value) != expected_length:
        raise RuntimeError(
            f"expected {expected_length}-element integer vector at {context}: {value!r}"
        )
    return [
        strict_nonnegative_int(item, context=f"{context}[{index}]")
        for index, item in enumerate(value)
    ]


def transport_tiers_from_peer_vector(values, *, rank, nonzero=False):
    result = {key: 0 for key in TRANSPORT_TIERS}
    rank_node = rank // EXPECTED_NPROC_PER_NODE
    for peer, raw_value in enumerate(values):
        value = int(raw_value > 0) if nonzero else raw_value
        if peer == rank:
            tier = "self"
        elif peer // EXPECTED_NPROC_PER_NODE == rank_node:
            tier = "intra_node"
        else:
            tier = "inter_node"
        result[tier] += value
        result["total"] += value
    return result


def validate_transport_tiers(value, *, context):
    if type(value) is not dict or set(value) != set(TRANSPORT_TIERS):
        raise RuntimeError(
            f"invalid transport tier schema at {context}: {sorted(value) if isinstance(value, dict) else value!r}"
        )
    result = {
        key: strict_nonnegative_int(value[key], context=f"{context}.{key}")
        for key in TRANSPORT_TIERS
    }
    if result["total"] != sum(result[key] for key in TRANSPORT_TIERS[:-1]):
        raise RuntimeError(f"transport tier total mismatch at {context}: {result}")
    return result


def expected_transport_mode(role):
    return "fused" if role in FUSED_TRANSPORT_ROLES else "default"


def validate_transport_sample(sample, *, path, rank, batch_slot, batch_index, role):
    context = f"{path}:rank={rank}.per_batch_transport[{batch_slot}]"
    if type(sample) is not dict or set(sample) != TRANSPORT_SAMPLE_FIELDS:
        observed = sorted(sample) if isinstance(sample, dict) else repr(sample)
        raise RuntimeError(f"invalid exact transport sample schema at {context}: {observed}")
    if sample["status"] != "ok":
        raise RuntimeError(f"transport sample status is not ok at {context}: {sample['status']!r}")
    if strict_json_int(sample["batch_index"], context=f"{context}.batch_index") != batch_index:
        raise RuntimeError(f"transport batch alignment mismatch at {context}")
    expected_iteration = 1 + batch_index * 32
    if (
        strict_json_int(sample["iteration"], context=f"{context}.iteration")
        != expected_iteration
    ):
        raise RuntimeError(
            f"transport iteration alignment mismatch at {context}: "
            f"expected={expected_iteration} actual={sample['iteration']!r}"
        )
    mode = sample["mode"]
    if type(mode) is not str or mode != expected_transport_mode(role):
        raise RuntimeError(
            f"transport mode mismatch at {context}: "
            f"expected={expected_transport_mode(role)!r} actual={mode!r}"
        )
    for key, expected in (
        ("world_size", EXPECTED_WORLD_SIZE),
        ("ranks_per_node", EXPECTED_NPROC_PER_NODE),
        ("num_cameras", 32),
    ):
        actual = strict_json_int(sample[key], context=f"{context}.{key}")
        if actual != expected:
            raise RuntimeError(
                f"transport topology mismatch at {context}.{key}: "
                f"expected={expected} actual={actual}"
            )

    send_vector = strict_nonnegative_int_vector(
        sample["send_rows_by_peer"],
        context=f"{context}.send_rows_by_peer",
        expected_length=EXPECTED_WORLD_SIZE,
    )
    recv_vector = strict_nonnegative_int_vector(
        sample["recv_rows_by_peer"],
        context=f"{context}.recv_rows_by_peer",
        expected_length=EXPECTED_WORLD_SIZE,
    )
    tier_values = {
        key: validate_transport_tiers(sample[key], context=f"{context}.{key}")
        for key in (
            *TRANSPORT_ROW_FIELDS,
            *TRANSPORT_BYTE_FIELDS,
            "nonzero_send_peers",
            "nonzero_recv_peers",
        )
    }
    expected_send = transport_tiers_from_peer_vector(send_vector, rank=rank)
    expected_recv = transport_tiers_from_peer_vector(recv_vector, rank=rank)
    if tier_values["forward_send_rows"] != expected_send:
        raise RuntimeError(f"transport send tier/vector mismatch at {context}")
    if tier_values["forward_recv_rows"] != expected_recv:
        raise RuntimeError(f"transport recv tier/vector mismatch at {context}")
    if tier_values["backward_send_rows"] != expected_recv:
        raise RuntimeError(f"transport backward-send reversal mismatch at {context}")
    if tier_values["backward_recv_rows"] != expected_send:
        raise RuntimeError(f"transport backward-recv reversal mismatch at {context}")
    if tier_values["nonzero_send_peers"] != transport_tiers_from_peer_vector(
        send_vector, rank=rank, nonzero=True
    ):
        raise RuntimeError(f"transport nonzero-send peer mismatch at {context}")
    if tier_values["nonzero_recv_peers"] != transport_tiers_from_peer_vector(
        recv_vector, rank=rank, nonzero=True
    ):
        raise RuntimeError(f"transport nonzero-recv peer mismatch at {context}")

    byte_contract = (
        ("forward_send_logical_payload_bytes", "forward_send_rows", 44),
        ("forward_recv_logical_payload_bytes", "forward_recv_rows", 44),
        ("backward_send_logical_payload_bytes", "backward_send_rows", 36),
        ("backward_recv_logical_payload_bytes", "backward_recv_rows", 36),
    )
    for byte_key, row_key, bytes_per_row in byte_contract:
        expected_bytes = {
            tier: tier_values[row_key][tier] * bytes_per_row
            for tier in TRANSPORT_TIERS
        }
        if tier_values[byte_key] != expected_bytes:
            raise RuntimeError(
                f"transport logical payload byte formula mismatch at {context}.{byte_key}: "
                f"expected={expected_bytes} actual={tier_values[byte_key]}"
            )

    entries = sample["collective_entries"]
    expected_entries = {
        "size_all_gather": 1,
        "forward_payload_all_to_all": 1 if mode == "fused" else 2,
        "backward_payload_all_to_all": 1,
    }
    if type(entries) is not dict or set(entries) != set(expected_entries):
        raise RuntimeError(f"invalid transport collective schema at {context}: {entries!r}")
    observed_entries = {
        key: strict_nonnegative_int(entries[key], context=f"{context}.collective_entries.{key}")
        for key in expected_entries
    }
    if observed_entries != expected_entries:
        raise RuntimeError(
            f"transport collective entry mismatch at {context}: "
            f"expected={expected_entries} actual={observed_entries}"
        )


def validate_transport_profiles(profiles, *, path, role):
    expected_batch_indices = list(range(20, 20 + EXPECTED_BATCHES))
    availability = []
    expected_schema_json = json.dumps(TRANSPORT_SCHEMA, sort_keys=True, separators=(",", ":"))
    for profile in profiles:
        rank = profile["rank"]
        present = TRANSPORT_PROFILE_FIELDS & set(profile)
        if not present:
            availability.append(False)
            if role != "original":
                raise RuntimeError(f"missing transport telemetry at {path}:rank={rank}")
            continue
        if present != TRANSPORT_PROFILE_FIELDS:
            raise RuntimeError(
                f"partial transport telemetry at {path}:rank={rank}: "
                f"missing={sorted(TRANSPORT_PROFILE_FIELDS - present)}"
            )
        availability.append(True)
        observed_schema_json = json.dumps(
            profile["transport_schema"], sort_keys=True, separators=(",", ":")
        )
        if observed_schema_json != expected_schema_json:
            raise RuntimeError(
                f"transport schema mismatch at {path}:rank={rank}: "
                f"{profile['transport_schema']!r}"
            )
        batch_indices = strict_nonnegative_int_vector(
            profile["recorded_batch_indices"],
            context=f"{path}:rank={rank}.recorded_batch_indices",
            expected_length=EXPECTED_BATCHES,
        )
        if batch_indices != expected_batch_indices:
            raise RuntimeError(
                f"transport recorded batch alignment mismatch at {path}:rank={rank}: "
                f"expected={expected_batch_indices} actual={batch_indices}"
            )
        raw_phases = profile["per_batch_phase_ms"]
        expected_phase_keys = set(profile["phases"]) | set(profile["nested"])
        if type(raw_phases) is not dict or set(raw_phases) != expected_phase_keys:
            raise RuntimeError(
                f"per-batch phase schema mismatch at {path}:rank={rank}: "
                f"expected={sorted(expected_phase_keys)} "
                f"actual={sorted(raw_phases) if isinstance(raw_phases, dict) else raw_phases!r}"
            )
        for key, values in raw_phases.items():
            if type(values) is not list or len(values) != EXPECTED_BATCHES:
                raise RuntimeError(
                    f"per-batch phase alignment mismatch at {path}:rank={rank}.{key}"
                )
            for batch_slot, value in enumerate(values):
                finite_number(
                    value,
                    context=(
                        f"{path}:rank={rank}.per_batch_phase_ms.{key}[{batch_slot}]"
                    ),
                    nonnegative=True,
                )
            timing_summary = (
                profile["phases"][key]
                if key in profile["phases"]
                else profile["nested"][key]
            )
            validate_raw_timing_summary(
                values,
                timing_summary,
                context=f"{path}:rank={rank}.per_batch_phase_ms.{key}_vs_summary",
            )
        samples = profile["per_batch_transport"]
        if type(samples) is not list or len(samples) != EXPECTED_BATCHES:
            raise RuntimeError(f"transport sample alignment mismatch at {path}:rank={rank}")
        for batch_slot, (batch_index, sample) in enumerate(zip(batch_indices, samples)):
            validate_transport_sample(
                sample,
                path=path,
                rank=rank,
                batch_slot=batch_slot,
                batch_index=batch_index,
                role=role,
            )

    if len(set(availability)) != 1:
        raise RuntimeError(f"transport telemetry availability differs across ranks in {path}")
    telemetry_available = bool(availability and availability[0])
    if not telemetry_available:
        return False

    for batch_slot in range(EXPECTED_BATCHES):
        global_send = 0
        global_recv = 0
        for src in range(EXPECTED_WORLD_SIZE):
            src_sample = profiles[src]["per_batch_transport"][batch_slot]
            global_send += src_sample["forward_send_rows"]["total"]
            global_recv += src_sample["forward_recv_rows"]["total"]
            for dst in range(EXPECTED_WORLD_SIZE):
                send_rows = src_sample["send_rows_by_peer"][dst]
                recv_rows = profiles[dst]["per_batch_transport"][batch_slot][
                    "recv_rows_by_peer"
                ][src]
                if send_rows != recv_rows:
                    raise RuntimeError(
                        "transport edge conservation mismatch at "
                        f"{path}:batch_slot={batch_slot} src={src} dst={dst}: "
                        f"send={send_rows} recv={recv_rows}"
                    )
        if global_send != global_recv:
            raise RuntimeError(
                f"transport global row total mismatch at {path}:batch_slot={batch_slot}: "
                f"send={global_send} recv={global_recv}"
            )
    return True


def load_profiles(path, *, role):
    if not path.is_dir():
        raise RuntimeError(f"profile arm is not a directory: {path}")
    profile_paths = sorted(path.glob("phase_profile_ws=*_rk=*.json"))
    profiles = [json.loads(item.read_text(encoding="utf-8")) for item in profile_paths]
    for index, profile in enumerate(profiles):
        strict_json_int(profile.get("rank"), context=f"{path}:profile[{index}].rank")
        strict_json_int(
            profile.get("world_size"), context=f"{path}:profile[{index}].world_size"
        )
    profiles.sort(key=lambda profile: profile["rank"])
    ranks = [profile["rank"] for profile in profiles]
    if ranks != list(range(EXPECTED_WORLD_SIZE)):
        raise RuntimeError(f"incomplete rank profiles in {path}: {ranks}")
    world_sizes = {profile["world_size"] for profile in profiles}
    if world_sizes != {EXPECTED_WORLD_SIZE}:
        raise RuntimeError(f"world-size mismatch in {path}: {world_sizes}")
    batch_counts = {len(profile["per_batch_step_ms"]) for profile in profiles}
    if batch_counts != {EXPECTED_BATCHES}:
        raise RuntimeError(f"profile batch-count mismatch in {path}: {batch_counts}")
    phase_key_sets = {tuple(sorted(profile["phases"])) for profile in profiles}
    nested_key_sets = {tuple(sorted(profile["nested"])) for profile in profiles}
    if len(phase_key_sets) != 1:
        raise RuntimeError(f"phase-key mismatch across ranks in {path}: {phase_key_sets}")
    if len(nested_key_sets) != 1:
        raise RuntimeError(f"nested-key mismatch across ranks in {path}: {nested_key_sets}")
    for profile in profiles:
        rank = profile["rank"]
        if strict_json_int(
            profile.get("n_batches_recorded"),
            context=f"{path}:rank={rank}.n_batches_recorded",
        ) != EXPECTED_BATCHES:
            raise RuntimeError(f"invalid n_batches_recorded in {path} rank {rank}")
        if strict_json_int(
            profile.get("warmup_batches"), context=f"{path}:rank={rank}.warmup_batches"
        ) != 20:
            raise RuntimeError(f"invalid warmup_batches in {path} rank {rank}")
        if strict_json_int(
            profile.get("drop_first"), context=f"{path}:rank={rank}.drop_first"
        ) != 0:
            raise RuntimeError(f"invalid drop_first in {path} rank {rank}")
        for batch, value in enumerate(profile["per_batch_step_ms"]):
            finite_number(
                value,
                context=f"{path}:rank={rank}.per_batch_step_ms[{batch}]",
                positive=True,
            )
        validate_timing_summary(
            profile["step"], context=f"{path}:rank={rank}.step", positive=True
        )
        validate_raw_timing_summary(
            profile["per_batch_step_ms"],
            profile["step"],
            context=f"{path}:rank={rank}.per_batch_step_ms_vs_step",
        )
        validate_timing_summary(
            profile["step_wall"],
            context=f"{path}:rank={rank}.step_wall",
            positive=True,
        )
        for section in ("phases", "nested"):
            for key, value in profile[section].items():
                validate_timing_summary(
                    value, context=f"{path}:rank={rank}.{section}.{key}"
                )
        phase_sum = finite_number(
            profile["phase_sum_mean_ms"],
            context=f"{path}:rank={rank}.phase_sum_mean_ms",
            nonnegative=True,
        )
        residual = finite_number(
            profile["residual_mean_ms"],
            context=f"{path}:rank={rank}.residual_mean_ms",
        )
        comm = finite_number(
            profile["comm_mean_ms"],
            context=f"{path}:rank={rank}.comm_mean_ms",
            nonnegative=True,
        )
        comm_fraction = finite_number(
            profile["comm_fraction_of_step"],
            context=f"{path}:rank={rank}.comm_fraction_of_step",
            nonnegative=True,
        )
        computed_phase_sum = sum(
            float(value["mean_ms"]) for value in profile["phases"].values()
        )
        step_mean = float(profile["step"]["mean_ms"])
        tolerance = 1e-6 * max(1.0, abs(step_mean), abs(phase_sum))
        if abs(phase_sum - computed_phase_sum) > tolerance:
            raise RuntimeError(f"phase_sum_mean_ms disagrees with phases in {path} rank {rank}")
        if abs(residual - (step_mean - phase_sum)) > tolerance:
            raise RuntimeError(f"residual_mean_ms disagrees with step minus phases in {path} rank {rank}")
        if abs(comm_fraction - comm / step_mean) > 1e-6:
            raise RuntimeError(f"comm_fraction_of_step disagrees with comm/step in {path} rank {rank}")
    validate_transport_profiles(profiles, path=path, role=role)
    return profiles


def nonnegative_stats(values):
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) or value < 0.0 for value in values):
        raise RuntimeError(f"invalid non-negative metric samples: {values}")
    return {
        "mean": mean(values),
        "median": median(values),
        "p90": percentile(values, 90),
        "min": min(values),
        "max": max(values),
        "n": len(values),
    }


def correlation_stats(values, *, total_batches):
    values = [float(value) for value in values]
    if any(not math.isfinite(value) for value in values):
        raise RuntimeError(f"invalid correlation samples: {values}")
    if not values:
        return {
            "mean": None,
            "median": None,
            "p90": None,
            "min": None,
            "max": None,
            "n": 0,
            "undefined_batches": total_batches,
        }
    return {
        "mean": mean(values),
        "median": median(values),
        "p90": percentile(values, 90),
        "min": min(values),
        "max": max(values),
        "n": len(values),
        "undefined_batches": total_batches - len(values),
    }


def endpoint_logical_payload_bytes(sample, tier):
    return sum(sample[field][tier] for field in TRANSPORT_BYTE_FIELDS)


def summarize_transport(profiles, critical_ranks):
    if "per_batch_transport" not in profiles[0]:
        return {
            "available": False,
            "reason": "historical_original_profiler_has_no_transport_telemetry",
            "payload_semantics": "not_collected",
            "all_self_every_rank_step": None,
        }

    samples = [profile["per_batch_transport"] for profile in profiles]
    all_self = all(
        sample[direction][tier] == 0
        for rank_samples in samples
        for sample in rank_samples
        for direction in ("forward_send_rows", "forward_recv_rows")
        for tier in ("intra_node", "inter_node")
    )
    critical_samples = [
        samples[critical_ranks[batch]][batch] for batch in range(EXPECTED_BATCHES)
    ]
    critical_tier_stats = {
        field: {
            tier: nonnegative_stats([sample[field][tier] for sample in critical_samples])
            for tier in TRANSPORT_TIERS
        }
        for field in (*TRANSPORT_ROW_FIELDS, *TRANSPORT_BYTE_FIELDS)
    }
    critical_tier_stats["bidirectional_endpoint_logical_payload_bytes"] = {
        tier: nonnegative_stats(
            [endpoint_logical_payload_bytes(sample, tier) for sample in critical_samples]
        )
        for tier in TRANSPORT_TIERS
    }

    inter_max_matches = 0
    unique_inter_max_batches = 0
    unique_inter_max_matches = 0
    inter_max_tie_sizes = []
    for batch in range(EXPECTED_BATCHES):
        values = [
            endpoint_logical_payload_bytes(samples[rank][batch], "inter_node")
            for rank in range(EXPECTED_WORLD_SIZE)
        ]
        maximum = max(values)
        maximizing_ranks = {rank for rank, value in enumerate(values) if value == maximum}
        inter_max_tie_sizes.append(len(maximizing_ranks))
        inter_max_matches += int(critical_ranks[batch] in maximizing_ranks)
        if len(maximizing_ranks) == 1:
            unique_inter_max_batches += 1
            unique_inter_max_matches += int(critical_ranks[batch] in maximizing_ranks)

    byte_tiers = ("intra_node", "inter_node", "total")
    flat_steps = []
    flat_bytes = {tier: [] for tier in byte_tiers}
    within_batch = {tier: [] for tier in byte_tiers}
    for batch in range(EXPECTED_BATCHES):
        batch_steps = [
            float(profiles[rank]["per_batch_step_ms"][batch])
            for rank in range(EXPECTED_WORLD_SIZE)
        ]
        flat_steps.extend(batch_steps)
        for tier in byte_tiers:
            batch_bytes = [
                endpoint_logical_payload_bytes(samples[rank][batch], tier)
                for rank in range(EXPECTED_WORLD_SIZE)
            ]
            flat_bytes[tier].extend(batch_bytes)
            value = pearson(batch_steps, batch_bytes)
            if value is not None:
                within_batch[tier].append(value)

    ratios = {}
    for tier in TRANSPORT_TIERS:
        critical_values = []
        noncritical_values = []
        for batch in range(EXPECTED_BATCHES):
            critical_rank = critical_ranks[batch]
            critical_values.append(
                endpoint_logical_payload_bytes(samples[critical_rank][batch], tier)
            )
            noncritical_values.extend(
                endpoint_logical_payload_bytes(samples[rank][batch], tier)
                for rank in range(EXPECTED_WORLD_SIZE)
                if rank != critical_rank
            )
        critical_mean = mean(critical_values)
        noncritical_mean = mean(noncritical_values)
        ratios[tier] = {
            "critical_rank_mean_logical_payload_bytes": critical_mean,
            "noncritical_rank_mean_logical_payload_bytes": noncritical_mean,
            "critical_to_noncritical_mean_ratio": (
                critical_mean / noncritical_mean if noncritical_mean > 0 else None
            ),
        }

    return {
        "available": True,
        "payload_semantics": "bidirectional_endpoint_logical_payload_not_wire_or_nic_bytes",
        "byte_metric_definition": (
            "forward_send + forward_recv + backward_send + backward_recv logical payload"
        ),
        "all_self_every_rank_step": all_self,
        "critical_rank_tier_stats": critical_tier_stats,
        "critical_rank_inter_byte_max_match": {
            "metric": "bidirectional_endpoint_inter_node_logical_payload_bytes",
            "tie_aware": True,
            "matched_batches": inter_max_matches,
            "total_batches": EXPECTED_BATCHES,
            "match_fraction": inter_max_matches / EXPECTED_BATCHES,
            "unique_max_batches": unique_inter_max_batches,
            "unique_matched_batches": unique_inter_max_matches,
            "unique_match_fraction": (
                unique_inter_max_matches / unique_inter_max_batches
                if unique_inter_max_batches > 0
                else None
            ),
            "maximizer_tie_size": nonnegative_stats(inter_max_tie_sizes),
        },
        "rank_step_pearson_vs_logical_payload_bytes": {
            tier: pearson(flat_steps, flat_bytes[tier]) for tier in byte_tiers
        },
        "within_batch_pearson_vs_logical_payload_bytes": {
            tier: correlation_stats(within_batch[tier], total_batches=EXPECTED_BATCHES)
            for tier in byte_tiers
        },
        "critical_to_noncritical_logical_payload_byte_ratios": ratios,
    }


def summarize_rank_metric(profiles, section, key):
    values = [float(profile[section][key]["mean_ms"]) for profile in profiles]
    return {
        "rank_mean_ms": mean(values),
        "rank_min_mean_ms": min(values),
        "rank_max_mean_ms": max(values),
        "rank_max": max(range(len(values)), key=values.__getitem__),
    }


def arm_summary(path):
    contract = parse_contract(path / "launcher_logs" / "launch_contract.txt")
    role = contract.get("role")
    profiles = load_profiles(path, role=role)
    per_rank_batches = [profile["per_batch_step_ms"] for profile in profiles]
    critical = [max(values) for values in zip(*per_rank_batches)]
    critical_ranks = [
        max(range(EXPECTED_WORLD_SIZE), key=lambda rank: per_rank_batches[rank][batch])
        for batch in range(EXPECTED_BATCHES)
    ]
    transport = summarize_transport(profiles, critical_ranks)
    phase_keys = sorted(set.intersection(*(set(profile["phases"]) for profile in profiles)))
    nested_keys = sorted(set.intersection(*(set(profile["nested"]) for profile in profiles)))
    phases = {
        key: summarize_rank_metric(profiles, "phases", key) for key in phase_keys
    }
    nested = {
        key: summarize_rank_metric(profiles, "nested", key) for key in nested_keys
    }
    rank_step_values = [float(profile["step"]["mean_ms"]) for profile in profiles]
    rank_vectors = {
        **{
            f"phase:{key}": [
                float(profile["phases"][key]["mean_ms"]) for profile in profiles
            ]
            for key in phase_keys
        },
        **{
            f"nested:{key}": [
                float(profile["nested"][key]["mean_ms"]) for profile in profiles
            ]
            for key in nested_keys
        },
    }
    correlations = {}
    for label, lhs_key, rhs_key in (
        (
            "fwd_render_vs_bwd_a2a_wait",
            "phase:fwd_render",
            "nested:bwd_a2a_wait",
        ),
        (
            "fwd_preprocess_vs_fwd_a2a_wait",
            "phase:fwd_preprocess",
            "nested:fwd_a2a_wait",
        ),
        (
            "fwd_render_vs_bwd_a2a_collective",
            "phase:fwd_render",
            "nested:bwd_a2a_collective",
        ),
    ):
        if lhs_key in rank_vectors and rhs_key in rank_vectors:
            correlations[label] = pearson(rank_vectors[lhs_key], rank_vectors[rhs_key])
    rank_step_mean = mean(rank_step_values)
    phase_ranking = sorted(
        (
            {
                "phase": key,
                "rank_mean_ms": value["rank_mean_ms"],
                "share_of_rank_step": value["rank_mean_ms"] / rank_step_mean,
            }
            for key, value in phases.items()
        ),
        key=lambda item: (-item["rank_mean_ms"], item["phase"]),
    )
    nested_ranking = sorted(
        (
            {
                "nested": key,
                "rank_mean_ms": value["rank_mean_ms"],
                "share_of_rank_step": value["rank_mean_ms"] / rank_step_mean,
            }
            for key, value in nested.items()
        ),
        key=lambda item: (-item["rank_mean_ms"], item["nested"]),
    )
    finish_control_plane = None
    finish_children = (
        "finish_stats_tensorize",
        "finish_stats_collective",
        "finish_stats_d2h",
    )
    if "finish_stats_allgather" in nested and all(key in nested for key in finish_children):
        total = nested["finish_stats_allgather"]["rank_mean_ms"]
        children = {key: nested[key]["rank_mean_ms"] for key in finish_children}
        remainder = total - sum(children.values())
        if remainder < -1e-3:
            raise RuntimeError(
                f"finish allgather parent is smaller than its children in {path}: "
                f"parent={total} children={children}"
            )
        finish_control_plane = {
            "allgather_parent_rank_mean_ms": total,
            "children_rank_mean_ms": children,
            "parent_minus_children_rank_mean_ms": remainder,
            "warning": "parent span contains the three children; do not add parent and children",
        }
    return {
        "path": str(path),
        "claim_eligible": False,
        "claim_blockers": [
            "single_profile_arm_no_repeat",
            "profile_instrumentation_enabled",
            "formal_correctness_gate_not_evaluated",
        ],
        "contract": contract,
        "critical_step": stats(critical),
        "critical_rank_histogram": dict(sorted(Counter(critical_ranks).items())),
        "all_self_every_rank_step": transport["all_self_every_rank_step"],
        "transport": transport,
        "rank_step_mean_ms": rank_step_mean,
        "rank_step_min_mean_ms": min(rank_step_values),
        "rank_step_max_mean_ms": max(rank_step_values),
        "phases": phases,
        "nested": nested,
        "phase_bottleneck_ranking": phase_ranking,
        "nested_bottleneck_ranking": nested_ranking,
        "finish_control_plane": finish_control_plane,
        "apparent_comm_rank_mean_ms": mean(
            float(profile["comm_mean_ms"]) for profile in profiles
        ),
        "residual_rank_mean_ms": mean(
            float(profile["residual_mean_ms"]) for profile in profiles
        ),
        "rank_correlations": correlations,
    }


def ratios(baseline, candidate):
    phase_common = sorted(set(baseline["phases"]) & set(candidate["phases"]))
    nested_common = sorted(set(baseline["nested"]) & set(candidate["nested"]))
    critical_mean_speedup = (
        baseline["critical_step"]["mean_ms"]
        / candidate["critical_step"]["mean_ms"]
    )
    result = {
        "denominator": baseline["path"],
        "numerator": candidate["path"],
        "denominator_role": baseline["contract"]["role"],
        "candidate_role": candidate["contract"]["role"],
        "comparison_scope": (
            "patched_historical_algorithm_total"
            if baseline["contract"]["role"] == "original"
            else "current_combined_incremental"
        ),
        "claim_eligible": False,
        "claim_blockers": [
            "single_profile_arm_no_repeat",
            "profile_instrumentation_enabled",
            "formal_correctness_gate_not_evaluated",
            *(
                ["patched_historical_tree_not_literal_parent_checkout"]
                if baseline["contract"]["role"] == "original"
                else []
            ),
            *(
                ["diagnostic_profile_role"]
                if candidate["contract"]["role"].endswith(("_imbalance", "_kernels"))
                else []
            ),
        ],
        "critical_mean_speedup": critical_mean_speedup,
        "critical_median_speedup": (
            baseline["critical_step"]["median_ms"]
            / candidate["critical_step"]["median_ms"]
        ),
        "apparent_comm_speedup": (
            baseline["apparent_comm_rank_mean_ms"]
            / candidate["apparent_comm_rank_mean_ms"]
        ),
        "phase_speedups": {
            key: baseline["phases"][key]["rank_mean_ms"]
            / candidate["phases"][key]["rank_mean_ms"]
            for key in phase_common
            if candidate["phases"][key]["rank_mean_ms"] > 0.0
        },
        "nested_speedups": {
            key: baseline["nested"][key]["rank_mean_ms"]
            / candidate["nested"][key]["rank_mean_ms"]
            for key in nested_common
            if candidate["nested"][key]["rank_mean_ms"] > 0.0
        },
    }
    if baseline["contract"]["role"] == "original":
        target = baseline["critical_step"]["mean_ms"] / 3.0
        candidate_mean = candidate["critical_step"]["mean_ms"]
        result["three_x_target"] = {
            "target_candidate_critical_mean_ms": target,
            "candidate_critical_mean_ms": candidate_mean,
            "meets_three_x": critical_mean_speedup >= 3.0,
            "remaining_reduction_ms": max(0.0, candidate_mean - target),
            "incremental_speedup_still_needed": max(1.0, candidate_mean / target),
        }
    return result


def expected_role_flags(role):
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


def validate_success_statuses(label, summary):
    logs = Path(summary["path"]) / "launcher_logs"
    expected_names = {f"node_rank{rank}.status" for rank in range(EXPECTED_NNODES)}
    observed = {path.name for path in logs.glob("node_rank*.status")}
    if observed != expected_names:
        raise RuntimeError(
            f"{label} does not have exactly four node success statuses: {sorted(observed)}"
        )
    failures = {
        name: (logs / name).read_text(encoding="utf-8").strip()
        for name in sorted(expected_names)
        if (logs / name).read_text(encoding="utf-8").strip() != "0"
    }
    if failures:
        raise RuntimeError(f"{label} contains failed node statuses: {failures}")

    completion_path = logs / "profile_completion.json"
    if completion_path.is_symlink() or not completion_path.is_file():
        raise RuntimeError(f"{label} is missing a regular profile completion artifact")
    try:
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"{label} has an invalid profile completion artifact") from error
    contract_path = logs / "launch_contract.txt"
    contract_sha256 = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    expected_completion = {
        "schema": "grendel.comm_bottleneck_4n32.profile_completion.v1",
        "role": summary["contract"]["role"],
        "launch_contract_sha256": contract_sha256,
        "gpu_scan_sha256": summary["contract"]["gpu_scan_sha256"],
        "repo_head": summary["contract"]["repo_head"],
        "repo_tracked_diff_sha256": summary["contract"]["repo_tracked_diff_sha256"],
        "runtime_sha256": summary["contract"]["runtime_sha256"],
        "node_statuses": [0, 0, 0, 0],
    }
    if completion != expected_completion:
        raise RuntimeError(
            f"{label} completion does not bind its final launch contract: "
            + json.dumps(completion, sort_keys=True)
        )


def validate_scan_contract(label, summary, nodes, uuid_rows):
    contract = summary["contract"]
    expected_path = (Path(summary["path"]) / "launcher_logs" / "gpu_scan.json").resolve()
    scan_path = Path(contract["gpu_scan"]).resolve()
    if scan_path != expected_path or not scan_path.is_file():
        raise RuntimeError(
            f"{label} gpu_scan must be the arm-local launcher artifact: {scan_path}"
        )
    payload = json.loads(scan_path.read_text(encoding="utf-8"))
    if payload.get("schema") != "codex.find_available_gpus.v1":
        raise RuntimeError(f"{label} has unexpected gpu scan schema")
    if payload.get("gpu_list_sha256") != contract["gpu_list_sha256"]:
        raise RuntimeError(f"{label} gpu-list hash disagrees with its scan")
    if payload.get("generated_at") != contract["gpu_scan_generated_at"]:
        raise RuntimeError(f"{label} scan timestamp disagrees with its contract")
    observed_scan_sha256 = hashlib.sha256(scan_path.read_bytes()).hexdigest()
    if observed_scan_sha256 != contract["gpu_scan_sha256"]:
        raise RuntimeError(f"{label} raw gpu scan hash disagrees with its contract")
    by_host = {item["host"]: item for item in payload.get("results", [])}
    scan_rows = []
    for host in nodes:
        item = by_host.get(host)
        if item is None:
            raise RuntimeError(f"{label} selected host missing from gpu scan: {host}")
        if item.get("status") != "AVAILABLE" or item.get("safe_gpu_indices") != list(range(8)):
            raise RuntimeError(f"{label} selected a non-AVAILABLE host: {host}")
        if item.get("listener_ports"):
            raise RuntimeError(f"{label} scan found a rendezvous listener on {host}")
        gpus = sorted(item.get("gpus", []), key=lambda value: int(value["index"]))
        if [int(gpu["index"]) for gpu in gpus] != list(range(8)):
            raise RuntimeError(f"{label} scan has an invalid GPU index set on {host}")
        scan_rows.extend(f"{host}:{int(gpu['index'])}:{gpu['uuid']}" for gpu in gpus)
    if scan_rows != uuid_rows:
        raise RuntimeError(f"{label} selected GPU UUIDs disagree with its scan")
    ports = payload.get("thresholds", {}).get("ports")
    if ports != [int(contract["master_port"])]:
        raise RuntimeError(f"{label} scan did not check its exact rendezvous port: {ports}")
    thresholds = payload.get("thresholds", {})
    if thresholds.get("samples") != 3 or thresholds.get("sample_interval_seconds") != 2:
        raise RuntimeError(
            f"{label} scan did not use samples=3 and sample_interval=2: {thresholds}"
        )


def validate_contract_comparability(summaries, baseline_label):
    required_fields = (
        "role",
        "repo",
        "repo_head",
        "repo_tracked_status_count",
        "repo_tracked_status_sha256",
        "repo_tracked_diff_sha256",
        "runtime_untracked_count",
        "launcher_sha256",
        "arguments_sha256",
        "phase_profiler_sha256",
        "general_utils_sha256",
        "train_internal_sha256",
        "renderer_python_sha256",
        "workload_division_sha256",
        "fused_exchange_sha256",
        "gradient_snapshot_sha256",
        "scene_init_sha256",
        "gaussian_model_sha256",
        "rasterizer_sha256",
        "rasterizer_submodule_head",
        "rasterizer_tracked_status_count",
        "rasterizer_untracked_source_count",
        "ssh_port",
        "nodes",
        "master_addr",
        "master_port",
        "nnodes",
        "nproc_per_node",
        "world_size",
        "gpu_list_sha256",
        "gpu_scan_sha256",
        "gpu_scanner_sha256",
        "gpu_scanner_expected_gpus",
        "gpu_scanner_samples",
        "gpu_scanner_sample_interval",
        "gpu_scan_generated_at",
        "gpu_uuid_fingerprint",
        "selected_gpu_uuids",
	        "gpu_scan",
	        "scene_id",
	        "source",
	        "source_images_bin_sha256",
	        "source_cameras_bin_sha256",
	        "raw_source_camera_count",
	        "images",
	        "images_entry_count",
	        "images_symlink_manifest_sha256",
	        "load_ply_path",
	        "load_ply_sha256",
	        "load_ply_vertex_count",
        "iterations",
        "bsz",
	        "num_train_cameras",
	        "num_test_cameras",
	        "eval",
        "profile_warmup_batches",
        "profile_max_batches",
        "normal_dynamic_default",
        "no_heuristics_update",
        "hostname_override_sha256",
        "python_sha256",
        "torchrun_sha256",
        "runtime",
        "runtime_sha256",
        "combined_optimizations",
        "fused_screen_exchange",
        "compact_single_owner_route",
        "profile_imbalance",
        "profile_kernels",
    )
    equal_fields = (
        "nodes",
        "master_addr",
        "nnodes",
        "nproc_per_node",
        "world_size",
        "gpu_list_sha256",
        "gpu_scanner_sha256",
        "gpu_scanner_expected_gpus",
        "gpu_scanner_samples",
        "gpu_scanner_sample_interval",
        "gpu_uuid_fingerprint",
	        "selected_gpu_uuids",
	        "scene_id",
	        "source",
	        "source_images_bin_sha256",
	        "source_cameras_bin_sha256",
	        "raw_source_camera_count",
	        "images",
	        "images_entry_count",
	        "images_symlink_manifest_sha256",
	        "load_ply_path",
	        "load_ply_sha256",
	        "load_ply_vertex_count",
        "iterations",
        "bsz",
	        "num_train_cameras",
	        "num_test_cameras",
	        "eval",
        "profile_warmup_batches",
        "profile_max_batches",
        "normal_dynamic_default",
        "no_heuristics_update",
        "hostname_override_sha256",
        "python_sha256",
        "torchrun_sha256",
        "runtime",
        "runtime_sha256",
        "ssh_port",
        "launcher_sha256",
    )
    missing = {
        label: [field for field in required_fields if field not in summary["contract"]]
        for label, summary in summaries.items()
    }
    missing = {label: values for label, values in missing.items() if values}
    if missing:
        raise RuntimeError(
            "profile arms have incomplete experiment contracts: "
            + json.dumps(missing, sort_keys=True)
        )
    conflicts = {}
    for field in equal_fields:
        values = {
            label: summary["contract"].get(field)
            for label, summary in summaries.items()
            if field in summary["contract"]
        }
        if len(set(values.values())) > 1:
            conflicts[field] = values
    if conflicts:
        raise RuntimeError(
            "profile arms have incompatible experiment contracts: "
            + json.dumps(conflicts, sort_keys=True)
        )
    expected_values = {
        "ssh_port": "36000",
        "nnodes": str(EXPECTED_NNODES),
        "nproc_per_node": str(EXPECTED_NPROC_PER_NODE),
	        "world_size": str(EXPECTED_WORLD_SIZE),
	        "scene_id": EXPECTED_SCENE_ID,
	        "source": EXPECTED_SOURCE,
	        "source_images_bin_sha256": EXPECTED_SOURCE_IMAGES_BIN_SHA256,
	        "source_cameras_bin_sha256": EXPECTED_SOURCE_CAMERAS_BIN_SHA256,
	        "raw_source_camera_count": str(EXPECTED_RAW_SOURCE_CAMERA_COUNT),
	        "images": EXPECTED_IMAGES,
	        "images_entry_count": str(EXPECTED_IMAGE_ENTRY_COUNT),
	        "images_symlink_manifest_sha256": EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256,
	        "load_ply_path": EXPECTED_PLY,
	        "load_ply_sha256": EXPECTED_LOAD_PLY_SHA256,
	        "load_ply_vertex_count": str(EXPECTED_LOAD_PLY_VERTEX_COUNT),
        "iterations": "2048",
        "bsz": "32",
	        "num_train_cameras": "64",
	        "num_test_cameras": "0",
	        "eval": "false",
        "profile_warmup_batches": "20",
        "profile_max_batches": str(EXPECTED_BATCHES),
        "normal_dynamic_default": "true",
        "no_heuristics_update": "false",
        "launcher_sha256": LOCAL_LAUNCHER_SHA256,
        "runtime_untracked_count": "0",
        "rasterizer_tracked_status_count": "0",
        "rasterizer_untracked_source_count": "0",
        "gpu_scanner_expected_gpus": "8",
        "gpu_scanner_samples": "3",
        "gpu_scanner_sample_interval": "2",
    }
    invalid = {}
    for label, summary in summaries.items():
        contract = summary["contract"]
        problems = {
            field: {"expected": expected, "actual": contract[field]}
            for field, expected in expected_values.items()
            if contract[field] != expected
        }
        role = contract["role"]
        if label != role:
            problems["role"] = {"label": label, "contract_role": role}
        if role not in ALLOWED_ROLES:
            problems["role"] = {"allowed": sorted(ALLOWED_ROLES), "actual": role}
        else:
            for field, expected in expected_role_flags(role).items():
                if contract[field] != expected:
                    problems[field] = {"expected": expected, "actual": contract[field]}
            expected_repo = ORIGINAL_REPO if role == "original" else CURRENT_REPO
            expected_rasterizer = (
                ORIGINAL_RASTERIZER if role == "original" else CURRENT_RASTERIZER
            )
            if contract["repo"] != expected_repo:
                problems["repo"] = {"expected": expected_repo, "actual": contract["repo"]}
            if contract["rasterizer_sha256"] != expected_rasterizer:
                problems["rasterizer_sha256"] = {
                    "expected": expected_rasterizer,
                    "actual": contract["rasterizer_sha256"],
                }
            if role == "original" and contract["repo_head"] != ORIGINAL_HEAD:
                problems["repo_head"] = {
                    "expected": ORIGINAL_HEAD,
                    "actual": contract["repo_head"],
                }
            if role == "original":
                for field, expected in ORIGINAL_CODE_IDENTITY.items():
                    if contract[field] != expected:
                        problems[field] = {
                            "expected": expected,
                            "actual": contract[field],
                        }
        if not GIT_HEAD_RE.fullmatch(contract["repo_head"]):
            problems["repo_head_format"] = contract["repo_head"]
        if not GIT_HEAD_RE.fullmatch(contract["rasterizer_submodule_head"]):
            problems["rasterizer_submodule_head_format"] = contract[
                "rasterizer_submodule_head"
            ]
        sha_fields = (
            "repo_tracked_status_sha256",
            "repo_tracked_diff_sha256",
            "launcher_sha256",
            "arguments_sha256",
            "phase_profiler_sha256",
            "general_utils_sha256",
            "train_internal_sha256",
            "renderer_python_sha256",
            "workload_division_sha256",
            "scene_init_sha256",
            "gaussian_model_sha256",
            "rasterizer_sha256",
            "hostname_override_sha256",
            "python_sha256",
            "torchrun_sha256",
            "gpu_list_sha256",
            "gpu_scan_sha256",
            "gpu_scanner_sha256",
	            "gpu_uuid_fingerprint",
	            "source_images_bin_sha256",
	            "source_cameras_bin_sha256",
	            "images_symlink_manifest_sha256",
	            "load_ply_sha256",
            "runtime_sha256",
        )
        invalid_hashes = [field for field in sha_fields if not SHA256_RE.fullmatch(contract[field])]
        for field in ("fused_exchange_sha256", "gradient_snapshot_sha256"):
            if contract[field] != "MISSING" and not SHA256_RE.fullmatch(contract[field]):
                invalid_hashes.append(field)
        if invalid_hashes:
            problems["invalid_sha256_fields"] = sorted(invalid_hashes)
        try:
            if int(contract["repo_tracked_status_count"]) < 0:
                raise ValueError
            master_port = int(contract["master_port"])
            if not 1024 <= master_port <= 65535:
                raise ValueError
            json.loads(contract["runtime"])
        except (ValueError, json.JSONDecodeError):
            problems["scalar_schema"] = "invalid status count, master port, or runtime JSON"
        try:
            nnodes = int(contract["nnodes"])
            nproc_per_node = int(contract["nproc_per_node"])
        except ValueError:
            problems["topology"] = "nnodes and nproc_per_node must be integers"
        else:
            nodes = contract["nodes"].split()
            uuid_rows = contract["selected_gpu_uuids"].split("|")
            if nnodes != EXPECTED_NNODES or nproc_per_node != EXPECTED_NPROC_PER_NODE:
                problems["topology"] = {
                    "expected": [EXPECTED_NNODES, EXPECTED_NPROC_PER_NODE],
                    "nnodes": nnodes,
                    "nproc_per_node": nproc_per_node,
                }
            if len(nodes) != nnodes:
                problems["nodes"] = {
                    "expected_count": nnodes,
                    "actual": nodes,
                }
            if len(nodes) != len(set(nodes)):
                problems["nodes_unique"] = nodes
            if nodes and contract["master_addr"] != nodes[0]:
                problems["master_addr"] = {
                    "expected": nodes[0],
                    "actual": contract["master_addr"],
                }
            if len(uuid_rows) != EXPECTED_WORLD_SIZE:
                problems["selected_gpu_uuids"] = {
                    "expected_count": EXPECTED_WORLD_SIZE,
                    "actual_count": len(uuid_rows),
                }
            else:
                expected_pairs = [(host, index) for host in nodes for index in range(8)]
                parsed_rows = []
                uuids = []
                try:
                    for row in uuid_rows:
                        host, index, uuid = row.split(":", 2)
                        parsed_rows.append((host, int(index)))
                        uuids.append(uuid)
                except ValueError:
                    problems["selected_gpu_uuids_schema"] = uuid_rows
                else:
                    if parsed_rows != expected_pairs or len(set(uuids)) != EXPECTED_WORLD_SIZE:
                        problems["selected_gpu_uuids_schema"] = uuid_rows
                    observed_fingerprint = hashlib.sha256(
                        contract["selected_gpu_uuids"].encode("ascii")
                    ).hexdigest()
                    if observed_fingerprint != contract["gpu_uuid_fingerprint"]:
                        problems["gpu_uuid_fingerprint"] = {
                            "expected": observed_fingerprint,
                            "actual": contract["gpu_uuid_fingerprint"],
                        }
        if not problems:
            validate_success_statuses(label, summary)
            validate_scan_contract(label, summary, nodes, uuid_rows)
        if problems:
            invalid[label] = problems
    if invalid:
        raise RuntimeError(
            "profile arms violate the frozen experiment contract: "
            + json.dumps(invalid, sort_keys=True)
        )
    code_identity_fields = (
        "repo_head",
        "repo_tracked_status_count",
        "repo_tracked_status_sha256",
        "repo_tracked_diff_sha256",
        "arguments_sha256",
        "phase_profiler_sha256",
        "general_utils_sha256",
        "train_internal_sha256",
        "renderer_python_sha256",
        "workload_division_sha256",
        "fused_exchange_sha256",
        "gradient_snapshot_sha256",
        "scene_init_sha256",
        "gaussian_model_sha256",
        "rasterizer_sha256",
        "rasterizer_submodule_head",
    )
    code_conflicts = {}
    for family, selected in (
        (
            "original",
            {label: value for label, value in summaries.items() if value["contract"]["role"] == "original"},
        ),
        (
            "current",
            {label: value for label, value in summaries.items() if value["contract"]["role"] != "original"},
        ),
    ):
        for field in code_identity_fields:
            values = {label: summary["contract"][field] for label, summary in selected.items()}
            if len(set(values.values())) > 1:
                code_conflicts[f"{family}:{field}"] = values
    if code_conflicts:
        raise RuntimeError(
            "profile arms changed code identity within a comparison family: "
            + json.dumps(code_conflicts, sort_keys=True)
        )
    phase_schemas = {label: sorted(summary["phases"]) for label, summary in summaries.items()}
    if len({tuple(value) for value in phase_schemas.values()}) != 1:
        raise RuntimeError(
            "profile arms have incompatible phase schemas: "
            + json.dumps(phase_schemas, sort_keys=True)
        )
    for label, summary in summaries.items():
        role = summary["contract"]["role"]
        phase_keys = set(summary["phases"])
        nested_keys = set(summary["nested"])
        if phase_keys != CORE_PHASES:
            raise RuntimeError(
                f"{label} has invalid exact phase schema: "
                f"missing={sorted(CORE_PHASES - phase_keys)} "
                f"unexpected={sorted(phase_keys - CORE_PHASES)}"
            )
        required_nested = set(CORE_NESTED)
        allowed_nested = set(CORE_NESTED)
        if role != "original":
            required_nested |= FINISH_NESTED_REQUIRED
            allowed_nested |= FINISH_NESTED_REQUIRED | FINISH_NESTED_OPTIONAL
        if role.endswith("_imbalance"):
            required_nested |= WAIT_NESTED
            allowed_nested |= WAIT_NESTED
        missing_nested = required_nested - nested_keys
        unexpected_nested = nested_keys - allowed_nested
        if missing_nested or unexpected_nested:
            raise RuntimeError(
                f"{label} has invalid nested schema: missing={sorted(missing_nested)} "
                f"unexpected={sorted(unexpected_nested)}"
            )
    if summaries[baseline_label]["contract"]["role"] != baseline_label:
        raise RuntimeError(f"baseline label/role mismatch: {baseline_label}")
    if summaries[baseline_label]["contract"]["role"] == "combined":
        reverse_originals = sorted(
            label
            for label, summary in summaries.items()
            if label != baseline_label and summary["contract"]["role"] == "original"
        )
        if reverse_originals:
            raise RuntimeError(
                "reverse combined -> original comparisons are forbidden; "
                f"original candidates={reverse_originals}"
            )
    return {
        "required_contract_fields": list(required_fields),
        "required_equal_fields": list(equal_fields),
        "required_same_family_code_fields": list(code_identity_fields),
        "complete": not missing,
        "missing_by_arm": missing,
        "conflicts": conflicts,
    }


def main():
    cli = parse_args()
    arms = dict(parse_arm(value) for value in cli.arm)
    if len(arms) != len(cli.arm):
        raise SystemExit("arm labels must be unique")
    if len(set(arms.values())) != len(arms):
        raise SystemExit("arm paths must be unique")
    summaries = {label: arm_summary(path) for label, path in arms.items()}
    baseline_label = cli.baseline
    if baseline_label not in summaries:
        raise SystemExit(f"unknown baseline label: {baseline_label}")
    comparability = validate_contract_comparability(summaries, baseline_label)
    output = {
        "claim_eligible": False,
        "claim_blockers": [
            "single_profile_arm_no_repeat",
            "profile_instrumentation_enabled",
            "formal_correctness_gate_not_evaluated",
        ],
	        "contract": {
	            "scene_id": EXPECTED_SCENE_ID,
	            "source": EXPECTED_SOURCE,
	            "images": EXPECTED_IMAGES,
	            "raw_source_camera_count": EXPECTED_RAW_SOURCE_CAMERA_COUNT,
	            "num_train_cameras": 64,
	            "load_ply_path": EXPECTED_PLY,
	            "load_ply_vertex_count": EXPECTED_LOAD_PLY_VERTEX_COUNT,
	            "world_size": EXPECTED_WORLD_SIZE,
            "nnodes": EXPECTED_NNODES,
            "nproc_per_node": EXPECTED_NPROC_PER_NODE,
            "batches_per_rank": EXPECTED_BATCHES,
            "critical_step_definition": "per batch max(step_ms over all ranks)",
            "imbalance_profiles_are_diagnostic_only": True,
            "historical_original_parent_head": HISTORICAL_ORIGINAL_PARENT_HEAD,
            "original_profile_patch_boundary": ORIGINAL_PROFILE_PATCH_BOUNDARY,
            "profile_claim_eligible": False,
            "profile_claim_blockers": [
                "single_profile_arm_no_repeat",
                "profile_instrumentation_enabled",
                "formal_correctness_gate_not_evaluated",
            ],
        },
        "contract_comparability": comparability,
        "arms": summaries,
        "comparisons_to_baseline": {
            label: ratios(summaries[baseline_label], summary)
            for label, summary in summaries.items()
            if label != baseline_label
        },
    }
    rendered = json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if cli.output:
        if cli.output.exists() or cli.output.is_symlink():
            raise SystemExit(f"refusing to overwrite analysis output: {cli.output}")
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=cli.output.parent,
            prefix=f".{cli.output.name}.tmp.",
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(rendered)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(temporary, cli.output)
            except FileExistsError as error:
                raise SystemExit(
                    f"refusing to overwrite analysis output: {cli.output}"
                ) from error
            directory_fd = os.open(cli.output.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
