#!/usr/bin/env python3
"""Fail-closed CPU analyzer for the frozen 4n32 gradient contract.

This tool intentionally analyzes correctness artifacts only.  It requires four
distinct B1/C1/C2/B2 arms and the complete 32-rank snapshot matrix before it
computes any comparison.  Exit status 0 means both numerical gates pass, 1
means the artifacts are valid but at least one gate fails, and 2 means the
artifact contract is incomplete or inconsistent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch


OUTPUT_SCHEMA = "grendel.comm_bottleneck_4n32.gradient_correctness.v1"
SNAPSHOT_SCHEMA = "grendel.gaussian_gradient_snapshot.v1"
SNAPSHOT_STAGE = "post_bsz_pre_step"
LAUNCH_CONTRACT_SCHEMA = "grendel.comm_bottleneck_4n32.correctness_launch.v2"
COMPLETION_SCHEMA = "grendel.comm_bottleneck_4n32.correctness_completion.v1"
RUNTIME_PROVENANCE_SCHEMA = (
    "grendel.comm_bottleneck_4n32.correctness_runtime_provenance.v1"
)
ROLES = ("B1", "C1", "C2", "B2")
EXPECTED_WORLD_SIZE = 32
EXPECTED_BATCH_SIZE = 32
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
EXPECTED_RANKS = tuple(range(EXPECTED_WORLD_SIZE))
# With bsz=32 the training loop visits exactly 1 + 32*k.  The old 2n16
# contract used 1009 because bsz=16; 1009 is unreachable in this 4n32 run.
EXPECTED_ITERATIONS = (1, 513, 993, 1025)
EXPECTED_FIELDS = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")
EXPECTED_DTYPE = torch.float32
EXPECTED_FIELD_SUFFIXES = {
    "xyz": (3,),
    "f_dc": (1, 3),
    "f_rest": (15, 3),
    "opacity": (1,),
    "scaling": (3,),
    "rotation": (4,),
}
IDENTITY_KEYS = (
    "sequence_id",
    "arm_role",
    "run_id",
    "implementation_sha256",
    "launch_contract_sha256",
)
ROLE_SEQUENCE_INDEX = {role: index for index, role in enumerate(ROLES)}
SAFE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
PAIR_MEMBERS = {
    "B1_vs_B2": ("B1", "B2"),
    "C1_vs_C2": ("C1", "C2"),
    "B1_vs_C1": ("B1", "C1"),
    "B2_vs_C2": ("B2", "C2"),
}
CROSS_ARM_PAIRS = ("B1_vs_C1", "B2_vs_C2")
CANDIDATE_REPEAT_PAIRS = ("C1_vs_C2",)


class ContractError(RuntimeError):
    """A missing, ambiguous, unsafe, or inconsistent correctness artifact."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a frozen 32-rank B1-C1-C2-B2 gradient contract against "
            "the per-key B1/B2 baseline-repeat envelope."
        )
    )
    for role in ROLES:
        parser.add_argument(
            f"--{role.lower()}",
            type=Path,
            required=True,
            metavar="ARM_DIR",
            help=f"complete {role} correctness arm",
        )
    parser.add_argument(
        "--output",
        type=Path,
        help="write JSON here; an existing path is never overwritten",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="number of worst failures retained per gate (default: 20)",
    )
    return parser.parse_args(argv)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _stat_signature(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_mode,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )


def parse_json_object_bytes(
    raw: bytes, *, path: Path, description: str
) -> dict[str, Any]:
    try:
        value = json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_strict_json_object,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ContractError(f"invalid {description} {path}: {error}") from error
    require(type(value) is dict, f"{description} is not an object: {path}")
    return value


def read_json_stable(path: Path) -> dict[str, Any]:
    raw = read_bytes_stable(path, description="snapshot manifest")
    return parse_json_object_bytes(raw, path=path, description="snapshot manifest")


def read_bytes_stable(path: Path, *, description: str) -> bytes:
    require(path.is_file(), f"missing required {description}: {path}")
    require(not path.is_symlink(), f"{description} must not be a symlink: {path}")
    before = _stat_signature(path)
    try:
        value = path.read_bytes()
    except OSError as error:
        raise ContractError(f"failed to read {description} {path}: {error}") from error
    after = _stat_signature(path)
    require(before == after, f"{description} changed while being read: {path}")
    return value


def sha256_file_stable(path: Path, *, description: str) -> str:
    require(path.is_file(), f"missing required {description}: {path}")
    require(not path.is_symlink(), f"{description} must not be a symlink: {path}")
    before = _stat_signature(path)
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(8 * 1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as error:
        raise ContractError(f"failed to hash {description} {path}: {error}") from error
    after = _stat_signature(path)
    require(before == after, f"{description} changed while being hashed: {path}")
    return digest.hexdigest()


def torch_load_stable(path: Path) -> dict[str, Any]:
    require(path.is_file(), f"missing required tensor dump: {path}")
    require(not path.is_symlink(), f"snapshot tensor must not be a symlink: {path}")
    before = _stat_signature(path)
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ContractError(f"safe CPU tensor load failed for {path}: {error}") from error
    after = _stat_signature(path)
    require(before == after, f"snapshot tensor changed while being loaded: {path}")
    require(isinstance(value, dict), f"snapshot tensor payload is not an object: {path}")
    return value


def strict_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(actual) is dict:
        return set(actual) == set(expected) and all(
            strict_equal(actual[key], expected[key]) for key in actual
        )
    if type(actual) is list:
        return len(actual) == len(expected) and all(
            strict_equal(lhs, rhs) for lhs, rhs in zip(actual, expected)
        )
    return actual == expected


def exact_int(value: Any, *, context: str) -> int:
    require(type(value) is int, f"expected exact integer at {context}: {value!r}")
    return value


def exact_string(value: Any, *, context: str) -> str:
    require(type(value) is str, f"expected exact string at {context}: {value!r}")
    return value


def validate_safe_id(value: Any, *, context: str) -> str:
    result = exact_string(value, context=context)
    require(SAFE_ID_PATTERN.fullmatch(result) is not None, f"invalid ID at {context}")
    return result


def validate_sha256(value: Any, *, context: str) -> str:
    result = exact_string(value, context=context)
    require(
        SHA256_PATTERN.fullmatch(result) is not None,
        f"expected lowercase SHA256 at {context}: {result!r}",
    )
    return result


def parse_utc_timestamp(value: Any, *, context: str) -> datetime:
    text = exact_string(value, context=context)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ContractError(f"invalid RFC3339 timestamp at {context}: {text!r}") from error
    require(
        parsed.tzinfo is not None and parsed.utcoffset() == timezone.utc.utcoffset(parsed),
        f"timestamp is not UTC at {context}: {text!r}",
    )
    return parsed


def _validate_role_flags(value: Any, *, context: str) -> dict[str, Any]:
    require(type(value) is dict and value, f"{context} must be a non-empty object")
    for key, item in value.items():
        require(
            type(key) is str and SAFE_ID_PATTERN.fullmatch(key) is not None,
            f"invalid role flag name at {context}: {key!r}",
        )
        require(
            type(item) in (bool, int, float, str) and not (
                type(item) is float and not math.isfinite(item)
            ),
            f"invalid role flag value at {context}.{key}: {item!r}",
        )
    return value


def implementation_fingerprint(contract: Mapping[str, Any]) -> str:
    payload = {
        key: contract[key]
        for key in (
            "repo_head",
            "git_diff_sha256",
            "rasterizer_sha256",
            "gradient_snapshot_sha256",
            "train_internal_sha256",
            "implementation",
            "role_flags",
        )
    }
    rendered = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def load_launch_contract(arm: Path, role: str) -> tuple[dict[str, Any], dict[str, str]]:
    launcher_dir = arm / "launcher_logs"
    require(
        launcher_dir.is_dir() and not launcher_dir.is_symlink(),
        f"{role}: missing regular launcher_logs directory: {launcher_dir}",
    )
    path = launcher_dir / "correctness_launch_contract.json"
    raw = read_bytes_stable(path, description=f"{role} correctness launch contract")
    contract_sha256 = hashlib.sha256(raw).hexdigest()
    contract = parse_json_object_bytes(
        raw, path=path, description=f"{role} correctness launch contract"
    )
    expected_keys = {
        "schema",
        "sequence_id",
        "sequence_index",
        "arm_role",
        "run_id",
        "repo_path",
        "repo_head",
        "git_diff_sha256",
        "rasterizer_sha256",
        "gradient_snapshot_sha256",
        "train_internal_sha256",
        "launcher_sha256",
        "implementation",
        "role_flags",
	        "implementation_sha256",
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
	        "source_train_camera_count",
	        "eval",
	        "num_test_cameras",
        "gpu_scan_sha256",
        "gpu_uuid_fingerprint_sha256",
        "runtime_provenance_sha256",
        "started_at_utc",
        "previous_arm_completion_sha256",
        "world_size",
        "nodes",
        "gpus_per_node",
        "batch_size",
        "snapshot_iterations",
        "snapshot_mode",
        "snapshot_stage",
        "fields",
        "dtype",
        "field_suffixes",
        "normal_dynamic_default",
        "no_heuristics_update",
        "disable_auto_densification",
    }
    require(
        set(contract) == expected_keys,
        f"{role}: correctness launch contract key set mismatch: "
        f"missing={sorted(expected_keys - set(contract))} "
        f"extra={sorted(set(contract) - expected_keys)}",
    )
    require(
        contract["schema"] == LAUNCH_CONTRACT_SCHEMA,
        f"{role}: bad correctness launch contract schema: {path}",
    )
    sequence_id = validate_safe_id(contract["sequence_id"], context=f"{path}.sequence_id")
    run_id = validate_safe_id(contract["run_id"], context=f"{path}.run_id")
    require(contract["arm_role"] == role, f"{role}: launch contract arm_role mismatch")
    require(
        exact_int(contract["sequence_index"], context=f"{path}.sequence_index")
        == ROLE_SEQUENCE_INDEX[role],
        f"{role}: launch contract sequence index mismatch",
    )
    repo_head = exact_string(contract["repo_head"], context=f"{path}.repo_head")
    require(re.fullmatch(r"[0-9a-f]{40}", repo_head) is not None, f"{role}: invalid repo HEAD")
    repo_path = exact_string(contract["repo_path"], context=f"{path}.repo_path")
    require(repo_path.startswith("/"), f"{role}: repo_path must be absolute")
    for key in (
        "git_diff_sha256",
        "rasterizer_sha256",
        "gradient_snapshot_sha256",
        "train_internal_sha256",
        "launcher_sha256",
	        "implementation_sha256",
	        "source_images_bin_sha256",
	        "source_cameras_bin_sha256",
	        "images_symlink_manifest_sha256",
	        "load_ply_sha256",
        "gpu_scan_sha256",
        "gpu_uuid_fingerprint_sha256",
        "runtime_provenance_sha256",
        "previous_arm_completion_sha256",
    ):
        validate_sha256(contract[key], context=f"{path}.{key}")
    implementation = exact_string(
        contract["implementation"], context=f"{path}.implementation"
    )
    expected_implementations = (
        ("combined",) if role in ("B1", "B2") else ("fused", "route", "sage")
    )
    require(
        implementation in expected_implementations,
        f"{role}: invalid implementation {implementation!r}",
    )
    role_flags = _validate_role_flags(
        contract["role_flags"], context=f"{path}.role_flags"
    )
    expected_role_flags = {
        "combined": {
            "combined_optimizations": True,
            "fused_screen_exchange": False,
            "compact_single_owner_route": False,
        },
        "fused": {
            "combined_optimizations": True,
            "fused_screen_exchange": True,
            "compact_single_owner_route": False,
        },
        "route": {
            "combined_optimizations": True,
            "fused_screen_exchange": False,
            "compact_single_owner_route": True,
        },
        "sage": {
            "combined_optimizations": True,
            "fused_screen_exchange": True,
            "compact_single_owner_route": True,
        },
    }
    require(
        strict_equal(role_flags, expected_role_flags[implementation]),
        f"{role}: role_flags do not match implementation {implementation}",
    )
    require(
        contract["implementation_sha256"] == implementation_fingerprint(contract),
        f"{role}: implementation SHA256 does not bind code and role flags",
    )
    for key in ("source", "images", "load_ply_path"):
        value = exact_string(contract[key], context=f"{path}.{key}")
        require(value.startswith("/"), f"{role}: {key} must be an absolute path")
    expected_scene_values = {
        "scene_id": EXPECTED_SCENE_ID,
        "source": EXPECTED_SOURCE,
        "source_images_bin_sha256": EXPECTED_SOURCE_IMAGES_BIN_SHA256,
        "source_cameras_bin_sha256": EXPECTED_SOURCE_CAMERAS_BIN_SHA256,
        "raw_source_camera_count": EXPECTED_RAW_SOURCE_CAMERA_COUNT,
        "images": EXPECTED_IMAGES,
        "images_entry_count": EXPECTED_IMAGE_ENTRY_COUNT,
        "images_symlink_manifest_sha256": EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256,
        "load_ply_path": EXPECTED_PLY,
        "load_ply_sha256": EXPECTED_LOAD_PLY_SHA256,
        "load_ply_vertex_count": EXPECTED_LOAD_PLY_VERTEX_COUNT,
        "source_train_camera_count": 64,
    }
    for key, expected in expected_scene_values.items():
        require(
            strict_equal(contract[key], expected),
            f"{role}: frozen H3DGS Campus contract mismatch for {key}: "
            f"expected={expected!r} actual={contract[key]!r}",
        )
    require(
        exact_int(
            contract["load_ply_vertex_count"],
            context=f"{path}.load_ply_vertex_count",
        )
        > 0,
        f"{role}: load_ply_vertex_count must be positive",
    )
    require(
        exact_int(
            contract["source_train_camera_count"],
            context=f"{path}.source_train_camera_count",
        )
        == 64,
        f"{role}: source_train_camera_count is not 64",
    )
    require(contract["eval"] is False, f"{role}: Campus contract must use eval=false")
    require(
        exact_int(contract["num_test_cameras"], context=f"{path}.num_test_cameras") == 0,
        f"{role}: num_test_cameras is not 0",
    )
    parse_utc_timestamp(contract["started_at_utc"], context=f"{path}.started_at_utc")
    validate_runtime_provenance(arm, role, contract)
    require(
        exact_int(contract["world_size"], context=f"{path}.world_size")
        == EXPECTED_WORLD_SIZE,
        f"{role}: launch contract world_size is not 32",
    )
    nodes = contract["nodes"]
    require(
        type(nodes) is list
        and len(nodes) == 4
        and all(type(node) is str and node for node in nodes)
        and len(set(nodes)) == 4,
        f"{role}: launch contract must name four unique nodes",
    )
    require(
        exact_int(contract["gpus_per_node"], context=f"{path}.gpus_per_node") == 8,
        f"{role}: launch contract gpus_per_node is not 8",
    )
    require(
        exact_int(contract["batch_size"], context=f"{path}.batch_size")
        == EXPECTED_BATCH_SIZE,
        f"{role}: launch contract batch_size is not 32",
    )
    require(
        strict_equal(contract["snapshot_iterations"], list(EXPECTED_ITERATIONS)),
        f"{role}: launch contract snapshot iterations mismatch",
    )
    require(contract["snapshot_mode"] == "dump", f"{role}: snapshot mode is not dump")
    require(
        contract["snapshot_stage"] == SNAPSHOT_STAGE,
        f"{role}: snapshot stage mismatch",
    )
    require(
        strict_equal(contract["fields"], list(EXPECTED_FIELDS)),
        f"{role}: launch contract field order mismatch",
    )
    require(contract["dtype"] == str(EXPECTED_DTYPE), f"{role}: dtype is not torch.float32")
    expected_suffixes = {
        field: list(suffix) for field, suffix in EXPECTED_FIELD_SUFFIXES.items()
    }
    require(
        strict_equal(contract["field_suffixes"], expected_suffixes),
        f"{role}: launch contract field suffixes mismatch",
    )
    require(
        contract["normal_dynamic_default"] is True,
        f"{role}: launch contract is not normal dynamic default",
    )
    require(
        contract["no_heuristics_update"] is False,
        f"{role}: no_heuristics_update is forbidden in the main correctness contract",
    )
    require(
        contract["disable_auto_densification"] is True,
        f"{role}: gradient contract requires disabled auto densification",
    )
    identity = {
        "sequence_id": sequence_id,
        "arm_role": role,
        "run_id": run_id,
        "implementation_sha256": contract["implementation_sha256"],
        "launch_contract_sha256": contract_sha256,
    }
    return contract, identity


def validate_runtime_provenance(
    arm: Path, role: str, launch_contract: Mapping[str, Any]
) -> None:
    path = arm / "launcher_logs" / "correctness_runtime_provenance.json"
    raw = read_bytes_stable(path, description=f"{role} correctness runtime provenance")
    require(
        hashlib.sha256(raw).hexdigest() == launch_contract["runtime_provenance_sha256"],
        f"{role}: runtime provenance SHA256 mismatch",
    )
    value = parse_json_object_bytes(
        raw, path=path, description=f"{role} correctness runtime provenance"
    )
    expected_keys = {
        "schema",
        "master_addr",
        "master_port",
        "ssh_port",
        "nodes",
        "gpu_list_path",
        "gpu_list_sha256",
        "gpu_scan_path",
        "gpu_scan_sha256",
        "gpu_scan_generated_at",
        "selected_gpu_uuid_rows",
        "gpu_uuid_fingerprint_sha256",
        "repo_path",
        "rasterizer_path",
        "rasterizer_sha256",
        "hostname_override_path",
        "hostname_override_sha256",
        "python_path",
        "python_sha256",
        "torchrun_path",
        "torchrun_sha256",
        "runtime",
    }
    require(
        set(value) == expected_keys,
        f"{role}: runtime provenance key set mismatch: "
        f"missing={sorted(expected_keys - set(value))} "
        f"extra={sorted(set(value) - expected_keys)}",
    )
    require(
        value["schema"] == RUNTIME_PROVENANCE_SCHEMA,
        f"{role}: bad runtime provenance schema",
    )
    nodes = value["nodes"]
    require(
        strict_equal(nodes, launch_contract["nodes"]),
        f"{role}: runtime provenance node list mismatch",
    )
    require(value["master_addr"] == nodes[0], f"{role}: master_addr is not node 0")
    master_port = exact_int(value["master_port"], context=f"{path}.master_port")
    require(1024 <= master_port <= 65535, f"{role}: invalid master_port")
    require(
        exact_int(value["ssh_port"], context=f"{path}.ssh_port") == 36000,
        f"{role}: runtime provenance SSH port is not 36000",
    )
    for key in (
        "gpu_list_sha256",
        "gpu_scan_sha256",
        "gpu_uuid_fingerprint_sha256",
        "rasterizer_sha256",
        "hostname_override_sha256",
        "python_sha256",
        "torchrun_sha256",
    ):
        validate_sha256(value[key], context=f"{path}.{key}")
    for key in (
        "gpu_list_path",
        "gpu_scan_path",
        "repo_path",
        "rasterizer_path",
        "hostname_override_path",
        "python_path",
        "torchrun_path",
    ):
        resolved = exact_string(value[key], context=f"{path}.{key}")
        require(resolved.startswith("/"), f"{role}: {key} must be absolute")
    require(
        value["repo_path"] == launch_contract["repo_path"],
        f"{role}: runtime repo_path mismatch",
    )
    require(
        value["gpu_scan_sha256"] == launch_contract["gpu_scan_sha256"],
        f"{role}: runtime gpu_scan_sha256 mismatch",
    )
    require(
        value["gpu_uuid_fingerprint_sha256"]
        == launch_contract["gpu_uuid_fingerprint_sha256"],
        f"{role}: runtime GPU UUID fingerprint mismatch",
    )
    require(
        value["rasterizer_sha256"] == launch_contract["rasterizer_sha256"],
        f"{role}: runtime rasterizer SHA256 mismatch",
    )
    require(
        sha256_file_stable(
            Path(value["gpu_list_path"]), description=f"{role} GPU inventory"
        )
        == value["gpu_list_sha256"],
        f"{role}: GPU inventory SHA256 mismatch",
    )
    require(
        Path(value["repo_path"]).is_dir(),
        f"{role}: runtime repo_path is not a directory",
    )
    scan_path = Path(value["gpu_scan_path"])
    scan_raw = read_bytes_stable(scan_path, description=f"{role} arm-local live GPU scan")
    require(
        hashlib.sha256(scan_raw).hexdigest() == value["gpu_scan_sha256"],
        f"{role}: arm-local live GPU scan SHA256 mismatch",
    )
    scan = parse_json_object_bytes(
        scan_raw, path=scan_path, description=f"{role} arm-local live GPU scan"
    )
    require(
        scan.get("schema") == "codex.find_available_gpus.v1",
        f"{role}: unexpected live GPU scan schema",
    )
    require(
        scan.get("gpu_list") == value["gpu_list_path"]
        and scan.get("gpu_list_sha256") == value["gpu_list_sha256"],
        f"{role}: live GPU scan inventory identity mismatch",
    )
    require(
        scan.get("generated_at") == value["gpu_scan_generated_at"],
        f"{role}: live GPU scan timestamp mismatch",
    )
    scan_results = scan.get("results")
    require(type(scan_results) is list, f"{role}: live GPU scan results are invalid")
    by_host = {
        item.get("host"): item
        for item in scan_results
        if type(item) is dict and type(item.get("host")) is str
    }
    require(
        all(host in by_host for host in launch_contract["nodes"]),
        f"{role}: selected hosts are missing from the live GPU scan",
    )
    rows = value["selected_gpu_uuid_rows"]
    require(type(rows) is list and len(rows) == 32, f"{role}: need 32 GPU UUID rows")
    expected_host_indices = [
        (host, index) for host in launch_contract["nodes"] for index in range(8)
    ]
    actual_host_indices = []
    uuids = []
    for row in rows:
        require(type(row) is str, f"{role}: GPU UUID row is not a string")
        pieces = row.split(":", 2)
        require(len(pieces) == 3, f"{role}: invalid GPU UUID row: {row!r}")
        host, raw_index, uuid = pieces
        try:
            index = int(raw_index)
        except ValueError as error:
            raise ContractError(f"{role}: invalid GPU index in row {row!r}") from error
        require(
            re.fullmatch(r"GPU-[0-9A-Fa-f-]+", uuid) is not None,
            f"{role}: invalid GPU UUID in row {row!r}",
        )
        actual_host_indices.append((host, index))
        uuids.append(uuid)
    require(
        actual_host_indices == expected_host_indices,
        f"{role}: GPU UUID rows do not cover nodes in rank order with indices 0..7",
    )
    require(len(set(uuids)) == 32, f"{role}: selected GPU UUIDs are not globally unique")
    actual_fingerprint = hashlib.sha256("|".join(rows).encode("utf-8")).hexdigest()
    require(
        actual_fingerprint == value["gpu_uuid_fingerprint_sha256"],
        f"{role}: canonical selected GPU UUID fingerprint mismatch",
    )
    row_uuid_by_host_index = {
        host_index: uuid for host_index, uuid in zip(actual_host_indices, uuids)
    }
    for host in launch_contract["nodes"]:
        item = by_host[host]
        require(
            item.get("status") == "AVAILABLE"
            and strict_equal(item.get("safe_gpu_indices"), list(range(8)))
            and strict_equal(item.get("listener_ports"), []),
            f"{role}: selected host was not AVAILABLE 0..7 with a free port: {host}",
        )
        gpus = item.get("gpus")
        require(type(gpus) is list and len(gpus) == 8, f"{role}: invalid GPU rows for {host}")
        sorted_gpus = sorted(
            gpus,
            key=lambda gpu: exact_int(
                gpu.get("index"), context=f"{scan_path}.{host}.gpu.index"
            ),
        )
        require(
            [gpu.get("index") for gpu in sorted_gpus] == list(range(8)),
            f"{role}: live scan GPU indices are not 0..7 for {host}",
        )
        for gpu in sorted_gpus:
            require(
                gpu.get("uuid") == row_uuid_by_host_index[(host, gpu["index"])],
                f"{role}: live scan GPU UUID does not match selected row for "
                f"{host}:{gpu['index']}",
            )
    for path_key, sha_key in (
        ("rasterizer_path", "rasterizer_sha256"),
        ("hostname_override_path", "hostname_override_sha256"),
        ("python_path", "python_sha256"),
        ("torchrun_path", "torchrun_sha256"),
    ):
        require(
            sha256_file_stable(
                Path(value[path_key]), description=f"{role} runtime {path_key}"
            )
            == value[sha_key],
            f"{role}: actual {path_key} does not match {sha_key}",
        )
    runtime = value["runtime"]
    require(
        type(runtime) is dict
        and set(runtime) == {"python", "torch", "torch_cuda"}
        and all(type(item) is str and item for item in runtime.values()),
        f"{role}: invalid runtime version object",
    )
    parse_utc_timestamp(
        value["gpu_scan_generated_at"], context=f"{path}.gpu_scan_generated_at"
    )


def load_completion_contract(
    arm: Path,
    role: str,
    launch_contract: Mapping[str, Any],
    identity: Mapping[str, str],
) -> tuple[dict[str, Any], str]:
    path = arm / "launcher_logs" / "correctness_completion.json"
    raw = read_bytes_stable(path, description=f"{role} correctness completion")
    completion_sha256 = hashlib.sha256(raw).hexdigest()
    value = parse_json_object_bytes(
        raw, path=path, description=f"{role} correctness completion"
    )
    expected_keys = {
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
    require(
        set(value) == expected_keys,
        f"{role}: correctness completion key set mismatch: "
        f"missing={sorted(expected_keys - set(value))} "
        f"extra={sorted(set(value) - expected_keys)}",
    )
    require(value["schema"] == COMPLETION_SCHEMA, f"{role}: bad completion schema")
    for key in (
        "sequence_id",
        "sequence_index",
        "arm_role",
        "run_id",
        "previous_arm_completion_sha256",
        "started_at_utc",
    ):
        require(
            strict_equal(value[key], launch_contract[key]),
            f"{role}: completion does not match launch contract for {key}",
        )
    require(
        value["launch_contract_sha256"] == identity["launch_contract_sha256"],
        f"{role}: completion launch contract SHA256 mismatch",
    )
    validate_sha256(
        value["launch_contract_sha256"], context=f"{path}.launch_contract_sha256"
    )
    started = parse_utc_timestamp(value["started_at_utc"], context=f"{path}.started_at_utc")
    completed = parse_utc_timestamp(
        value["completed_at_utc"], context=f"{path}.completed_at_utc"
    )
    require(completed >= started, f"{role}: completion timestamp precedes start")
    statuses = value["node_statuses"]
    require(
        type(statuses) is list
        and len(statuses) == 4
        and all(type(status) is int and status == 0 for status in statuses),
        f"{role}: completion must contain four exact zero node statuses",
    )
    require(
        exact_int(value["world_size"], context=f"{path}.world_size")
        == EXPECTED_WORLD_SIZE,
        f"{role}: completion world_size is not 32",
    )
    expected_snapshots = len(EXPECTED_ITERATIONS) * EXPECTED_WORLD_SIZE
    for key in ("snapshot_manifest_count", "snapshot_tensor_count"):
        require(
            exact_int(value[key], context=f"{path}.{key}") == expected_snapshots,
            f"{role}: completion {key} is not {expected_snapshots}",
        )
    return value, completion_sha256


def validate_completion_sequence(
    launches: Mapping[str, Mapping[str, Any]],
    completions: Mapping[str, Mapping[str, Any]],
    completion_hashes: Mapping[str, str],
) -> None:
    zero_hash = "0" * 64
    require(
        launches["B1"]["previous_arm_completion_sha256"] == zero_hash,
        "B1 must start the correctness completion hash chain",
    )
    for previous_role, role in zip(ROLES, ROLES[1:]):
        require(
            launches[role]["previous_arm_completion_sha256"]
            == completion_hashes[previous_role],
            f"{role}: previous completion hash does not bind {previous_role}",
        )
        previous_completed = parse_utc_timestamp(
            completions[previous_role]["completed_at_utc"],
            context=f"{previous_role}.completed_at_utc",
        )
        current_started = parse_utc_timestamp(
            launches[role]["started_at_utc"], context=f"{role}.started_at_utc"
        )
        require(
            current_started >= previous_completed,
            f"correctness arm order is not sequential: {previous_role} then {role}",
        )


def validate_frozen_ply(contract: Mapping[str, Any]) -> int:
    configured = Path(contract["load_ply_path"])
    ply_path = configured if configured.suffix == ".ply" else configured / "point_cloud.ply"
    actual_sha256 = sha256_file_stable(ply_path, description="frozen input PLY")
    require(
        actual_sha256 == contract["load_ply_sha256"],
        f"frozen input PLY SHA256 mismatch: {ply_path}",
    )
    before = _stat_signature(ply_path)
    try:
        with ply_path.open("rb") as handle:
            header = handle.read(4 * 1024 * 1024)
    except OSError as error:
        raise ContractError(f"failed to read frozen PLY header {ply_path}: {error}") from error
    after = _stat_signature(ply_path)
    require(before == after, f"frozen PLY changed while reading its header: {ply_path}")
    normalized = header.replace(b"\r\n", b"\n")
    marker = b"end_header\n"
    require(marker in normalized, f"frozen PLY header exceeds 4 MiB or is invalid: {ply_path}")
    raw_header = normalized.split(marker, 1)[0]
    try:
        lines = raw_header.decode("ascii").splitlines()
    except UnicodeDecodeError as error:
        raise ContractError(f"frozen PLY header is not ASCII: {ply_path}") from error
    vertex_lines = [line for line in lines if line.startswith("element vertex ")]
    require(len(vertex_lines) == 1, f"frozen PLY must declare one vertex element: {ply_path}")
    try:
        vertex_count = int(vertex_lines[0].split()[2])
    except (IndexError, ValueError) as error:
        raise ContractError(f"invalid vertex count in frozen PLY: {ply_path}") from error
    require(vertex_count > 0, f"frozen PLY vertex count must be positive: {ply_path}")
    require(
        vertex_count == contract["load_ply_vertex_count"],
        f"frozen PLY vertex count mismatch: contract={contract['load_ply_vertex_count']} "
        f"actual={vertex_count}",
    )
    return vertex_count


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    if value.numel() == 0:
        payload = b""
    else:
        payload = value.view(torch.uint8).numpy().tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def aggregate_metadata_sha256(fields: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for field in EXPECTED_FIELDS:
        digest.update(
            json.dumps(
                fields[field], sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def index_arm(arm: Path, role: str) -> dict[tuple[int, int], tuple[Path, Path]]:
    root = arm / "gradient_snapshots"
    require(
        root.is_dir() and not root.is_symlink(),
        f"{role}: missing regular gradient snapshot root: {root}",
    )
    expected_directories = {
        root / f"iteration_{iteration:07d}" for iteration in EXPECTED_ITERATIONS
    }
    actual_directories = set(root.iterdir())
    require(
        actual_directories == expected_directories,
        f"{role}: iteration directory set mismatch: "
        f"missing={sorted(expected_directories - actual_directories)} "
        f"extra={sorted(actual_directories - expected_directories)}",
    )

    indexed: dict[tuple[int, int], tuple[Path, Path]] = {}
    for iteration in EXPECTED_ITERATIONS:
        directory = root / f"iteration_{iteration:07d}"
        require(
            directory.is_dir() and not directory.is_symlink(),
            f"{role}: snapshot iteration must be a regular directory: {directory}",
        )
        expected_entries: set[Path] = set()
        for rank in EXPECTED_RANKS:
            stem = directory / f"rank_{rank:05d}"
            manifest_path = stem.with_suffix(".json")
            tensor_path = stem.with_suffix(".pt")
            expected_entries.update((manifest_path, tensor_path))
            indexed[(iteration, rank)] = (manifest_path, tensor_path)
        actual_entries = set(directory.iterdir())
        require(
            actual_entries == expected_entries,
            f"{role}: rank artifact set mismatch at iteration {iteration}: "
            f"missing={sorted(expected_entries - actual_entries)[:8]} "
            f"extra={sorted(actual_entries - expected_entries)[:8]}",
        )
        for path in expected_entries:
            require(
                path.is_file() and not path.is_symlink(),
                f"{role}: snapshot artifact must be a regular file: {path}",
            )
    expected_keys = {
        (iteration, rank)
        for iteration in EXPECTED_ITERATIONS
        for rank in EXPECTED_RANKS
    }
    require(
        set(indexed) == expected_keys,
        f"{role}: internal snapshot key-set mismatch",
    )
    return indexed


def reject_reused_artifact_inodes(
    arms: Mapping[str, Path],
    indices: Mapping[str, Mapping[tuple[int, int], tuple[Path, Path]]],
) -> None:
    seen: dict[tuple[int, int], tuple[str, Path]] = {}
    for role in ROLES:
        paths = [
            arms[role] / "launcher_logs" / "correctness_launch_contract.json",
            arms[role] / "launcher_logs" / "correctness_completion.json",
            arms[role] / "launcher_logs" / "correctness_runtime_provenance.json",
        ]
        for files in indices[role].values():
            paths.extend(files)
        for path in paths:
            try:
                stat = path.stat()
            except OSError as error:
                raise ContractError(f"{role}: failed to stat artifact {path}: {error}") from error
            identity = (stat.st_dev, stat.st_ino)
            previous = seen.get(identity)
            if previous is not None:
                raise ContractError(
                    f"{role}: artifact reuses inode from {previous[0]}: "
                    f"{path} aliases {previous[1]}"
                )
            seen[identity] = (role, path)


def validate_contract_sequence(
    contracts: Mapping[str, Mapping[str, Any]],
    identities: Mapping[str, Mapping[str, str]],
) -> None:
    require(
        len({identity["sequence_id"] for identity in identities.values()}) == 1,
        "B1/C1/C2/B2 launch contracts do not share one sequence_id",
    )
    require(
        len({identity["run_id"] for identity in identities.values()}) == len(ROLES),
        "B1/C1/C2/B2 must have four unique run_id values",
    )
    require(
        len(
            {identity["launch_contract_sha256"] for identity in identities.values()}
        )
        == len(ROLES),
        "B1/C1/C2/B2 launch contracts must have unique content hashes",
    )
    for key in (
        "scene_id",
        "source",
        "source_images_bin_sha256",
        "source_cameras_bin_sha256",
        "raw_source_camera_count",
        "images",
        "images_entry_count",
        "images_symlink_manifest_sha256",
        "repo_path",
        "load_ply_path",
        "load_ply_sha256",
        "load_ply_vertex_count",
	        "source_train_camera_count",
	        "eval",
	        "num_test_cameras",
        "gpu_uuid_fingerprint_sha256",
        "nodes",
        "world_size",
        "gpus_per_node",
        "batch_size",
        "snapshot_iterations",
        "snapshot_mode",
        "snapshot_stage",
        "fields",
        "dtype",
        "field_suffixes",
        "normal_dynamic_default",
        "no_heuristics_update",
        "disable_auto_densification",
        "launcher_sha256",
    ):
        reference = contracts["B1"][key]
        require(
            all(strict_equal(contracts[role][key], reference) for role in ROLES[1:]),
            f"cross-arm correctness launch contract mismatch for {key}",
        )
    for lhs, rhs, family in (("B1", "B2", "baseline"), ("C1", "C2", "candidate")):
        require(
            identities[lhs]["implementation_sha256"]
            == identities[rhs]["implementation_sha256"],
            f"{family} repeat implementation fingerprint mismatch: {lhs} vs {rhs}",
        )
    require(
        identities["B1"]["implementation_sha256"]
        != identities["C1"]["implementation_sha256"],
        "baseline and candidate implementation fingerprints must differ",
    )


def _validate_common_identity(
    value: Mapping[str, Any],
    *,
    role: str,
    iteration: int,
    rank: int,
    path: Path,
) -> dict[str, str]:
    required = {
        "schema",
        "stage",
        "rank",
        "world_size",
        "iteration",
        "mode",
        "batch_size",
        "normalization",
        "parameter_order",
        "fields",
        "aggregate_sha256",
        "tensor_file",
        *IDENTITY_KEYS,
    }
    expected_keys = required | ({"gradients"} if path.suffix == ".pt" else set())
    require(
        set(value) == expected_keys,
        f"{role}: snapshot key set mismatch: missing={sorted(expected_keys - set(value))} "
        f"extra={sorted(set(value) - expected_keys)}: {path}",
    )
    require(value["schema"] == SNAPSHOT_SCHEMA, f"{role}: bad snapshot schema: {path}")
    require(value["stage"] == SNAPSHOT_STAGE, f"{role}: bad snapshot stage: {path}")
    require(value["mode"] == "dump", f"{role}: snapshot is not dump mode: {path}")
    require(
        exact_int(value["rank"], context=f"{path}.rank") == rank,
        f"{role}: snapshot rank mismatch: {path}",
    )
    require(
        exact_int(value["world_size"], context=f"{path}.world_size")
        == EXPECTED_WORLD_SIZE,
        f"{role}: snapshot world_size is not 32: {path}",
    )
    require(
        exact_int(value["iteration"], context=f"{path}.iteration") == iteration,
        f"{role}: snapshot iteration mismatch: {path}",
    )
    require(
        exact_int(value["batch_size"], context=f"{path}.batch_size")
        == EXPECTED_BATCH_SIZE,
        f"{role}: snapshot batch_size is not 32: {path}",
    )
    require(
        value["normalization"] == "divide_by_bsz",
        f"{role}: unexpected gradient normalization: {path}",
    )
    require(
        type(value["parameter_order"]) is list
        and tuple(value["parameter_order"]) == EXPECTED_FIELDS,
        f"{role}: snapshot parameter order mismatch: {path}",
    )
    require(
        type(value["fields"]) is dict
        and set(value["fields"]) == set(EXPECTED_FIELDS),
        f"{role}: snapshot field set mismatch: {path}",
    )
    require(
        exact_string(value["tensor_file"], context=f"{path}.tensor_file")
        == path.with_suffix(".pt").name,
        f"{role}: tensor_file does not name the exact sibling dump: {path}",
    )
    validate_sha256(value["aggregate_sha256"], context=f"{path}.aggregate_sha256")
    identity = {
        "sequence_id": validate_safe_id(
            value["sequence_id"], context=f"{path}.sequence_id"
        ),
        "arm_role": exact_string(value["arm_role"], context=f"{path}.arm_role"),
        "run_id": validate_safe_id(value["run_id"], context=f"{path}.run_id"),
        "implementation_sha256": validate_sha256(
            value["implementation_sha256"], context=f"{path}.implementation_sha256"
        ),
        "launch_contract_sha256": validate_sha256(
            value["launch_contract_sha256"],
            context=f"{path}.launch_contract_sha256",
        ),
    }
    require(identity["arm_role"] == role, f"{role}: snapshot arm_role mismatch: {path}")
    return identity


def load_snapshot(
    files: tuple[Path, Path],
    *,
    role: str,
    iteration: int,
    rank: int,
    expected_identity: Mapping[str, str],
) -> dict[str, torch.Tensor]:
    manifest_path, tensor_path = files
    manifest = read_json_stable(manifest_path)
    manifest_identity = _validate_common_identity(
        manifest,
        role=role,
        iteration=iteration,
        rank=rank,
        path=manifest_path,
    )
    require(
        strict_equal(manifest_identity, expected_identity),
        f"{role}: snapshot identity drifts from launch contract: {manifest_path}",
    )
    require(
        aggregate_metadata_sha256(manifest["fields"])
        == manifest["aggregate_sha256"],
        f"{role}: gradient metadata aggregate SHA256 mismatch: {manifest_path}",
    )

    payload = torch_load_stable(tensor_path)
    payload_identity = _validate_common_identity(
        payload,
        role=role,
        iteration=iteration,
        rank=rank,
        path=tensor_path,
    )
    require(
        strict_equal(payload_identity, expected_identity),
        f"{role}: tensor identity drifts from launch contract: {tensor_path}",
    )
    for key in (
        "schema",
        "stage",
        "rank",
        "world_size",
        "iteration",
        "mode",
        "batch_size",
        "normalization",
        "parameter_order",
        "fields",
        "aggregate_sha256",
        "tensor_file",
        *IDENTITY_KEYS,
    ):
        require(
            strict_equal(payload[key], manifest[key]),
            f"{role}: manifest/payload {key} mismatch: {tensor_path}",
        )
    gradients = payload.get("gradients")
    require(
        type(gradients) is dict and set(gradients) == set(EXPECTED_FIELDS),
        f"{role}: tensor payload gradient field set mismatch: {tensor_path}",
    )

    result: dict[str, torch.Tensor] = {}
    for group_index, field in enumerate(EXPECTED_FIELDS):
        tensor = gradients[field]
        require(
            isinstance(tensor, torch.Tensor),
            f"{role}: missing tensor for field {field}: {tensor_path}",
        )
        require(
            tensor.device.type == "cpu",
            f"{role}: tensor was not loaded on CPU for field {field}: {tensor_path}",
        )
        require(
            tensor.layout == torch.strided and tensor.dtype == EXPECTED_DTYPE,
            f"{role}: gradient must be strided torch.float32 for {field}: "
            f"dtype={tensor.dtype} layout={tensor.layout}: {tensor_path}",
        )
        require(
            tensor.numel() > 0,
            f"{role}: empty gradient tensor for field {field}: {tensor_path}",
        )
        metadata = manifest["fields"].get(field)
        require(
            type(metadata) is dict,
            f"{role}: invalid metadata for field {field}: {manifest_path}",
        )
        expected_metadata_keys = {
            "field",
            "group_index",
            "has_gradient",
            "dtype",
            "shape",
            "numel",
            "sha256",
        }
        require(
            set(metadata) == expected_metadata_keys,
            f"{role}: metadata key set mismatch for {field}: {manifest_path}",
        )
        require(
            exact_string(metadata["field"], context=f"{manifest_path}.{field}.field")
            == field
            and exact_int(
                metadata["group_index"], context=f"{manifest_path}.{field}.group_index"
            )
            == group_index
            and metadata["has_gradient"] is True,
            f"{role}: invalid gradient-presence metadata for {field}: {manifest_path}",
        )
        raw_shape = metadata.get("shape")
        require(
            type(raw_shape) is list
            and all(type(dimension) is int and dimension >= 0 for dimension in raw_shape),
            f"{role}: invalid metadata shape for {field}: {manifest_path}",
        )
        require(
            exact_string(metadata["dtype"], context=f"{manifest_path}.{field}.dtype")
            == str(tensor.dtype),
            f"{role}: manifest/tensor dtype mismatch for {field}: {manifest_path}",
        )
        require(
            raw_shape == list(tensor.shape),
            f"{role}: manifest/tensor shape mismatch for {field}: {manifest_path}",
        )
        require(
            exact_int(metadata.get("numel"), context=f"{manifest_path}.{field}.numel")
            == tensor.numel(),
            f"{role}: manifest/tensor numel mismatch for {field}: {manifest_path}",
        )
        require(
            validate_sha256(
                metadata["sha256"], context=f"{manifest_path}.{field}.sha256"
            )
            == tensor_sha256(tensor),
            f"{role}: manifest/tensor SHA256 mismatch for {field}: {manifest_path}",
        )
        require(
            bool(torch.isfinite(tensor).all().item()),
            f"{role}: non-finite gradient for iteration={iteration} rank={rank} "
            f"field={field}: {tensor_path}",
        )
        result[field] = tensor.detach().contiguous()
    point_count = result["xyz"].shape[0]
    require(point_count > 0, f"{role}: snapshot has no Gaussian rows: {tensor_path}")
    for field, suffix in EXPECTED_FIELD_SUFFIXES.items():
        shape = tuple(result[field].shape)
        suffix_text = ",".join(map(str, suffix))
        require(
            len(shape) == len(suffix) + 1
            and shape[0] == point_count
            and shape[1:] == suffix,
            f"{role}: frozen Gaussian shape mismatch for {field}: "
            f"expected=[N,{suffix_text}] actual={list(shape)}: {tensor_path}",
        )
    return result


def pair_stats(lhs: torch.Tensor, rhs: torch.Tensor) -> dict[str, Any]:
    require(lhs.shape == rhs.shape, "internal pair shape mismatch")
    require(lhs.dtype == rhs.dtype, "internal pair dtype mismatch")
    lhs64 = lhs.to(dtype=torch.float64)
    rhs64 = rhs.to(dtype=torch.float64)
    delta = (lhs64 - rhs64).abs()
    require(
        bool(torch.isfinite(delta).all().item()),
        "non-finite delta produced by finite gradients",
    )
    flat = delta.reshape(-1)
    flat_index = int(flat.argmax().item())
    maximum = float(flat[flat_index].item())
    sum_abs = float(flat.sum(dtype=torch.float64).item())
    mean_abs = float(flat.mean(dtype=torch.float64).item())
    rms = float(torch.sqrt(torch.mean(flat.square())).item())
    require(
        all(math.isfinite(value) for value in (maximum, sum_abs, mean_abs, rms)),
        "non-finite comparison statistic produced by finite gradients",
    )
    if delta.ndim:
        index = [
            int(value)
            for value in torch.unravel_index(
                torch.tensor(flat_index, dtype=torch.int64), delta.shape
            )
        ]
    else:
        index = []
    return {
        "exact_value_equal": bool(torch.equal(lhs, rhs)),
        "mismatch_elements": int(torch.count_nonzero(lhs != rhs).item()),
        "sum_abs": sum_abs,
        "mean_abs": mean_abs,
        "rms": rms,
        "max_abs": maximum,
        "max_location": {
            "flat_index": flat_index,
            "index": index,
            "lhs": float(lhs.reshape(-1)[flat_index].item()),
            "rhs": float(rhs.reshape(-1)[flat_index].item()),
        },
    }


def new_pair_aggregate() -> dict[str, Any]:
    return {
        "keys": 0,
        "elements": 0,
        "exact_equal_keys": 0,
        "mismatch_elements": 0,
        "sum_abs": 0.0,
        "max_abs": 0.0,
        "max_location": None,
    }


def update_pair_aggregate(
    aggregate: dict[str, Any],
    stats: Mapping[str, Any],
    *,
    iteration: int,
    rank: int,
    field: str,
    numel: int,
) -> None:
    aggregate["keys"] += 1
    aggregate["elements"] += numel
    aggregate["exact_equal_keys"] += int(stats["exact_value_equal"])
    aggregate["mismatch_elements"] += int(stats["mismatch_elements"])
    aggregate["sum_abs"] += float(stats["sum_abs"])
    require(
        math.isfinite(aggregate["sum_abs"]),
        f"non-finite aggregate sum_abs for comparison containing "
        f"iteration={iteration} rank={rank} field={field}",
    )
    if float(stats["max_abs"]) > aggregate["max_abs"] or aggregate["max_location"] is None:
        aggregate["max_abs"] = float(stats["max_abs"])
        aggregate["max_location"] = {
            "iteration": iteration,
            "rank": rank,
            "field": field,
            **stats["max_location"],
        }


def summarize_pair_aggregate(aggregate: Mapping[str, Any]) -> dict[str, Any]:
    require(aggregate["elements"] > 0, "internal empty pair aggregate")
    mean_abs = aggregate["sum_abs"] / aggregate["elements"]
    require(
        math.isfinite(mean_abs) and math.isfinite(aggregate["max_abs"]),
        "non-finite aggregate comparison statistic",
    )
    return {
        "keys": aggregate["keys"],
        "elements": aggregate["elements"],
        "exact_equal_keys": aggregate["exact_equal_keys"],
        "mismatch_elements": aggregate["mismatch_elements"],
        "mean_abs": mean_abs,
        "max_abs": aggregate["max_abs"],
        "max_location": aggregate["max_location"],
    }


def failure_record(
    *,
    pair: str,
    iteration: int,
    rank: int,
    field: str,
    dtype: torch.dtype,
    shape: torch.Size,
    envelope: float,
    observed: Mapping[str, Any],
) -> dict[str, Any]:
    observed_max = float(observed["max_abs"])
    ratio = None
    ratio_is_infinite = False
    if envelope > 0.0:
        try:
            candidate_ratio = observed_max / envelope
        except OverflowError:
            candidate_ratio = math.inf
        if math.isfinite(candidate_ratio):
            ratio = candidate_ratio
        elif observed_max > 0.0:
            ratio_is_infinite = True
    elif observed_max > 0.0:
        ratio_is_infinite = True
    return {
        "pair": pair,
        "iteration": iteration,
        "rank": rank,
        "field": field,
        "dtype": str(dtype),
        "shape": list(shape),
        "baseline_repeat_max_abs": envelope,
        "observed_max_abs": observed_max,
        "absolute_exceedance": observed_max - envelope,
        "observed_to_envelope_ratio": ratio,
        "ratio_is_infinite": ratio_is_infinite,
        "observed_max_location": observed["max_location"],
    }


def order_failures(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(item: Mapping[str, Any]) -> tuple[Any, ...]:
        infinite = bool(item["ratio_is_infinite"])
        ratio = item["observed_to_envelope_ratio"]
        return (
            0 if infinite else 1,
            -(float(ratio) if ratio is not None else 0.0),
            -float(item["absolute_exceedance"]),
            int(item["iteration"]),
            int(item["rank"]),
            str(item["field"]),
            str(item["pair"]),
        )

    return sorted(values, key=key)


def gate_summary(
    *,
    failures: list[dict[str, Any]],
    pairs: tuple[str, ...],
    pair_aggregates: Mapping[str, Mapping[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    ordered = order_failures(failures)
    by_pair = Counter(item["pair"] for item in failures)
    by_iteration = Counter(str(item["iteration"]) for item in failures)
    by_field = Counter(item["field"] for item in failures)
    unique_keys = {
        (item["iteration"], item["rank"], item["field"]) for item in failures
    }
    comparisons = {}
    for pair in pairs:
        summary = summarize_pair_aggregate(pair_aggregates[pair])
        summary.update(
            {
                "failed_keys": by_pair[pair],
                "passed_keys": summary["keys"] - by_pair[pair],
                "pass": by_pair[pair] == 0,
            }
        )
        comparisons[pair] = summary
    return {
        "pass": not failures,
        "failure_count": len(failures),
        "failed_unique_iteration_rank_field_keys": len(unique_keys),
        "failure_counts_by_pair": dict(sorted(by_pair.items())),
        "failure_counts_by_iteration": dict(sorted(by_iteration.items())),
        "failure_counts_by_field": dict(sorted(by_field.items())),
        "comparisons": comparisons,
        "worst_failures": ordered[:top_k],
        "worst_failures_truncated": len(ordered) > top_k,
    }


def analyze(arms: Mapping[str, Path], *, top_k: int) -> dict[str, Any]:
    require(top_k > 0, "--top-k must be positive")
    require(tuple(arms) == ROLES, f"arm order must be exactly {ROLES}")
    require(
        len(set(arms.values())) == len(ROLES),
        "B1/C1/C2/B2 must resolve to four distinct arm directories",
    )
    contract_pairs = {
        role: load_launch_contract(arms[role], role) for role in ROLES
    }
    contracts = {role: contract_pairs[role][0] for role in ROLES}
    identities = {role: contract_pairs[role][1] for role in ROLES}
    validate_contract_sequence(contracts, identities)
    frozen_ply_vertex_count = validate_frozen_ply(contracts["B1"])
    completion_pairs = {
        role: load_completion_contract(
            arms[role], role, contracts[role], identities[role]
        )
        for role in ROLES
    }
    completions = {role: completion_pairs[role][0] for role in ROLES}
    completion_hashes = {role: completion_pairs[role][1] for role in ROLES}
    validate_completion_sequence(contracts, completions, completion_hashes)
    indices = {role: index_arm(arms[role], role) for role in ROLES}
    reject_reused_artifact_inodes(arms, indices)
    pair_aggregates = {pair: new_pair_aggregate() for pair in PAIR_MEMBERS}
    cross_failures: list[dict[str, Any]] = []
    candidate_failures: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    point_counts_by_rank: dict[int, int] = {}

    for iteration in EXPECTED_ITERATIONS:
        for rank in EXPECTED_RANKS:
            snapshots = {
                role: load_snapshot(
                    indices[role][(iteration, rank)],
                    role=role,
                    iteration=iteration,
                    rank=rank,
                    expected_identity=identities[role],
                )
                for role in ROLES
            }
            point_count = snapshots["B1"]["xyz"].shape[0]
            previous_point_count = point_counts_by_rank.setdefault(rank, point_count)
            require(
                previous_point_count == point_count,
                f"densification-disabled point count changed across iterations: "
                f"rank={rank} expected={previous_point_count} actual={point_count} "
                f"iteration={iteration}",
            )
            for field in EXPECTED_FIELDS:
                tensors = {role: snapshots[role][field] for role in ROLES}
                shapes = {tuple(tensor.shape) for tensor in tensors.values()}
                dtypes = {tensor.dtype for tensor in tensors.values()}
                require(
                    len(shapes) == 1,
                    f"cross-arm gradient shape mismatch: iteration={iteration} "
                    f"rank={rank} field={field} shapes="
                    f"{dict((role, list(value.shape)) for role, value in tensors.items())}",
                )
                require(
                    len(dtypes) == 1,
                    f"cross-arm gradient dtype mismatch: iteration={iteration} "
                    f"rank={rank} field={field} dtypes="
                    f"{dict((role, str(value.dtype)) for role, value in tensors.items())}",
                )
                dtype = tensors["B1"].dtype
                shape = tensors["B1"].shape
                numel = tensors["B1"].numel()
                metrics = {}
                for pair, (lhs_role, rhs_role) in PAIR_MEMBERS.items():
                    metrics[pair] = pair_stats(tensors[lhs_role], tensors[rhs_role])
                    update_pair_aggregate(
                        pair_aggregates[pair],
                        metrics[pair],
                        iteration=iteration,
                        rank=rank,
                        field=field,
                        numel=numel,
                    )

                envelope = float(metrics["B1_vs_B2"]["max_abs"])
                cross_passes = {}
                for pair in CROSS_ARM_PAIRS:
                    passed = float(metrics[pair]["max_abs"]) <= envelope
                    cross_passes[pair] = passed
                    if not passed:
                        cross_failures.append(
                            failure_record(
                                pair=pair,
                                iteration=iteration,
                                rank=rank,
                                field=field,
                                dtype=dtype,
                                shape=shape,
                                envelope=envelope,
                                observed=metrics[pair],
                            )
                        )
                candidate_pass = (
                    float(metrics["C1_vs_C2"]["max_abs"]) <= envelope
                )
                if not candidate_pass:
                    candidate_failures.append(
                        failure_record(
                            pair="C1_vs_C2",
                            iteration=iteration,
                            rank=rank,
                            field=field,
                            dtype=dtype,
                            shape=shape,
                            envelope=envelope,
                            observed=metrics["C1_vs_C2"],
                        )
                    )
                rows.append(
                    {
                        "iteration": iteration,
                        "rank": rank,
                        "field": field,
                        "dtype": str(dtype),
                        "shape": list(shape),
                        "numel": numel,
                        "baseline_repeat_envelope_max_abs": envelope,
                        "pairs": metrics,
                        "within_envelope": {
                            "cross_arm": cross_passes,
                            "candidate_repeat": {"C1_vs_C2": candidate_pass},
                        },
                    }
                )
            del snapshots

    expected_keys_per_pair = (
        len(EXPECTED_ITERATIONS) * EXPECTED_WORLD_SIZE * len(EXPECTED_FIELDS)
    )
    require(
        sum(point_counts_by_rank.values()) == frozen_ply_vertex_count,
        f"sum of rank-local Gaussian rows does not match frozen PLY vertex count: "
        f"rank_sum={sum(point_counts_by_rank.values())} "
        f"ply={frozen_ply_vertex_count}",
    )
    for pair, aggregate in pair_aggregates.items():
        require(
            aggregate["keys"] == expected_keys_per_pair,
            f"internal incomplete comparison for {pair}: {aggregate['keys']}",
        )
    cross = gate_summary(
        failures=cross_failures,
        pairs=CROSS_ARM_PAIRS,
        pair_aggregates=pair_aggregates,
        top_k=top_k,
    )
    candidate = gate_summary(
        failures=candidate_failures,
        pairs=CANDIDATE_REPEAT_PAIRS,
        pair_aggregates=pair_aggregates,
        top_k=top_k,
    )
    strict_pass = bool(cross["pass"] and candidate["pass"])
    return {
        "schema": OUTPUT_SCHEMA,
	        "contract": {
	            "scene_id": EXPECTED_SCENE_ID,
	            "source": EXPECTED_SOURCE,
	            "images": EXPECTED_IMAGES,
	            "raw_source_camera_count": EXPECTED_RAW_SOURCE_CAMERA_COUNT,
	            "source_train_camera_count": 64,
	            "load_ply_path": EXPECTED_PLY,
	            "arms_in_frozen_order": [
                {
                    "role": role,
                    "path": os.fspath(arms[role]),
                    **identities[role],
                    "repo_head": contracts[role]["repo_head"],
                    "git_diff_sha256": contracts[role]["git_diff_sha256"],
                    "rasterizer_sha256": contracts[role]["rasterizer_sha256"],
                    "completion_sha256": completion_hashes[role],
                    "started_at_utc": contracts[role]["started_at_utc"],
                    "completed_at_utc": completions[role]["completed_at_utc"],
                    "role_flags": contracts[role]["role_flags"],
                }
                for role in ROLES
            ],
            "world_size": EXPECTED_WORLD_SIZE,
            "ranks": list(EXPECTED_RANKS),
            "batch_size": EXPECTED_BATCH_SIZE,
            "snapshot_iterations": list(EXPECTED_ITERATIONS),
            "snapshot_stage": SNAPSHOT_STAGE,
            "fields": list(EXPECTED_FIELDS),
            "dtype": str(EXPECTED_DTYPE),
            "field_suffixes": {
                field: list(suffix)
                for field, suffix in EXPECTED_FIELD_SUFFIXES.items()
            },
            "point_counts_by_rank": {
                str(rank): point_counts_by_rank[rank] for rank in EXPECTED_RANKS
            },
            "frozen_ply_sha256": contracts["B1"]["load_ply_sha256"],
            "frozen_ply_vertex_count": frozen_ply_vertex_count,
            "snapshots_per_arm": len(EXPECTED_ITERATIONS) * EXPECTED_WORLD_SIZE,
            "keys_per_pair": expected_keys_per_pair,
            "envelope_policy": (
                "for each iteration/rank/field, observed pair max_abs must be "
                "<= B1_vs_B2 max_abs"
            ),
            "cross_arm_pairs": list(CROSS_ARM_PAIRS),
            "candidate_repeat_pair": "C1_vs_C2",
        },
        "artifact_validation": {
            "complete": True,
            "fail_closed_checks": [
                "exact iteration directories and rank file sets",
                "strict JSON without duplicate keys or nested type coercion",
                "unique artifact inodes across all four arms",
                "launch contract, role, sequence, run, implementation, and snapshot binding",
                "sequential B1-C1-C2-B2 completion hash chain with four zero node statuses",
                "frozen PLY file SHA256 and global rank-row sum equal to PLY vertex count",
                "manifest/payload identity and SHA256 binding",
                "exact world_size=32 and batch_size=32",
                "exact schema, stage, field order, dump mode, float32 dtype, and field suffixes",
                "same non-empty Gaussian row count within snapshots and across frozen iterations",
                "finite raw gradients and finite comparison statistics",
            ],
        },
        "pair_summaries": {
            pair: summarize_pair_aggregate(aggregate)
            for pair, aggregate in pair_aggregates.items()
        },
        "cross_arm": cross,
        "candidate_repeat": candidate,
        "gates": {
            "cross_arm_within_baseline_repeat_envelope": cross["pass"],
            "candidate_repeat_within_baseline_repeat_envelope": candidate["pass"],
            "strict_all_rank_gradient_gate": strict_pass,
        },
        "rows": rows,
        "scope_boundary": {
            "gradient_snapshots": "evaluated",
            "training_loss_trajectory": "not evaluated",
            "final_ply": "not evaluated",
            "render_quality": "not evaluated",
            "strict_lossless_claim": False,
        },
    }


def run(argv: list[str] | None = None) -> int:
    try:
        cli = parse_args(argv)
        if cli.output is not None:
            require(
                not cli.output.exists() and not cli.output.is_symlink(),
                f"refusing to overwrite analysis output: {cli.output}",
            )
        arms = {}
        for role in ROLES:
            raw_path = getattr(cli, role.lower())
            try:
                resolved = raw_path.resolve(strict=True)
            except OSError as error:
                raise ContractError(f"{role}: arm path does not exist: {raw_path}") from error
            require(resolved.is_dir(), f"{role}: arm path is not a directory: {resolved}")
            arms[role] = resolved
        output = analyze(arms, top_k=cli.top_k)
        try:
            rendered = json.dumps(
                output,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            ) + "\n"
        except (TypeError, ValueError) as error:
            raise ContractError(f"analysis output is not strict finite JSON: {error}") from error
        if cli.output is None:
            sys.stdout.write(rendered)
        else:
            cli.output.parent.mkdir(parents=True, exist_ok=True)
            try:
                with cli.output.open("x", encoding="utf-8") as handle:
                    handle.write(rendered)
            except OSError as error:
                raise ContractError(
                    f"failed to create analysis output {cli.output}: {error}"
                ) from error
        return 0 if output["gates"]["strict_all_rank_gradient_gate"] else 1
    except ContractError as error:
        print(f"FAIL_CLOSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run())
