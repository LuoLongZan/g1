#!/usr/bin/env python3
"""CPU-only synthetic tests for the frozen 4n32 correctness analyzer."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Iterator

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_correctness as correctness


ANALYZER = HERE / "analyze_correctness.py"
ROLES = ("B1", "C1", "C2", "B2")
ITERATIONS = (1, 513, 993, 1025)
RANKS = tuple(range(32))
FIELDS = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")
FIELD_SHAPES = {
    "xyz": (2, 3),
    "f_dc": (2, 1, 3),
    "f_rest": (2, 15, 3),
    "opacity": (2, 1),
    "scaling": (2, 3),
    "rotation": (2, 4),
}
ROLE_VALUES = {"B1": 0.0, "B2": 2.0, "C1": 0.5, "C2": 1.5}
SEQUENCE_ID = "synthetic-sequence"
RUN_IDS = {role: f"synthetic-{role.lower()}-run" for role in ROLES}
NODES = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]


def implementation_payload(role: str, fixture_root: Path) -> dict[str, object]:
    candidate = role in ("C1", "C2")
    implementation = "fused" if candidate else "combined"
    repo = fixture_root / "synthetic_repo"
    rasterizer = fixture_root / "synthetic_runtime" / "rasterizer.so"
    return {
        "repo_head": "1" * 40,
        "git_diff_sha256": "a" * 64,
        "rasterizer_sha256": hashlib.sha256(rasterizer.read_bytes()).hexdigest(),
        "gradient_snapshot_sha256": hashlib.sha256(
            (repo / "utils" / "gaussian_gradient_snapshot.py").read_bytes()
        ).hexdigest(),
        "train_internal_sha256": hashlib.sha256(
            (repo / "train_internal.py").read_bytes()
        ).hexdigest(),
        "implementation": implementation,
        "role_flags": {
            "combined_optimizations": True,
            "fused_screen_exchange": candidate,
            "compact_single_owner_route": False,
        },
    }


def implementation_sha256(role: str, fixture_root: Path) -> str:
    rendered = json.dumps(
        implementation_payload(role, fixture_root),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def write_launch_contract(
    arm: Path, role: str, previous_completion_sha256: str
) -> tuple[dict[str, str], dict[str, object]]:
    fixture_root = arm.parent
    implementation = implementation_payload(role, fixture_root)
    ply_file = fixture_root / "synthetic_ply" / "point_cloud.ply"
    launcher_dir = arm / "launcher_logs"
    launcher_dir.mkdir(parents=True, exist_ok=True)
    runtime_root = fixture_root / "synthetic_runtime"
    scan_path = launcher_dir / "gpu_scan.json"
    uuid_rows = [
        f"{host}:{index}:GPU-{node_index * 8 + index:032x}"
        for node_index, host in enumerate(NODES)
        for index in range(8)
    ]
    uuid_fingerprint = hashlib.sha256("|".join(uuid_rows).encode()).hexdigest()
    gpu_list_path = fixture_root / "gpu-list.txt"
    gpu_list_sha256 = hashlib.sha256(gpu_list_path.read_bytes()).hexdigest()
    scan_payload = {
        "schema": "codex.find_available_gpus.v1",
        "gpu_list": str(gpu_list_path),
        "gpu_list_sha256": gpu_list_sha256,
        "generated_at": "2026-08-03T00:00:00Z",
        "results": [
            {
                "host": host,
                "status": "AVAILABLE",
                "safe_gpu_indices": list(range(8)),
                "listener_ports": [],
                "gpus": [
                    {
                        "index": index,
                        "uuid": f"GPU-{node_index * 8 + index:032x}",
                    }
                    for index in range(8)
                ],
            }
            for node_index, host in enumerate(NODES)
        ],
    }
    scan_path.write_text(
        json.dumps(scan_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    runtime_path = launcher_dir / "correctness_runtime_provenance.json"
    runtime = {
        "schema": "grendel.comm_bottleneck_4n32.correctness_runtime_provenance.v1",
        "master_addr": NODES[0],
        "master_port": 30728 + ROLES.index(role),
        "ssh_port": 36000,
        "nodes": NODES,
        "gpu_list_path": str(gpu_list_path),
        "gpu_list_sha256": gpu_list_sha256,
        "gpu_scan_path": str(scan_path),
        "gpu_scan_sha256": hashlib.sha256(scan_path.read_bytes()).hexdigest(),
        "gpu_scan_generated_at": "2026-08-03T00:00:00Z",
        "selected_gpu_uuid_rows": uuid_rows,
        "gpu_uuid_fingerprint_sha256": uuid_fingerprint,
        "repo_path": str(fixture_root / "synthetic_repo"),
        "rasterizer_path": str(runtime_root / "rasterizer.so"),
        "rasterizer_sha256": implementation["rasterizer_sha256"],
        "hostname_override_path": str(runtime_root / "hostname_override.so"),
        "hostname_override_sha256": hashlib.sha256(
            (runtime_root / "hostname_override.so").read_bytes()
        ).hexdigest(),
        "python_path": str(runtime_root / "python"),
        "python_sha256": hashlib.sha256(
            (runtime_root / "python").read_bytes()
        ).hexdigest(),
        "torchrun_path": str(runtime_root / "torchrun"),
        "torchrun_sha256": hashlib.sha256(
            (runtime_root / "torchrun").read_bytes()
        ).hexdigest(),
        "runtime": {
            "python": "3.11.synthetic",
            "torch": "2.synthetic",
            "torch_cuda": "12.synthetic",
        },
    }
    runtime_path.write_text(
        json.dumps(runtime, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    contract = {
	        "schema": "grendel.comm_bottleneck_4n32.correctness_launch.v2",
        "sequence_id": SEQUENCE_ID,
        "sequence_index": ROLES.index(role),
        "arm_role": role,
        "run_id": RUN_IDS[role],
        "repo_path": str(fixture_root / "synthetic_repo"),
        **implementation,
        "launcher_sha256": "6" * 64,
        "implementation_sha256": implementation_sha256(role, fixture_root),
	        "scene_id": "synthetic_h3dgs_campus_30k",
	        "source": str(fixture_root / "synthetic_source"),
	        "source_images_bin_sha256": "7" * 64,
	        "source_cameras_bin_sha256": "8" * 64,
	        "raw_source_camera_count": 64,
	        "images": str(fixture_root / "synthetic_images"),
	        "images_entry_count": 64,
	        "images_symlink_manifest_sha256": "9" * 64,
        "load_ply_path": str(ply_file.parent),
        "load_ply_sha256": hashlib.sha256(ply_file.read_bytes()).hexdigest(),
        "load_ply_vertex_count": 64,
	        "source_train_camera_count": 64,
	        "eval": False,
	        "num_test_cameras": 0,
        "gpu_scan_sha256": runtime["gpu_scan_sha256"],
        "gpu_uuid_fingerprint_sha256": uuid_fingerprint,
        "runtime_provenance_sha256": hashlib.sha256(
            runtime_path.read_bytes()
        ).hexdigest(),
        "started_at_utc": f"2026-08-03T00:00:{ROLES.index(role) * 2:02d}Z",
        "previous_arm_completion_sha256": previous_completion_sha256,
        "world_size": 32,
        "nodes": NODES,
        "gpus_per_node": 8,
        "batch_size": 32,
        "snapshot_iterations": list(ITERATIONS),
        "snapshot_mode": "dump",
        "snapshot_stage": "post_bsz_pre_step",
        "fields": list(FIELDS),
        "dtype": "torch.float32",
        "field_suffixes": {
            field: list(shape[1:]) for field, shape in FIELD_SHAPES.items()
        },
        "normal_dynamic_default": True,
        "no_heuristics_update": False,
        "disable_auto_densification": True,
    }
    path = launcher_dir / "correctness_launch_contract.json"
    path.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    identity = {
        "sequence_id": SEQUENCE_ID,
        "arm_role": role,
        "run_id": RUN_IDS[role],
        "implementation_sha256": contract["implementation_sha256"],
        "launch_contract_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return identity, contract


def write_completion(
    arm: Path,
    role: str,
    identity: dict[str, str],
    contract: dict[str, object],
) -> str:
    completion = {
        "schema": "grendel.comm_bottleneck_4n32.correctness_completion.v1",
        "sequence_id": SEQUENCE_ID,
        "sequence_index": ROLES.index(role),
        "arm_role": role,
        "run_id": RUN_IDS[role],
        "launch_contract_sha256": identity["launch_contract_sha256"],
        "previous_arm_completion_sha256": contract[
            "previous_arm_completion_sha256"
        ],
        "started_at_utc": contract["started_at_utc"],
        "completed_at_utc": f"2026-08-03T00:00:{ROLES.index(role) * 2 + 1:02d}Z",
        "node_statuses": [0, 0, 0, 0],
        "world_size": 32,
        "snapshot_manifest_count": 128,
        "snapshot_tensor_count": 128,
    }
    path = arm / "launcher_logs" / "correctness_completion.json"
    path.write_text(
        json.dumps(completion, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().contiguous().cpu()
    payload = value.view(torch.uint8).numpy().tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def field_metadata(gradients: dict[str, torch.Tensor]) -> dict[str, dict[str, object]]:
    return {
        field: {
            "field": field,
            "group_index": group_index,
            "has_gradient": True,
            "dtype": str(gradients[field].dtype),
            "shape": list(gradients[field].shape),
            "numel": gradients[field].numel(),
            "sha256": tensor_sha256(gradients[field]),
        }
        for group_index, field in enumerate(FIELDS)
    }


def aggregate_sha256(fields: dict[str, dict[str, object]]) -> str:
    digest = hashlib.sha256()
    for field in FIELDS:
        digest.update(
            json.dumps(
                fields[field], sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def artifact_paths(
    arm: Path, iteration: int, rank: int
) -> tuple[Path, Path]:
    directory = arm / "gradient_snapshots" / f"iteration_{iteration:07d}"
    stem = directory / f"rank_{rank:05d}"
    return stem.with_suffix(".json"), stem.with_suffix(".pt")


def write_snapshot(
    arm: Path,
    role: str,
    iteration: int,
    rank: int,
    identity: dict[str, str],
) -> None:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    gradients = {
        field: torch.full(FIELD_SHAPES[field], ROLE_VALUES[role], dtype=torch.float32)
        for field in FIELDS
    }
    fields = field_metadata(gradients)
    common = {
        "schema": "grendel.gaussian_gradient_snapshot.v1",
        "stage": "post_bsz_pre_step",
        "rank": rank,
        "world_size": 32,
        "iteration": iteration,
        "mode": "dump",
        "batch_size": 32,
        "normalization": "divide_by_bsz",
        "parameter_order": list(FIELDS),
        "fields": fields,
        "aggregate_sha256": aggregate_sha256(fields),
        "tensor_file": tensor_path.name,
        **identity,
    }
    payload = {**common, "gradients": gradients}
    torch.save(payload, tensor_path)
    manifest_path.write_text(
        json.dumps(common, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_frozen_inputs(root: Path) -> None:
    ply_file = root / "synthetic_ply" / "point_cloud.ply"
    ply_file.parent.mkdir(parents=True, exist_ok=True)
    ply_file.write_text(
        "ply\nformat ascii 1.0\nelement vertex 64\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
        + "0 0 0\n" * 64,
        encoding="ascii",
    )
    repo = root / "synthetic_repo"
    (repo / "utils").mkdir(parents=True)
    (repo / "utils" / "gaussian_gradient_snapshot.py").write_text(
        "# synthetic snapshot producer\n", encoding="utf-8"
    )
    (repo / "train_internal.py").write_text(
        "# synthetic trainer\n", encoding="utf-8"
    )
    runtime_root = root / "synthetic_runtime"
    runtime_root.mkdir()
    for name in ("rasterizer.so", "hostname_override.so", "python", "torchrun"):
        (runtime_root / name).write_bytes(f"synthetic-{name}\n".encode())
    (root / "gpu-list.txt").write_text("\n".join(NODES) + "\n", encoding="utf-8")
    source = root / "synthetic_source"
    source.mkdir()
    (root / "synthetic_images").mkdir()
    for index in range(64):
        (source / f"camera_{index:03d}.stub").touch()


def write_fixture(root: Path) -> dict[str, Path]:
    write_frozen_inputs(root)
    arms = {role: root / role.lower() for role in ROLES}
    previous_completion_sha256 = "0" * 64
    for role, arm in arms.items():
        identity, contract = write_launch_contract(
            arm, role, previous_completion_sha256
        )
        for iteration in ITERATIONS:
            for rank in RANKS:
                write_snapshot(arm, role, iteration, rank, identity)
        previous_completion_sha256 = write_completion(
            arm, role, identity, contract
        )
    return arms


def analyzer_args(arms: dict[str, Path]) -> list[str]:
    result: list[str] = []
    for role in ROLES:
        result.extend((f"--{role.lower()}", str(arms[role])))
    return result


def run_analyzer(
    arms: dict[str, Path], *extra: object
) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ""
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    fixture_root = next(iter(arms.values())).parent
    wrapper = """
import json
import sys
from pathlib import Path
import analyze_correctness as analyzer

root = Path(sys.argv[1])
ply = root / "synthetic_ply" / "point_cloud.ply"
analyzer.EXPECTED_SCENE_ID = "synthetic_h3dgs_campus_30k"
analyzer.EXPECTED_SOURCE = str(root / "synthetic_source")
analyzer.EXPECTED_IMAGES = str(root / "synthetic_images")
analyzer.EXPECTED_PLY = str(ply.parent)
analyzer.EXPECTED_SOURCE_IMAGES_BIN_SHA256 = "7" * 64
analyzer.EXPECTED_SOURCE_CAMERAS_BIN_SHA256 = "8" * 64
analyzer.EXPECTED_RAW_SOURCE_CAMERA_COUNT = 64
analyzer.EXPECTED_IMAGE_ENTRY_COUNT = 64
analyzer.EXPECTED_IMAGE_SYMLINK_MANIFEST_SHA256 = "9" * 64
analyzer.EXPECTED_LOAD_PLY_SHA256 = json.loads(
    (root / "b1" / "launcher_logs" / "correctness_launch_contract.json").read_text()
)["load_ply_sha256"]
analyzer.EXPECTED_LOAD_PLY_VERTEX_COUNT = 64
raise SystemExit(analyzer.run(sys.argv[2:]))
"""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            wrapper,
            str(fixture_root),
            *analyzer_args(arms),
            *(str(value) for value in extra),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        cwd=HERE,
        check=False,
    )


def rewrite_field(
    arm: Path,
    *,
    iteration: int,
    rank: int,
    field: str,
    value: torch.Tensor,
) -> None:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    payload["gradients"][field] = value.detach().contiguous().cpu()
    fields = field_metadata(payload["gradients"])
    manifest["fields"] = fields
    manifest["aggregate_sha256"] = aggregate_sha256(fields)
    payload["fields"] = fields
    payload["aggregate_sha256"] = manifest["aggregate_sha256"]
    torch.save(payload, tensor_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def rewrite_gradients(
    arm: Path,
    *,
    iteration: int,
    rank: int,
    gradients: dict[str, torch.Tensor],
) -> None:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
    payload["gradients"] = {
        field: gradients[field].detach().contiguous().cpu() for field in FIELDS
    }
    fields = field_metadata(payload["gradients"])
    manifest["fields"] = fields
    manifest["aggregate_sha256"] = aggregate_sha256(fields)
    payload["fields"] = fields
    payload["aggregate_sha256"] = manifest["aggregate_sha256"]
    torch.save(payload, tensor_path)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


@contextmanager
def changed_field(
    arm: Path,
    *,
    iteration: int = 1,
    rank: int = 0,
    field: str = "xyz",
    value: torch.Tensor,
) -> Iterator[None]:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    original_manifest = manifest_path.read_bytes()
    original_tensor = tensor_path.read_bytes()
    try:
        rewrite_field(
            arm,
            iteration=iteration,
            rank=rank,
            field=field,
            value=value,
        )
        yield
    finally:
        manifest_path.write_bytes(original_manifest)
        tensor_path.write_bytes(original_tensor)


@contextmanager
def changed_identity(
    arm: Path,
    *,
    key: str,
    value: object,
    iteration: int = 1,
    rank: int = 0,
) -> Iterator[None]:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    original_manifest = manifest_path.read_bytes()
    original_tensor = tensor_path.read_bytes()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
        manifest[key] = value
        payload[key] = value
        torch.save(payload, tensor_path)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        yield
    finally:
        manifest_path.write_bytes(original_manifest)
        tensor_path.write_bytes(original_tensor)


@contextmanager
def changed_gradients(
    arm: Path,
    *,
    gradients: dict[str, torch.Tensor],
    iteration: int = 1,
    rank: int = 0,
) -> Iterator[None]:
    manifest_path, tensor_path = artifact_paths(arm, iteration, rank)
    original_manifest = manifest_path.read_bytes()
    original_tensor = tensor_path.read_bytes()
    try:
        rewrite_gradients(
            arm,
            iteration=iteration,
            rank=rank,
            gradients=gradients,
        )
        yield
    finally:
        manifest_path.write_bytes(original_manifest)
        tensor_path.write_bytes(original_tensor)


@contextmanager
def changed_bytes(path: Path, value: bytes) -> Iterator[None]:
    original = path.read_bytes()
    try:
        path.write_bytes(value)
        yield
    finally:
        path.write_bytes(original)


@contextmanager
def removed_file(path: Path) -> Iterator[None]:
    original = path.read_bytes()
    path.unlink()
    try:
        yield
    finally:
        path.write_bytes(original)


class FrozenCampusContractConstantsTests(unittest.TestCase):
    def test_production_constants_are_exact_campus_assets(self) -> None:
        self.assertEqual(correctness.EXPECTED_SCENE_ID, "h3dgs_campus_30k")
        self.assertEqual(correctness.EXPECTED_RAW_SOURCE_CAMERA_COUNT, 22042)
        self.assertEqual(correctness.EXPECTED_IMAGE_ENTRY_COUNT, 22042)
        self.assertEqual(correctness.EXPECTED_LOAD_PLY_VERTEX_COUNT, 4826131)
        self.assertEqual(
            correctness.EXPECTED_IMAGES,
            "/jizhicfs/pkuhetu/luolongzan/campus_flat_images",
        )


class StrictCorrectnessAnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.arms = write_fixture(cls.root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_complete_32_rank_contract_passes(self) -> None:
        result = run_analyzer(self.arms, "--top-k", 3)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["contract"]["world_size"], 32)
        self.assertEqual(payload["contract"]["ranks"], list(range(32)))
        self.assertEqual(payload["contract"]["snapshot_iterations"], list(ITERATIONS))
        self.assertEqual(payload["contract"]["fields"], list(FIELDS))
        self.assertEqual(payload["contract"]["keys_per_pair"], 768)
        self.assertTrue(payload["gates"]["strict_all_rank_gradient_gate"])

    def test_cross_arm_failure_is_reported_separately(self) -> None:
        value = torch.full(FIELD_SHAPES["xyz"], 5.0, dtype=torch.float32)
        with ExitStack() as stack:
            stack.enter_context(changed_field(self.arms["C1"], value=value))
            stack.enter_context(changed_field(self.arms["C2"], value=value))
            result = run_analyzer(self.arms, "--top-k", 4)
        self.assertEqual(result.returncode, 1, result.stderr)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["cross_arm"]["pass"])
        self.assertEqual(payload["cross_arm"]["failure_count"], 2)
        self.assertTrue(payload["candidate_repeat"]["pass"])
        self.assertEqual(payload["candidate_repeat"]["failure_count"], 0)

    def test_candidate_repeat_failure_is_reported_separately(self) -> None:
        c1 = torch.full(FIELD_SHAPES["xyz"], -2.0, dtype=torch.float32)
        c2 = torch.full(FIELD_SHAPES["xyz"], 4.0, dtype=torch.float32)
        with ExitStack() as stack:
            stack.enter_context(changed_field(self.arms["C1"], value=c1))
            stack.enter_context(changed_field(self.arms["C2"], value=c2))
            result = run_analyzer(self.arms, "--top-k", 4)
        self.assertEqual(result.returncode, 1, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["cross_arm"]["pass"])
        self.assertFalse(payload["candidate_repeat"]["pass"])
        self.assertEqual(payload["candidate_repeat"]["failure_count"], 1)
        failure = payload["candidate_repeat"]["worst_failures"][0]
        self.assertEqual((failure["iteration"], failure["rank"], failure["field"]), (1, 0, "xyz"))

    def test_missing_rank_tensor_fails_closed(self) -> None:
        _, tensor_path = artifact_paths(self.arms["B2"], 1025, 31)
        with removed_file(tensor_path):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("rank artifact set mismatch", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_declared_world_size_16_fails_closed(self) -> None:
        with changed_identity(self.arms["C1"], key="world_size", value=16):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("world_size is not 32", result.stderr)

    def test_cross_arm_shape_mismatch_fails_closed(self) -> None:
        value = torch.zeros((3, 3), dtype=torch.float32)
        with changed_field(self.arms["C1"], value=value):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("frozen Gaussian shape mismatch", result.stderr)

    def test_cross_arm_dtype_mismatch_fails_closed(self) -> None:
        value = torch.zeros(FIELD_SHAPES["xyz"], dtype=torch.float64)
        with changed_field(self.arms["C1"], value=value):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("strided torch.float32", result.stderr)

    def test_nan_gradient_fails_closed_before_comparison(self) -> None:
        value = torch.zeros(FIELD_SHAPES["xyz"], dtype=torch.float32)
        value[0, 0] = float("nan")
        with changed_field(self.arms["C1"], value=value):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-finite gradient", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_four_arm_paths_must_be_distinct(self) -> None:
        aliases = {role: self.arms["B1"] for role in ROLES}
        result = run_analyzer(aliases)
        self.assertEqual(result.returncode, 2)
        self.assertIn("four distinct arm directories", result.stderr)

    def test_four_distinct_directories_cannot_hardlink_one_snapshot_tree(self) -> None:
        with tempfile.TemporaryDirectory(dir=self.root) as temporary:
            root = Path(temporary)
            write_frozen_inputs(root)
            aliases = {}
            previous_completion_sha256 = "0" * 64
            for role in ROLES:
                arm = root / role.lower()
                identity, contract = write_launch_contract(
                    arm, role, previous_completion_sha256
                )
                shutil.copytree(
                    self.arms["B1"] / "gradient_snapshots",
                    arm / "gradient_snapshots",
                    copy_function=os.link,
                )
                previous_completion_sha256 = write_completion(
                    arm, role, identity, contract
                )
                aliases[role] = arm
            result = run_analyzer(aliases)
        self.assertEqual(result.returncode, 2)
        self.assertIn("artifact reuses inode", result.stderr)

    def test_snapshot_role_is_bound_to_launch_contract(self) -> None:
        with changed_identity(self.arms["C1"], key="arm_role", value="B1"):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("snapshot arm_role mismatch", result.stderr)

    def test_same_bogus_shape_and_dtype_in_all_arms_still_fails_closed(self) -> None:
        value = torch.zeros((1,), dtype=torch.float16)
        with ExitStack() as stack:
            for role in ROLES:
                stack.enter_context(changed_field(self.arms[role], value=value))
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("strided torch.float32", result.stderr)

    def test_point_count_cannot_drift_across_frozen_iterations(self) -> None:
        gradients = {
            field: torch.zeros((3, *shape[1:]), dtype=torch.float32)
            for field, shape in FIELD_SHAPES.items()
        }
        with ExitStack() as stack:
            for role in ROLES:
                stack.enter_context(
                    changed_gradients(
                        self.arms[role],
                        gradients=gradients,
                        iteration=1025,
                    )
                )
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("point count changed across iterations", result.stderr)

    def test_duplicate_json_keys_are_rejected(self) -> None:
        manifest_path, _ = artifact_paths(self.arms["B1"], 1, 0)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        schema = manifest.pop("schema")
        duplicate = (
            '{"schema":"forged","schema":'
            + json.dumps(schema)
            + ","
            + json.dumps(manifest, sort_keys=True)[1:]
        ).encode("utf-8")
        with changed_bytes(manifest_path, duplicate):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("duplicate JSON object key", result.stderr)

    def test_nested_bool_is_not_equal_to_integer_metadata(self) -> None:
        _, tensor_path = artifact_paths(self.arms["B1"], 1, 0)
        original = tensor_path.read_bytes()
        try:
            payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
            payload["fields"]["xyz"]["group_index"] = False
            torch.save(payload, tensor_path)
            result = run_analyzer(self.arms)
        finally:
            tensor_path.write_bytes(original)
        self.assertEqual(result.returncode, 2)
        self.assertIn("manifest/payload fields mismatch", result.stderr)

    def test_finite_ratio_overflow_is_encoded_without_nonfinite_json(self) -> None:
        record = correctness.failure_record(
            pair="B1_vs_C1",
            iteration=1,
            rank=0,
            field="xyz",
            dtype=torch.float64,
            shape=torch.Size([1]),
            envelope=float.fromhex("0x0.0000000000001p-1022"),
            observed={"max_abs": 1.0, "max_location": {}},
        )
        self.assertIsNone(record["observed_to_envelope_ratio"])
        self.assertTrue(record["ratio_is_infinite"])
        json.dumps(record, allow_nan=False)

    def test_aggregate_overflow_fails_closed(self) -> None:
        aggregate = correctness.new_pair_aggregate()
        aggregate["sum_abs"] = sys.float_info.max
        with self.assertRaises(correctness.ContractError):
            correctness.update_pair_aggregate(
                aggregate,
                {
                    "exact_value_equal": False,
                    "mismatch_elements": 1,
                    "sum_abs": sys.float_info.max,
                    "max_abs": 1.0,
                    "max_location": {},
                },
                iteration=1,
                rank=0,
                field="xyz",
                numel=1,
            )

    def test_runtime_provenance_tamper_fails_closed(self) -> None:
        path = (
            self.arms["B1"]
            / "launcher_logs"
            / "correctness_runtime_provenance.json"
        )
        with changed_bytes(path, path.read_bytes() + b" "):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("runtime provenance SHA256 mismatch", result.stderr)

    def test_completion_must_match_hash_chain_launch_contract(self) -> None:
        path = self.arms["C1"] / "launcher_logs" / "correctness_completion.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["previous_arm_completion_sha256"] = "f" * 64
        changed = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
        with changed_bytes(path, changed):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not match launch contract", result.stderr)

    def test_frozen_ply_content_tamper_fails_closed(self) -> None:
        path = self.root / "synthetic_ply" / "point_cloud.ply"
        with changed_bytes(path, path.read_bytes() + b"0 0 0\n"):
            result = run_analyzer(self.arms)
        self.assertEqual(result.returncode, 2)
        self.assertIn("frozen input PLY SHA256 mismatch", result.stderr)

    def test_existing_output_is_not_overwritten(self) -> None:
        output = self.root / "existing-analysis.json"
        output.write_text("sentinel\n", encoding="utf-8")
        try:
            result = run_analyzer(self.arms, "--output", output)
            self.assertEqual(result.returncode, 2)
            self.assertIn("refusing to overwrite", result.stderr)
            self.assertEqual(output.read_text(encoding="utf-8"), "sentinel\n")
        finally:
            output.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
