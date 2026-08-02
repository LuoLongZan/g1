"""Default-off Gaussian-gradient snapshots for correctness diagnostics."""

import hashlib
import json
import os

import torch


SCHEMA = "grendel.gaussian_gradient_snapshot.v1"
STAGE = "post_bsz_pre_step"
ITERATIONS_ENV = "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS"
MODE_ENV = "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE"


def parse_snapshot_iterations(value):
    value = str(value or "").strip()
    if not value:
        return frozenset()
    iterations = set()
    for piece in value.split(","):
        piece = piece.strip()
        if not piece:
            raise ValueError(f"{ITERATIONS_ENV} contains an empty iteration")
        iteration = int(piece)
        if iteration < 1:
            raise ValueError(f"{ITERATIONS_ENV} iterations must be positive")
        iterations.add(iteration)
    return frozenset(iterations)


def gradient_snapshot_config_from_env(environ=None):
    environ = os.environ if environ is None else environ
    iterations = parse_snapshot_iterations(environ.get(ITERATIONS_ENV, ""))
    if not iterations:
        return None
    mode = str(environ.get(MODE_ENV, "dump") or "dump").strip().lower()
    if mode not in ("dump", "hash"):
        raise ValueError(f"{MODE_ENV} must be dump or hash")
    return {"iterations": iterations, "mode": mode}


def _tensor_bytes(tensor):
    if tensor.numel() == 0:
        return b""
    return tensor.view(torch.uint8).numpy().tobytes(order="C")


def _atomic_json_dump(value, path):
    temporary = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_torch_save(value, path):
    temporary = f"{path}.tmp.{os.getpid()}"
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def maybe_save_gaussian_gradient_snapshot(
    config,
    optimizer,
    *,
    model_path,
    iteration,
    rank,
    world_size,
    batch_size,
    normalization,
):
    if config is None or int(iteration) not in config["iterations"]:
        return None
    parameter_order = []
    fields = {}
    gradients = {}
    aggregate = hashlib.sha256()
    for group_index, group in enumerate(optimizer.param_groups):
        params = list(group.get("params", ()))
        if len(params) != 1:
            raise ValueError(
                f"Gaussian optimizer group {group_index} must contain one parameter"
            )
        field = str(group.get("name", "")).strip()
        if not field or field in fields:
            raise ValueError(f"invalid or duplicate optimizer field: {field!r}")
        parameter_order.append(field)
        grad = params[0].grad
        if grad is None:
            cpu_grad = None
            metadata = {
                "field": field,
                "group_index": group_index,
                "has_gradient": False,
                "dtype": None,
                "shape": None,
                "numel": 0,
                "sha256": None,
            }
        else:
            cpu_grad = grad.detach().contiguous().to(device="cpu")
            digest = hashlib.sha256(_tensor_bytes(cpu_grad)).hexdigest()
            metadata = {
                "field": field,
                "group_index": group_index,
                "has_gradient": True,
                "dtype": str(cpu_grad.dtype),
                "shape": [int(dim) for dim in cpu_grad.shape],
                "numel": int(cpu_grad.numel()),
                "sha256": digest,
            }
        fields[field] = metadata
        gradients[field] = cpu_grad if config["mode"] == "dump" else None
        aggregate.update(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        )
        aggregate.update(b"\n")

    snapshot_dir = os.path.join(
        os.fspath(model_path),
        "gradient_snapshots",
        f"iteration_{int(iteration):07d}",
    )
    os.makedirs(snapshot_dir, exist_ok=True)
    stem = f"rank_{int(rank):05d}"
    tensor_name = f"{stem}.pt" if config["mode"] == "dump" else None
    common = {
        "schema": SCHEMA,
        "stage": STAGE,
        "rank": int(rank),
        "world_size": int(world_size),
        "iteration": int(iteration),
        "mode": config["mode"],
        "batch_size": int(batch_size),
        "normalization": str(normalization),
        "parameter_order": parameter_order,
        "fields": fields,
        "aggregate_sha256": aggregate.hexdigest(),
        "tensor_file": tensor_name,
    }
    if tensor_name is not None:
        payload = dict(common)
        payload["gradients"] = gradients
        _atomic_torch_save(payload, os.path.join(snapshot_dir, tensor_name))
    manifest_path = os.path.join(snapshot_dir, f"{stem}.json")
    _atomic_json_dump(common, manifest_path)
    return manifest_path
