#!/usr/bin/env python3
"""Analyze the frozen 2x8 B1-C1-C2-B2 communication experiment."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from statistics import mean, median

import numpy as np


ROOT = Path(__file__).resolve().parent
ARMS = {
    "b1": ROOT / "formal_b1",
    "c1": ROOT / "formal_c1",
    "c2": ROOT / "formal_c2",
    "b2": ROOT / "formal_b2",
}
PHASES = (
    "fwd_preprocess",
    "fwd_a2a",
    "fwd_render",
    "loss",
    "backward",
    "finish_strategy",
)
NESTED = (
    "fwd_a2a_local2j",
    "fwd_a2a_sizes",
    "fwd_a2a_pack",
    "fwd_a2a_collective",
    "fwd_a2a_unpack",
    "bwd_a2a_collective",
)
PLY_GROUPS = {
    "xyz": ("x", "y", "z"),
    "f_dc": tuple(f"f_dc_{index}" for index in range(3)),
    "f_rest": tuple(f"f_rest_{index}" for index in range(45)),
    "opacity": ("opacity",),
    "scale": tuple(f"scale_{index}" for index in range(3)),
    "rotation": tuple(f"rot_{index}" for index in range(4)),
}
LOSS_RE = re.compile(r"iteration\[[^]]+\) loss: \[(.*?)\] image: (\[.*\])")
FLOAT32_RE = re.compile(r"np\.float32\(([^)]+)\)")
EPOCH_RE = re.compile(r"epoch (\d+) loss: ([0-9eE+.-]+)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze a topology-matched B1-C1-C2-B2 performance contract."
    )
    for arm in ("b1", "c1", "c2", "b2"):
        parser.add_argument(
            f"--{arm}",
            type=Path,
            default=ARMS[arm],
            help=f"artifact directory for {arm.upper()}",
        )
    return parser.parse_args()


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def load_profiles(path):
    profiles = []
    for profile_path in path.glob("phase_profile_ws=16_rk=*.json"):
        profile = json.loads(profile_path.read_text())
        profiles.append(profile)
    profiles.sort(key=lambda profile: int(profile["rank"]))
    if [int(profile["rank"]) for profile in profiles] != list(range(16)):
        raise RuntimeError(f"incomplete profiles: {path}")
    batch_counts = {len(profile["per_batch_step_ms"]) for profile in profiles}
    if batch_counts != {40}:
        raise RuntimeError(f"unexpected profile batch counts: {path}: {batch_counts}")
    return profiles


def parse_log(path):
    text = path.read_text(errors="replace")
    losses = []
    cameras = []
    for line in text.splitlines():
        match = LOSS_RE.search(line)
        if match:
            losses.extend(float(value) for value in FLOAT32_RE.findall(match.group(1)))
            cameras.extend(ast.literal_eval(match.group(2)))
    epochs = {int(index): float(value) for index, value in EPOCH_RE.findall(text)}
    total_match = re.search(r"end2end total_time: ([0-9.]+) s", text)
    memory_match = re.search(r"Max Memory usage: ([0-9.]+) GB", text)
    if len(losses) != 1024 or len(cameras) != 1024 or len(epochs) != 16:
        raise RuntimeError(
            f"unexpected training log cardinality: {path}: "
            f"loss={len(losses)} camera={len(cameras)} epoch={len(epochs)}"
        )
    return {
        "losses": losses,
        "cameras": cameras,
        "epochs": epochs,
        "makespan_s": float(total_match.group(1)) if total_match else None,
        "peak_memory_gb": float(memory_match.group(1)) if memory_match else None,
    }


def parse_contract(path):
    result = {}
    for line in path.read_text().splitlines():
        key, value = line.split("=", 1)
        result[key] = value
    return result


def arm_summary(path):
    profiles = load_profiles(path)
    critical = [
        max(batch_values)
        for batch_values in zip(
            *(profile["per_batch_step_ms"] for profile in profiles)
        )
    ]
    log = parse_log(path / "python_ws=16_rk=0.log")
    return {
        "critical_step_ms": {
            "mean": mean(critical),
            "median": median(critical),
            "p90": percentile(critical, 90),
            "min": min(critical),
            "max": max(critical),
            "samples": len(critical),
        },
        "rank_step_mean_ms": mean(profile["step"]["mean_ms"] for profile in profiles),
        "phases_mean_ms": {
            phase: mean(profile["phases"][phase]["mean_ms"] for profile in profiles)
            for phase in PHASES
        },
        "nested_mean_ms": {
            phase: mean(profile["nested"][phase]["mean_ms"] for profile in profiles)
            for phase in NESTED
        },
        "apparent_comm_mean_ms": mean(profile["comm_mean_ms"] for profile in profiles),
        "makespan_s": log["makespan_s"],
        "peak_memory_gb_rank0": log["peak_memory_gb"],
        "epoch_16_loss": log["epochs"][16],
        "contract": parse_contract(path / "launcher_logs" / "launch_contract.txt"),
        "log": log,
    }


def ply_path(arm, rank):
    return (
        ARMS[arm]
        / "point_cloud"
        / "iteration_1009"
        / f"point_cloud_rk{rank}_ws16.ply"
    )


def open_ply(path):
    with path.open("rb") as stream:
        header_lines = []
        while True:
            line = stream.readline()
            if not line:
                raise RuntimeError(f"unterminated PLY header: {path}")
            decoded = line.decode("ascii").strip()
            header_lines.append(decoded)
            if decoded == "end_header":
                offset = stream.tell()
                break
    if "format binary_little_endian 1.0" not in header_lines:
        raise RuntimeError(f"unsupported PLY format: {path}")
    vertex_line = next(line for line in header_lines if line.startswith("element vertex "))
    count = int(vertex_line.split()[-1])
    properties = [
        line.split()[-1] for line in header_lines if line.startswith("property float ")
    ]
    dtype = np.dtype([(name, "<f4") for name in properties])
    return np.memmap(path, mode="r", offset=offset, dtype=dtype, shape=(count,))


def compare_ply_pair(lhs_arm, rhs_arm):
    aggregate = {
        group: {"sum_abs": 0.0, "count": 0, "max_abs": 0.0, "location": None}
        for group in PLY_GROUPS
    }
    total_vertices = 0
    for rank in range(16):
        lhs = open_ply(ply_path(lhs_arm, rank))
        rhs = open_ply(ply_path(rhs_arm, rank))
        if lhs.shape != rhs.shape or lhs.dtype.names != rhs.dtype.names:
            raise RuntimeError(f"PLY shape/schema mismatch: rank={rank} {lhs_arm}/{rhs_arm}")
        total_vertices += int(lhs.shape[0])
        for group, fields in PLY_GROUPS.items():
            for field in fields:
                delta = np.abs(
                    lhs[field].astype(np.float64) - rhs[field].astype(np.float64)
                )
                if not np.isfinite(delta).all():
                    raise RuntimeError(
                        f"non-finite PLY delta: {lhs_arm}/{rhs_arm} rank={rank} field={field}"
                    )
                aggregate[group]["sum_abs"] += float(delta.sum())
                aggregate[group]["count"] += int(delta.size)
                field_max = float(delta.max(initial=0.0))
                if field_max > aggregate[group]["max_abs"]:
                    row = int(delta.argmax())
                    aggregate[group]["max_abs"] = field_max
                    aggregate[group]["location"] = {
                        "rank": rank,
                        "field": field,
                        "row": row,
                        "lhs": float(lhs[field][row]),
                        "rhs": float(rhs[field][row]),
                    }
    return {
        "vertices": total_vertices,
        "groups": {
            group: {
                "mean_abs": stats["sum_abs"] / stats["count"],
                "max_abs": stats["max_abs"],
                "max_location": stats["location"],
            }
            for group, stats in aggregate.items()
        },
    }


def compare_loss(lhs, rhs):
    lhs_values = np.asarray(lhs["losses"], dtype=np.float64)
    rhs_values = np.asarray(rhs["losses"], dtype=np.float64)
    delta = np.abs(lhs_values - rhs_values)
    index = int(delta.argmax())
    return {
        "mean_abs": float(delta.mean()),
        "max_abs": float(delta[index]),
        "max_index": index,
        "lhs": float(lhs_values[index]),
        "rhs": float(rhs_values[index]),
        "epoch_16_abs": abs(lhs["epochs"][16] - rhs["epochs"][16]),
    }


def main():
    cli = parse_args()
    for arm in ARMS:
        ARMS[arm] = getattr(cli, arm).resolve()
    summaries = {name: arm_summary(path) for name, path in ARMS.items()}
    logs = {name: summaries[name].pop("log") for name in ARMS}
    camera_order_equal = all(
        logs[name]["cameras"] == logs["b1"]["cameras"] for name in ARMS
    )
    loss_pairs = {
        "b1_b2": compare_loss(logs["b1"], logs["b2"]),
        "c1_c2": compare_loss(logs["c1"], logs["c2"]),
        "b1_c1": compare_loss(logs["b1"], logs["c1"]),
        "b2_c2": compare_loss(logs["b2"], logs["c2"]),
    }
    ply_pairs = {
        "b1_b2": compare_ply_pair("b1", "b2"),
        "c1_c2": compare_ply_pair("c1", "c2"),
        "b1_c1": compare_ply_pair("b1", "c1"),
        "b2_c2": compare_ply_pair("b2", "c2"),
    }
    baseline_mean = mean(
        summaries[name]["critical_step_ms"]["mean"] for name in ("b1", "b2")
    )
    candidate_mean = mean(
        summaries[name]["critical_step_ms"]["mean"] for name in ("c1", "c2")
    )
    baseline_median = mean(
        summaries[name]["critical_step_ms"]["median"] for name in ("b1", "b2")
    )
    candidate_median = mean(
        summaries[name]["critical_step_ms"]["median"] for name in ("c1", "c2")
    )
    baseline_loss_max = loss_pairs["b1_b2"]["max_abs"]
    cross_loss_max = max(
        loss_pairs[pair]["max_abs"] for pair in ("b1_c1", "b2_c2")
    )
    ply_noise_pass = True
    ply_failed = []
    candidate_repeat_pass = True
    candidate_repeat_failed = []
    for group in PLY_GROUPS:
        envelope = ply_pairs["b1_b2"]["groups"][group]["max_abs"]
        observed = max(
            ply_pairs[pair]["groups"][group]["max_abs"]
            for pair in ("b1_c1", "b2_c2")
        )
        if observed > envelope:
            ply_noise_pass = False
            ply_failed.append(
                {"group": group, "baseline_repeat_max": envelope, "cross_arm_max": observed}
            )
        repeat_observed = ply_pairs["c1_c2"]["groups"][group]["max_abs"]
        if repeat_observed > envelope:
            candidate_repeat_pass = False
            candidate_repeat_failed.append(
                {
                    "group": group,
                    "baseline_repeat_max": envelope,
                    "candidate_repeat_max": repeat_observed,
                }
            )
    output = {
        "contract": {"arms": {arm: str(path) for arm, path in ARMS.items()}},
        "arms": summaries,
        "performance": {
            "baseline_critical_mean_ms": baseline_mean,
            "candidate_critical_mean_ms": candidate_mean,
            "incremental_mean_speedup": baseline_mean / candidate_mean,
            "baseline_critical_median_ms": baseline_median,
            "candidate_critical_median_ms": candidate_median,
            "incremental_median_speedup": baseline_median / candidate_median,
            "mean_ranges_nonoverlap": max(
                summaries[name]["critical_step_ms"]["mean"] for name in ("c1", "c2")
            )
            < min(
                summaries[name]["critical_step_ms"]["mean"] for name in ("b1", "b2")
            ),
        },
        "camera_order_equal_1024": camera_order_equal,
        "loss_pairs": loss_pairs,
        "ply_pairs": ply_pairs,
        "gates": {
            "performance_positive": candidate_mean < baseline_mean,
            "camera_order": camera_order_equal,
            "loss_within_baseline_repeat_max": cross_loss_max <= baseline_loss_max,
            "ply_within_baseline_repeat_max_all_groups": ply_noise_pass,
            "ply_failed_groups": ply_failed,
            "candidate_repeat_within_baseline_repeat_max_all_groups": candidate_repeat_pass,
            "candidate_repeat_failed_groups": candidate_repeat_failed,
            "all_rank_gradient_gate": "NOT_RUN",
            "strict_lossless_claim": False,
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
