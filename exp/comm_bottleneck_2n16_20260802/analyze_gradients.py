#!/usr/bin/env python3
"""Topology-aware all-rank gradient comparison for the frozen candidate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
ARMS = {
    "b1": ROOT / "grad_b1",
    "c1": ROOT / "grad_c1",
    "c2": ROOT / "grad_c2",
    "b2": ROOT / "grad_b2",
}
ITERATIONS = (1, 513, 993, 1009)
PAIRS = ("b1_b2", "c1_c2", "b1_c1", "b2_c2")
EXPECTED_FIELDS = ("xyz", "f_dc", "f_rest", "opacity", "scaling", "rotation")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare a topology-matched B1-C1-C2-B2 gradient contract."
    )
    for arm in ("b1", "c1", "c2", "b2"):
        parser.add_argument(
            f"--{arm}",
            type=Path,
            default=ARMS[arm],
            help=f"artifact directory for {arm.upper()}",
        )
    return parser.parse_args()


def snapshot_path(arm, iteration, rank):
    return (
        ARMS[arm]
        / "gradient_snapshots"
        / f"iteration_{iteration:07d}"
        / f"rank_{rank:05d}.pt"
    )


def load_snapshot(arm, iteration, rank):
    path = snapshot_path(arm, iteration, rank)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["schema"] != "grendel.gaussian_gradient_snapshot.v1":
        raise RuntimeError(f"unexpected snapshot schema: {path}")
    if payload["stage"] != "post_bsz_pre_step":
        raise RuntimeError(f"unexpected snapshot stage: {path}")
    if payload["iteration"] != iteration or payload["rank"] != rank:
        raise RuntimeError(f"snapshot identity mismatch: {path}")
    if tuple(payload["parameter_order"]) != EXPECTED_FIELDS:
        raise RuntimeError(f"snapshot field mismatch: {path}")
    return payload["gradients"]


def empty_stats():
    return {"sum_abs": 0.0, "count": 0, "max_abs": 0.0, "max_location": None}


def update_stats(stats, delta, iteration, rank, field, lhs, rhs):
    flat = delta.reshape(-1)
    stats["sum_abs"] += float(flat.sum(dtype=torch.float64))
    stats["count"] += int(flat.numel())
    observed = float(flat.max()) if flat.numel() else 0.0
    if observed > stats["max_abs"]:
        flat_index = int(flat.argmax())
        multi_index = list(torch.unravel_index(torch.tensor(flat_index), delta.shape))
        index = [int(value) for value in multi_index]
        stats["max_abs"] = observed
        stats["max_location"] = {
            "iteration": iteration,
            "rank": rank,
            "field": field,
            "flat_index": flat_index,
            "index": index,
            "lhs": float(lhs.reshape(-1)[flat_index]),
            "rhs": float(rhs.reshape(-1)[flat_index]),
        }


def main():
    cli = parse_args()
    for arm in ARMS:
        ARMS[arm] = getattr(cli, arm).resolve()
    aggregate = {
        pair: {
            str(iteration): {field: empty_stats() for field in EXPECTED_FIELDS}
            for iteration in ITERATIONS
        }
        for pair in PAIRS
    }
    failures = {"cross_arm": [], "candidate_repeat": []}
    exact_equal_keys = {pair: 0 for pair in PAIRS}
    total_keys = len(ITERATIONS) * 16 * len(EXPECTED_FIELDS)

    for iteration in ITERATIONS:
        for rank in range(16):
            snapshots = {
                arm: load_snapshot(arm, iteration, rank) for arm in ARMS
            }
            for field in EXPECTED_FIELDS:
                tensors = {arm: snapshots[arm][field] for arm in ARMS}
                if any(tensor is None for tensor in tensors.values()):
                    raise RuntimeError(
                        f"missing gradient: iteration={iteration} rank={rank} field={field}"
                    )
                shapes = {tuple(tensor.shape) for tensor in tensors.values()}
                dtypes = {tensor.dtype for tensor in tensors.values()}
                if len(shapes) != 1 or len(dtypes) != 1:
                    raise RuntimeError(
                        f"gradient schema mismatch: iteration={iteration} rank={rank} field={field}"
                    )
                deltas = {}
                for pair in PAIRS:
                    lhs_arm, rhs_arm = pair.split("_")
                    lhs = tensors[lhs_arm]
                    rhs = tensors[rhs_arm]
                    delta = (lhs.to(torch.float64) - rhs.to(torch.float64)).abs()
                    if not torch.isfinite(delta).all():
                        raise RuntimeError(
                            f"non-finite gradient delta: {pair} iteration={iteration} "
                            f"rank={rank} field={field}"
                        )
                    deltas[pair] = delta
                    if torch.equal(lhs, rhs):
                        exact_equal_keys[pair] += 1
                    update_stats(
                        aggregate[pair][str(iteration)][field],
                        delta,
                        iteration,
                        rank,
                        field,
                        lhs,
                        rhs,
                    )

                envelope = float(deltas["b1_b2"].max())
                checks = (
                    ("cross_arm", "b1_c1"),
                    ("cross_arm", "b2_c2"),
                    ("candidate_repeat", "c1_c2"),
                )
                for category, pair in checks:
                    observed_delta = deltas[pair]
                    observed = float(observed_delta.max())
                    if observed <= envelope:
                        continue
                    flat_index = int(observed_delta.reshape(-1).argmax())
                    lhs_arm, rhs_arm = pair.split("_")
                    lhs = tensors[lhs_arm]
                    rhs = tensors[rhs_arm]
                    failures[category].append(
                        {
                            "pair": pair,
                            "iteration": iteration,
                            "rank": rank,
                            "field": field,
                            "baseline_repeat_max_abs": envelope,
                            "observed_max_abs": observed,
                            "ratio": (
                                observed / envelope if envelope > 0.0 else math.inf
                            ),
                            "flat_index": flat_index,
                            "index": [
                                int(value)
                                for value in torch.unravel_index(
                                    torch.tensor(flat_index), observed_delta.shape
                                )
                            ],
                            "lhs": float(lhs.reshape(-1)[flat_index]),
                            "rhs": float(rhs.reshape(-1)[flat_index]),
                        }
                    )

    summarized = {}
    for pair in PAIRS:
        summarized[pair] = {}
        for iteration in ITERATIONS:
            summarized[pair][str(iteration)] = {}
            for field in EXPECTED_FIELDS:
                stats = aggregate[pair][str(iteration)][field]
                summarized[pair][str(iteration)][field] = {
                    "mean_abs": stats["sum_abs"] / stats["count"],
                    "max_abs": stats["max_abs"],
                    "max_location": stats["max_location"],
                }

    def ordered_failures(values):
        return sorted(
            values,
            key=lambda item: (
                -item["ratio"],
                item["iteration"],
                item["rank"],
                item["field"],
            ),
        )

    cross_failures = ordered_failures(failures["cross_arm"])
    repeat_failures = ordered_failures(failures["candidate_repeat"])
    output = {
        "contract": {
            "arms": {arm: str(path) for arm, path in ARMS.items()},
            "iterations": list(ITERATIONS),
            "ranks": 16,
            "fields": list(EXPECTED_FIELDS),
            "keys_per_pair": total_keys,
            "stage": "post_bsz_pre_step",
        },
        "exact_equal_keys": exact_equal_keys,
        "pair_metrics": summarized,
        "gates": {
            "cross_arm_within_topology_matched_baseline_repeat": not cross_failures,
            "candidate_repeat_within_topology_matched_baseline_repeat": not repeat_failures,
            "cross_arm_failure_count": len(cross_failures),
            "candidate_repeat_failure_count": len(repeat_failures),
            "worst_cross_arm_failures": cross_failures[:20],
            "worst_candidate_repeat_failures": repeat_failures[:20],
            "strict_all_rank_gradient_gate": not cross_failures
            and not repeat_failures,
        },
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
