#!/usr/bin/env python3
"""Small NCCL contract test for the asymmetric fused screen exchange."""

import os

import torch
import torch.distributed as dist

from gaussian_renderer.fused_screen_exchange import fused_screen_all_to_all


def main():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    send_chunks = []
    send_counts = []
    for destination in range(world_size):
        rows = (rank + 2 * destination) % 3 + 1
        send_counts.append(rows)
        values = torch.arange(
            rows * 11, dtype=torch.float32, device="cuda"
        ).reshape(rows, 11)
        values = values + float(10000 * rank + 1000 * destination)
        send_chunks.append(values.requires_grad_())

    local_counts = torch.tensor(send_counts, dtype=torch.int64, device="cuda")
    all_counts = torch.empty(
        (world_size, world_size), dtype=torch.int64, device="cuda"
    )
    dist.all_gather_into_tensor(all_counts, local_counts)
    output_counts = [int(all_counts[source, rank]) for source in range(world_size)]

    received = fused_screen_all_to_all(
        send_chunks, output_counts, group=dist.group.WORLD
    )
    assert len(received) == world_size
    for source, chunk in enumerate(received):
        rows = output_counts[source]
        expected = torch.arange(
            rows * 11, dtype=torch.float32, device="cuda"
        ).reshape(rows, 11)
        expected = expected + float(10000 * source + 1000 * rank)
        torch.testing.assert_close(chunk, expected, rtol=0.0, atol=0.0)

    weight = float(rank + 1)
    loss = sum(chunk[:, :9].sum() * weight for chunk in received)
    loss.backward()
    for destination, chunk in enumerate(send_chunks):
        expected = torch.zeros_like(chunk)
        expected[:, :9] = float(destination + 1)
        torch.testing.assert_close(chunk.grad, expected, rtol=0.0, atol=0.0)

    dist.barrier()
    if rank == 0:
        print("fused screen exchange forward/backward contract: PASS")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
