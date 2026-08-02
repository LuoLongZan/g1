"""Exact asymmetric exchange for fused screen-space Gaussian rows.

The legacy path issues one differentiable all-to-all for nine parameter
columns and another forward-only all-to-all for two auxiliary columns.  This
module coalesces both forward payloads into one 11-column list exchange,
then sends only the nine differentiable columns on the reverse autograd path.
No rows are pruned and no dtype or value is changed.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.distributed as dist

from utils import profile_phases


DIFFERENTIABLE_COLUMNS = 9
AUXILIARY_COLUMNS = 2
FUSED_COLUMNS = DIFFERENTIABLE_COLUMNS + AUXILIARY_COLUMNS


def _validate_matrix(tensor, columns, name):
    if tensor.ndim != 2 or int(tensor.shape[1]) != int(columns):
        raise ValueError(
            "{} must have shape (N, {}), got {}".format(
                name, columns, tuple(tensor.shape)
            )
        )
    if tensor.dtype != torch.float32:
        raise ValueError("{} must use float32".format(name))
    if not tensor.is_cuda:
        raise ValueError("{} must be a CUDA tensor".format(name))


class _FusedScreenAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        output_split_sizes,
        group,
        *send_chunks,
    ):
        output_split_sizes = tuple(int(value) for value in output_split_sizes)
        if any(value < 0 for value in output_split_sizes):
            raise ValueError("all-to-all split sizes must be non-negative")

        process_group = dist.group.WORLD if group is None else group
        world_size = int(dist.get_world_size(group=process_group))
        if len(send_chunks) != world_size or len(output_split_sizes) != world_size:
            raise ValueError("split count must match process-group size")
        for index, chunk in enumerate(send_chunks):
            _validate_matrix(chunk, FUSED_COLUMNS, "send_chunks[{}]".format(index))
            if chunk.device != send_chunks[0].device:
                raise ValueError("all send chunks must use one device")

        ctx.group = process_group
        ctx.input_split_sizes = tuple(int(chunk.shape[0]) for chunk in send_chunks)
        ctx.output_split_sizes = output_split_sizes
        ctx.device = send_chunks[0].device
        ctx.dtype = send_chunks[0].dtype

        received_chunks = [
            send_chunks[0].new_empty((row_count, FUSED_COLUMNS))
            for row_count in output_split_sizes
        ]
        dist.all_to_all(
            received_chunks,
            list(send_chunks),
            group=process_group,
        )
        return tuple(received_chunks)

    @staticmethod
    def backward(ctx, *grad_received_chunks):
        profiler = profile_phases.get_profiler()
        if profiler is not None:
            profiler.barrier_to_split_wait("bwd_a2a_wait")
            profiler.start_nested("bwd_a2a_collective")
        grad_send_chunks = []
        for gradient, row_count in zip(
            grad_received_chunks, ctx.output_split_sizes
        ):
            if gradient is None:
                gradient = torch.zeros(
                    (row_count, FUSED_COLUMNS),
                    dtype=ctx.dtype,
                    device=ctx.device,
                )
            grad_send_chunks.append(
                gradient[:, :DIFFERENTIABLE_COLUMNS].contiguous()
            )
        grad_parameter_chunks = [
            torch.empty(
                (row_count, DIFFERENTIABLE_COLUMNS),
                dtype=ctx.dtype,
                device=ctx.device,
            )
            for row_count in ctx.input_split_sizes
        ]
        dist.all_to_all(
            grad_parameter_chunks,
            grad_send_chunks,
            group=ctx.group,
        )
        if profiler is not None:
            profiler.stop_nested("bwd_a2a_collective")
        grad_fused_chunks = tuple(
            torch.cat(
                (
                    gradient,
                    gradient.new_zeros(
                        (int(gradient.shape[0]), AUXILIARY_COLUMNS)
                    ),
                ),
                dim=1,
            )
            for gradient in grad_parameter_chunks
        )
        return (None, None) + grad_fused_chunks


def fused_screen_all_to_all(
    send_chunks: Sequence[torch.Tensor],
    output_split_sizes: Sequence[int],
    group=None,
) -> tuple[torch.Tensor, ...]:
    """Exchange 11 float32 columns forward and only nine backward."""

    return _FusedScreenAllToAll.apply(
        tuple(int(value) for value in output_split_sizes),
        group,
        *tuple(send_chunks),
    )
