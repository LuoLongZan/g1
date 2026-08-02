"""Non-overlapping phase profiler for the Grendel-GS training step.

The existing `utils.timer.Timer` only fires on `log_interval` iterations and its
keys nest (``loss_computation`` contains ``local_loss_computation``, and so on),
so summing them double-counts.  This module records a flat, mutually exclusive
partition of every training step instead, so the phase table sums to the
measured step time and the communication share can be read directly.

Design notes:

- Each phase is closed before the next one opens, so ``sum(phases) == step``
  up to a residual that is reported explicitly rather than hidden.
- Timing uses CUDA events recorded on the current stream, so we do not inject
  ``cuda.synchronize()`` calls inside the step that would serialize work and
  hide kernel/communication overlap.  A single synchronize happens once per
  step, when the events are read.
- The backward pass also performs all-to-all communication, through
  ``torch.distributed.nn.functional``.  That cost is inside the backward phase,
  so it is additionally bracketed by :class:`_BwdSpan`, an identity autograd
  op whose ``backward`` opens/closes a nested span around the backward
  collective.
- Enabled only with ``--profile_phases``, and only after
  ``--profile_warmup_batches`` batches, so warm-up work (dataset paging,
  cuDNN/NCCL autotuning, strategy warm-up) never pollutes the steady state.
"""

import json
import os
import time
from collections import OrderedDict

import torch

import utils.general_utils as utils

# Phases are recorded in this order; the report preserves it for readability.
PHASE_ORDER = [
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
]

# Sub-measurements that live *inside* one of the phases above.  They are
# reported separately and never added into the phase total.
NESTED_KEYS = [
    "fwd_a2a_local2j",     # inside fwd_a2a: routing / destination masks
    "fwd_a2a_sizes",       # inside fwd_a2a: all_gather of the size matrix
    "fwd_a2a_pack",        # inside fwd_a2a: gather + cat of send buffers
    "fwd_a2a_collective",  # inside fwd_a2a: the all_to_all calls themselves
    "fwd_a2a_unpack",      # inside fwd_a2a: split + cat of received buffers
    "bwd_a2a_collective",  # inside backward: the autograd all_to_all
    # Only present under --profile_imbalance: barriers placed right before the
    # forward/backward collectives.  They measure how long this rank waits for
    # the slowest rank, which is otherwise hidden inside the collective span.
    "fwd_a2a_wait",
    "bwd_a2a_wait",
]

# Phase / nested keys counted as communication for the comm share.
COMM_PHASES = ["fwd_a2a"]
COMM_NESTED = ["bwd_a2a_collective"]


class _Span:
    __slots__ = ("start_event", "stop_event", "cpu_start", "cpu_stop", "closed")

    def __init__(self):
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.stop_event = torch.cuda.Event(enable_timing=True)
        self.cpu_start = 0.0
        self.cpu_stop = 0.0
        self.closed = False


class _BwdSpan(torch.autograd.Function):
    """Identity in forward; opens or closes a nested span in backward.

    Wrapping the *inputs* of a communication op with ``mode="close"`` and its
    *outputs* with ``mode="open"`` brackets the backward collective, because
    the backward graph runs output-side nodes before the op and input-side
    nodes after it.
    """

    @staticmethod
    def forward(ctx, key, mode, *tensors):
        ctx.key = key
        ctx.mode = mode
        return tuple(t.view_as(t) for t in tensors)

    @staticmethod
    def backward(ctx, *grads):
        prof = get_profiler()
        if prof is not None:
            if ctx.mode == "open":
                # The output-side identity runs immediately before autograd's
                # all-to-all backward.  A diagnostic barrier here therefore
                # separates arrival skew from the transfer itself, symmetrically
                # with the forward path.  No-op without --profile_imbalance.
                prof.barrier_to_split_wait("bwd_a2a_wait")
                prof.start_nested(ctx.key)
            else:
                prof.stop_nested(ctx.key)
        return (None, None) + grads


class PhaseProfiler:
    """Records a flat, non-overlapping partition of each training step."""

    def __init__(self, args):
        self.enabled = bool(getattr(args, "profile_phases", False))
        self.measure_imbalance = bool(getattr(args, "profile_imbalance", False))
        self.warmup_batches = int(getattr(args, "profile_warmup_batches", 20))
        self.max_batches = int(getattr(args, "profile_max_batches", -1))
        self.out_path = getattr(args, "profile_output", "") or None
        if self.enabled and self.out_path is None:
            self.out_path = os.path.join(
                args.log_folder,
                "phase_profile_ws={}_rk={}.json".format(
                    utils.WORLD_SIZE, utils.GLOBAL_RANK
                ),
            )

        self.batch_index = -1
        self.recording = False
        self._open_key = None
        self._spans = OrderedDict()
        self._step_span = None

        # samples[key][i] is the total time of ``key`` during recorded batch i.
        self.samples = OrderedDict()
        self.step_samples = []
        self.step_wall_samples = []
        self.n_recorded = 0

    # ---- lifecycle -----------------------------------------------------

    def begin_step(self):
        """Open a step.  Called once per optimizer step, before any phase."""
        if not self.enabled:
            return
        self.batch_index += 1
        self.recording = self.batch_index >= self.warmup_batches
        if self.max_batches > 0 and self.n_recorded >= self.max_batches:
            self.recording = False
        if not self.recording:
            return
        self._spans = OrderedDict()
        self._open_key = None
        self._step_span = _Span()
        self._step_span.cpu_start = time.perf_counter()
        self._step_span.start_event.record()

    def end_step(self):
        """Close a step and fold its spans into the running samples."""
        if not self.enabled or not self.recording:
            return
        if self._open_key is not None:
            self.stop(self._open_key)
        self._step_span.stop_event.record()
        self._step_span.cpu_stop = time.perf_counter()

        # One synchronize per step, so every recorded event is readable.
        torch.cuda.synchronize()

        step_ms = self._step_span.start_event.elapsed_time(self._step_span.stop_event)
        self.step_samples.append(step_ms)
        self.step_wall_samples.append(
            (self._step_span.cpu_stop - self._step_span.cpu_start) * 1000.0
        )

        for key, spans in self._spans.items():
            total = 0.0
            for span in spans:
                if span.closed:
                    total += span.start_event.elapsed_time(span.stop_event)
            if key not in self.samples:
                # Pad so every key's array stays aligned with the batch index.
                self.samples[key] = [0.0] * self.n_recorded
            self.samples[key].append(total)

        for key in self.samples:
            if key not in self._spans:
                self.samples[key].append(0.0)

        self.n_recorded += 1
        self._spans = OrderedDict()
        self._step_span = None

    # ---- phase recording ----------------------------------------------

    def start(self, key):
        """Open a top-level phase, implicitly closing the previous one."""
        if not self.enabled or not self.recording:
            return
        if self._open_key is not None and self._open_key != key:
            self.stop(self._open_key)
        span = _Span()
        span.cpu_start = time.perf_counter()
        span.start_event.record()
        self._spans.setdefault(key, []).append(span)
        self._open_key = key

    def stop(self, key):
        if not self.enabled or not self.recording:
            return
        spans = self._spans.get(key)
        if not spans or spans[-1].closed:
            return
        span = spans[-1]
        span.stop_event.record()
        span.cpu_stop = time.perf_counter()
        span.closed = True
        if self._open_key == key:
            self._open_key = None

    def start_nested(self, key):
        """Open a span inside the currently open phase; does not close it."""
        if not self.enabled or not self.recording:
            return
        span = _Span()
        span.cpu_start = time.perf_counter()
        span.start_event.record()
        self._spans.setdefault(key, []).append(span)

    def stop_nested(self, key):
        if not self.enabled or not self.recording:
            return
        spans = self._spans.get(key)
        if not spans or spans[-1].closed:
            return
        span = spans[-1]
        span.stop_event.record()
        span.cpu_stop = time.perf_counter()
        span.closed = True

    def barrier_to_split_wait(self, key="fwd_a2a_wait"):
        """Time a barrier so a following collective measures transfer only.

        A collective's duration includes however long this rank sat idle waiting
        for the slowest participant, so on its own it cannot say whether the
        cost is the network or load imbalance.  Under ``--profile_imbalance`` a
        barrier is timed here: it absorbs the skew, and whatever the collective
        reports afterwards is transfer.  No-op unless the flag is set, because
        the barrier itself destroys overlap.
        """
        if not self.enabled or not self.recording or not self.measure_imbalance:
            return
        self.start_nested(key)
        torch.distributed.barrier(group=utils.DEFAULT_GROUP)
        self.stop_nested(key)

    def mark_backward_a2a(self, send_tensors, recv_tensors,
                          key="bwd_a2a_collective"):
        """Bracket the backward collective of one forward all-to-all.

        ``send_tensors`` / ``recv_tensors`` are the input and output lists that
        were handed to the differentiable all-to-all.  Both lists are updated
        in place with the wrapped aliases, so callers keep using them normally.

        Must be called *after* the forward collective, so the received tensors
        already carry the collective's ``grad_fn``.
        """
        if not self.enabled or not self.recording:
            return

        grad_recv = [i for i, t in enumerate(recv_tensors) if t.requires_grad]
        grad_send = [i for i, t in enumerate(send_tensors) if t.requires_grad]
        if not grad_recv or not grad_send:
            return

        opened = _BwdSpan.apply(
            key, "open", *[recv_tensors[i] for i in grad_recv]
        )
        for slot, tensor in zip(grad_recv, opened):
            recv_tensors[slot] = tensor

        # The send tensors were already consumed by the forward collective, so
        # wrapping them now would not attach to the graph.  Instead the close
        # side is registered as a hook on their grads, which are produced by
        # the backward collective.
        state = {"pending": len(grad_send)}

        def _close(_grad):
            state["pending"] -= 1
            if state["pending"] == 0:
                self.stop_nested(key)
            return None

        for i in grad_send:
            send_tensors[i].register_hook(_close)

    # ---- reporting -----------------------------------------------------

    def summary(self, drop_first=0):
        """Aggregate the recorded samples into a report dictionary."""
        if not self.enabled or self.n_recorded == 0:
            return None

        def stats(values):
            vals = values[drop_first:]
            if not vals:
                return None
            ordered = sorted(vals)
            n = len(ordered)
            return {
                "mean_ms": sum(ordered) / n,
                "median_ms": ordered[n // 2],
                "p90_ms": ordered[min(n - 1, int(0.9 * n))],
                "min_ms": ordered[0],
                "max_ms": ordered[-1],
                "n": n,
            }

        step = stats(self.step_samples)
        phases = OrderedDict()
        for key in PHASE_ORDER:
            if key in self.samples:
                s = stats(self.samples[key])
                if s is not None:
                    phases[key] = s
        for key in self.samples:
            if key not in PHASE_ORDER and key not in NESTED_KEYS:
                s = stats(self.samples[key])
                if s is not None:
                    phases[key] = s

        nested = OrderedDict()
        for key in NESTED_KEYS:
            if key in self.samples:
                s = stats(self.samples[key])
                if s is not None:
                    nested[key] = s

        phase_sum = sum(v["mean_ms"] for v in phases.values())
        comm_ms = sum(phases[k]["mean_ms"] for k in COMM_PHASES if k in phases)
        comm_ms += sum(nested[k]["mean_ms"] for k in COMM_NESTED if k in nested)

        return {
            "rank": utils.GLOBAL_RANK,
            "world_size": utils.WORLD_SIZE,
            "n_batches_recorded": self.n_recorded,
            "warmup_batches": self.warmup_batches,
            "drop_first": drop_first,
            "step": step,
            "step_wall": stats(self.step_wall_samples),
            "phases": phases,
            "nested": nested,
            "phase_sum_mean_ms": phase_sum,
            "residual_mean_ms": (step["mean_ms"] - phase_sum) if step else None,
            "comm_mean_ms": comm_ms,
            "comm_fraction_of_step": (
                comm_ms / step["mean_ms"] if step and step["mean_ms"] > 0 else None
            ),
            "per_batch_step_ms": self.step_samples,
        }

    def write(self, drop_first=0):
        report = self.summary(drop_first=drop_first)
        if report is None:
            return None
        with open(self.out_path, "w") as f:
            json.dump(report, f, indent=2)
        return report

    def format_table(self, drop_first=0):
        report = self.summary(drop_first=drop_first)
        if report is None:
            return ""
        step_mean = report["step"]["mean_ms"]

        def share(ms):
            return 100.0 * ms / step_mean if step_mean else 0.0

        lines = [
            "phase profile  rank={} ws={} batches={} (first {} skipped)".format(
                report["rank"],
                report["world_size"],
                report["n_batches_recorded"],
                report["warmup_batches"],
            ),
            "{:<24} {:>10} {:>10} {:>10} {:>8}".format(
                "phase", "mean_ms", "median_ms", "p90_ms", "share"
            ),
        ]
        for key, s in report["phases"].items():
            lines.append(
                "{:<24} {:>10.3f} {:>10.3f} {:>10.3f} {:>7.2f}%".format(
                    key, s["mean_ms"], s["median_ms"], s["p90_ms"],
                    share(s["mean_ms"]),
                )
            )
        lines.append(
            "{:<24} {:>10.3f} {:>10} {:>10} {:>7.2f}%".format(
                "residual", report["residual_mean_ms"], "-", "-",
                share(report["residual_mean_ms"]),
            )
        )
        lines.append(
            "{:<24} {:>10.3f} {:>10.3f} {:>10.3f}".format(
                "STEP(total)", step_mean,
                report["step"]["median_ms"], report["step"]["p90_ms"],
            )
        )
        if report["nested"]:
            lines.append("-- nested (inside a phase above; not added in) --")
            for key, s in report["nested"].items():
                lines.append(
                    "{:<24} {:>10.3f} {:>10.3f} {:>10.3f} {:>7.2f}%".format(
                        key, s["mean_ms"], s["median_ms"], s["p90_ms"],
                        share(s["mean_ms"]),
                    )
                )
        lines.append(
            "communication: {:.3f} ms = {:.2f}% of step".format(
                report["comm_mean_ms"], 100.0 * report["comm_fraction_of_step"]
            )
        )
        return "\n".join(lines)


PROFILER = None


def set_profiler(profiler):
    global PROFILER
    PROFILER = profiler


def get_profiler():
    return PROFILER
