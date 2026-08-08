import unittest
from collections import OrderedDict
from unittest import mock

from utils import profile_phases


def _zero_matrix(world_size, num_cameras):
    return [
        [[0 for _ in range(num_cameras)] for _ in range(world_size)]
        for _ in range(world_size)
    ]


def _collective_entries(*, forward):
    return {
        "size_all_gather": 1,
        "forward_payload_all_to_all": forward,
        "backward_payload_all_to_all": 1,
    }


class ScreenTransportSummaryTests(unittest.TestCase):
    def test_exact_peer_tiers_rows_and_logical_bytes(self):
        matrix = _zero_matrix(4, 2)

        # Rank 1 sends [3, 4, 5, 6] rows to peers 0..3.
        matrix[1][0] = [1, 2]
        matrix[1][1] = [3, 1]
        matrix[1][2] = [2, 3]
        matrix[1][3] = [0, 6]

        # Rank 1 receives [2, 4, 7, 9] rows from peers 0..3.
        matrix[0][1] = [2, 0]
        matrix[2][1] = [4, 3]
        matrix[3][1] = [8, 1]

        sample = profile_phases.summarize_screen_transport(
            matrix,
            rank=1,
            ranks_per_node=2,
            batch_index=20,
            iteration=641,
            mode="default",
            collective_entries=_collective_entries(forward=2),
        )

        self.assertEqual(sample["status"], "ok")
        self.assertEqual(sample["send_rows_by_peer"], [3, 4, 5, 6])
        self.assertEqual(sample["recv_rows_by_peer"], [2, 4, 7, 9])
        self.assertEqual(
            sample["forward_send_rows"],
            {"self": 4, "intra_node": 3, "inter_node": 11, "total": 18},
        )
        self.assertEqual(
            sample["forward_recv_rows"],
            {"self": 4, "intra_node": 2, "inter_node": 16, "total": 22},
        )
        self.assertEqual(sample["backward_send_rows"], sample["forward_recv_rows"])
        self.assertEqual(sample["backward_recv_rows"], sample["forward_send_rows"])
        self.assertEqual(
            sample["forward_send_logical_payload_bytes"],
            {"self": 176, "intra_node": 132, "inter_node": 484, "total": 792},
        )
        self.assertEqual(
            sample["forward_recv_logical_payload_bytes"],
            {"self": 176, "intra_node": 88, "inter_node": 704, "total": 968},
        )
        self.assertEqual(
            sample["backward_send_logical_payload_bytes"],
            {"self": 144, "intra_node": 72, "inter_node": 576, "total": 792},
        )
        self.assertEqual(
            sample["backward_recv_logical_payload_bytes"],
            {"self": 144, "intra_node": 108, "inter_node": 396, "total": 648},
        )
        self.assertEqual(
            sample["nonzero_send_peers"],
            {"self": 1, "intra_node": 1, "inter_node": 2, "total": 4},
        )
        self.assertEqual(sample["collective_entries"], _collective_entries(forward=2))

    def test_fused_all_self_uses_same_payload_width_and_one_forward_entry(self):
        matrix = _zero_matrix(4, 2)
        matrix[2][2] = [5, 6]

        sample = profile_phases.summarize_screen_transport(
            matrix,
            rank=2,
            ranks_per_node=2,
            batch_index=4,
            iteration=129,
            mode="fused",
            collective_entries=_collective_entries(forward=1),
        )

        self.assertEqual(sample["send_rows_by_peer"], [0, 0, 11, 0])
        self.assertEqual(
            sample["forward_send_rows"],
            {"self": 11, "intra_node": 0, "inter_node": 0, "total": 11},
        )
        self.assertEqual(
            sample["forward_send_logical_payload_bytes"]["total"], 11 * 44
        )
        self.assertEqual(
            sample["backward_recv_logical_payload_bytes"]["total"], 11 * 36
        )
        self.assertEqual(sample["collective_entries"], _collective_entries(forward=1))

    def test_invalid_host_metadata_fails_closed(self):
        matrix = _zero_matrix(4, 2)
        matrix[1][2][0] = -1
        with self.assertRaisesRegex(ValueError, "non-negative Python int"):
            profile_phases.summarize_screen_transport(
                matrix,
                rank=1,
                ranks_per_node=2,
                batch_index=0,
                iteration=1,
                mode="default",
                collective_entries=_collective_entries(forward=2),
            )


class _FakeEvent:
    def __init__(self, order=None, label=None):
        self.order = order
        self.label = label

    def record(self):
        if self.order is not None:
            self.order.append(self.label)

    def elapsed_time(self, _other):
        return 1.0


class _FakeSpan:
    def __init__(self, order=None):
        self.start_event = _FakeEvent(order, "span_start")
        self.stop_event = _FakeEvent(order, "span_stop")
        self.cpu_start = 0.0
        self.cpu_stop = 0.0
        self.closed = False


def _bare_profiler():
    profiler = profile_phases.PhaseProfiler.__new__(profile_phases.PhaseProfiler)
    profiler.enabled = True
    profiler.recording = True
    profiler.batch_index = 7
    profiler._step_iteration = 225
    profiler._pending_transport = None
    profiler._pending_transport_error = None
    profiler._collective_entries = profile_phases._empty_collective_entries()
    return profiler


class TransportProfilerLifecycleTests(unittest.TestCase):
    def test_duplicate_and_missing_sources_are_explicit_invalid_samples(self):
        profiler = _bare_profiler()
        matrix = _zero_matrix(2, 1)

        self.assertTrue(
            profiler.record_transport_source(
                matrix,
                rank=0,
                ranks_per_node=1,
                iteration=225,
                mode="default",
            )
        )
        self.assertFalse(
            profiler.record_transport_source(
                matrix,
                rank=0,
                ranks_per_node=1,
                iteration=225,
                mode="default",
            )
        )
        duplicate = profiler._consume_transport_source()
        self.assertEqual(duplicate["status"], "invalid")
        self.assertEqual(duplicate["reason"], "duplicate_transport_source")

        missing = profiler._consume_transport_source()
        self.assertEqual(missing["status"], "missing")
        self.assertEqual(missing["reason"], "transport_source_not_recorded")
        self.assertNotIn("send_rows_by_peer", missing)

    def test_collective_entries_are_counted_without_distributed_calls(self):
        profiler = _bare_profiler()
        profiler._spans = OrderedDict()
        with mock.patch.object(profile_phases, "_Span", _FakeSpan):
            profiler.start_nested("fwd_a2a_sizes")
            profiler.start_nested("fwd_a2a_collective")
            profiler.start_nested("fwd_a2a_collective")
            profiler.start_nested("bwd_a2a_collective")
        self.assertEqual(profiler._collective_entries, _collective_entries(forward=2))

    def test_end_step_aggregates_only_after_existing_synchronize(self):
        order = []
        profiler = _bare_profiler()
        profiler._open_key = None
        phase_span = _FakeSpan()
        phase_span.closed = True
        nested_span = _FakeSpan()
        nested_span.closed = True
        profiler._spans = OrderedDict(
            [
                ("fwd_a2a", [phase_span]),
                ("bwd_a2a_collective", [nested_span]),
            ]
        )
        profiler._step_span = _FakeSpan(order)
        profiler.samples = OrderedDict()
        profiler.step_samples = []
        profiler.step_wall_samples = []
        profiler.recorded_batch_indices = []
        profiler.transport_samples = []
        profiler.n_recorded = 0
        profiler.warmup_batches = 0
        profiler._collective_entries = _collective_entries(forward=2)
        profiler.record_transport_source(
            _zero_matrix(2, 1),
            rank=0,
            ranks_per_node=1,
            iteration=225,
            mode="default",
        )

        original_summary = profile_phases.summarize_screen_transport

        def summarize_after_sync(*args, **kwargs):
            order.append("aggregate")
            return original_summary(*args, **kwargs)

        with mock.patch.object(
            profile_phases.torch.cuda,
            "synchronize",
            side_effect=lambda: order.append("synchronize"),
        ), mock.patch.object(
            profile_phases,
            "summarize_screen_transport",
            side_effect=summarize_after_sync,
        ):
            profiler.end_step()

        self.assertLess(order.index("synchronize"), order.index("aggregate"))
        self.assertEqual(profiler.transport_samples[0]["status"], "ok")
        self.assertEqual(profiler.recorded_batch_indices, [7])
        self.assertEqual(profiler.n_recorded, 1)
        report = profiler.summary()
        self.assertEqual(
            report["per_batch_phase_ms"],
            OrderedDict(
                [
                    ("fwd_a2a", [1.0]),
                    ("bwd_a2a_collective", [1.0]),
                ]
            ),
        )
        self.assertTrue(
            all(
                len(values) == len(report["recorded_batch_indices"])
                for values in report["per_batch_phase_ms"].values()
            )
        )


if __name__ == "__main__":
    unittest.main()
