#!/usr/bin/env python3
"""CPU and ABI contract tests for the combined optimization profile."""

import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
RASTERIZER_ROOT = ROOT / "submodules" / "diff-gaussian-rasterization"
sys.path.insert(0, str(RASTERIZER_ROOT))
sys.path.insert(0, str(ROOT))

import diff_gaussian_rasterization  # noqa: E402
from arguments import (  # noqa: E402
    AuxiliaryParams,
    BenchmarkParams,
    DebugParams,
    DistributionParams,
    ModelParams,
    OptimizationParams,
    PipelineParams,
    init_args,
)
from argparse import ArgumentParser  # noqa: E402
from gaussian_renderer import (  # noqa: E402
    _cat_rows_preserving_empty_autograd,
    _normal_dynamic_ssim_halo_empty_rendered_image,
)
from gaussian_renderer.loss_distribution import (  # noqa: E402
    final_system_loss_computation_for_tile_range,
    final_system_loss_computation_for_tile_range_with_context,
)
from gaussian_renderer.workload_division import (  # noqa: E402
    DivisionStrategyFinal,
    _strategy_feedback_value,
    finish_strategy_final,
)
from scene.gaussian_model import GaussianModel  # noqa: E402
import utils.general_utils as utils  # noqa: E402
from utils.timer import Timer  # noqa: E402
from utils.gaussian_gradient_snapshot import (  # noqa: E402
    gradient_snapshot_config_from_env,
    maybe_save_gaussian_gradient_snapshot,
    parse_snapshot_iterations,
)


PARAMETER_FIELDS = (
    ("xyz", "_xyz"),
    ("f_dc", "_features_dc"),
    ("f_rest", "_features_rest"),
    ("opacity", "_opacity"),
    ("scaling", "_scaling"),
    ("rotation", "_rotation"),
)
AUXILIARY_FIELDS = (
    "xyz_gradient_accum",
    "denom",
    "max_radii2D",
    "sum_visible_count_in_one_batch",
    "send_to_gpui_cnt",
)


class _FakeGroup:
    def __init__(self, size=2, rank=0):
        self._size = int(size)
        self._rank = int(rank)

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _parser():
    parser = ArgumentParser()
    for group in (
        AuxiliaryParams,
        ModelParams,
        PipelineParams,
        OptimizationParams,
        DistributionParams,
        BenchmarkParams,
        DebugParams,
    ):
        group(parser)
    return parser


def _make_densification_model():
    scales = torch.tensor(
        [
            [0.5, 0.6, 0.7],
            [2.0, 2.1, 2.2],
            [0.4, 0.4, 0.4],
            [1.5, 1.6, 1.7],
            [0.2, 0.3, 0.4],
        ],
        dtype=torch.float32,
    )
    gradients = torch.tensor([0.8, 0.9, 0.1, 0.7, 0.6]).reshape(-1, 1)
    opacities = torch.tensor([0.5, 0.5, 0.05, 0.5, 0.5]).reshape(-1, 1)
    n_points = int(scales.shape[0])
    ids = torch.arange(n_points, dtype=torch.float32)

    model = GaussianModel(sh_degree=1)
    model._xyz = nn.Parameter(
        torch.stack((ids + 0.125, ids + 0.25, ids + 0.5), dim=1)
    )
    model._features_dc = nn.Parameter(
        torch.stack((ids, ids + 0.01, ids + 0.02), dim=1).reshape(
            n_points, 1, 3
        )
    )
    model._features_rest = nn.Parameter(
        torch.arange(n_points * 6, dtype=torch.float32).reshape(
            n_points, 2, 3
        )
        / 17.0
    )
    model._opacity = nn.Parameter(torch.logit(opacities))
    model._scaling = nn.Parameter(torch.log(scales))
    rotations = torch.zeros((n_points, 4), dtype=torch.float32)
    rotations[:, 0] = 1.0
    rotations[:, 1] = ids * 0.01
    rotations[:, 2] = ids * -0.005
    model._rotation = nn.Parameter(rotations)
    model.percent_dense = 0.1

    model.xyz_gradient_accum = gradients.clone()
    model.denom = torch.ones_like(gradients)
    model.max_radii2D = torch.arange(n_points, dtype=torch.float32)
    model.sum_visible_count_in_one_batch = (
        torch.arange(n_points, dtype=torch.float32) + 10.0
    )
    model.send_to_gpui_cnt = torch.stack(
        (
            torch.arange(n_points, dtype=torch.int32),
            torch.arange(n_points, dtype=torch.int32) + 100,
        ),
        dim=1,
    )

    groups = [
        {"params": [getattr(model, field)], "lr": 0.001, "name": name}
        for name, field in PARAMETER_FIELDS
    ]
    model.optimizer = torch.optim.Adam(groups, lr=0.0, eps=1.0e-15)
    for group_index, group in enumerate(model.optimizer.param_groups):
        parameter = group["params"][0]
        values = torch.arange(
            parameter.numel(), dtype=parameter.dtype
        ).reshape_as(parameter)
        model.optimizer.state[parameter] = {
            "step": torch.tensor(7.0),
            "exp_avg": values / 1000.0 + float(group_index + 1),
            "exp_avg_sq": values / 10000.0 + float(group_index + 11),
        }
    return model


def _run_densification(model, *, fused, single_prune, index_select):
    args = SimpleNamespace(
        gaussians_distribution=True,
        fused_densify_clone_split_transaction=bool(fused),
        fused_densify_single_prune_transaction=bool(single_prune),
        densify_selection_index_select=bool(index_select),
        densify_prune_index_select=bool(index_select),
        skip_unused_densification_stats=True,
        skip_densify_empty_cache=True,
    )
    log = io.StringIO()
    utils.set_args(args)
    utils.set_log_file(log)
    torch.manual_seed(8675309)
    rng_before = torch.random.get_rng_state().clone()
    model.densify_and_prune(
        max_grad=0.5,
        min_opacity=0.1,
        extent=10.0,
        max_screen_size=None,
    )
    return log.getvalue(), rng_before, torch.random.get_rng_state().clone()


def _assert_models_equal(test, expected, actual):
    for name, field in PARAMETER_FIELDS:
        lhs = getattr(expected, field)
        rhs = getattr(actual, field)
        test.assertEqual(tuple(lhs.shape), tuple(rhs.shape), name)
        test.assertEqual(lhs.dtype, rhs.dtype, name)
        test.assertTrue(torch.equal(lhs, rhs), name)
    for field in AUXILIARY_FIELDS:
        test.assertTrue(
            torch.equal(getattr(expected, field), getattr(actual, field)), field
        )
    for lhs_group, rhs_group in zip(
        expected.optimizer.param_groups, actual.optimizer.param_groups
    ):
        test.assertEqual(lhs_group["name"], rhs_group["name"])
        lhs_state = expected.optimizer.state[lhs_group["params"][0]]
        rhs_state = actual.optimizer.state[rhs_group["params"][0]]
        for field in ("step", "exp_avg", "exp_avg_sq"):
            test.assertTrue(
                torch.equal(lhs_state[field], rhs_state[field]),
                "{}:{}".format(lhs_group["name"], field),
            )


class CombinedOptimizationContracts(unittest.TestCase):
    def setUp(self):
        utils.DEFAULT_GROUP = _FakeGroup()
        utils.GLOBAL_RANK = 0
        utils.WORLD_SIZE = 2

    def test_native_abi_is_the_bundled_build(self):
        for symbol in (
            "deferred_rasterizer_timer_count",
            "flush_deferred_rasterizer_timers",
            "get_local2j_ids_bool_opacity_aware",
            "owner_tile_route_select_rows_bool",
        ):
            self.assertTrue(hasattr(diff_gaussian_rasterization._C, symbol), symbol)
        self.assertEqual(
            tuple(diff_gaussian_rasterization._C.get_block_XY()), (16, 16, 256)
        )
        self.assertEqual(
            diff_gaussian_rasterization.deferred_rasterizer_timer_count(), 0
        )

    def test_gradient_snapshot_configuration_is_default_off(self):
        self.assertEqual(parse_snapshot_iterations("1,513,993,1009"), {1, 513, 993, 1009})
        self.assertIsNone(gradient_snapshot_config_from_env({}))
        self.assertIsNone(
            gradient_snapshot_config_from_env(
                {"GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID": "ignored_when_disabled"}
            )
        )
        self.assertEqual(
            gradient_snapshot_config_from_env(
                {
                    "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS": "1,513",
                    "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE": "dump",
                }
            ),
            {"iterations": {1, 513}, "mode": "dump"},
        )

    def test_gradient_snapshot_complete_identity_is_written_to_common_metadata(self):
        identity = {
            "sequence_id": "strict-gradient-4n32.20260803",
            "arm_role": "C1",
            "run_id": "candidate_repeat_01",
            "implementation_sha256": "a" * 64,
            "launch_contract_sha256": "0" * 64,
        }
        environ = {
            "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS": "1",
            "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_MODE": "dump",
            "GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID": identity["sequence_id"],
            "GRENDEL_GAUSSIAN_GRAD_ARM_ROLE": identity["arm_role"],
            "GRENDEL_GAUSSIAN_GRAD_RUN_ID": identity["run_id"],
            "GRENDEL_GAUSSIAN_GRAD_IMPLEMENTATION_SHA256": identity[
                "implementation_sha256"
            ],
            "GRENDEL_GAUSSIAN_GRAD_LAUNCH_CONTRACT_SHA256": identity[
                "launch_contract_sha256"
            ],
        }
        config = gradient_snapshot_config_from_env(environ)
        self.assertEqual(config["identity"], identity)

        parameter = nn.Parameter(torch.tensor([1.0, 2.0]))
        parameter.grad = torch.tensor([0.25, -0.5])
        optimizer = torch.optim.SGD(
            [{"params": [parameter], "name": "xyz"}], lr=0.1
        )
        with tempfile.TemporaryDirectory() as model_path:
            manifest_path = maybe_save_gaussian_gradient_snapshot(
                config,
                optimizer,
                model_path=model_path,
                iteration=1,
                rank=0,
                world_size=32,
                batch_size=32,
                normalization="bsz",
            )
            with open(manifest_path, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            payload = torch.load(
                Path(manifest_path).with_suffix(".pt"),
                map_location="cpu",
                weights_only=True,
            )
        for field, value in identity.items():
            self.assertEqual(manifest[field], value)
            self.assertEqual(payload[field], value)
        self.assertNotIn("identity", manifest)
        self.assertNotIn("identity", payload)

    def test_gradient_snapshot_identity_rejects_partial_configuration(self):
        with self.assertRaisesRegex(ValueError, "requires all five variables"):
            gradient_snapshot_config_from_env(
                {
                    "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS": "1",
                    "GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID": "sequence_01",
                    "GRENDEL_GAUSSIAN_GRAD_ARM_ROLE": "B1",
                }
            )

    def test_gradient_snapshot_identity_rejects_illegal_values(self):
        valid = {
            "GRENDEL_GAUSSIAN_GRAD_SNAPSHOT_ITERS": "1",
            "GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID": "sequence_01",
            "GRENDEL_GAUSSIAN_GRAD_ARM_ROLE": "B1",
            "GRENDEL_GAUSSIAN_GRAD_RUN_ID": "run-01",
            "GRENDEL_GAUSSIAN_GRAD_IMPLEMENTATION_SHA256": "a" * 64,
            "GRENDEL_GAUSSIAN_GRAD_LAUNCH_CONTRACT_SHA256": "b" * 64,
        }
        invalid_cases = {
            "unsafe sequence ID": (
                "GRENDEL_GAUSSIAN_GRAD_SEQUENCE_ID",
                "../sequence",
            ),
            "unsafe run ID": ("GRENDEL_GAUSSIAN_GRAD_RUN_ID", "run id"),
            "unknown role": ("GRENDEL_GAUSSIAN_GRAD_ARM_ROLE", "baseline"),
            "uppercase implementation sha": (
                "GRENDEL_GAUSSIAN_GRAD_IMPLEMENTATION_SHA256",
                "A" * 64,
            ),
            "short launch-contract sha": (
                "GRENDEL_GAUSSIAN_GRAD_LAUNCH_CONTRACT_SHA256",
                "b" * 63,
            ),
        }
        for label, (env_name, value) in invalid_cases.items():
            with self.subTest(label=label), self.assertRaises(ValueError):
                environ = dict(valid)
                environ[env_name] = value
                gradient_snapshot_config_from_env(environ)

    def test_combined_profile_keeps_normal_dynamic_feedback(self):
        args = _parser().parse_args(["--combined_optimizations"])
        init_args(args)
        self.assertTrue(args.normal_dynamic_ssim_halo)
        self.assertEqual(args.strategy_feedback_mode, "wall_time")
        self.assertFalse(args.skip_unused_strategy_stats)
        self.assertEqual(args.rasterizer_backward_mode, "warp")
        for key in (
            "rasterizer_opacity_aware_support_cull",
            "rasterizer_contribution_bitset",
            "rasterizer_active_intersection_compaction",
            "rasterizer_timer_fast_path",
            "rasterizer_skip_unused_output_stats",
            "fused_densify_clone_split_transaction",
            "fused_densify_single_prune_transaction",
            "densify_selection_index_select",
            "densify_prune_index_select",
            "skip_unused_densification_stats",
            "skip_densify_empty_cache",
        ):
            self.assertTrue(getattr(args, key), key)

        speed_args = _parser().parse_args(
            [
                "--combined_optimizations",
                "--strategy_feedback_mode",
                "screen_tokens",
                "--skip_unused_strategy_stats",
            ]
        )
        init_args(speed_args)
        self.assertEqual(speed_args.strategy_feedback_mode, "screen_tokens")
        self.assertTrue(speed_args.skip_unused_strategy_stats)

    def test_single_rank_combined_profile_disables_distributed_halo(self):
        utils.DEFAULT_GROUP = _FakeGroup(size=1)
        utils.WORLD_SIZE = 1
        args = _parser().parse_args(["--combined_optimizations"])
        init_args(args)
        self.assertFalse(args.gaussians_distribution)
        self.assertFalse(args.image_distribution)
        self.assertEqual(args.image_distribution_mode, "")
        self.assertFalse(args.normal_dynamic_ssim_halo)
        self.assertTrue(args.rasterizer_active_intersection_compaction)
        self.assertTrue(args.fused_densify_clone_split_transaction)

    def test_elastic_routing_requires_halo_and_feedback_updates(self):
        with self.assertRaisesRegex(ValueError, "requires normal_dynamic_ssim_halo"):
            init_args(_parser().parse_args(["--critical_path_elastic_routing"]))
        with self.assertRaisesRegex(ValueError, "conflicts with no_heuristics_update"):
            init_args(
                _parser().parse_args(
                    [
                        "--combined_optimizations",
                        "--critical_path_elastic_routing",
                        "--no_heuristics_update",
                    ]
                )
            )
        args = _parser().parse_args(
            ["--combined_optimizations", "--critical_path_elastic_routing"]
        )
        init_args(args)
        self.assertTrue(args.normal_dynamic_ssim_halo)
        self.assertTrue(args.critical_path_elastic_routing)

    def test_compact_single_owner_route_reuses_preprocess_visibility(self):
        args = SimpleNamespace(compact_single_owner_route=True)
        utils.set_args(args)
        utils.set_img_size(80, 80)
        strategy = DivisionStrategyFinal(
            None,
            1,
            [0],
            [0, 5],
            [(0, 5)],
            normal_dynamic_ssim_halo=True,
        )
        means2d = torch.zeros((5, 2), dtype=torch.float32)
        radii = torch.tensor([0, 3, 1, 0, 9], dtype=torch.int32)
        ids, mask = strategy.get_local2j_ids(
            means2d,
            radii,
            SimpleNamespace(image_height=80, image_width=80),
            {"mode": "train"},
        )
        torch.testing.assert_close(ids[0], torch.tensor([[1], [2], [4]]))
        torch.testing.assert_close(
            mask,
            torch.tensor([[False], [True], [True], [False], [True]]),
        )

    def test_halo_ranges_and_screen_token_feedback(self):
        utils.set_img_size(70, 47)
        utils.GLOBAL_RANK = 5
        strategy = DivisionStrategyFinal(
            None,
            3,
            [2, 5, 7],
            [0, 1, 3, 5],
            [(0, 1), (1, 3), (3, 5)],
            normal_dynamic_ssim_halo=True,
        )
        self.assertEqual(
            [strategy.get_render_tile_range(rank) for rank in range(3)],
            [(0, 2), (0, 4), (2, 5)],
        )
        self.assertEqual(
            strategy._normal_dynamic_ssim_halo_atomic_bands(),
            ((0, 2, 4, 5), ((0,), (0, 1), (1, 2))),
        )
        feedback_args = SimpleNamespace(
            strategy_feedback_mode="screen_tokens",
            strategy_feedback_screen_token_tile_weight=1200,
            strategy_feedback_screen_token_scale=0.0002,
        )
        self.assertEqual(
            _strategy_feedback_value(
                {"strategy_screen_tokens": 100}, strategy, feedback_args, 5
            ),
            0.5,
        )

    def test_finish_strategy_profiler_splits_control_plane(self):
        class FakeProfiler:
            enabled = True
            recording = True

            def __init__(self):
                self.events = []

            def start_nested(self, key):
                self.events.append(("start", key))

            def stop_nested(self, key):
                self.events.append(("stop", key))

        class FakeHistory:
            def __init__(self):
                self.calls = []

            def store_stats(self, *args):
                self.calls.append(args)

        args = SimpleNamespace(
            strategy_feedback_mode="screen_tokens",
            strategy_feedback_screen_token_tile_weight=1200,
            strategy_feedback_screen_token_scale=0.0002,
            adjust_strategy_warmp_iterations=64,
            critical_path_elastic_routing=False,
            no_heuristics_update=False,
            bsz=2,
            heuristic_decay=0.0,
        )
        utils.set_args(args)
        utils.set_cur_iter(1)
        utils.set_img_size(1080, 1920)
        profiler = FakeProfiler()
        history = FakeHistory()
        strategy = SimpleNamespace(gpu_ids=[0], division_pos=[0, 4])
        stats = [{"strategy_screen_tokens": 100}]
        gathered = [[0.98], [-1.0]]

        def fake_allgather(_data, _group, profiler=None):
            for key in (
                "finish_stats_tensorize",
                "finish_stats_collective",
                "finish_stats_d2h",
            ):
                profiler.start_nested(key)
                profiler.stop_nested(key)
            return gathered

        with patch(
            "gaussian_renderer.workload_division.profile_phases.get_profiler",
            return_value=profiler,
        ), patch.object(
            utils,
            "our_allgather_among_cpu_processes_float_list",
            side_effect=fake_allgather,
        ):
            finish_strategy_final(
                [SimpleNamespace(uid=7)], history, [strategy], stats
            )
        self.assertEqual(len(history.calls), 1)
        self.assertIs(history.calls[0][1], gathered)
        self.assertEqual(
            profiler.events,
            [
                ("start", "finish_feedback_prepare"),
                ("stop", "finish_feedback_prepare"),
                ("start", "finish_stats_allgather"),
                ("start", "finish_stats_tensorize"),
                ("stop", "finish_stats_tensorize"),
                ("start", "finish_stats_collective"),
                ("stop", "finish_stats_collective"),
                ("start", "finish_stats_d2h"),
                ("stop", "finish_stats_d2h"),
                ("stop", "finish_stats_allgather"),
                ("start", "finish_history_store"),
                ("stop", "finish_history_store"),
            ],
        )

    def test_finish_allgather_helper_records_real_span_order(self):
        class FakeProfiler:
            def __init__(self):
                self.events = []

            def start_nested(self, key):
                self.events.append(("start", key))

            def stop_nested(self, key):
                self.events.append(("stop", key))

        class OneRankGroup:
            @staticmethod
            def size():
                return 1

        profiler = FakeProfiler()
        real_tensor = torch.tensor
        real_empty = torch.empty

        def cpu_tensor(*args, **kwargs):
            kwargs.pop("device", None)
            return real_tensor(*args, **kwargs)

        def cpu_empty(*args, **kwargs):
            kwargs.pop("device", None)
            return real_empty(*args, **kwargs)

        with patch.object(torch, "tensor", side_effect=cpu_tensor), patch.object(
            torch, "empty", side_effect=cpu_empty
        ):
            gathered = utils.our_allgather_among_cpu_processes_float_list(
                [1.25, 2.5], OneRankGroup(), profiler=profiler
            )

        self.assertEqual(gathered, [[1.25, 2.5]])
        self.assertEqual(
            profiler.events,
            [
                ("start", "finish_stats_tensorize"),
                ("stop", "finish_stats_tensorize"),
                ("start", "finish_stats_collective"),
                ("stop", "finish_stats_collective"),
                ("start", "finish_stats_d2h"),
                ("stop", "finish_stats_d2h"),
            ],
        )

    def test_all_empty_row_cat_preserves_autograd(self):
        sources = [
            torch.empty((0, 3), requires_grad=True),
            torch.empty((0, 3), requires_grad=True),
        ]
        result = _cat_rows_preserving_empty_autograd([], sources)
        self.assertEqual(tuple(result.shape), (0, 3))
        self.assertIsNotNone(result.grad_fn)
        result.sum().backward()
        for source in sources:
            self.assertIsNotNone(source.grad)
            self.assertEqual(tuple(source.grad.shape), (0, 3))

    def test_missing_empty_route_gradient_is_counted_as_zero(self):
        model = GaussianModel(sh_degree=1)
        model.xyz_gradient_accum = torch.zeros((3, 1), dtype=torch.float32)
        model.denom = torch.zeros((3, 1), dtype=torch.float32)
        screen_points = torch.zeros((3, 3), requires_grad=True)
        update_filter = torch.tensor([True, False, True])

        self.assertIsNone(screen_points.grad)
        model.add_densification_stats(screen_points, update_filter)

        torch.testing.assert_close(
            model.xyz_gradient_accum, torch.zeros((3, 1), dtype=torch.float32)
        )
        torch.testing.assert_close(
            model.denom, torch.tensor([[1.0], [0.0], [1.0]])
        )

    def test_empty_halo_render_materializes_background_and_graph(self):
        utils.BLOCK_X = 16
        utils.BLOCK_Y = 16
        settings = SimpleNamespace(
            image_height=20,
            image_width=20,
            bg=torch.tensor([0.1, 0.2, 0.3]),
        )
        rasterizer = SimpleNamespace(raster_settings=settings)
        compute = torch.tensor([[True, False], [False, False]])
        means = torch.empty((0, 2), requires_grad=True)
        conic = torch.empty((0, 4), requires_grad=True)
        rgb = torch.empty((0, 3), requires_grad=True)
        rendered = _normal_dynamic_ssim_halo_empty_rendered_image(
            rasterizer, compute, means, conic, rgb
        )
        torch.testing.assert_close(rendered[:, 0, 0], settings.bg)
        torch.testing.assert_close(rendered[:, 0, 17], torch.zeros(3))
        rendered.sum().backward()
        for tensor in (means, conic, rgb):
            self.assertIsNotNone(tensor.grad)

    def test_halo_loss_matches_full_camera_objective(self):
        args = SimpleNamespace(
            skip_unused_strategy_stats=True,
            enable_timer=False,
            bsz=1,
            log_interval=250,
        )
        utils.set_args(args)
        utils.set_cur_iter(1)
        utils.set_img_size(40, 32)
        utils.set_timers(Timer(args))
        torch.manual_seed(7)
        gt = torch.randint(0, 256, (3, 40, 32), dtype=torch.uint8)
        prediction = torch.rand((3, 40, 32), dtype=torch.float32)

        full = prediction.clone().requires_grad_(True)
        full_l1, full_ssim = final_system_loss_computation_for_tile_range(
            full, SimpleNamespace(original_image=gt), 0, 3, {}
        )
        (full_l1 + full_ssim).backward()

        split = prediction.clone().requires_grad_(True)
        first_l1, first_ssim = (
            final_system_loss_computation_for_tile_range_with_context(
                split,
                SimpleNamespace(original_image=gt[:, :32, :]),
                0,
                1,
                0,
                2,
                {},
            )
        )
        second_l1, second_ssim = (
            final_system_loss_computation_for_tile_range_with_context(
                split,
                SimpleNamespace(original_image=gt),
                1,
                3,
                0,
                3,
                {},
            )
        )
        split_objective = first_l1 + first_ssim + second_l1 + second_ssim
        split_objective.backward()

        torch.testing.assert_close(
            full_l1, first_l1 + second_l1, rtol=1.0e-6, atol=1.0e-7
        )
        torch.testing.assert_close(
            full_ssim, first_ssim + second_ssim, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            full.grad, split.grad, rtol=1.0e-6, atol=2.0e-9
        )

    def test_fused_densification_is_bitwise_equal_on_cpu_fixture(self):
        original_zeros = torch.zeros

        def cpu_zeros(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return original_zeros(*args, **kwargs)

        torch.zeros = cpu_zeros
        try:
            models = [_make_densification_model() for _ in range(4)]
            records = [
                _run_densification(
                    models[0], fused=False, single_prune=False, index_select=False
                ),
                _run_densification(
                    models[1], fused=True, single_prune=False, index_select=False
                ),
                _run_densification(
                    models[2], fused=True, single_prune=True, index_select=False
                ),
                _run_densification(
                    models[3], fused=True, single_prune=True, index_select=True
                ),
            ]
        finally:
            torch.zeros = original_zeros

        for model in models[1:]:
            _assert_models_equal(self, models[0], model)
        self.assertEqual(int(models[0].get_xyz.shape[0]), 8)
        for record in records[1:]:
            self.assertEqual(records[0][0], record[0])
            self.assertTrue(torch.equal(records[0][1], record[1]))
            self.assertTrue(torch.equal(records[0][2], record[2]))


if __name__ == "__main__":
    unittest.main()
