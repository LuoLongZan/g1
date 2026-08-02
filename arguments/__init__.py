#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import math
import sys
import os
from gaussian_renderer.distribution_config import init_image_distribution_config
import utils.general_utils as utils
import diff_gaussian_rasterization


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, action="store_true"
                    )
                else:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, type=t
                    )
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                elif t == list:
                    type_to_use = int
                    if len(value) > 0:
                        type_to_use = type(value[0])
                    group.add_argument(
                        "--" + key, default=value, nargs="+", type=type_to_use
                    )
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class AuxiliaryParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.debug_from = -1
        self.detect_anomaly = False
        self.test_iterations = [7_000, 30_000]
        self.save_iterations = [7_000, 30_000]
        self.quiet = False
        self.checkpoint_iterations = []
        self.start_checkpoint = ""
        self.auto_start_checkpoint = False
        self.log_folder = "/tmp/gaussian_splatting"
        self.log_interval = 250
        self.llffhold = 8
        self.backend = "default" # "default", "gsplat"
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        return g


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = "/tmp/gaussian_splatting"
        self._images = "images"
        self._white_background = False
        self.eval = False
        # Optional warm-start PLY directory (containing point_cloud.ply).
        # Keeping the default empty preserves the original COLMAP bootstrap.
        self.load_ply_path = ""
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.lr_scale_loss = 1.0
        self.lr_scale_pos_and_scale = 1.0
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.densify_memory_limit_percentage = 0.9
        self.disable_auto_densification = False
        self.opacity_reset_until_iter = -1
        self.random_background = False
        self.min_opacity = 0.005
        self.lr_scale_mode = "sqrt"  # can be "linear", "sqrt", or "accumu"

        # Exact-order densification implementation imported from the RDMA
        # optimization line.  The individual switches remain available for
        # focused ablations; --combined_optimizations enables the candidate
        # combination in init_args().
        self.fused_densify_clone_split_transaction = False
        self.fused_densify_single_prune_transaction = False
        self.densify_selection_index_select = False
        self.densify_prune_index_select = False
        self.skip_unused_densification_stats = False
        self.skip_densify_empty_cache = False
        super().__init__(parser, "Optimization Parameters")


class DistributionParams(ParamGroup):
    def __init__(self, parser):
        # Distribution for pixel-wise workloads.
        self.image_distribution = True
        self.image_distribution_mode = "final"
        self.heuristic_decay = 0.0
        self.no_heuristics_update = False
        self.border_divpos_coeff = 1.0
        self.adjust_strategy_warmp_iterations = -1
        self.save_strategy_history = False

        # Combined local + RDMA optimization profile.  Existing local fast
        # paths remain the default; this opt-in switch adds the complementary
        # RDMA structural and densification paths.
        self.combined_optimizations = False

        # Keep the full 11x11 SSIM neighbourhood at dynamic tile-row
        # boundaries.  This is a correctness fix and must be enabled for both
        # baseline and candidate when making quality comparisons.
        self.normal_dynamic_ssim_halo = False

        # Dynamic load feedback.  screen_tokens avoids feeding accelerated
        # kernel timings back into the partitioner and makes render/loss timer
        # statistics dead state.
        self.strategy_feedback_mode = "wall_time"  # wall_time, screen_tokens
        self.strategy_feedback_screen_token_tile_weight = 1200
        self.strategy_feedback_screen_token_scale = 0.0002
        self.skip_unused_strategy_stats = False

        # Rasterizer structural fast paths.  "warp" preserves the optimized
        # local backward kernel; "plain" is the original reference path and
        # "block" is retained for isolated experiments only.
        self.rasterizer_backward_mode = "warp"  # plain, warp, block
        self.rasterizer_opacity_aware_support_cull = False
        self.rasterizer_contribution_bitset = False
        self.rasterizer_active_intersection_compaction = False
        self.rasterizer_timer_fast_path = False
        self.rasterizer_skip_unused_output_stats = False

        # Exact communication candidate: fuse the nine differentiable and two
        # auxiliary screen-space columns into one forward all-to-all, while
        # returning only the nine required gradient columns in backward.
        self.fused_screen_exchange = False

        # Permit the normal-dynamic feedback loop to split cameras at this
        # batch/resolution instead of pinning one whole camera to each rank.
        # This is opt-in because it changes the workload schedule, even though
        # the SSIM halo keeps the optimized objective exact at split borders.
        self.critical_path_elastic_routing = False

        # The native preprocess contract sets radii > 0 exactly for projected
        # rows that overlap the image.  When a camera has one owner, reuse that
        # visibility mask instead of launching another rectangle-route kernel.
        self.compact_single_owner_route = False

        # Distribution for 3DGS-wise workloads.
        self.gaussians_distribution = True
        self.redistribute_gaussians_mode = "random_redistribute"  # "no_redistribute"
        self.redistribute_gaussians_frequency = (
            10  # redistribution frequency for 3DGS storage location.
        )
        self.redistribute_gaussians_threshold = (
            1.1  # threshold to apply redistribution for 3DGS storage location
        )
        self.sync_grad_mode = "dense"  # "dense", "sparse", "fused_dense", "fused_sparse" gradient synchronization. Only use when gaussians_distribution is False.
        self.grad_normalization_mode = "none"  # "divide_by_visible_count", "square_multiply_by_visible_count", "multiply_by_visible_count", "none" gradient normalization mode.

        # Dataset and Model save
        self.bsz = 1  # batch size.
        self.distributed_dataset_storage = True  # if True, we store dataset only on rank 0 and broadcast to other ranks.
        self.distributed_save = True
        self.local_sampling = False
        self.preload_dataset_to_gpu = (
            False  # By default, we do not preload dataset to GPU.
        )
        self.preload_dataset_to_gpu_threshold = (
            10  # unit is GB, by default 10GB memory limit for dataset.
        )
        self.multiprocesses_image_loading = True
        self.num_train_cameras = -1
        self.num_test_cameras = -1

        super().__init__(parser, "Distribution Parameters")


class BenchmarkParams(ParamGroup):
    def __init__(self, parser):
        self.enable_timer = False  # Log running time from python side.
        self.end2end_time = True  # Log end2end training time.
        self.zhx_time = False  # Log running time from gpu side.
        self.check_gpu_memory = False  # check gpu memory usage.
        self.check_cpu_memory = False  # check cpu memory usage.
        self.log_memory_summary = False

        # Kernel-level breakdown with torch.profiler, for a few steps in the
        # middle of a run.  The phase profiler says *where* time goes; this says
        # which kernels, which is what you need to decide what to rewrite.
        self.profile_kernels = 0  # number of steps to trace; 0 disables.

        # Non-overlapping phase profiler (utils/profile_phases.py).  Unlike
        # enable_timer it records every step in the measured window and never
        # injects extra cuda synchronizations inside the step.
        self.profile_phases = False
        self.profile_warmup_batches = 20  # batches skipped before recording.
        self.profile_max_batches = -1  # -1 records until the run ends.
        self.profile_output = ""  # defaults to log_folder/phase_profile_*.json

        # Attribute the cost of a collective between "waiting for the slowest
        # rank" and "moving bytes".  A collective reports both as one number, so
        # with this flag a barrier is timed immediately before the all-to-all:
        # the barrier absorbs the imbalance, leaving the collective to measure
        # transfer.  This CHANGES the schedule (it removes overlap), so it is a
        # diagnostic run, not a configuration to train under.
        self.profile_imbalance = False

        super().__init__(parser, "Benchmark Parameters")


class DebugParams(ParamGroup):
    def __init__(self, parser):
        self.zhx_debug = False  # log debug information that zhx needs.
        self.stop_update_param = (
            False  # stop updating parameters. No optimizer.step() will be called.
        )
        self.time_image_loading = False  # Log image loading time.

        self.nsys_profile = False  # profile with nsys.
        self.drop_initial_3dgs_p = 0.0  # profile with nsys.
        self.drop_duplicate_gaussians_coeff = 1.0

        super().__init__(parser, "Debug Parameters")


def get_combined_args(parser: ArgumentParser, auto_find_cfg_args_path=False):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        if auto_find_cfg_args_path:
            if hasattr(args_cmdline, "load_ply_path"):
                path = args_cmdline.load_ply_path
                while not os.path.exists(
                    os.path.join(path, "cfg_args")
                ) and os.path.exists(path):
                    path = os.path.join(path, "..")
                cfgfilepath = os.path.join(path, "cfg_args")
        else:
            cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)


def print_all_args(args, log_file):
    # print all arguments in a readable format, each argument in a line.
    log_file.write("arguments:\n")
    log_file.write("-" * 30 + "\n")
    for arg in vars(args):
        log_file.write("{}: {}\n".format(arg, getattr(args, arg)))
    log_file.write("-" * 30 + "\n\n")
    log_file.write(
        "world_size: "
        + str(utils.WORLD_SIZE)
        + " rank: "
        + str(utils.GLOBAL_RANK)
        + "; bsz: "
        + str(args.bsz)
        + "\n"
    )

    # Make sure block size match between python and cuda code.
    cuda_block_x, cuda_block_y, one_dim_block_size = (
        diff_gaussian_rasterization._C.get_block_XY()
    )
    utils.set_block_size(cuda_block_x, cuda_block_y, one_dim_block_size)
    log_file.write(
        "cuda_block_x: {}; cuda_block_y: {}; one_dim_block_size: {};\n".format(
            cuda_block_x, cuda_block_y, one_dim_block_size
        )
    )


def find_latest_checkpoint(log_folder):
    checkpoint_folder = os.path.join(log_folder, "checkpoints")
    if os.path.exists(checkpoint_folder):
        all_sub_folders = os.listdir(checkpoint_folder)
        if len(all_sub_folders) > 0:
            all_sub_folders.sort(key=lambda x: int(x), reverse=True)
            return os.path.join(checkpoint_folder, all_sub_folders[0])
    return ""


def init_args(args):

    # Expand the single public profile into explicit, logged switches.  This
    # keeps args.json self-describing and still lets each component be enabled
    # independently for an ablation without the meta switch.
    if bool(getattr(args, "combined_optimizations", False)):
        args.normal_dynamic_ssim_halo = True
        args.rasterizer_backward_mode = "warp"
        args.rasterizer_opacity_aware_support_cull = True
        args.rasterizer_contribution_bitset = True
        args.rasterizer_active_intersection_compaction = True
        args.rasterizer_timer_fast_path = True
        args.rasterizer_skip_unused_output_stats = True
        args.fused_densify_clone_split_transaction = True
        args.fused_densify_single_prune_transaction = True
        args.densify_selection_index_select = True
        args.densify_prune_index_select = True
        args.skip_unused_densification_stats = True
        args.skip_densify_empty_cache = True

        required_python_symbols = (
            "deferred_rasterizer_timer_count",
            "flush_deferred_rasterizer_timers",
        )
        required_native_symbols = (
            "deferred_rasterizer_timer_count",
            "flush_deferred_rasterizer_timers",
            "get_local2j_ids_bool_opacity_aware",
            "owner_tile_route_select_rows_bool",
        )
        missing = [
            "python:" + name
            for name in required_python_symbols
            if not hasattr(diff_gaussian_rasterization, name)
        ] + [
            "native:" + name
            for name in required_native_symbols
            if not hasattr(diff_gaussian_rasterization._C, name)
        ]
        if missing:
            raise RuntimeError(
                "combined_optimizations requires the bundled rasterizer ABI; "
                "rebuild/install submodules/diff-gaussian-rasterization "
                "(missing: {})".format(", ".join(missing))
            )

    # Normalize single-process launches before validating options that only
    # make sense for distributed image/Gaussian partitioning.  In particular,
    # the combined profile may enable the SSIM halo above, but a single rank
    # has no partition boundary that needs halo pixels.
    if utils.DEFAULT_GROUP.size() == 1:
        args.gaussians_distribution = False
        args.image_distribution = False
        args.image_distribution_mode = ""
        args.distributed_dataset_storage = False
        args.distributed_save = False
        args.local_sampling = False
        args.normal_dynamic_ssim_halo = False

    feedback_mode = str(
        getattr(args, "strategy_feedback_mode", "wall_time")
    ).lower()
    if feedback_mode not in ("wall_time", "screen_tokens"):
        raise ValueError(
            "strategy_feedback_mode must be wall_time or screen_tokens"
        )
    args.strategy_feedback_mode = feedback_mode
    if feedback_mode == "screen_tokens":
        tile_weight = int(
            getattr(args, "strategy_feedback_screen_token_tile_weight", 1200)
        )
        scale = float(
            getattr(args, "strategy_feedback_screen_token_scale", 0.0002)
        )
        if tile_weight < 0:
            raise ValueError(
                "strategy_feedback_screen_token_tile_weight must be non-negative"
            )
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                "strategy_feedback_screen_token_scale must be finite and positive"
            )

    backward_mode = str(
        getattr(args, "rasterizer_backward_mode", "warp")
    ).lower()
    if backward_mode not in ("plain", "warp", "block"):
        raise ValueError(
            "rasterizer_backward_mode must be plain, warp, or block"
        )
    args.rasterizer_backward_mode = backward_mode

    if bool(getattr(args, "normal_dynamic_ssim_halo", False)):
        if args.backend != "default":
            raise ValueError(
                "normal_dynamic_ssim_halo currently requires backend=default"
            )
        if not args.image_distribution or args.image_distribution_mode != "final":
            raise ValueError(
                "normal_dynamic_ssim_halo requires image_distribution_mode=final"
            )
        if not args.gaussians_distribution:
            raise ValueError(
                "normal_dynamic_ssim_halo requires sharded Gaussian experts"
            )
        _, cuda_block_y, _ = diff_gaussian_rasterization._C.get_block_XY()
        if int(cuda_block_y) < 5:
            raise ValueError(
                "normal_dynamic_ssim_halo requires CUDA BLOCK_Y >= 5"
            )

    if bool(getattr(args, "critical_path_elastic_routing", False)):
        if not bool(getattr(args, "normal_dynamic_ssim_halo", False)):
            raise ValueError(
                "critical_path_elastic_routing requires "
                "normal_dynamic_ssim_halo"
            )
        if bool(getattr(args, "no_heuristics_update", False)):
            raise ValueError(
                "critical_path_elastic_routing conflicts with "
                "no_heuristics_update"
            )

    if bool(getattr(args, "compact_single_owner_route", False)) and not bool(
        getattr(args, "normal_dynamic_ssim_halo", False)
    ):
        raise ValueError(
            "compact_single_owner_route requires normal_dynamic_ssim_halo"
        )

    if bool(getattr(args, "skip_unused_strategy_stats", False)):
        if feedback_mode != "screen_tokens":
            raise ValueError(
                "skip_unused_strategy_stats requires screen-token feedback"
            )
        if not bool(getattr(args, "rasterizer_timer_fast_path", False)):
            raise ValueError(
                "skip_unused_strategy_stats requires rasterizer_timer_fast_path"
            )

    if bool(getattr(args, "rasterizer_active_intersection_compaction", False)):
        if not bool(getattr(args, "rasterizer_contribution_bitset", False)):
            raise ValueError(
                "rasterizer_active_intersection_compaction requires "
                "rasterizer_contribution_bitset"
            )

    if bool(getattr(args, "fused_densify_single_prune_transaction", False)):
        if not bool(
            getattr(args, "fused_densify_clone_split_transaction", False)
        ):
            raise ValueError(
                "fused_densify_single_prune_transaction requires "
                "fused_densify_clone_split_transaction"
            )

    if bool(getattr(args, "densify_selection_index_select", False)):
        if not bool(
            getattr(args, "fused_densify_clone_split_transaction", False)
        ):
            raise ValueError(
                "densify_selection_index_select requires "
                "fused_densify_clone_split_transaction"
            )

    if bool(getattr(args, "rasterizer_skip_unused_output_stats", False)):
        if args.backend != "default":
            raise ValueError(
                "rasterizer_skip_unused_output_stats requires backend=default"
            )
        if bool(getattr(args, "zhx_time", False)):
            raise ValueError(
                "rasterizer_skip_unused_output_stats conflicts with zhx_time"
            )

    if args.opacity_reset_until_iter == -1:
        args.opacity_reset_until_iter = args.densify_until_iter + args.bsz

    # Logging are saved with where model is saved.
    args.log_folder = args.model_path

    if args.auto_start_checkpoint:
        args.start_checkpoint = find_latest_checkpoint(args.log_folder)

    if args.preload_dataset_to_gpu:
        args.distributed_dataset_storage = False
        args.local_sampling = False
        # TODO: args.preload_dataset_to_gpu should be independent of args.local_sampling and args.distributed_dataset_storage
        # We can distributedly save dataset and preload every shard to GPU at the same time.

    if args.local_sampling:
        assert args.distributed_dataset_storage, "local_sampling works only when distributed_dataset_storage==True"

    if not args.gaussians_distribution:
        args.distributed_save = False

    # sort test_iterations
    args.test_iterations.sort()
    args.save_iterations.sort()
    if len(args.save_iterations) > 0 and args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)
    args.checkpoint_iterations.sort()

    # Set up global args
    utils.set_args(args)
    # TODO: handle the warning: https://github.com/pytorch/pytorch/blob/bae409388cfc20cce656bf7b671e45aaf81dd1c8/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp#L1849-L1852
