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

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
import os
os.path.dirname(os.path.abspath(__file__))

setup(
    name="diff_gaussian_rasterization",
    packages=['diff_gaussian_rasterization'],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization._C",
            sources=[
            "cuda_rasterizer/rasterizer_impl.cu",
            "cuda_rasterizer/forward.cu",
            "cuda_rasterizer/backward.cu",
            "cuda_rasterizer/timers.cu",
            "rasterize_points.cu",
            "ext.cpp"],
            # ``headers`` is not a setuptools Extension option and was ignored,
            # which let config/header-only changes reuse stale CUDA objects.
            # Declare the real source dependencies so incremental builds notice
            # every native interface and kernel-configuration edit.
            depends=[
                "cuda_rasterizer/auxiliary.h",
                "cuda_rasterizer/backward.h",
                "cuda_rasterizer/config.h",
                "cuda_rasterizer/exact_support.h",
                "cuda_rasterizer/forward.h",
                "cuda_rasterizer/rasterizer.h",
                "cuda_rasterizer/rasterizer_impl.h",
                "cuda_rasterizer/timers.h",
                "rasterize_points.h",
            ],
            extra_compile_args={"nvcc": ["-I" + os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/glm/")]})
        ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
