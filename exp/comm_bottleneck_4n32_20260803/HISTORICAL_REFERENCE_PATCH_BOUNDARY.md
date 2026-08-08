# 4n32 historical reference patch boundary

The performance denominator is the isolated checkout
`/jizhicfs/pkuhetu/luolongzan/Grendel-GS-original-ref-20260801`, not the
current optimized tree.

## Frozen identity

- Upstream algorithm parent: `6e50e9a7a542c97520f1b2d35d66b4f7f31d5339`
  (`origin/main`).
- Checked-out commit: `8802c2e4878f559dd630e95bc8cb564a064238a9`.
- Commit subject: `Fix multi-node training and add a phase profiler`.
- Frozen tracked status count: `3`.
- Frozen tracked status SHA256:
  `099a012f4c7edb73b5faaf479e9cc6183dcb8410e6983b7d1a719eefe48d5ad2`.
- Frozen tracked diff SHA256:
  `79da87c8a0175a9d375cea23d3dfd9397bd7c47810f140689f814d25d57473d3`.
- Original rasterizer binary SHA256:
  `5d191e657c52106115ecb7f81c1e0e262a5c8d98beff8767253b93f7b09fa166`.

## Why the checkout differs from untouched upstream

Commit `8802c2e` changes six files relative to `6e50e9a`:

- bind each distributed rank to its local CUDA device before NCCL process-group
  construction;
- avoid forking the image-loader pool after NCCL initialization;
- add opt-in, CUDA-event phase instrumentation and its CLI wiring.

The three frozen dirty files add the common 30k-PLY warm start and repair the
multi-node Gaussian split to use the process-group global rank rather than the
node-local rank:

- `arguments/__init__.py`;
- `scene/__init__.py`;
- `scene/gaussian_model.py`.

Without these changes the upstream checkout either cannot complete this 4n32
contract or duplicates the PLY partition across nodes. They are therefore
runability/correctness/instrumentation patches, but they are still real source
changes and must remain visible in the comparison provenance.

## Claim boundary

Call this denominator `patched_historical_algorithm_reference`, and call the
ratio against it a total speedup over that exact frozen reference. Do not call
it a byte-for-byte or untouched historical-original result. A single
instrumented 40-step profile is bottleneck/performance-gate evidence only; a
paper claim additionally needs an uninstrumented paired repeat and the frozen
correctness/quality gates.
