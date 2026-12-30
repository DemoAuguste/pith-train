# AscendC operators for PithTrain (vendored `fla_npu_native`)

This directory is the self-contained build project for the Ascend NPU operators that PithTrain's
Dory2 path calls. It vendors the source tree of the private `fla_npu_native` fork so the repository
can build the operator wheel (`fla_npu` package + `opp` operator binaries) without any external or
remote fork checkout.

## Provenance

- Source: `fla_npu_native` fork (`/home/zh/npu_probe/fla_npu_native`), branch `verify`, HEAD
  `081e025`, snapshot date 2026-12-30.
- The snapshot includes the local, previously uncommitted changes made for the Dory2 NPU
  optimization work:
  - new operators: `fused_gated_group_rmsnorm_fwd/bwd`, `relu_square_fwd/bwd`,
    `modulated_rmsnorm_fwd/bwd/finalize`, `bnsd_pack`, `bnsd_unpack`;
  - modified operator: `causal_conv1d_bwd` (`arch35/causal_conv1d_bwd_regbase.h`, merged
    `ComputeDxDwDbActivatedB16Vf` VF);
  - new stable C++ adapters `torch_custom/fla_npu/csrc/src/stable_*.cpp` and the matching
    `stable_ops.cpp` / `_stable.py` / `__init__.py` / `scripts/check_packaged_wheel_api.py` edits.
- The extracted tree was verified against a sha256 manifest of the fork snapshot: 1581/1581 files
  identical. The vendor tarball sha256 is
  `bf24203dea4dc6b1b2fa38a8e41f7d44dac9dcfb299ca197c112c843804f028f`.

## What is in / out

Included: `fla/` (AscendC operator sources: `op_host` tiling, `op_kernel`, per-op `CMakeLists.txt`,
plus the `triton_core` package mirrored into the wheel), `torch_custom/fla_npu/` (stable C++
adapters, `fla_npu` Python package/`_stable.py`, build helpers), `scripts/` (`build_wheel.py` and
related build/validation scripts), `cmake/`, `common/`, root build files (`CMakeLists.txt`,
`setup.py`, `pyproject.toml`, `version.*`, `MANIFEST.in`, `requirements.txt`), and the upstream
`LICENSE` / `NOTICE` / `LICENSES`.

Not included (kept out of git, see the repository `.gitignore`):

- `third_party/` — the upstream CMake `FetchContent` cache (catlass, opbase, ascend_protobuf,
  eigen, abseil, json, ...; ~174 MB). It is populated on demand by `cmake/third_party/*.cmake`
  (public upstream repositories) or exposed via `build_wheel.sh --third-party <dir>`.
- `tests/`, `docs/`, `experimental/`, `ci/`, `examples/` from the fork.
- Build outputs: `build/`, `dist/`, `tmp/`, `output/`, `*.so`, `*.o`, `__pycache__/` (git-ignored).

## Operator inventory

Dory2-specific operators (new or modified in this work; `fla/ops/ascendc/gdn/gdn_preprocess/`):

| Operator dir | Kind | Purpose |
|---|---|---|
| `fused_gated_group_rmsnorm_fwd` / `_bwd` | new | N3 / N3 v2 fused gated-group RMSNorm (OP1 baseline kernel) |
| `relu_square_fwd` / `_bwd` | new | fused relu² forward/backward |
| `modulated_rmsnorm_fwd` / `_bwd` | new | loop-conditioned modulated RMSNorm (modrms v2) |
| `modulated_rmsnorm_finalize` | new | dw/dgamma/dbeta finalize reduction kernel |
| `bnsd_pack` / `bnsd_unpack` | new | GDN layout/padding pack/unpack |
| `causal_conv1d_bwd` | modified | `arch35` merged dx+dw+db VF (`ComputeDxDwDbActivatedB16Vf`) |

Upstream fork operators also built (existing code in `fla/ops/ascendc/gdn/`): `causal_conv1d`,
`chunk_gated_delta_rule_fwd`, `chunk_gated_delta_rule_bwd`, `chunk_gated_delta_rule_fwd_h`,
`chunk_gated_delta_rule_fwd_prepare`, `chunk_gated_delta_rule_bwd_dhu`,
`chunk_gated_delta_rule_bwd_finalize`, `chunk_fwd_h`, `chunk_fwd_o`, `chunk_bwd_dqkwg`,
`chunk_bwd_dv_local`, `chunk_gdn_bwd_intra`, `chunk_local_cumsum`, `chunk_scaled_dot_kkt`,
`merge_fwd_bwd_kernel`, `prepare_wy_repr_bwd`, `prepare_wy_repr_bwd_da`, `prepare_wy_repr_bwd_full`,
`pre_process_fwd_kernel_merged`, `pre_process_bwd_kernel_merged`, `recompute_w_u_fwd`,
`recurrent_gated_delta_rule`, `solve_tri` (the 33-op list in `build_wheel.sh`).

## Quick start

```bash
# 1) Build the Dory2 operator wheel (33 ops) on an Ascend node with CANN 9.3.0.
ops/ascendc/build_wheel.sh --third-party /home/zh/npu_probe/fla_npu_native/third_party

# 2) Install the wheel into a runtime package directory.
ops/ascendc/build_wheel.sh --install-to /home/zh/npu_probe/fla_native_vendor \
  --third-party /home/zh/npu_probe/fla_npu_native/third_party

# 3) Run Dory2 with the installed package.
export DORY2_FUSED_PKG_ROOT=/home/zh/npu_probe/fla_native_vendor
CARDS=0,1 NPROC_PER_NODE=2 bash examples/pretrain_lm/dory2-4b-npu/launch_fused.sh
```

Full directory layout, build internals and verification steps:
[`docs/npu-ascendc-ops-build-and-layout.md`](../../docs/npu-ascendc-ops-build-and-layout.md).

## Verification record (2026-12-30)

- Full 33-op wheel built from this tree with `build_wheel.sh` (14:55:15–15:28:09, ~33 min):
  `dist/flash_linear_attention_npu_a5-26.10.0+unknown-py3-none-manylinux_2_34_aarch64.whl`
  (25,448,424 bytes, sha256 `bf4b80c777aa7651843347b0cbf741ee27224c19afb661001e6e477cf31155ff`;
  the exported tree has no git metadata, hence the `+unknown` version suffix).
- Installed with `pip install --no-deps --target`, `tests/npu/tiny_dory2/test_fused_ops.py` printed
  `DORY2 FUSED OPS PARITY PASSED`, and a 2-card 20-step `script_fused.py` run gave median 1.334 s,
  peak 73.68 GiB, 6,140 tok/s, 0 failure — matching the verified 1.337 s / 73.68 GiB.
- Build tips: build under `/home/...` (large disk), not `/tmp` on the shared node; keep
  `cmake/third_party/build/` (patch modules) in the tree; mount `--third-party` to reuse the
  FetchContent cache.
