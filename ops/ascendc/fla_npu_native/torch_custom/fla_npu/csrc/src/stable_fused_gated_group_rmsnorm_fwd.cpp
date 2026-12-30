// Stable-ABI adapter for npu_fused_gated_group_rmsnorm_fwd.
// aclnn: aclnnFusedGatedGroupRmsnormFwd
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <tuple>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::at_shim::kFloat;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::tensor;

constexpr const char* kSchema_npu_fused_gated_group_rmsnorm_fwd =
    "npu_fused_gated_group_rmsnorm_fwd(Tensor x, Tensor gate, Tensor weight, "
    "int group, float eps, int stream) -> (Tensor, Tensor)";

std::tuple<Tensor, Tensor> run_npu_fused_gated_group_rmsnorm_fwd(
    Tensor x, Tensor gate, Tensor weight, int64_t group, double eps, int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta gate_meta = meta_of(gate);
  const TensorMeta weight_meta = meta_of(weight);
  const int64_t t = SIZE_OF(x_meta, 0);
  const int64_t d = SIZE_OF(x_meta, 1);
  const int64_t ng = d / group;
  Tensor out = allocate_like(x_meta);
  Tensor rstd = allocate_sizes({t * ng}, kFloat, x_meta);
  FLA_STABLE_EXEC("aclnnFusedGatedGroupRmsnormFwd", x_meta, stream,
                  tensor(x_meta), tensor(gate_meta), tensor(weight_meta),
                  scalar(group), scalar(eps), scalar(t), scalar(d), scalar(ng),
                  out_tensor(meta_of(out)), out_tensor(meta_of(rstd)));
  return std::make_tuple(out, rstd);
}

}  // namespace
