// Stable-ABI adapter for npu_fused_gated_group_rmsnorm_bwd.
// aclnn: aclnnFusedGatedGroupRmsnormBwd

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <tuple>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::tensor;

constexpr const char* kSchema_npu_fused_gated_group_rmsnorm_bwd =
    "npu_fused_gated_group_rmsnorm_bwd(Tensor x, Tensor gate, Tensor weight, Tensor do, "
    "Tensor rstd, Tensor dw_partial, int group, int stream) -> (Tensor, Tensor)";

std::tuple<Tensor, Tensor> run_npu_fused_gated_group_rmsnorm_bwd(
    Tensor x, Tensor gate, Tensor weight, Tensor do_gm, Tensor rstd, Tensor dw_partial,
    int64_t group, int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta gate_meta = meta_of(gate);
  const TensorMeta weight_meta = meta_of(weight);
  const TensorMeta do_meta = meta_of(do_gm);
  const TensorMeta rstd_meta = meta_of(rstd);
  const TensorMeta dwp_meta = meta_of(dw_partial);
  const int64_t t = SIZE_OF(x_meta, 0);
  const int64_t d = SIZE_OF(x_meta, 1);
  const int64_t ng = d / group;
  Tensor dx = allocate_like(x_meta);
  Tensor dgate = allocate_like(x_meta);
  FLA_STABLE_EXEC("aclnnFusedGatedGroupRmsnormBwd", x_meta, stream,
                  tensor(x_meta), tensor(gate_meta), tensor(weight_meta),
                  tensor(do_meta), tensor(rstd_meta), tensor(dwp_meta),
                  scalar(group), scalar(t), scalar(d), scalar(ng),
                  out_tensor(meta_of(dx)), out_tensor(meta_of(dgate)));
  return std::make_tuple(dx, dgate);
}

}  // namespace
