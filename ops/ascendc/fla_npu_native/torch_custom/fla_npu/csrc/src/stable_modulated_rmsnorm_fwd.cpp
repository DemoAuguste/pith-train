// Stable-ABI adapter for npu_modulated_rmsnorm_fwd.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_like;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::out_tensor;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::tensor;

constexpr const char* kSchema_npu_modulated_rmsnorm_fwd =
    "npu_modulated_rmsnorm_fwd(Tensor x, Tensor weight, Tensor gamma, Tensor beta, float eps, int stream) -> Tensor";

Tensor run_npu_modulated_rmsnorm_fwd(Tensor x, Tensor weight, Tensor gamma, Tensor beta, double eps,
                                     int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta w_meta = meta_of(weight);
  const TensorMeta g_meta = meta_of(gamma);
  const TensorMeta b_meta = meta_of(beta);
  const int64_t t = SIZE_OF(x_meta, 0);
  const int64_t d = SIZE_OF(x_meta, 1);
  Tensor out = allocate_like(x_meta);
  FLA_STABLE_EXEC("aclnnModulatedRmsnormFwd", x_meta, stream,
                  tensor(x_meta), tensor(w_meta), tensor(g_meta), tensor(b_meta),
                  scalar(t), scalar(d), scalar(eps), out_tensor(meta_of(out)));
  return out;
}

}  // namespace
