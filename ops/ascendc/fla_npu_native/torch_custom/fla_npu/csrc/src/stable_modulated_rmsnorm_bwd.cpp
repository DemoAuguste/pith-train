// Stable-ABI adapter for npu_modulated_rmsnorm_bwd.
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

constexpr const char* kSchema_npu_modulated_rmsnorm_bwd =
    "npu_modulated_rmsnorm_bwd(Tensor x, Tensor weight, Tensor gamma, Tensor do, Tensor du_partial, "
    "Tensor db_partial, float eps, int stream) -> Tensor";

Tensor run_npu_modulated_rmsnorm_bwd(Tensor x, Tensor weight, Tensor gamma, Tensor do_gm, Tensor du_partial,
                                     Tensor db_partial, double eps, int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta w_meta = meta_of(weight);
  const TensorMeta g_meta = meta_of(gamma);
  const TensorMeta do_meta = meta_of(do_gm);
  const TensorMeta du_meta = meta_of(du_partial);
  const TensorMeta db_meta = meta_of(db_partial);
  const int64_t t = SIZE_OF(x_meta, 0);
  const int64_t d = SIZE_OF(x_meta, 1);
  Tensor dx = allocate_like(x_meta);
  FLA_STABLE_EXEC("aclnnModulatedRmsnormBwd", x_meta, stream,
                  tensor(x_meta), tensor(w_meta), tensor(g_meta), tensor(do_meta),
                  tensor(du_meta), tensor(db_meta),
                  scalar(t), scalar(d), scalar(eps), out_tensor(meta_of(dx)));
  return dx;
}

}  // namespace
