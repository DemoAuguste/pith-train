// Stable-ABI adapter for npu_modulated_rmsnorm_finalize.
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

constexpr const char* kSchema_npu_modulated_rmsnorm_finalize =
    "npu_modulated_rmsnorm_finalize(Tensor du_partial, Tensor db_partial, Tensor weight, Tensor gamma, "
    "int t, int d, int stream) -> (Tensor, Tensor, Tensor)";

std::tuple<Tensor, Tensor, Tensor> run_npu_modulated_rmsnorm_finalize(
    Tensor du_partial, Tensor db_partial, Tensor weight, Tensor gamma, int64_t t, int64_t d,
    int64_t stream) {
  const TensorMeta du_meta = meta_of(du_partial);
  const TensorMeta db_meta = meta_of(db_partial);
  const TensorMeta w_meta = meta_of(weight);
  const TensorMeta g_meta = meta_of(gamma);
  Tensor dw = allocate_like(w_meta);
  Tensor dgamma = allocate_like(w_meta);
  Tensor dbeta = allocate_like(w_meta);
  FLA_STABLE_EXEC("aclnnModulatedRmsnormFinalize", du_meta, stream,
                  tensor(du_meta), tensor(db_meta), tensor(w_meta), tensor(g_meta),
                  scalar(t), scalar(d),
                  out_tensor(meta_of(dw)), out_tensor(meta_of(dgamma)), out_tensor(meta_of(dbeta)));
  return {dw, dgamma, dbeta};
}

}  // namespace
