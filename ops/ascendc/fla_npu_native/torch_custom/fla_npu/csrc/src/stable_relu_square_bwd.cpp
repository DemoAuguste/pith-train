// Stable-ABI adapter for npu_relu_square_bwd.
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

constexpr const char* kSchema_npu_relu_square_bwd =
    "npu_relu_square_bwd(Tensor x, Tensor dy, int stream) -> Tensor";

Tensor run_npu_relu_square_bwd(Tensor x, Tensor dy, int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta dy_meta = meta_of(dy);
  const int64_t t = SIZE_OF(x_meta, 0);
  const int64_t d = SIZE_OF(x_meta, 1);
  Tensor dx = allocate_like(x_meta);
  FLA_STABLE_EXEC("aclnnReluSquareBwd", x_meta, stream,
                  tensor(x_meta), tensor(dy_meta), scalar(t), scalar(d),
                  out_tensor(meta_of(dx)));
  return dx;
}

}  // namespace
