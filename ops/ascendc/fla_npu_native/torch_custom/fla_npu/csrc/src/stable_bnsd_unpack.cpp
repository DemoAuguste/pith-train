// Stable-ABI adapter for npu_bnsd_unpack.
#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::scalar;
using fla_npu_stable::stable::tensor;

constexpr const char* kSchema_npu_bnsd_unpack =
    "npu_bnsd_unpack(Tensor x, Tensor out, int h, int n, int target, int d_out, int n_in, "
    "int row_offset, int row_stride, int stream) -> Tensor";

Tensor run_npu_bnsd_unpack(Tensor x, Tensor out, int64_t h, int64_t n, int64_t target,
                           int64_t d_out, int64_t n_in, int64_t row_offset,
                           int64_t row_stride, int64_t stream) {
  const TensorMeta x_meta = meta_of(x);
  const TensorMeta out_meta = meta_of(out);
  FLA_STABLE_EXEC("aclnnBnsdUnpack", x_meta, stream,
                  tensor(x_meta), scalar(h), scalar(n), scalar(target), scalar(d_out),
                  scalar(n_in), scalar(row_offset), scalar(row_stride),
                  tensor(out_meta));
  return out;
}

}  // namespace
