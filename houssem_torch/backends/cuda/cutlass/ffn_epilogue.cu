// CUTLASS GEMMs with fused epilogues for the Transformer feed-forward block.
//
// Built with nvcc into a shared library (see build.py) and called through
// ctypes from houssem_torch/backends/cuda/cutlass/__init__.py. All matrices
// row-major fp16, accumulation in fp32, Turing tensor cores (sm_75).
//
//   ht_ffn_up_relu:   a   = relu(h · W_up + bias)               (M x N)
//                     h: (M, K), W_up: (K, N) row-major, bias: (N,)
//                     The bias is the C operand with row stride 0
//                     (broadcast over rows), as in CUTLASS example 12.
//   ht_ffn_dgrad_relu: g_u = (g_y · W_downᵀ) ⊙ [a != 0] · scale  (M x N)
//                     g_y: (M, K), W_down: (N, K) row-major (read as a
//                     column-major K x N), a: (M, N) the saved activation.
//                     a == 0 exactly where ReLU or dropout zeroed it, so
//                     this is the ReLU derivative and the dropout mask at
//                     once; scale = 1 / (1 - p).
//
// `tile` picks the threadblock shape (0: 128x128x32, 1: 128x256x32, 2:
// 256x128x32); warps are 64x64x32, two pipeline stages (Turing).
// Return value: 0 ok, otherwise a cutlass::Status code + 100 (can_implement
// / initialize) or + 200 (run), or 1 for a bad tile.

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_relu.h"
#include "cutlass/gemm/device/gemm.h"

namespace {

using half = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
constexpr int kVec = 128 / cutlass::sizeof_bits<half>::value;   // 8

// relu(alpha * acc + C), C = the bias broadcast over rows (no beta).
using EpiRelu = cutlass::epilogue::thread::LinearCombinationRelu<
    half, kVec, float, float,
    cutlass::epilogue::thread::ScaleType::NoBetaScaling>;

// out = src != 0 ? alpha * acc : 0, with src the saved activation.
class EpiDReluMask
    : public cutlass::epilogue::thread::LinearCombination<
          half, kVec, float, float,
          cutlass::epilogue::thread::ScaleType::NoBetaScaling> {
 public:
  using Base = cutlass::epilogue::thread::LinearCombination<
      half, kVec, float, float,
      cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
  using Params = typename Base::Params;
  using FragmentOutput = typename Base::FragmentOutput;
  using FragmentAccumulator = typename Base::FragmentAccumulator;
  using FragmentSrc = cutlass::Array<half, kVec>;
  static int const kCount = kVec;

  CUTLASS_HOST_DEVICE
  explicit EpiDReluMask(Params const &params)
      : Base(params), scale_(params.alpha) {}

  CUTLASS_HOST_DEVICE
  bool is_source_needed() const { return true; }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const &acc,
                            FragmentSrc const &src) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      float keep = float(src[i]) != 0.f ? scale_ : 0.f;
      out[i] = half(float(acc[i]) * keep);
    }
    return out;
  }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const &acc) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) out[i] = half(float(acc[i]) * scale_);
    return out;
  }

 private:
  float scale_;
};

template <class LayoutB, class Epi, class TB>
using Gemm = cutlass::gemm::device::Gemm<
    half, Row, half, LayoutB, half, Row, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, TB,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 8>,
    Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 2>;

using TB0 = cutlass::gemm::GemmShape<128, 128, 32>;
using TB1 = cutlass::gemm::GemmShape<128, 256, 32>;
using TB2 = cutlass::gemm::GemmShape<256, 128, 32>;

template <class Op>
int run(typename Op::Arguments const &args, cudaStream_t stream) {
  Op op;
  cutlass::Status s = op.can_implement(args);
  if (s != cutlass::Status::kSuccess) return 100 + int(s);
  s = op.initialize(args, nullptr, stream);
  if (s != cutlass::Status::kSuccess) return 100 + int(s);
  s = op(stream);
  if (s != cutlass::Status::kSuccess) return 200 + int(s);
  return 0;
}

template <class TB>
int up_relu(const void *h, const void *w, const void *bias, void *out, int M,
            int N, int K, cudaStream_t stream) {
  using Op = Gemm<Row, EpiRelu, TB>;
  typename Op::Arguments args(
      {M, N, K}, {static_cast<const half *>(h), K},
      {static_cast<const half *>(w), N}, {static_cast<const half *>(bias), 0},
      {static_cast<half *>(out), N}, {1.0f});
  return run<Op>(args, stream);
}

template <class TB>
int dgrad_relu(const void *gy, const void *w, const void *aux, void *out,
               int M, int N, int K, float scale, cudaStream_t stream) {
  using Op = Gemm<Col, EpiDReluMask, TB>;
  typename Op::Arguments args(
      {M, N, K}, {static_cast<const half *>(gy), K},
      {static_cast<const half *>(w), K}, {static_cast<const half *>(aux), N},
      {static_cast<half *>(out), N}, {scale});
  return run<Op>(args, stream);
}

}  // namespace

extern "C" {

int ht_cutlass_version() { return 1; }

int ht_ffn_up_relu(const void *h, const void *w, const void *bias, void *out,
                   int M, int N, int K, int tile, void *stream) {
  auto s = static_cast<cudaStream_t>(stream);
  switch (tile) {
    case 0: return up_relu<TB0>(h, w, bias, out, M, N, K, s);
    case 1: return up_relu<TB1>(h, w, bias, out, M, N, K, s);
    case 2: return up_relu<TB2>(h, w, bias, out, M, N, K, s);
    default: return 1;
  }
}

int ht_ffn_dgrad_relu(const void *gy, const void *w, const void *aux,
                      void *out, int M, int N, int K, float scale, int tile,
                      void *stream) {
  auto s = static_cast<cudaStream_t>(stream);
  switch (tile) {
    case 0: return dgrad_relu<TB0>(gy, w, aux, out, M, N, K, scale, s);
    case 1: return dgrad_relu<TB1>(gy, w, aux, out, M, N, K, scale, s);
    case 2: return dgrad_relu<TB2>(gy, w, aux, out, M, N, K, scale, s);
    default: return 1;
  }
}

}  // extern "C"
