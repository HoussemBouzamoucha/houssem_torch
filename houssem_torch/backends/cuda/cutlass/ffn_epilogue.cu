// CUTLASS GEMMs with fused epilogues for the Transformer feed-forward block.
//
// Built with nvcc into a shared library (see build.py) and called through
// ctypes from houssem_torch/backends/cuda/cutlass/__init__.py. All matrices
// row-major fp16, accumulation in fp32, Turing tensor cores (sm_75).
//
//   ht_ffn_up_relu:   a   = dropout_p(relu(h · W_up + bias))    (M x N)
//                     h: (M, K), W_up: (K, N) row-major, bias: (N,),
//                     dropout seed read from device memory (see
//                     EpiBiasReluDrop), p = 0: no dropout.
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

__device__ __forceinline__ unsigned mix32(unsigned h) {  // = kernels.cu
  h ^= h >> 16; h *= 0x85EBCA6Bu;
  h ^= h >> 13; h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

// dropout(relu(acc + C)), C = the bias broadcast over rows.
//
// The functor sees no element coordinates, so each element's dropout draw
// hashes (seed, block, thread, the thread's call count, lane): unique per
// element of one launch, the same for the same seed and launch shape. The
// backward pass never regenerates the mask (it reads a != 0), so it does
// not need to be the index hash the other kernels use. The seed is read
// from device memory (null: 0), so a recorded graph picks up new seeds.
class EpiBiasReluDrop
    : public cutlass::epilogue::thread::LinearCombination<
          half, kVec, float, float,
          cutlass::epilogue::thread::ScaleType::NoBetaScaling> {
 public:
  using Base = cutlass::epilogue::thread::LinearCombination<
      half, kVec, float, float,
      cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
  using FragmentOutput = typename Base::FragmentOutput;
  using FragmentAccumulator = typename Base::FragmentAccumulator;
  using FragmentSrc = cutlass::Array<half, kVec>;
  static int const kCount = kVec;

  struct Params {
    const unsigned *seedp;
    float p;
    CUTLASS_HOST_DEVICE Params() : seedp(nullptr), p(0.f) {}
    CUTLASS_HOST_DEVICE Params(const unsigned *s, float p_) : seedp(s), p(p_) {}
  };

  CUTLASS_HOST_DEVICE
  explicit EpiBiasReluDrop(Params const &params)
      : Base(typename Base::Params(1.0f)), p_(params.p), calls_(0) {
#ifdef __CUDA_ARCH__
    unsigned seed = params.seedp ? *params.seedp : 0u;
    seed_mix_ = mix32(seed);
    unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    base_ = (block * blockDim.x + threadIdx.x) * 64u;
#else
    seed_mix_ = 0u;
    base_ = 0u;
#endif
    inv_keep_ = p_ > 0.f ? 1.f / (1.f - p_) : 1.f;
  }

  CUTLASS_HOST_DEVICE
  bool is_source_needed() const { return true; }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const &acc,
                            FragmentSrc const &src) const {
    FragmentOutput out;
    unsigned key = (base_ + calls_++) * kCount;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kCount; ++i) {
      float v = fmaxf(float(acc[i]) + float(src[i]), 0.f);
      if (p_ > 0.f) {
        unsigned r = mix32((key + i) * 0x9E3779B9u ^ seed_mix_);
        float u = (r >> 8) * (1.0f / 16777216.0f);
        v = u >= p_ ? v * inv_keep_ : 0.f;
      }
      out[i] = half(v);
    }
    return out;
  }

  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(FragmentAccumulator const &acc) const {
    FragmentSrc zero;
    zero.clear();
    return (*this)(acc, zero);
  }

 private:
  float p_, inv_keep_;
  unsigned seed_mix_, base_;
  mutable unsigned calls_;
};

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
            int N, int K, const unsigned *seedp, float p, cudaStream_t stream) {
  using Op = Gemm<Row, EpiBiasReluDrop, TB>;
  typename Op::Arguments args(
      {M, N, K}, {static_cast<const half *>(h), K},
      {static_cast<const half *>(w), N}, {static_cast<const half *>(bias), 0},
      {static_cast<half *>(out), N},
      typename EpiBiasReluDrop::Params(seedp, p));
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

int ht_cutlass_version() { return 2; }

int ht_ffn_up_relu(const void *h, const void *w, const void *bias, void *out,
                   int M, int N, int K, const void *seedp, float p, int tile,
                   void *stream) {
  auto s = static_cast<cudaStream_t>(stream);
  auto sp = static_cast<const unsigned *>(seedp);
  switch (tile) {
    case 0: return up_relu<TB0>(h, w, bias, out, M, N, K, sp, p, s);
    case 1: return up_relu<TB1>(h, w, bias, out, M, N, K, sp, p, s);
    case 2: return up_relu<TB2>(h, w, bias, out, M, N, K, sp, p, s);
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
