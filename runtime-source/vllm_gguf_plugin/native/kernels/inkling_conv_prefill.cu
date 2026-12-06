// SPDX-License-Identifier: Apache-2.0
// Zero-workspace fused CUDA 4-tap convolution kernel for prefill and batched steps.
//   Eliminates [T, 4, C] FP32 win & (win*w) materializations (~288 MiB peak VRAM & ~55 GB/chunk traffic!)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace {

constexpr float INV_SQRT5 = 0.44721359549995793928f;
constexpr float INV_SQRT9 = 0.33333333333333333333f;

__device__ __forceinline__ float read_elem(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float read_elem(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float read_elem(const float* p) { return *p; }
__device__ __forceinline__ void write_elem(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void write_elem(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void write_elem(float* p, float v) { *p = v; }

template <typename InT, typename StT>
__device__ __forceinline__ float fetch_buf(
    int64_t idx, int64_t hist_rows, int c, int offset,
    const InT* __restrict__ X, int stride_x,
    const StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const int64_t* __restrict__ SIDX, const uint8_t* __restrict__ INIT) {
  if (idx >= hist_rows) {
    return read_elem(X + (idx - hist_rows) * stride_x + c);
  }
  const int64_t req = idx / 3;
  const int64_t col = idx - req * 3;
  if (!INIT[req]) return 0.0f;
  const int64_t slot = SIDX[req];
  return read_elem(ST + slot * stride_sb + int64_t(offset + c) * stride_sc + col * stride_sk);
}

template <typename InT, typename StT, typename DynT, bool HasDyn>
__global__ void __launch_bounds__(128)
conv_prefill_fused_kernel(
    const InT* __restrict__ X, int stride_x,
    const float* __restrict__ W,
    const DynT* __restrict__ DYN, int stride_dyn,
    const StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const int64_t* __restrict__ SIDX, const uint8_t* __restrict__ INIT,
    const int64_t* __restrict__ WIN,
    float* __restrict__ OUT,
    int T, int C, int R, int offset, int CH) {
  const int c = blockIdx.x * 128 + threadIdx.x;
  if (c >= C) return;

  const int t0 = blockIdx.y * 16;
  const int t1 = min(t0 + 16, T);
  const int64_t hist_rows = int64_t(R) * 3;
  const float4 w = *reinterpret_cast<const float4*>(W + c * 4);
  constexpr float scale = HasDyn ? INV_SQRT9 : INV_SQRT5;
  const int head = HasDyn ? (c / CH) : 0;

  for (int t = t0; t < t1; ++t) {
    const int64_t i0 = WIN[int64_t(t) * 4 + 0];
    const int64_t i1 = WIN[int64_t(t) * 4 + 1];
    const int64_t i2 = WIN[int64_t(t) * 4 + 2];
    const int64_t i3 = WIN[int64_t(t) * 4 + 3];

    const float v0 = fetch_buf(i0, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);
    const float v1 = fetch_buf(i1, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);
    const float v2 = fetch_buf(i2, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);
    const float v3 = fetch_buf(i3, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);

    float acc = v0 * w.x;
    acc = fmaf(v1, w.y, acc);
    acc = fmaf(v2, w.z, acc);
    acc = fmaf(v3, w.w, acc);

    if constexpr (HasDyn) {
      const DynT* dp = DYN + int64_t(t) * stride_dyn + head * 4;
      const float d0 = read_elem(dp + 0);
      const float d1 = read_elem(dp + 1);
      const float d2 = read_elem(dp + 2);
      const float d3 = read_elem(dp + 3);
      acc = fmaf(v3, d0, acc);
      acc = fmaf(v2, d1, acc);
      acc = fmaf(v1, d2, acc);
      acc = fmaf(v0, d3, acc);
    }

    OUT[int64_t(t) * C + c] = (v3 + acc) * scale;
  }
}

template <typename InT, typename StT>
__global__ void __launch_bounds__(256)
conv_prefill_update_state_kernel(
    const InT* __restrict__ X, int stride_x,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const int64_t* __restrict__ SIDX, const uint8_t* __restrict__ INIT,
    const int64_t* __restrict__ NEW_IDX,
    int C, int R, int offset) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * 256 + threadIdx.x;
  if (r >= R || c >= C) return;

  const int64_t hist_rows = int64_t(R) * 3;
  const int64_t n0 = NEW_IDX[int64_t(r) * 3 + 0];
  const int64_t n1 = NEW_IDX[int64_t(r) * 3 + 1];
  const int64_t n2 = NEW_IDX[int64_t(r) * 3 + 2];

  // Read all 3 new history values into registers BEFORE writing back to ST[sidx[r]]
  const float h0 = fetch_buf(n0, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);
  const float h1 = fetch_buf(n1, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);
  const float h2 = fetch_buf(n2, hist_rows, c, offset, X, stride_x, ST, stride_sb, stride_sc, stride_sk, SIDX, INIT);

  const int64_t slot = SIDX[r];
  StT* dst = ST + slot * stride_sb + int64_t(offset + c) * stride_sc;
  write_elem(dst + 0 * stride_sk, h0);
  write_elem(dst + 1 * stride_sk, h1);
  write_elem(dst + 2 * stride_sk, h2);
}

}  // namespace

extern "C" int inkling_conv_prefill_fused(
    const void* x, int x_is_bf16, int stride_x,
    const void* w,
    const void* dyn, int dyn_is_bf16, int stride_dyn,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, const void* init, const void* win, const void* new_idx,
    void* out, int T, int C, int R, int offset, int CH, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || C < 1 || R < 1) return int(cudaErrorInvalidValue);
  const dim3 grid1((C + 127) / 128, (T + 15) / 16);
  const dim3 grid2(R, (C + 255) / 256);
  const bool has_dyn = (dyn != nullptr);

  auto wp = reinterpret_cast<const float*>(w);
  auto sp = reinterpret_cast<const int64_t*>(sidx);
  auto ip = reinterpret_cast<const uint8_t*>(init);
  auto winp = reinterpret_cast<const int64_t*>(win);
  auto newp = reinterpret_cast<const int64_t*>(new_idx);
  auto op = reinterpret_cast<float*>(out);

#define LAUNCH_PF(INT, STT, DYNT, HD) do { \
    conv_prefill_fused_kernel<INT, STT, DYNT, HD><<<grid1, 128, 0, stream>>>( \
        reinterpret_cast<const INT*>(x), stride_x, wp, \
        reinterpret_cast<const DYNT*>(dyn), stride_dyn, \
        reinterpret_cast<const STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), \
        sp, ip, winp, op, T, C, R, offset, CH); \
    cudaError_t e1 = cudaGetLastError(); \
    if (e1 != cudaSuccess) return int(e1); \
    conv_prefill_update_state_kernel<INT, STT><<<grid2, 256, 0, stream>>>( \
        reinterpret_cast<const INT*>(x), stride_x, \
        reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), \
        sp, ip, newp, C, R, offset); \
    return int(cudaGetLastError()); \
  } while (0)

#define DISPATCH_DYN(INT, STT) do { \
    if (!has_dyn) { LAUNCH_PF(INT, STT, float, false); } \
    if (dyn_is_bf16 == 1) { LAUNCH_PF(INT, STT, __nv_bfloat16, true); } \
    if (dyn_is_bf16 == 2) { LAUNCH_PF(INT, STT, __half, true); } \
    LAUNCH_PF(INT, STT, float, true); \
  } while (0)

#define DISPATCH_ST(INT) do { \
    if (st_is_bf16 == 1) { DISPATCH_DYN(INT, __nv_bfloat16); } \
    else if (st_is_bf16 == 2) { DISPATCH_DYN(INT, __half); } \
    else { DISPATCH_DYN(INT, float); } \
  } while (0)

  if (x_is_bf16 == 1) { DISPATCH_ST(__nv_bfloat16); }
  else if (x_is_bf16 == 2) { DISPATCH_ST(__half); }
  else { DISPATCH_ST(float); }
#undef DISPATCH_ST
#undef DISPATCH_DYN
#undef LAUNCH_PF
}
