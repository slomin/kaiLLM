// SPDX-License-Identifier: Apache-2.0
// Fast Blackwell (sm_120) CUDA MoE kernels for new GGML block formats:
//   NVFP4 (40), MXFP4 (39), Q2_0 (42), Q1_0 (41)
//
// Provides for every format:
//   - Decode GEMV (1 warp per output row, vectorized loads, constant LUTs, exact FP32 accum)
//   - Expert-grouped verify/batched GEMV (BM=4, shares weight decode across <=4 routed tokens)
//   - Chunked coalesced FP16 prefill decoder (exact mode, bounded L2-friendly workspace)
//   - Chunked coalesced FP8-E4M3 prefill decoder (--trust-me-bro, direct FP8 TC input)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

struct Fp4Lut {
  __device__ __forceinline__ float operator[](uint32_t q) const {
    const uint32_t w0 = 0x03020100u;  // 0, 1, 2, 3
    const uint32_t w1 = 0x0c080604u;  // 4, 6, 8, 12
    const uint32_t wd = (q & 4u) ? w1 : w0;
    const float mag = float((wd >> ((q & 3u) << 3)) & 0xffu);
    return (q & 8u) ? -mag : mag;
  }
};
#define c_fp4 Fp4Lut{}

// Bit-exact ggml_ue4m3_to_fp32 * 0.5 (matches inkling/ggml_types.py _ue4m3_half)
__device__ __forceinline__ float ue4m3_half(uint32_t x) {
  if (x == 0u || x == 0x7fu) return 0.f;
  const int e = int((x >> 3) & 0xfu);
  const float m = float(x & 7u);
  if (e == 0) return m * (0.5f / 512.f);
  // (1 + m/8) * 2^(e - 7) * 0.5 = (1 + m/8) * 2^(e - 8)
  // Exact IEEE float bits: exponent = (e - 8 + 127) = e + 119, mantissa = m << 20
  const uint32_t bits = (uint32_t(e + 119) << 23) | ((x & 7u) << 20);
  return __uint_as_float(bits);
}

// Bit-exact ggml_e8m0_to_fp32_half (matches inkling/ggml_types.py _e8m0_half)
__device__ __forceinline__ float e8m0_half(uint32_t e) {
  const uint32_t bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
  return __uint_as_float(bits);
}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
  uint16_t raw = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
  __half h = *reinterpret_cast<const __half*>(&raw);
  return __half2float(h);
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float (&x)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 f0 = __bfloat1622float2(h[0]);
  float2 f1 = __bfloat1622float2(h[1]);
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float (&x)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load_actx4(const __nv_bfloat16* p, float (&x)[4]) { load_bf16x4(p, x); }
__device__ __forceinline__ void load_actx4(const __half* p, float (&x)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
  float2 f0 = __half22float2(h[0]);
  float2 f1 = __half22float2(h[1]);
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
}

__device__ __forceinline__ void load_actx8(const __nv_bfloat16* p, float (&x)[8]) { load_bf16x8(p, x); }
__device__ __forceinline__ void load_actx8(const __half* p, float (&x)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __half22float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void store_fp16x8(__half* dst, const float (&w)[8]) {
  __half2 h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(w[2 * i], w[2 * i + 1]);
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ void store_fp8x8(__nv_fp8_e4m3* dst, const float (&w)[8]) {
  uint8_t b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float v = fminf(fmaxf(w[i], -448.f), 448.f);
    b[i] = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(b);
}

__device__ __forceinline__ void store_i8x8(int8_t* dst, const float (&w)[8]) {
  int8_t b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int q = __float2int_rn(fminf(fmaxf(w[i], -127.f), 127.f));
    b[i] = static_cast<int8_t>(q);
  }
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(b);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// ====================================================================================================
// 1. NVFP4 (type 40): 64 values / 36 bytes = 9 uint32s (4-byte aligned)
//    word 0: 4 x uint8 UE4M3 scales (sub = 0..3)
//    words 1 + 2*sub + h (h=0,1): 4 bytes; byte j low nib -> sub*16 + 4*h + j, high -> + 8
// ====================================================================================================

template <int WARPS, bool USE_LUT = false, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, const int* __restrict__ slot_lut,
                      float* __restrict__ y, int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  int e = __ldg(ids + route);
  if (e < 0) return;
  if constexpr (USE_LUT) {
    e = __ldg(slot_lut + e);
    if (e < 0) return;
  }

  const int n_blk = K >> 6;  // K / 64
  const uint32_t* wrow = reinterpret_cast<const uint32_t*>(w) + (size_t(e) * rows + r) * (size_t(n_blk) * 9);
  const ActT* xrow = x + size_t(route / act_div) * K;

  // 8 lanes per 64-val block -> 4 blocks (256 elems) per warp step
  const int b_off = lane >> 3;         // 0..3
  const int sub = (lane >> 1) & 3;     // 0..3
  const int h = lane & 1;              // 0..1

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 4) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint32_t* bp = wrow + size_t(b) * 9;
      const uint32_t sw = __ldg(bp);
      const float sc = ue4m3_half((sw >> (8 * sub)) & 0xffu);
      const uint32_t qw = __ldg(bp + 1 + 2 * sub + h);
      const int k_lo = b * 64 + sub * 16 + h * 4;
      float xl[4], xh[4];
      load_actx4(xrow + k_lo, xl);
      load_actx4(xrow + k_lo + 8, xh);
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        dot = fmaf(c_fp4[by & 15u], xl[j], dot);
        dot = fmaf(c_fp4[by >> 4], xh[j], dot);
      }
      acc = fmaf(dot, sc, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
nvfp4_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                              const int* __restrict__ perm, const int* __restrict__ tile_row0,
                              const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                              float* __restrict__ y, int max_tiles, int act_div, int rows, int K) {
  const int tile = blockIdx.y;
  if (tile >= max_tiles) return;
  const int e = __ldg(tile_expert + tile);
  if (e < 0) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  if (r >= rows) return;

  const int row0 = __ldg(tile_row0 + tile);
  const int cnt = __ldg(tile_row_end + tile) - row0;
  int ridx[BM];
  const ActT* xptr[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_blk = K >> 6;
  const uint32_t* wrow = reinterpret_cast<const uint32_t*>(w) + (size_t(e) * rows + r) * (size_t(n_blk) * 9);
  const int b_off = lane >> 3;
  const int sub = (lane >> 1) & 3;
  const int h = lane & 1;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 4) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint32_t* bp = wrow + size_t(b) * 9;
      const uint32_t sw = __ldg(bp);
      const float sc = ue4m3_half((sw >> (8 * sub)) & 0xffu);
      const uint32_t qw = __ldg(bp + 1 + 2 * sub + h);
      float wl[4], wh[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        wl[j] = c_fp4[by & 15u] * sc;
        wh[j] = c_fp4[by >> 4] * sc;
      }
      const int k_lo = b * 64 + sub * 16 + h * 4;
#pragma unroll
      for (int g = 0; g < BM; ++g) {
        if (g < cnt) {
          float xl[4], xh[4];
          load_actx4(xptr[g] + k_lo, xl);
          load_actx4(xptr[g] + k_lo + 8, xh);
          float dot = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dot = fmaf(wl[j], xl[j], dot);
            dot = fmaf(wh[j], xh[j], dot);
          }
          acc[g] += dot;
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

// Chunked coalesced decoder for NVFP4: 4 lanes per 64-val block (1 lane = 1 sub-block of 16 vals = 2x8 contiguous)
// OUT_MODE: 0=FP16, 1=FP8, 2=INT8 (per-row scale)
template <int OUT_MODE>
__global__ void __launch_bounds__(256)
nvfp4_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                          const float* __restrict__ row_inv_scale,
                          void* __restrict__ out, int e_start, int e_count, int rows, int K, float pre_scale) {
  const int le = blockIdx.y;
  if (le >= e_count) return;
  const int e = e_start + le;
  if (expert_offs) {
    const int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const float eff_scale = (OUT_MODE == 2 && row_inv_scale != nullptr)
      ? __ldg(row_inv_scale + size_t(e) * rows + r)
      : pre_scale;

  const int n_blk = K >> 6;
  const uint32_t* wrow = reinterpret_cast<const uint32_t*>(w) + (size_t(e) * rows + r) * (size_t(n_blk) * 9);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 2;   // 0..7 (8 blocks = 512 vals per step)
  const int sub = lane & 3;      // 0..3 (16 vals per lane)

  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint32_t* bp = wrow + size_t(b) * 9;
      const float sc = ue4m3_half((__ldg(bp) >> (8 * sub)) & 0xffu) * eff_scale;
      const uint32_t q0 = __ldg(bp + 1 + 2 * sub);
      const uint32_t q1 = __ldg(bp + 2 + 2 * sub);
      float vlo[8], vhi[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by0 = (q0 >> (8 * j)) & 0xffu;
        const uint32_t by1 = (q1 >> (8 * j)) & 0xffu;
        vlo[j]     = c_fp4[by0 & 15u] * sc;
        vhi[j]     = c_fp4[by0 >> 4]  * sc;
        vlo[j + 4] = c_fp4[by1 & 15u] * sc;
        vhi[j + 4] = c_fp4[by1 >> 4]  * sc;
      }
      const int col = b * 64 + sub * 16;
      if constexpr (OUT_MODE == 2) {
        int8_t* dst = reinterpret_cast<int8_t*>(out) + out_off + col;
        store_i8x8(dst, vlo);
        store_i8x8(dst + 8, vhi);
      } else if constexpr (OUT_MODE == 1) {
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col;
        store_fp8x8(dst, vlo);
        store_fp8x8(dst + 8, vhi);
      } else {
        __half* dst = reinterpret_cast<__half*>(out) + out_off + col;
        store_fp16x8(dst, vlo);
        store_fp16x8(dst + 8, vhi);
      }
    }
  }
}

// ====================================================================================================
// 2. MXFP4 (type 39): 32 values / 17 bytes (byte 0 = E8M0 scale, bytes 1..16 = lo 0..15, hi 16..31)
// ====================================================================================================

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
mxfp4_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, float* __restrict__ y,
                      int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_blk = K >> 5;  // K / 32
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 17);
  const ActT* xrow = x + size_t(route / act_div) * K;

  // 4 lanes per 32-val block -> 8 blocks (256 elems) per step
  const int b_off = lane >> 2;  // 0..7
  const int q4 = lane & 3;      // 0..3 (4 bytes = 4 lo + 4 hi)

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 17;
      const float sc = e8m0_half(__ldg(bp));
      const uint32_t qw = load_u32_unaligned(bp + 1 + 4 * q4);
      const int k_lo = b * 32 + 4 * q4;
      float xl[4], xh[4];
      load_actx4(xrow + k_lo, xl);
      load_actx4(xrow + k_lo + 16, xh);
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        dot = fmaf(c_fp4[by & 15u], xl[j], dot);
        dot = fmaf(c_fp4[by >> 4], xh[j], dot);
      }
      acc = fmaf(dot, sc, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
mxfp4_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                              const int* __restrict__ perm, const int* __restrict__ tile_row0,
                              const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                              float* __restrict__ y, int max_tiles, int act_div, int rows, int K) {
  const int tile = blockIdx.y;
  if (tile >= max_tiles) return;
  const int e = __ldg(tile_expert + tile);
  if (e < 0) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  if (r >= rows) return;

  const int row0 = __ldg(tile_row0 + tile);
  const int cnt = __ldg(tile_row_end + tile) - row0;
  int ridx[BM];
  const ActT* xptr[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 17);
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 17;
      const float sc = e8m0_half(__ldg(bp));
      const uint32_t qw = load_u32_unaligned(bp + 1 + 4 * q4);
      float wl[4], wh[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        wl[j] = c_fp4[by & 15u] * sc;
        wh[j] = c_fp4[by >> 4] * sc;
      }
      const int k_lo = b * 32 + 4 * q4;
#pragma unroll
      for (int g = 0; g < BM; ++g) {
        if (g < cnt) {
          float xl[4], xh[4];
          load_actx4(xptr[g] + k_lo, xl);
          load_actx4(xptr[g] + k_lo + 16, xh);
          float dot = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            dot = fmaf(wl[j], xl[j], dot);
            dot = fmaf(wh[j], xh[j], dot);
          }
          acc[g] += dot;
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(256)
mxfp4_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                          const float* __restrict__ row_inv_scale,
                          void* __restrict__ out, int e_start, int e_count, int rows, int K, float pre_scale) {
  const int le = blockIdx.y;
  if (le >= e_count) return;
  const int e = e_start + le;
  if (expert_offs) {
    const int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const float eff_scale = (OUT_MODE == 2 && row_inv_scale != nullptr)
      ? __ldg(row_inv_scale + size_t(e) * rows + r)
      : pre_scale;

  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 17);
  const size_t out_off = (size_t(le) * rows + r) * K;
  // 2 lanes per 32-val block: h=0 -> 0..7 & 16..23, h=1 -> 8..15 & 24..31
  const int b_off = lane >> 1;
  const int h = lane & 1;

  for (int b0 = 0; b0 < n_blk; b0 += 16) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 17;
      const float sc = e8m0_half(__ldg(bp)) * eff_scale;
      const uint32_t q0 = load_u32_unaligned(bp + 1 + 8 * h);
      const uint32_t q1 = load_u32_unaligned(bp + 5 + 8 * h);
      float vlo[8], vhi[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by0 = (q0 >> (8 * j)) & 0xffu;
        const uint32_t by1 = (q1 >> (8 * j)) & 0xffu;
        vlo[j]     = c_fp4[by0 & 15u] * sc;
        vhi[j]     = c_fp4[by0 >> 4]  * sc;
        vlo[j + 4] = c_fp4[by1 & 15u] * sc;
        vhi[j + 4] = c_fp4[by1 >> 4]  * sc;
      }
      const int col = b * 32 + 8 * h;
      if constexpr (OUT_MODE == 2) {
        int8_t* dst = reinterpret_cast<int8_t*>(out) + out_off + col;
        store_i8x8(dst, vlo);
        store_i8x8(dst + 16, vhi);
      } else if constexpr (OUT_MODE == 1) {
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col;
        store_fp8x8(dst, vlo);
        store_fp8x8(dst + 16, vhi);
      } else {
        __half* dst = reinterpret_cast<__half*>(out) + out_off + col;
        store_fp16x8(dst, vlo);
        store_fp16x8(dst + 16, vhi);
      }
    }
  }
}

// ====================================================================================================
// 3. Q2_0 (type 42): 64 values / 18 bytes (f16 d, 16 bytes of 2-bit codes; val = (q - 1) * d)
// ====================================================================================================

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q2_0_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                     const int* __restrict__ ids, float* __restrict__ y,
                     int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_blk = K >> 6;  // K / 64
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const ActT* xrow = x + size_t(route / act_div) * K;

  // 4 lanes per 64-val block -> 8 blocks (512 elems) per step; each lane reads 4 bytes = 16 contiguous vals
  const int b_off = lane >> 2;  // 0..7
  const int q4 = lane & 3;      // 0..3

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp);
      const uint32_t qw = load_u32_unaligned(bp + 2 + 4 * q4);
      const int col = b * 64 + q4 * 16;
      float x0[8], x1[8];
      load_actx8(xrow + col, x0);
      load_actx8(xrow + col + 8, x1);
      float dot = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float v0 = float(int((qw >> (2 * i)) & 3u) - 1);
        const float v1 = float(int((qw >> (16 + 2 * i)) & 3u) - 1);
        dot = fmaf(v0, x0[i], dot);
        dot = fmaf(v1, x1[i], dot);
      }
      acc = fmaf(dot, d, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q2_0_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                             const int* __restrict__ perm, const int* __restrict__ tile_row0,
                             const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                             float* __restrict__ y, int max_tiles, int act_div, int rows, int K) {
  const int tile = blockIdx.y;
  if (tile >= max_tiles) return;
  const int e = __ldg(tile_expert + tile);
  if (e < 0) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  if (r >= rows) return;

  const int row0 = __ldg(tile_row0 + tile);
  const int cnt = __ldg(tile_row_end + tile) - row0;
  int ridx[BM];
  const ActT* xptr[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_blk = K >> 6;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp);
      const uint32_t qw = load_u32_unaligned(bp + 2 + 4 * q4);
      float wv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        wv[i] = float(int((qw >> (2 * i)) & 3u) - 1) * d;
      }
      const int col = b * 64 + q4 * 16;
#pragma unroll
      for (int g = 0; g < BM; ++g) {
        if (g < cnt) {
          float x0[8], x1[8];
          load_actx8(xptr[g] + col, x0);
          load_actx8(xptr[g] + col + 8, x1);
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            dot = fmaf(wv[i], x0[i], dot);
            dot = fmaf(wv[i + 8], x1[i], dot);
          }
          acc[g] += dot;
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(256)
q2_0_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                         const float* __restrict__ row_inv_scale,
                         void* __restrict__ out, int e_start, int e_count, int rows, int K, float pre_scale) {
  const int le = blockIdx.y;
  if (le >= e_count) return;
  const int e = e_start + le;
  if (expert_offs) {
    const int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const float eff_scale = (OUT_MODE == 2 && row_inv_scale != nullptr)
      ? __ldg(row_inv_scale + size_t(e) * rows + r)
      : pre_scale;

  const int n_blk = K >> 6;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp) * eff_scale;
      const uint32_t qw = load_u32_unaligned(bp + 2 + 4 * q4);
      float v0[8], v1[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v0[i] = float(int((qw >> (2 * i)) & 3u) - 1) * d;
        v1[i] = float(int((qw >> (16 + 2 * i)) & 3u) - 1) * d;
      }
      const int col = b * 64 + q4 * 16;
      if constexpr (OUT_MODE == 2) {
        int8_t* dst = reinterpret_cast<int8_t*>(out) + out_off + col;
        store_i8x8(dst, v0);
        store_i8x8(dst + 8, v1);
      } else if constexpr (OUT_MODE == 1) {
        __nv_fp8_e4m3* dst = reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col;
        store_fp8x8(dst, v0);
        store_fp8x8(dst + 8, v1);
      } else {
        __half* dst = reinterpret_cast<__half*>(out) + out_off + col;
        store_fp16x8(dst, v0);
        store_fp16x8(dst + 8, v1);
      }
    }
  }
}

// ====================================================================================================
// 4. Q1_0 (type 41): 128 values / 18 bytes (f16 d, 16 bytes of sign bits; bit=1 -> +d, bit=0 -> -d)
// ====================================================================================================

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q1_0_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                     const int* __restrict__ ids, float* __restrict__ y,
                     int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_blk = K >> 7;  // K / 128
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const ActT* xrow = x + size_t(route / act_div) * K;

  // 4 lanes per 128-val block -> 8 blocks (1024 elems) per step; each lane reads 4 bytes = 32 sign bits
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp);
      const uint32_t bits = load_u32_unaligned(bp + 2 + 4 * q4);
      const int col = b * 128 + q4 * 32;
      float dot = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float xv[8];
        load_actx8(xrow + col + c * 8, xv);
        const uint32_t by = (bits >> (8 * c)) & 0xffu;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dot += ((by >> i) & 1u) ? xv[i] : -xv[i];
        }
      }
      acc = fmaf(dot, d, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q1_0_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                             const int* __restrict__ perm, const int* __restrict__ tile_row0,
                             const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                             float* __restrict__ y, int max_tiles, int act_div, int rows, int K) {
  const int tile = blockIdx.y;
  if (tile >= max_tiles) return;
  const int e = __ldg(tile_expert + tile);
  if (e < 0) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  if (r >= rows) return;

  const int row0 = __ldg(tile_row0 + tile);
  const int cnt = __ldg(tile_row_end + tile) - row0;
  int ridx[BM];
  const ActT* xptr[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_blk = K >> 7;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp);
      const uint32_t bits = load_u32_unaligned(bp + 2 + 4 * q4);
      const int col = b * 128 + q4 * 32;
#pragma unroll
      for (int g = 0; g < BM; ++g) {
        if (g < cnt) {
          float dot = 0.f;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            float xv[8];
            load_actx8(xptr[g] + col + c * 8, xv);
            const uint32_t by = (bits >> (8 * c)) & 0xffu;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              dot += ((by >> i) & 1u) ? xv[i] : -xv[i];
            }
          }
          acc[g] = fmaf(dot, d, acc[g]);
        }
      }
    }
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(256)
q1_0_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                         const float* __restrict__ row_inv_scale,
                         void* __restrict__ out, int e_start, int e_count, int rows, int K, float pre_scale) {
  const int le = blockIdx.y;
  if (le >= e_count) return;
  const int e = e_start + le;
  if (expert_offs) {
    const int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const float eff_scale = (OUT_MODE == 2 && row_inv_scale != nullptr)
      ? __ldg(row_inv_scale + size_t(e) * rows + r)
      : pre_scale;

  const int n_blk = K >> 7;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float d = load_f16_unaligned(bp) * eff_scale;
      const uint32_t bits = load_u32_unaligned(bp + 2 + 4 * q4);
      const int col = b * 128 + q4 * 32;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t by = (bits >> (8 * c)) & 0xffu;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = ((by >> i) & 1u) ? d : -d;
        if constexpr (OUT_MODE == 2) {
          store_i8x8(reinterpret_cast<int8_t*>(out) + out_off + col + c * 8, v);
        } else if constexpr (OUT_MODE == 1) {
          store_fp8x8(reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col + c * 8, v);
        } else {
          store_fp16x8(reinterpret_cast<__half*>(out) + out_off + col + c * 8, v);
        }
      }
    }
  }
}

// ====================================================================================================
// 5. BF16 (type 30): raw contiguous __nv_bfloat16 weights [E, rows, K] (K % 32 == 0)
// ====================================================================================================
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
bf16_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                     const int* __restrict__ ids, float* __restrict__ y,
                     int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const ActT* xrow = x + size_t(route / act_div) * K;
  const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(w) + (size_t(e) * rows + r) * K;
  float acc = 0.f;
  for (int k = lane * 8; k < K; k += 256) {
    float xv[8], wv[8];
    load_actx8(xrow + k, xv);
    load_bf16x8(wrow + k, wv);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = fmaf(xv[i], wv[i], acc);
  }
  float tot = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = tot;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
bf16_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                             const int* __restrict__ perm, const int* __restrict__ tile_row0,
                             const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                             float* __restrict__ y, int max_tiles, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int tile = blockIdx.y;
  if (r >= rows || tile >= max_tiles) return;
  const int e = __ldg(tile_expert + tile);
  if (e < 0) return;
  const int r0 = __ldg(tile_row0 + tile);
  const int r1 = __ldg(tile_row_end + tile);
  const int cnt = r1 - r0;
  if (cnt <= 0) return;

  int ridx[BM];
  const ActT* xptr[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + r0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }
  const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(w) + (size_t(e) * rows + r) * K;
  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int k = lane * 8; k < K; k += 256) {
    float wv[8];
    load_bf16x8(wrow + k, wv);
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + k, xv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g] = fmaf(xv[i], wv[i], acc[g]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int OUT_MODE>
__global__ void __launch_bounds__(256)
bf16_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                         const float* __restrict__ row_inv_scale,
                         void* __restrict__ out, int e_start, int e_count, int rows, int K, float pre_scale) {
  const int le = blockIdx.y;
  if (le >= e_count) return;
  const int e = e_start + le;
  if (expert_offs) {
    const int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const float eff_scale = (OUT_MODE == 2 && row_inv_scale != nullptr)
      ? __ldg(row_inv_scale + size_t(e) * rows + r)
      : pre_scale;

  const __nv_bfloat16* wrow = reinterpret_cast<const __nv_bfloat16*>(w) + (size_t(e) * rows + r) * K;
  const size_t out_off = (size_t(le) * rows + r) * K;
  for (int k = lane * 8; k < K; k += 256) {
    float v[8];
    load_bf16x8(wrow + k, v);
    if constexpr (OUT_MODE == 2) {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= eff_scale;
      store_i8x8(reinterpret_cast<int8_t*>(out) + out_off + k, v);
    } else if constexpr (OUT_MODE == 1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] *= eff_scale;
      store_fp8x8(reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + k, v);
    } else {
      store_fp16x8(reinterpret_cast<__half*>(out) + out_off + k, v);
    }
  }
}

}  // namespace

#define EXPORT_NEW_TYPE(NAME) \
extern "C" int NAME##_moe_gemv(const void* x, const void* w, const void* ids, void* y, \
                               int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  NAME##_moe_gemv_kernel<WARPS, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_f16(const void* x, const void* w, const void* ids, void* y, \
                                   int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  NAME##_moe_gemv_kernel<WARPS, __half><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped(const void* x, const void* w, const void* perm, \
                                       const void* tile_row0, const void* tile_row_end, \
                                       const void* tile_expert, void* y, int max_tiles, \
                                       int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles); \
  NAME##_moe_gemv_grouped_kernel<WARPS, 4, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm, \
                                           const void* tile_row0, const void* tile_row_end, \
                                           const void* tile_expert, void* y, int max_tiles, \
                                           int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles); \
  NAME##_moe_gemv_grouped_kernel<WARPS, 4, __half><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_bm8(const void* x, const void* w, const void* perm, \
                                           const void* tile_row0, const void* tile_row_end, \
                                           const void* tile_expert, void* y, int max_tiles, \
                                           int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles); \
  NAME##_moe_gemv_grouped_kernel<WARPS, 8, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_bm8_f16(const void* x, const void* w, const void* perm, \
                                               const void* tile_row0, const void* tile_row_end, \
                                               const void* tile_expert, void* y, int max_tiles, \
                                               int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles); \
  NAME##_moe_gemv_grouped_kernel<WARPS, 8, __half><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp16_chunk(const void* w, const void* expert_offs, void* out, \
                                        int e_start, int e_count, int rows, int K, \
                                        float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 grid((rows + 7) / 8, e_count); \
  NAME##_decode_chunk_kernel<0><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp8_chunk(const void* w, const void* expert_offs, void* out, \
                                       int e_start, int e_count, int rows, int K, \
                                       float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 grid((rows + 7) / 8, e_count); \
  NAME##_decode_chunk_kernel<1><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_i8_chunk(const void* w, const void* expert_offs, \
                                      const void* row_inv_scale, void* out, \
                                      int e_start, int e_count, int rows, int K, \
                                      float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 grid((rows + 7) / 8, e_count); \
  NAME##_decode_chunk_kernel<2><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
}

EXPORT_NEW_TYPE(mxfp4)
EXPORT_NEW_TYPE(q2_0)
EXPORT_NEW_TYPE(q1_0)
EXPORT_NEW_TYPE(bf16)

extern "C" int nvfp4_moe_gemv(const void* x, const void* w, const void* ids, void* y,
                              int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, R);
  nvfp4_moe_gemv_kernel<WARPS, false, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), nullptr, reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_f16(const void* x, const void* w, const void* ids, void* y,
                                  int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, R);
  nvfp4_moe_gemv_kernel<WARPS, false, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), nullptr, reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_lut(const void* x, const void* w, const void* ids, const void* slot_lut,
                                  void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, R);
  nvfp4_moe_gemv_kernel<WARPS, true, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const int*>(slot_lut),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_lut_f16(const void* x, const void* w, const void* ids, const void* slot_lut,
                                      void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, R);
  nvfp4_moe_gemv_kernel<WARPS, true, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const int*>(slot_lut),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                      const void* tile_row0, const void* tile_row_end,
                                      const void* tile_expert, void* y, int max_tiles,
                                      int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles);
  nvfp4_moe_gemv_grouped_kernel<WARPS, 4, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                          const void* tile_row0, const void* tile_row_end,
                                          const void* tile_expert, void* y, int max_tiles,
                                          int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles);
  nvfp4_moe_gemv_grouped_kernel<WARPS, 4, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_grouped_bm8(const void* x, const void* w, const void* perm,
                                          const void* tile_row0, const void* tile_row_end,
                                          const void* tile_expert, void* y, int max_tiles,
                                          int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles);
  nvfp4_moe_gemv_grouped_kernel<WARPS, 8, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_moe_gemv_grouped_bm8_f16(const void* x, const void* w, const void* perm,
                                              const void* tile_row0, const void* tile_row_end,
                                              const void* tile_expert, void* y, int max_tiles,
                                              int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((rows + WARPS - 1) / WARPS, max_tiles);
  nvfp4_moe_gemv_grouped_kernel<WARPS, 8, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_decode_fp16_chunk(const void* w, const void* expert_offs, void* out,
                                       int e_start, int e_count, int rows, int K,
                                       float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid((rows + 7) / 8, e_count);
  nvfp4_decode_chunk_kernel<0><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_decode_fp8_chunk(const void* w, const void* expert_offs, void* out,
                                      int e_start, int e_count, int rows, int K,
                                      float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid((rows + 7) / 8, e_count);
  nvfp4_decode_chunk_kernel<1><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int nvfp4_decode_i8_chunk(const void* w, const void* expert_offs,
                                     const void* row_inv_scale, void* out,
                                     int e_start, int e_count, int rows, int K,
                                     float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid((rows + 7) / 8, e_count);
  nvfp4_decode_chunk_kernel<2><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}
