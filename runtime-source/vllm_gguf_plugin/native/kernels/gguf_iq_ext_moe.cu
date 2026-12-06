// SPDX-License-Identifier: Apache-2.0
// Fast Blackwell (sm_120) CUDA MoE kernels for ALL 9 GGML IQ formats:
//   New GEMV + Grouped + Chunked Decode: IQ2_XXS (16), IQ2_XS (17), IQ1_M (29), IQ3_S (21), IQ4_XS (23)
//   Chunked FP16 / FP8 Prefill Decoders: also IQ1_S (19), IQ2_S (22), IQ3_XXS (18), IQ4_NL (20)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

struct Iq4nlLut {
  __device__ __forceinline__ float operator[](uint32_t q) const {
    const uint32_t w0 = 0xbfad9881u;  // -127, -104, -83, -65
    const uint32_t w1 = 0xf6eaddcfu;  //  -49,  -35, -22, -10
    const uint32_t w2 = 0x26190d01u;  //    1,   13,  25,  38
    const uint32_t w3 = 0x71594535u;  //   53,   69,  89, 113
    const uint32_t lo = (q & 4u) ? w1 : w0;
    const uint32_t hi = (q & 4u) ? w3 : w2;
    const uint32_t wd = (q & 8u) ? hi : lo;
    return float(static_cast<int8_t>((wd >> ((q & 3u) << 3)) & 0xffu));
  }
};
#define c_iq4nl_vals Iq4nlLut{}

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
  uint16_t raw = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
  __half h = *reinterpret_cast<const __half*>(&raw);
  return __half2float(h);
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t* p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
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

// ---------------- Per-lane 8-element decoders for contiguous 256-value IQ superblocks ----------------
enum IQKind {
  IQ_2_XXS = 16, IQ_2_XS = 17, IQ_3_XXS = 18, IQ_1_S = 19,
  IQ_3_S = 21, IQ_2_S = 22, IQ_1_M = 29
};

template <int KIND>
__device__ __forceinline__ constexpr int iq_block_bytes() {
  if constexpr (KIND == IQ_2_XXS) return 66;
  if constexpr (KIND == IQ_2_XS) return 74;
  if constexpr (KIND == IQ_3_XXS) return 98;
  if constexpr (KIND == IQ_1_S) return 50;
  if constexpr (KIND == IQ_3_S) return 110;
  if constexpr (KIND == IQ_2_S) return 82;
  return 56;  // IQ_1_M
}

template <int KIND>
__device__ __forceinline__ void decode_iq256_lane(
    const uint8_t* bp, int lane, const uint8_t* grid, const uint8_t* ksigns, float (&wv)[8], float& scale) {
  const int ib = lane >> 2;
  const int il = lane & 3;
  if constexpr (KIND == IQ_2_XXS) {
    const float d = load_f16_unaligned(bp);
    const uint8_t* q2 = bp + 2 + 8 * ib;
    const uint32_t aux32 = load_u32_unaligned(q2 + 4);
    scale = d * (float(aux32 >> 28) + 0.5f) * 0.25f;
    const int idx = int(q2[il]);
    const uint8_t signs = __ldg(ksigns + ((aux32 >> (7 * il)) & 127u));
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
  } else if constexpr (KIND == IQ_2_XS) {
    const float d = load_f16_unaligned(bp);
    const uint16_t q2 = load_u16_unaligned(bp + 2 + 2 * lane);
    const int idx = int(q2 & 0x1ffu);
    const uint8_t signs = __ldg(ksigns + (q2 >> 9));
    const uint8_t scb = bp[66 + ib];
    scale = d * (float((scb >> (4 * (il >> 1))) & 0xfu) + 0.5f) * 0.25f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
  } else if constexpr (KIND == IQ_1_M) {
    const uint16_t sc0 = load_u16_unaligned(bp + 48);
    const uint16_t sc1 = load_u16_unaligned(bp + 50);
    const uint16_t sc2 = load_u16_unaligned(bp + 52);
    const uint16_t sc3 = load_u16_unaligned(bp + 54);
    const uint16_t base_bits = uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
    const __half dh = *reinterpret_cast<const __half*>(&base_bits);
    const float d = __half2float(dh);
    const int ib16 = lane >> 1;
    const uint16_t sc_sel = (ib16 < 4) ? sc0 : (ib16 < 8) ? sc1 : (ib16 < 12) ? sc2 : sc3;
    scale = d * (2.f * float((sc_sel >> (3 * (ib16 & 3))) & 7u) + 1.f) * 0.125f;
    const uint8_t qh = bp[32 + (lane >> 1)];
    const uint32_t nib = (qh >> (4 * (lane & 1))) & 0xfu;
    const int idx = int(bp[lane]) | (int(nib & 7u) << 8);
    const float delta = (nib & 8u) ? -9.f : -7.f;
    const uint2 gv = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(grid) + idx * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      wv[j]     = float(g0 * 8) + delta;
      wv[j + 4] = float(g1 * 8) + delta;
    }
  } else if constexpr (KIND == IQ_3_S) {
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx1 = int(bp[2 + 2 * lane]) | ((qh << (8 - 2 * il)) & 0x100);
    const int idx2 = int(bp[2 + 2 * lane + 1]) | ((qh << (7 - 2 * il)) & 0x100);
    const uint8_t signs = bp[74 + lane];
    const uint8_t scb = bp[106 + (ib >> 1)];
    scale = d * float(1 + 2 * int((scb >> (4 * (ib & 1))) & 0xfu));
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
  } else if constexpr (KIND == IQ_1_S) {
    const float d = load_f16_unaligned(bp);
    const uint16_t qh = load_u16_unaligned(bp + 34 + 2 * ib);
    const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
    const float delta = (qh & 0x8000u) ? -9.f : -7.f;
    scale = d * (2.f * float((qh >> 12) & 7) + 1.f) * 0.125f;
    const uint2 gv = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(grid) + idx * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      wv[j]     = float(g0 * 8) + delta;
      wv[j + 4] = float(g1 * 8) + delta;
    }
  } else if constexpr (KIND == IQ_2_S) {
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
    const uint8_t signs = bp[34 + lane];
    const uint8_t scb = bp[74 + ib];
    scale = d * (float((scb >> (4 * (il >> 1))) & 0xfu) + 0.5f) * 0.25f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
  } else {  // IQ_3_XXS
    const float d = load_f16_unaligned(bp);
    const uint32_t aux = load_u32_unaligned(bp + 66 + 4 * ib);
    const uint8_t signs = __ldg(ksigns + ((aux >> (7 * il)) & 127u));
    scale = d * (float(aux >> 28) + 0.5f) * 0.5f;
    const int idx1 = int(bp[2 + 2 * lane]);
    const int idx2 = int(bp[2 + 2 * lane + 1]);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
  }
}

template <int KIND, int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq256_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, const uint8_t* __restrict__ grid,
                      const uint8_t* __restrict__ ksigns, float* __restrict__ y,
                      int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  constexpr int BB = iq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  const ActT* xrow = x + size_t(route / act_div) * K;

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8], xv[8], scale;
    decode_iq256_lane<KIND>(wrow + size_t(sb) * BB, lane, grid, ksigns, wv, scale);
    load_actx8(xrow + sb * 256 + lane * 8, xv);
    float sub = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sub = fmaf(wv[i], xv[i], sub);
    acc = fmaf(sub, scale, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int KIND, int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq256_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                              const int* __restrict__ perm, const int* __restrict__ tile_row0,
                              const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                              const uint8_t* __restrict__ grid, const uint8_t* __restrict__ ksigns,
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

  constexpr int BB = iq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8], scale;
    decode_iq256_lane<KIND>(wrow + size_t(sb) * BB, lane, grid, ksigns, wv, scale);
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + sb * 256 + lane * 8, xv);
        float sub = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sub = fmaf(wv[i], xv[i], sub);
        acc[g] = fmaf(sub, scale, acc[g]);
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

template <int KIND, int OUT_MODE>
__global__ void __launch_bounds__(256)
iq256_decode_chunk_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ grid,
                          const uint8_t* __restrict__ ksigns, const int* __restrict__ expert_offs,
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

  constexpr int BB = iq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  const size_t out_off = (size_t(le) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8], scale;
    decode_iq256_lane<KIND>(wrow + size_t(sb) * BB, lane, grid, ksigns, wv, scale);
    const float sc = scale * eff_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] *= sc;
    const int col = sb * 256 + lane * 8;
    if constexpr (OUT_MODE == 2) store_i8x8(reinterpret_cast<int8_t*>(out) + out_off + col, wv);
    else if constexpr (OUT_MODE == 1) store_fp8x8(reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col, wv);
    else store_fp16x8(reinterpret_cast<__half*>(out) + out_off + col, wv);
  }
}

// ---------------- IQ4_XS (type 23, 136B / 256 elems) ----------------
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq4_xs_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                       const int* __restrict__ ids, float* __restrict__ y,
                       int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * 136);
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int ib = lane >> 2;  // 0..7
  const int q4 = lane & 3;   // 0..3 (4 bytes -> 4 lo + 4 hi)

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + size_t(sb) * 136;
    const float d = load_f16_unaligned(bp);
    const uint16_t scales_h = load_u16_unaligned(bp + 2);
    const uint8_t sc_l = bp[4 + (ib >> 1)];
    const int ls = int((sc_l >> (4 * (ib & 1))) & 0xfu) | (int((scales_h >> (2 * ib)) & 3u) << 4);
    const float sc = d * float(ls - 32);
    const uint32_t qw = load_u32_unaligned(bp + 8 + 16 * ib + 4 * q4);
    const int k_lo = sb * 256 + 32 * ib + 4 * q4;
    float xl[4], xh[4];
    load_actx4(xrow + k_lo, xl);
    load_actx4(xrow + k_lo + 16, xh);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t by = (qw >> (8 * j)) & 0xffu;
      dot = fmaf(float(c_iq4nl_vals[by & 15u]), xl[j], dot);
      dot = fmaf(float(c_iq4nl_vals[by >> 4]), xh[j], dot);
    }
    acc = fmaf(dot, sc, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq4_xs_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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

  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * 136);
  const int ib = lane >> 2;
  const int q4 = lane & 3;
  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + size_t(sb) * 136;
    const float d = load_f16_unaligned(bp);
    const uint16_t scales_h = load_u16_unaligned(bp + 2);
    const uint8_t sc_l = bp[4 + (ib >> 1)];
    const int ls = int((sc_l >> (4 * (ib & 1))) & 0xfu) | (int((scales_h >> (2 * ib)) & 3u) << 4);
    const float sc = d * float(ls - 32);
    const uint32_t qw = load_u32_unaligned(bp + 8 + 16 * ib + 4 * q4);
    float wl[4], wh[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t by = (qw >> (8 * j)) & 0xffu;
      wl[j] = float(c_iq4nl_vals[by & 15u]) * sc;
      wh[j] = float(c_iq4nl_vals[by >> 4]) * sc;
    }
    const int k_lo = sb * 256 + 32 * ib + 4 * q4;
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        float xl[4], xh[4];
        load_actx4(xptr[g] + k_lo, xl);
        load_actx4(xptr[g] + k_lo + 16, xh);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[g] = fmaf(wl[j], xl[j], acc[g]);
          acc[g] = fmaf(wh[j], xh[j], acc[g]);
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
iq4_xs_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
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

  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * 136);
  const size_t out_off = (size_t(le) * rows + r) * K;
  // 2 lanes per 32-elem sub-block (16 lanes per 256-sb -> 2 superblocks per step? No, 16 lanes = 1 sb, 2 sbs/step!)
  const int sb_off = lane >> 4;    // 0..1
  const int ib = (lane >> 1) & 7;  // 0..7
  const int h = lane & 1;          // 0..1 (8 bytes -> 8 lo + 8 hi)

  for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
    const int sb = sb0 + sb_off;
    if (sb < n_sb) {
      const uint8_t* bp = wrow + size_t(sb) * 136;
      const float d = load_f16_unaligned(bp);
      const uint16_t scales_h = load_u16_unaligned(bp + 2);
      const uint8_t sc_l = bp[4 + (ib >> 1)];
      const int ls = int((sc_l >> (4 * (ib & 1))) & 0xfu) | (int((scales_h >> (2 * ib)) & 3u) << 4);
      const float sc = d * float(ls - 32) * eff_scale;
      const uint32_t q0 = load_u32_unaligned(bp + 8 + 16 * ib + 8 * h);
      const uint32_t q1 = load_u32_unaligned(bp + 8 + 16 * ib + 8 * h + 4);
      float vlo[8], vhi[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by0 = (q0 >> (8 * j)) & 0xffu;
        const uint32_t by1 = (q1 >> (8 * j)) & 0xffu;
        vlo[j]     = float(c_iq4nl_vals[by0 & 15u]) * sc;
        vhi[j]     = float(c_iq4nl_vals[by0 >> 4])  * sc;
        vlo[j + 4] = float(c_iq4nl_vals[by1 & 15u]) * sc;
        vhi[j + 4] = float(c_iq4nl_vals[by1 >> 4])  * sc;
      }
      const int col = sb * 256 + ib * 32 + 8 * h;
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

// ---------------- Chunked IQ4_NL (type 20, 18B / 32 elems) decoder ----------------
template <int OUT_MODE>
__global__ void __launch_bounds__(256)
iq4_nl_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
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
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 18);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 1;
  const int h = lane & 1;

  for (int b0 = 0; b0 < n_blk; b0 += 16) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 18;
      const float sc = load_f16_unaligned(bp) * eff_scale;
      const uint32_t q0 = load_u32_unaligned(bp + 2 + 8 * h);
      const uint32_t q1 = load_u32_unaligned(bp + 6 + 8 * h);
      float vlo[8], vhi[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by0 = (q0 >> (8 * j)) & 0xffu;
        const uint32_t by1 = (q1 >> (8 * j)) & 0xffu;
        vlo[j]     = float(c_iq4nl_vals[by0 & 15u]) * sc;
        vhi[j]     = float(c_iq4nl_vals[by0 >> 4])  * sc;
        vlo[j + 4] = float(c_iq4nl_vals[by1 & 15u]) * sc;
        vhi[j + 4] = float(c_iq4nl_vals[by1 >> 4])  * sc;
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

}  // namespace

#define EXPORT_IQ256(NAME, KIND) \
extern "C" int NAME##_moe_gemv(const void* x, const void* w, const void* ids, \
                               const void* grid, const void* ksigns, void* y, \
                               int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, R); \
  iq256_moe_gemv_kernel<KIND, WARPS, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid), \
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_f16(const void* x, const void* w, const void* ids, \
                                   const void* grid, const void* ksigns, void* y, \
                                   int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, R); \
  iq256_moe_gemv_kernel<KIND, WARPS, __half><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid), \
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped(const void* x, const void* w, const void* perm, \
                                       const void* tile_row0, const void* tile_row_end, \
                                       const void* tile_expert, const void* grid, const void* ksigns, \
                                       void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles); \
  iq256_moe_gemv_grouped_kernel<KIND, WARPS, 4, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm, \
                                           const void* tile_row0, const void* tile_row_end, \
                                           const void* tile_expert, const void* grid, const void* ksigns, \
                                           void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles); \
  iq256_moe_gemv_grouped_kernel<KIND, WARPS, 4, __half><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_bm8(const void* x, const void* w, const void* perm, \
                                           const void* tile_row0, const void* tile_row_end, \
                                           const void* tile_expert, const void* grid, const void* ksigns, \
                                           void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles); \
  iq256_moe_gemv_grouped_kernel<KIND, WARPS, 8, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_grouped_bm8_f16(const void* x, const void* w, const void* perm, \
                                               const void* tile_row0, const void* tile_row_end, \
                                               const void* tile_expert, const void* grid, const void* ksigns, \
                                               void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles); \
  iq256_moe_gemv_grouped_kernel<KIND, WARPS, 8, __half><<<g, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0), \
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert), \
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns), \
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp16_chunk(const void* w, const void* grid, const void* ksigns, \
                                        const void* expert_offs, void* out, int e_start, int e_count, \
                                        int rows, int K, float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 g((rows + 7) / 8, e_count); \
  iq256_decode_chunk_kernel<KIND, 0><<<g, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid), \
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp8_chunk(const void* w, const void* grid, const void* ksigns, \
                                       const void* expert_offs, void* out, int e_start, int e_count, \
                                       int rows, int K, float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 g((rows + 7) / 8, e_count); \
  iq256_decode_chunk_kernel<KIND, 1><<<g, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid), \
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_i8_chunk(const void* w, const void* grid, const void* ksigns, \
                                      const void* expert_offs, const void* row_inv_scale, void* out, \
                                      int e_start, int e_count, int rows, int K, float pre_scale, \
                                      void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 g((rows + 7) / 8, e_count); \
  iq256_decode_chunk_kernel<KIND, 2><<<g, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid), \
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<const int*>(expert_offs), \
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
}

EXPORT_IQ256(iq2_xxs, IQ_2_XXS)
EXPORT_IQ256(iq2_xs,  IQ_2_XS)
EXPORT_IQ256(iq1_m,   IQ_1_M)
EXPORT_IQ256(iq3_s,   IQ_3_S)
EXPORT_IQ256(iq1_s,   IQ_1_S)
EXPORT_IQ256(iq2_s,   IQ_2_S)
EXPORT_IQ256(iq3_xxs, IQ_3_XXS)

extern "C" int iq4_xs_moe_gemv(const void* x, const void* w, const void* ids, void* y,
                               int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, R);
  iq4_xs_moe_gemv_kernel<WARPS, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_moe_gemv_f16(const void* x, const void* w, const void* ids, void* y,
                                   int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, R);
  iq4_xs_moe_gemv_kernel<WARPS, __half><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                       const void* tile_row0, const void* tile_row_end,
                                       const void* tile_expert, void* y, int max_tiles,
                                       int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_xs_moe_gemv_grouped_kernel<WARPS, 4, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                           const void* tile_row0, const void* tile_row_end,
                                           const void* tile_expert, void* y, int max_tiles,
                                           int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_xs_moe_gemv_grouped_kernel<WARPS, 4, __half><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_moe_gemv_grouped_bm8(const void* x, const void* w, const void* perm,
                                           const void* tile_row0, const void* tile_row_end,
                                           const void* tile_expert, void* y, int max_tiles,
                                           int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_xs_moe_gemv_grouped_kernel<WARPS, 8, __nv_bfloat16><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_moe_gemv_grouped_bm8_f16(const void* x, const void* w, const void* perm,
                                               const void* tile_row0, const void* tile_row_end,
                                               const void* tile_expert, void* y, int max_tiles,
                                               int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 g((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_xs_moe_gemv_grouped_kernel<WARPS, 8, __half><<<g, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_decode_fp16_chunk(const void* w, const void* expert_offs, void* out,
                                        int e_start, int e_count, int rows, int K,
                                        float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_xs_decode_chunk_kernel<0><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_decode_fp8_chunk(const void* w, const void* expert_offs, void* out,
                                       int e_start, int e_count, int rows, int K,
                                       float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_xs_decode_chunk_kernel<1><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_xs_decode_i8_chunk(const void* w, const void* expert_offs,
                                      const void* row_inv_scale, void* out,
                                      int e_start, int e_count, int rows, int K,
                                      float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_xs_decode_chunk_kernel<2><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_decode_fp16_chunk(const void* w, const void* expert_offs, void* out,
                                        int e_start, int e_count, int rows, int K,
                                        float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_nl_decode_chunk_kernel<0><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_decode_fp8_chunk(const void* w, const void* expert_offs, void* out,
                                       int e_start, int e_count, int rows, int K,
                                       float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_nl_decode_chunk_kernel<1><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      nullptr, out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_decode_i8_chunk(const void* w, const void* expert_offs,
                                      const void* row_inv_scale, void* out,
                                      int e_start, int e_count, int rows, int K,
                                      float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 g((rows + 7) / 8, e_count);
  iq4_nl_decode_chunk_kernel<2><<<g, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale);
  return int(cudaGetLastError());
}
