// SPDX-License-Identifier: Apache-2.0
// Fast Blackwell (sm_120) CUDA MoE kernels for standard & K-quant GGML formats:
//   Q8_0 (8), Q4_0 (2), Q5_0 (6), Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14)
//
// Provides for every format:
//   - Decode GEMV (1 warp per output row, coalesced 8*lane mapping, exact FP32 accum)
//   - Expert-grouped verify/batched GEMV (BM=4)
//   - Chunked coalesced FP16 prefill decoder (exact mode)
//   - Chunked coalesced FP8-E4M3 prefill decoder (--trust-me-bro)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace {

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

// ---------------- Per-lane 8-element decoders for 256-value K-quant superblocks ----------------
// Every decoder maps lane 0..31 to contiguous elements [8*lane .. 8*lane + 7] inside superblock bp.

__device__ __forceinline__ void decode_q2_k_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  const int group = lane >> 4;        // 0..1
  const int part = (lane >> 2) & 3;   // 0..3
  const int sub = lane & 3;           // 0..3 (8 elems, i = 8*sub..+7)
  const float d = load_f16_unaligned(bp + 80);
  const float dmin = load_f16_unaligned(bp + 82);
  const uint8_t scb = __ldg(bp + 8 * group + 2 * part + (sub >> 1));
  const float sc = float(scb & 0xfu) * d;
  const float mn = float(scb >> 4) * dmin;
  const uint8_t* qp = bp + 16 + 32 * group + 8 * sub;
  const uint32_t q0 = load_u32_unaligned(qp);
  const uint32_t q1 = load_u32_unaligned(qp + 4);
  const int sh = 2 * part;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b0 = (q0 >> (8 * i)) & 0xffu;
    uint32_t b1 = (q1 >> (8 * i)) & 0xffu;
    wv[i]     = fmaf(float((b0 >> sh) & 3u), sc, -mn);
    wv[i + 4] = fmaf(float((b1 >> sh) & 3u), sc, -mn);
  }
}

__device__ __forceinline__ void decode_q3_k_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  const int group = lane >> 4;
  const int j = (lane >> 2) & 3;
  const int half = (lane >> 1) & 1;
  const int q8 = lane & 1;
  const int is_idx = lane >> 1;  // 0..15
  const uint8_t* sc = bp + 96;
  int scale;
  if (is_idx < 4) {
    scale = int(sc[is_idx] & 0xfu) | (int((sc[is_idx + 8] >> 0) & 3u) << 4);
  } else if (is_idx < 8) {
    scale = int(sc[is_idx] & 0xfu) | (int((sc[is_idx + 4] >> 2) & 3u) << 4);
  } else if (is_idx < 12) {
    scale = int((sc[is_idx - 8] >> 4) & 0xfu) | (int((sc[is_idx] >> 4) & 3u) << 4);
  } else {
    scale = int((sc[is_idx - 8] >> 4) & 0xfu) | (int((sc[is_idx - 4] >> 6) & 3u) << 4);
  }
  const float dq = float(scale - 32) * load_f16_unaligned(bp + 108);
  const int l0 = 16 * half + 8 * q8;
  const uint32_t ql0 = load_u32_unaligned(bp + 32 + 32 * group + l0);
  const uint32_t ql1 = load_u32_unaligned(bp + 32 + 32 * group + l0 + 4);
  const uint32_t hm0 = load_u32_unaligned(bp + l0);
  const uint32_t hm1 = load_u32_unaligned(bp + l0 + 4);
  const uint32_t hm_mask = 1u << (4 * group + j);
  const int sh = 2 * j;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t bq0 = (ql0 >> (8 * i)) & 0xffu;
    uint32_t bq1 = (ql1 >> (8 * i)) & 0xffu;
    uint32_t bh0 = (hm0 >> (8 * i)) & 0xffu;
    uint32_t bh1 = (hm1 >> (8 * i)) & 0xffu;
    int v0 = int((bq0 >> sh) & 3u) - ((bh0 & hm_mask) ? 0 : 4);
    int v1 = int((bq1 >> sh) & 3u) - ((bh1 & hm_mask) ? 0 : 4);
    wv[i]     = float(v0) * dq;
    wv[i + 4] = float(v1) * dq;
  }
}

__device__ __forceinline__ void decode_q4_k_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  const int j = lane >> 2;        // 0..7
  const int group = j >> 1;       // 0..3
  const int part = j & 1;         // 0..1
  const int sub = lane & 3;       // 0..3
  const float dall = load_f16_unaligned(bp);
  const float dmin = load_f16_unaligned(bp + 2);
  const uint8_t* sc = bp + 4;
  int sc_q, mn_q;
  if (j < 4) {
    sc_q = int(sc[j] & 63u);
    mn_q = int(sc[j + 4] & 63u);
  } else {
    uint8_t hi = sc[j + 4];
    sc_q = int(hi & 15u) | (int(sc[j - 4] >> 6) << 4);
    mn_q = int(hi >> 4)  | (int(sc[j] >> 6) << 4);
  }
  const float d = dall * float(sc_q);
  const float m = dmin * float(mn_q);
  const uint8_t* qp = bp + 16 + 32 * group + 8 * sub;
  const uint32_t q0 = load_u32_unaligned(qp);
  const uint32_t q1 = load_u32_unaligned(qp + 4);
  const int sh = 4 * part;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b0 = (q0 >> (8 * i)) & 0xffu;
    uint32_t b1 = (q1 >> (8 * i)) & 0xffu;
    wv[i]     = fmaf(float((b0 >> sh) & 15u), d, -m);
    wv[i + 4] = fmaf(float((b1 >> sh) & 15u), d, -m);
  }
}

__device__ __forceinline__ void decode_q5_k_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  const int j = lane >> 2;
  const int group = j >> 1;
  const int part = j & 1;
  const int sub = lane & 3;
  const float dall = load_f16_unaligned(bp);
  const float dmin = load_f16_unaligned(bp + 2);
  const uint8_t* sc = bp + 4;
  int sc_q, mn_q;
  if (j < 4) {
    sc_q = int(sc[j] & 63u);
    mn_q = int(sc[j + 4] & 63u);
  } else {
    uint8_t hi = sc[j + 4];
    sc_q = int(hi & 15u) | (int(sc[j - 4] >> 6) << 4);
    mn_q = int(hi >> 4)  | (int(sc[j] >> 6) << 4);
  }
  const float d = dall * float(sc_q);
  const float m = dmin * float(mn_q);
  const uint32_t qh0 = load_u32_unaligned(bp + 16 + 8 * sub);
  const uint32_t qh1 = load_u32_unaligned(bp + 16 + 8 * sub + 4);
  const uint32_t ql0 = load_u32_unaligned(bp + 48 + 32 * group + 8 * sub);
  const uint32_t ql1 = load_u32_unaligned(bp + 48 + 32 * group + 8 * sub + 4);
  const int sh = 4 * part;
  const uint32_t hm_mask = 1u << j;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t bl0 = (ql0 >> (8 * i)) & 0xffu;
    uint32_t bl1 = (ql1 >> (8 * i)) & 0xffu;
    uint32_t bh0 = (qh0 >> (8 * i)) & 0xffu;
    uint32_t bh1 = (qh1 >> (8 * i)) & 0xffu;
    int v0 = int((bl0 >> sh) & 15u) + ((bh0 & hm_mask) ? 16 : 0);
    int v1 = int((bl1 >> sh) & 15u) + ((bh1 & hm_mask) ? 16 : 0);
    wv[i]     = fmaf(float(v0), d, -m);
    wv[i + 4] = fmaf(float(v1), d, -m);
  }
}

__device__ __forceinline__ void decode_q6_k_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  const int half_blk = lane >> 4;
  const int group = (lane >> 2) & 3;
  const int half = (lane >> 1) & 1;
  const int q8 = lane & 1;
  const float d = load_f16_unaligned(bp + 208);
  const float sc = float(int8_t(bp[192 + (lane >> 1)])) * d;
  const int il = 16 * half + 8 * q8;
  const int ql_off = 64 * half_blk + ((group & 1) ? 32 : 0) + il;
  const int qh_off = 128 + 32 * half_blk + il;
  const uint32_t ql0 = load_u32_unaligned(bp + ql_off);
  const uint32_t ql1 = load_u32_unaligned(bp + ql_off + 4);
  const uint32_t qh0 = load_u32_unaligned(bp + qh_off);
  const uint32_t qh1 = load_u32_unaligned(bp + qh_off + 4);
  const int lo_sh = (group < 2) ? 0 : 4;
  const int hi_sh = 2 * group;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t bl0 = (ql0 >> (8 * i)) & 0xffu;
    uint32_t bl1 = (ql1 >> (8 * i)) & 0xffu;
    uint32_t bh0 = (qh0 >> (8 * i)) & 0xffu;
    uint32_t bh1 = (qh1 >> (8 * i)) & 0xffu;
    int v0 = int(((bl0 >> lo_sh) & 15u) | (((bh0 >> hi_sh) & 3u) << 4)) - 32;
    int v1 = int(((bl1 >> lo_sh) & 15u) | (((bh1 >> hi_sh) & 3u) << 4)) - 32;
    wv[i]     = float(v0) * sc;
    wv[i + 4] = float(v1) * sc;
  }
}

// Generic templates for all 256-value K-quant superblocks!
enum KQKind { KQ_Q2K = 10, KQ_Q3K = 11, KQ_Q4K = 12, KQ_Q5K = 13, KQ_Q6K = 14 };

template <int KIND>
__device__ __forceinline__ constexpr int kq_block_bytes() {
  if constexpr (KIND == KQ_Q2K) return 84;
  if constexpr (KIND == KQ_Q3K) return 110;
  if constexpr (KIND == KQ_Q4K) return 144;
  if constexpr (KIND == KQ_Q5K) return 176;
  return 210;  // KQ_Q6K
}

template <int KIND>
__device__ __forceinline__ void decode_kq_lane(const uint8_t* bp, int lane, float (&wv)[8]) {
  if constexpr (KIND == KQ_Q2K) decode_q2_k_lane(bp, lane, wv);
  else if constexpr (KIND == KQ_Q3K) decode_q3_k_lane(bp, lane, wv);
  else if constexpr (KIND == KQ_Q4K) decode_q4_k_lane(bp, lane, wv);
  else if constexpr (KIND == KQ_Q5K) decode_q5_k_lane(bp, lane, wv);
  else decode_q6_k_lane(bp, lane, wv);
}

template <int KIND, int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
kq_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                   const int* __restrict__ ids, float* __restrict__ y,
                   int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  constexpr int BB = kq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  const ActT* xrow = x + size_t(route / act_div) * K;

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8], xv[8];
    decode_kq_lane<KIND>(wrow + size_t(sb) * BB, lane, wv);
    load_actx8(xrow + sb * 256 + lane * 8, xv);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc = fmaf(wv[i], xv[i], acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int KIND, int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
kq_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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

  constexpr int BB = kq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8];
    decode_kq_lane<KIND>(wrow + size_t(sb) * BB, lane, wv);
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + sb * 256 + lane * 8, xv);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[g] = fmaf(wv[i], xv[i], acc[g]);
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
kq_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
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

  constexpr int BB = kq_block_bytes<KIND>();
  const int n_sb = K >> 8;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_sb) * BB);
  const size_t out_off = (size_t(le) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    float wv[8];
    decode_kq_lane<KIND>(wrow + size_t(sb) * BB, lane, wv);
    if (eff_scale != 1.f) {
#pragma unroll
      for (int i = 0; i < 8; ++i) wv[i] *= eff_scale;
    }
    const int col = sb * 256 + lane * 8;
    if constexpr (OUT_MODE == 2) {
      store_i8x8(reinterpret_cast<int8_t*>(out) + out_off + col, wv);
    } else if constexpr (OUT_MODE == 1) {
      store_fp8x8(reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col, wv);
    } else {
      store_fp16x8(reinterpret_cast<__half*>(out) + out_off + col, wv);
    }
  }
}

// ---------------- Standard 32-value blocks: Q8_0 (8), Q4_0 (2), Q5_0 (6) ----------------

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q8_0_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                     const int* __restrict__ ids, float* __restrict__ y,
                     int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 34);
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int b_off = lane >> 2;  // 0..7 (8 blocks = 256 elems/step)
  const int q4 = lane & 3;      // 0..3 (8 int8s per lane)

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 34;
      const float d = load_f16_unaligned(bp);
      const uint32_t q0 = load_u32_unaligned(bp + 2 + 8 * q4);
      const uint32_t q1 = load_u32_unaligned(bp + 6 + 8 * q4);
      float xv[8];
      load_actx8(xrow + b * 32 + 8 * q4, xv);
      float dot = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dot = fmaf(float(int8_t((q0 >> (8 * i)) & 0xffu)), xv[i], dot);
        dot = fmaf(float(int8_t((q1 >> (8 * i)) & 0xffu)), xv[i + 4], dot);
      }
      acc = fmaf(dot, d, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q8_0_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 34);
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 34;
      const float d = load_f16_unaligned(bp);
      const uint32_t q0 = load_u32_unaligned(bp + 2 + 8 * q4);
      const uint32_t q1 = load_u32_unaligned(bp + 6 + 8 * q4);
      float wv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[i]     = float(int8_t((q0 >> (8 * i)) & 0xffu)) * d;
        wv[i + 4] = float(int8_t((q1 >> (8 * i)) & 0xffu)) * d;
      }
      const int col = b * 32 + 8 * q4;
#pragma unroll
      for (int g = 0; g < BM; ++g) {
        if (g < cnt) {
          float xv[8];
          load_actx8(xptr[g] + col, xv);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[g] = fmaf(wv[i], xv[i], acc[g]);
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
q8_0_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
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
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * 34);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * 34;
      const float d = load_f16_unaligned(bp) * eff_scale;
      const uint32_t q0 = load_u32_unaligned(bp + 2 + 8 * q4);
      const uint32_t q1 = load_u32_unaligned(bp + 6 + 8 * q4);
      float wv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[i]     = float(int8_t((q0 >> (8 * i)) & 0xffu)) * d;
        wv[i + 4] = float(int8_t((q1 >> (8 * i)) & 0xffu)) * d;
      }
      const int col = b * 32 + 8 * q4;
      if constexpr (OUT_MODE == 2) store_i8x8(reinterpret_cast<int8_t*>(out) + out_off + col, wv);
      else if constexpr (OUT_MODE == 1) store_fp8x8(reinterpret_cast<__nv_fp8_e4m3*>(out) + out_off + col, wv);
      else store_fp16x8(reinterpret_cast<__half*>(out) + out_off + col, wv);
    }
  }
}

// Q4_0 (type 2, 18B/32) and Q5_0 (type 6, 22B/32) share 4-lanes-per-block structure
template <bool IS_Q5, int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q45_0_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, float* __restrict__ y,
                      int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  constexpr int BB = IS_Q5 ? 22 : 18;
  constexpr int QOFF = IS_Q5 ? 6 : 2;
  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * BB);
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * BB;
      const float d = load_f16_unaligned(bp);
      const uint32_t qh = IS_Q5 ? load_u32_unaligned(bp + 2) : 0u;
      const uint32_t qw = load_u32_unaligned(bp + QOFF + 4 * q4);
      const int k_lo = b * 32 + 4 * q4;
      float xl[4], xh[4];
      load_actx4(xrow + k_lo, xl);
      load_actx4(xrow + k_lo + 16, xh);
      float dot = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        int vlo, vhi;
        if constexpr (IS_Q5) {
          const int bit_lo = 4 * q4 + j;
          vlo = int((by & 15u) | (((qh >> bit_lo) & 1u) << 4)) - 16;
          vhi = int((by >> 4)  | (((qh >> (bit_lo + 16)) & 1u) << 4)) - 16;
        } else {
          vlo = int(by & 15u) - 8;
          vhi = int(by >> 4) - 8;
        }
        dot = fmaf(float(vlo), xl[j], dot);
        dot = fmaf(float(vhi), xh[j], dot);
      }
      acc = fmaf(dot, d, acc);
    }
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

template <bool IS_Q5, int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
q45_0_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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

  constexpr int BB = IS_Q5 ? 22 : 18;
  constexpr int QOFF = IS_Q5 ? 6 : 2;
  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * BB);
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * BB;
      const float d = load_f16_unaligned(bp);
      const uint32_t qh = IS_Q5 ? load_u32_unaligned(bp + 2) : 0u;
      const uint32_t qw = load_u32_unaligned(bp + QOFF + 4 * q4);
      float wl[4], wh[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by = (qw >> (8 * j)) & 0xffu;
        int vlo, vhi;
        if constexpr (IS_Q5) {
          const int bit_lo = 4 * q4 + j;
          vlo = int((by & 15u) | (((qh >> bit_lo) & 1u) << 4)) - 16;
          vhi = int((by >> 4)  | (((qh >> (bit_lo + 16)) & 1u) << 4)) - 16;
        } else {
          vlo = int(by & 15u) - 8;
          vhi = int(by >> 4) - 8;
        }
        wl[j] = float(vlo) * d;
        wh[j] = float(vhi) * d;
      }
      const int k_lo = b * 32 + 4 * q4;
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
  }
#pragma unroll
  for (int g = 0; g < BM; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <bool IS_Q5, int OUT_MODE>
__global__ void __launch_bounds__(256)
q45_0_decode_chunk_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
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

  constexpr int BB = IS_Q5 ? 22 : 18;
  constexpr int QOFF = IS_Q5 ? 6 : 2;
  const int n_blk = K >> 5;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * (size_t(n_blk) * BB);
  const size_t out_off = (size_t(le) * rows + r) * K;
  const int b_off = lane >> 1;  // 2 lanes per 32-val block -> 8 lo + 8 hi per lane
  const int h = lane & 1;

  for (int b0 = 0; b0 < n_blk; b0 += 16) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const uint8_t* bp = wrow + size_t(b) * BB;
      const float d = load_f16_unaligned(bp) * eff_scale;
      const uint32_t qh = IS_Q5 ? load_u32_unaligned(bp + 2) : 0u;
      const uint32_t q0 = load_u32_unaligned(bp + QOFF + 8 * h);
      const uint32_t q1 = load_u32_unaligned(bp + QOFF + 8 * h + 4);
      float vlo[8], vhi[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t by0 = (q0 >> (8 * j)) & 0xffu;
        const uint32_t by1 = (q1 >> (8 * j)) & 0xffu;
        if constexpr (IS_Q5) {
          const int bl0 = 8 * h + j;
          const int bl1 = 8 * h + j + 4;
          vlo[j]     = float(int((by0 & 15u) | (((qh >> bl0) & 1u) << 4)) - 16) * d;
          vhi[j]     = float(int((by0 >> 4)  | (((qh >> (bl0 + 16)) & 1u) << 4)) - 16) * d;
          vlo[j + 4] = float(int((by1 & 15u) | (((qh >> bl1) & 1u) << 4)) - 16) * d;
          vhi[j + 4] = float(int((by1 >> 4)  | (((qh >> (bl1 + 16)) & 1u) << 4)) - 16) * d;
        } else {
          vlo[j]     = float(int(by0 & 15u) - 8) * d;
          vhi[j]     = float(int(by0 >> 4) - 8) * d;
          vlo[j + 4] = float(int(by1 & 15u) - 8) * d;
          vhi[j + 4] = float(int(by1 >> 4) - 8) * d;
        }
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

#define EXPORT_KQ(NAME, KIND) \
extern "C" int NAME##_moe_gemv(const void* x, const void* w, const void* ids, void* y, \
                               int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  kq_moe_gemv_kernel<KIND, WARPS, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_f16(const void* x, const void* w, const void* ids, void* y, \
                                   int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  kq_moe_gemv_kernel<KIND, WARPS, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  kq_moe_gemv_grouped_kernel<KIND, WARPS, 4, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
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
  kq_moe_gemv_grouped_kernel<KIND, WARPS, 4, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  kq_moe_gemv_grouped_kernel<KIND, WARPS, 8, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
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
  kq_moe_gemv_grouped_kernel<KIND, WARPS, 8, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  kq_decode_chunk_kernel<KIND, 0><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp8_chunk(const void* w, const void* expert_offs, void* out, \
                                       int e_start, int e_count, int rows, int K, \
                                       float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 grid((rows + 7) / 8, e_count); \
  kq_decode_chunk_kernel<KIND, 1><<<grid, 256, 0, stream>>>( \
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
  kq_decode_chunk_kernel<KIND, 2><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
}

EXPORT_KQ(q2_k, KQ_Q2K)
EXPORT_KQ(q3_k, KQ_Q3K)
EXPORT_KQ(q4_k, KQ_Q4K)
EXPORT_KQ(q5_k, KQ_Q5K)
EXPORT_KQ(q6_k, KQ_Q6K)

#define EXPORT_STD(NAME, KERN_PREFIX, ...) \
extern "C" int NAME##_moe_gemv(const void* x, const void* w, const void* ids, void* y, \
                               int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  KERN_PREFIX##_moe_gemv_kernel<__VA_ARGS__ WARPS, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w), \
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_moe_gemv_f16(const void* x, const void* w, const void* ids, void* y, \
                                   int R, int act_div, int rows, int K, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  constexpr int WARPS = 4; \
  dim3 grid((rows + WARPS - 1) / WARPS, R); \
  KERN_PREFIX##_moe_gemv_kernel<__VA_ARGS__ WARPS, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  KERN_PREFIX##_moe_gemv_grouped_kernel<__VA_ARGS__ WARPS, 4, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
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
  KERN_PREFIX##_moe_gemv_grouped_kernel<__VA_ARGS__ WARPS, 4, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  KERN_PREFIX##_moe_gemv_grouped_kernel<__VA_ARGS__ WARPS, 8, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>( \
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
  KERN_PREFIX##_moe_gemv_grouped_kernel<__VA_ARGS__ WARPS, 8, __half><<<grid, WARPS * 32, 0, stream>>>( \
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
  KERN_PREFIX##_decode_chunk_kernel<__VA_ARGS__ 0><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      nullptr, out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
} \
extern "C" int NAME##_decode_fp8_chunk(const void* w, const void* expert_offs, void* out, \
                                       int e_start, int e_count, int rows, int K, \
                                       float pre_scale, void* stream_ptr) { \
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr); \
  dim3 grid((rows + 7) / 8, e_count); \
  KERN_PREFIX##_decode_chunk_kernel<__VA_ARGS__ 1><<<grid, 256, 0, stream>>>( \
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
  KERN_PREFIX##_decode_chunk_kernel<__VA_ARGS__ 2><<<grid, 256, 0, stream>>>( \
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs), \
      reinterpret_cast<const float*>(row_inv_scale), out, e_start, e_count, rows, K, pre_scale); \
  return int(cudaGetLastError()); \
}

EXPORT_STD(q8_0, q8_0)
EXPORT_STD(q4_0, q45_0, false,)
EXPORT_STD(q5_0, q45_0, true,)
