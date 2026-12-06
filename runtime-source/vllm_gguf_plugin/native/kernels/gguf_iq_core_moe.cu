// SPDX-License-Identifier: Apache-2.0
// Fast Blackwell CUDA kernels for Inkling-2-Mini IQ1_S, IQ2_S, IQ3_XXS, IQ4_NL routed experts:
//   - Decode GEMV (1 warp per output row across K, vectorized uint4 BF16 x loads, zero padding)
//   - Prefill 1-launch BF16 decode (all 128 experts or active experts) for torch._grouped_mm

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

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

__device__ __forceinline__ void load_actx8(const __nv_bfloat16* p, float (&x)[8]) {
  load_bf16x8(p, x);
}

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

__device__ __forceinline__ float load_act1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float load_act1(const __half* p) { return __half2float(*p); }

__device__ __forceinline__ void store_bf16x8(__nv_bfloat16* dst, const float (&w)[8]) {
  __nv_bfloat162 h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2bfloat162_rn(w[2 * i], w[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
}

__device__ __forceinline__ void store_fp16x8(__half* dst, const float (&w)[8]) {
  __half2 h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(w[2 * i], w[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(h);
}

__global__ void __launch_bounds__(256)
build_expert_tiles_kernel(const int* __restrict__ offs,
                          int* __restrict__ tile_row0,
                          int* __restrict__ tile_row_end,
                          int* __restrict__ tile_expert,
                          int E, int BM, int max_tiles) {
  __shared__ int sm_nt[256];
  const int tid = threadIdx.x;
  int start = 0, end = 0, nt = 0;
  if (tid < E) {
    start = tid > 0 ? offs[tid - 1] : 0;
    end = offs[tid];
    int cnt = end - start;
    nt = (cnt + BM - 1) / BM;
  }
  sm_nt[tid] = nt;
  __syncthreads();
  for (int step = 1; step < 256; step <<= 1) {
    int val = (tid >= step) ? sm_nt[tid - step] : 0;
    __syncthreads();
    sm_nt[tid] += val;
    __syncthreads();
  }
  const int total = sm_nt[E - 1];
  if (tid < E && nt > 0) {
    const int t0 = sm_nt[tid] - nt;
    for (int j = 0; j < nt; ++j) {
      int r0 = start + j * BM;
      int r1 = r0 + BM;
      if (r1 > end) r1 = end;
      tile_row0[t0 + j] = r0;
      tile_row_end[t0 + j] = r1;
      tile_expert[t0 + j] = tid;
    }
  }
  for (int t = total + tid; t < max_tiles; t += 256) {
    tile_expert[t] = -1;
  }
}

__global__ void __launch_bounds__(256)
build_expert_tiles_chunk_kernel(const int* __restrict__ offs,
                                int* __restrict__ tile_row0,
                                int* __restrict__ tile_row_end,
                                int* __restrict__ tile_expert,
                                int e_start, int e_count, int BM, int max_tiles) {
  __shared__ int sm_nt[256];
  const int tid = threadIdx.x;
  int start = 0, end = 0, nt = 0;
  if (tid < e_count) {
    const int e = e_start + tid;
    start = e > 0 ? offs[e - 1] : 0;
    end = offs[e];
    int cnt = end - start;
    nt = (cnt + BM - 1) / BM;
  }
  sm_nt[tid] = nt;
  __syncthreads();
  for (int step = 1; step < 256; step <<= 1) {
    int val = (tid >= step) ? sm_nt[tid - step] : 0;
    __syncthreads();
    sm_nt[tid] += val;
    __syncthreads();
  }
  const int total = e_count > 0 ? sm_nt[e_count - 1] : 0;
  if (tid < e_count && nt > 0) {
    const int t0 = sm_nt[tid] - nt;
    for (int j = 0; j < nt; ++j) {
      int r0 = start + j * BM;
      int r1 = r0 + BM;
      if (r1 > end) r1 = end;
      if (t0 + j < max_tiles) {
        tile_row0[t0 + j] = r0;
        tile_row_end[t0 + j] = r1;
        tile_expert[t0 + j] = tid;  // local chunk expert index [0, e_count)
      }
    }
  }
  for (int t = total + tid; t < max_tiles; t += 256) {
    tile_expert[t] = -1;
  }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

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

// ---------------- IQ1_S (type 19, 50 bytes / 256 elements) ----------------
// Grid: (ceil(rows / WARPS), R)  [decode], 1 warp = 32 lanes = 32 groups of 8 elements per 256-block
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq1_s_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, const int8_t* __restrict__ grid,
                      float* __restrict__ y, int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 50;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 50;
    const float d = load_f16_unaligned(bp);
    const uint16_t qh = load_u16_unaligned(bp + 34 + 2 * ib);
    const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
    const float delta = (qh & 0x8000u) ? -9.f : -7.f;
    const float scale = d * (2.f * float((qh >> 12) & 7) + 1.f) * 0.125f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float xv[8];
    load_actx8(xrow + sb * 256 + lane * 8, xv);
    float sub = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      sub = fmaf(float(g0 * 8) + delta, xv[j], sub);
      sub = fmaf(float(g1 * 8) + delta, xv[j + 4], sub);
    }
    acc = fmaf(sub, scale, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

__global__ void __launch_bounds__(256)
iq1_s_decode_bf16_all_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ grid,
                             const int* __restrict__ expert_offs, __nv_bfloat16* __restrict__ out,
                             int E, int rows, int K) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 50;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;

  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __nv_bfloat16* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 50;
    const float d = load_f16_unaligned(bp);
    const uint16_t qh = load_u16_unaligned(bp + 34 + 2 * ib);
    const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
    const float delta = (qh & 0x8000u) ? -9.f : -7.f;
    const float scale = d * (2.f * float((qh >> 12) & 7) + 1.f) * 0.125f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      wv[j] = (float(g0 * 8) + delta) * scale;
      wv[j + 4] = (float(g1 * 8) + delta) * scale;
    }
    store_bf16x8(orow + sb * 256 + lane * 8, wv);
  }
}

// ---------------- IQ2_S (type 22, 82 bytes / 256 elements) ----------------
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq2_s_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                      const int* __restrict__ ids, const uint8_t* __restrict__ grid,
                      float* __restrict__ y, int R, int act_div, int rows, int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= rows || route >= R) return;
  const int e = __ldg(ids + route);
  if (e < 0) return;

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 82;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 82;
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
    const uint8_t signs = bp[34 + lane];
    const uint8_t scb = bp[74 + ib];
    const float scale = d * (float((scb >> (4 * (il >> 1))) & 0x0f) + 0.5f) * 0.25f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float xv[8];
    load_actx8(xrow + sb * 256 + lane * 8, xv);
    float sub = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      sub = fmaf(m0, xv[j], sub);
      sub = fmaf(m1, xv[j + 4], sub);
    }
    acc = fmaf(sub, scale, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

__global__ void __launch_bounds__(256)
iq2_s_decode_bf16_all_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ grid,
                             const int* __restrict__ expert_offs, __nv_bfloat16* __restrict__ out,
                             int E, int rows, int K) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 82;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;

  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __nv_bfloat16* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 82;
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
    const uint8_t signs = bp[34 + lane];
    const uint8_t scb = bp[74 + ib];
    const float scale = d * (float((scb >> (4 * (il >> 1))) & 0x0f) + 0.5f) * 0.25f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0 * scale;
      wv[j + 4] = m1 * scale;
    }
    store_bf16x8(orow + sb * 256 + lane * 8, wv);
  }
}

// ---------------- IQ3_XXS (type 18, 98 bytes / 256 elements) ----------------
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq3_xxs_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 98;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc = 0.f;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 98;
    const float d = load_f16_unaligned(bp);
    const uint32_t aux = load_u32_unaligned(bp + 66 + 4 * ib);
    const uint8_t signs = __ldg(ksigns + ((aux >> (7 * il)) & 127));
    const float scale = d * (float(aux >> 28) + 0.5f) * 0.5f;
    const int idx1 = int(bp[2 + 2 * lane]);
    const int idx2 = int(bp[2 + 2 * lane + 1]);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
    float xv[8];
    load_actx8(xrow + sb * 256 + lane * 8, xv);
    float sub = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      sub = fmaf(m0, xv[j], sub);
      sub = fmaf(m1, xv[j + 4], sub);
    }
    acc = fmaf(sub, scale, acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

__global__ void __launch_bounds__(256)
iq3_xxs_decode_bf16_all_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ grid,
                               const uint8_t* __restrict__ ksigns, const int* __restrict__ expert_offs,
                               __nv_bfloat16* __restrict__ out, int E, int rows, int K) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 98;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;

  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __nv_bfloat16* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 98;
    const float d = load_f16_unaligned(bp);
    const uint32_t aux = load_u32_unaligned(bp + 66 + 4 * ib);
    const uint8_t signs = __ldg(ksigns + ((aux >> (7 * il)) & 127));
    const float scale = d * (float(aux >> 28) + 0.5f) * 0.5f;
    const int idx1 = int(bp[2 + 2 * lane]);
    const int idx2 = int(bp[2 + 2 * lane + 1]);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0 * scale;
      wv[j + 4] = m1 * scale;
    }
    store_bf16x8(orow + sb * 256 + lane * 8, wv);
  }
}

// ---------------- IQ4_NL (type 20, 18 bytes / 32 elements) ----------------
// 1 warp processes 2 blocks of 32 elements at a time (16 lanes per block, 2 elements per lane)
template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq4_nl_moe_gemv_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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
  const size_t row_bytes = size_t(n_blk) * 18;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const ActT* xrow = x + size_t(route / act_div) * K;
  const int half = lane >> 4;
  const int j = lane & 15;

  float acc = 0.f;
  for (int b = half; b < n_blk; b += 2) {
    const uint8_t* bp = wrow + b * 18;
    const float d = load_f16_unaligned(bp);
    const uint8_t q = bp[2 + j];
    const float w0 = float(c_iq4nl_vals[q & 15]);
    const float w1 = float(c_iq4nl_vals[q >> 4]);
    const float x0 = load_act1(xrow + b * 32 + j);
    const float x1 = load_act1(xrow + b * 32 + j + 16);
    acc = fmaf(d, fmaf(w0, x0, w1 * x1), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) y[size_t(route) * rows + r] = acc;
}

__global__ void __launch_bounds__(256)
iq4_nl_decode_bf16_all_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                              __nv_bfloat16* __restrict__ out, int E, int rows, int K) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_blk = K >> 5;
  const size_t row_bytes = size_t(n_blk) * 18;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = lane >> 4;
  const int j = lane & 15;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;

  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __nv_bfloat16* orow = out + (size_t(e) * rows + r) * K;
  for (int b = half; b < n_blk; b += 2) {
    const uint8_t* bp = wrow + b * 18;
    const float d = load_f16_unaligned(bp);
    const uint8_t q = bp[2 + j];
    orow[b * 32 + j] = __float2bfloat16_rn(float(c_iq4nl_vals[q & 15]) * d);
    orow[b * 32 + j + 16] = __float2bfloat16_rn(float(c_iq4nl_vals[q >> 4]) * d);
  }
}

__global__ void __launch_bounds__(256)
iq1_s_decode_fp16_all_kernel(const uint8_t* __restrict__ w, const int8_t* __restrict__ grid,
                             const int* __restrict__ expert_offs, __half* __restrict__ out,
                             int E, int rows, int K, float pre_scale) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 50;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __half* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 50;
    const float d = load_f16_unaligned(bp);
    const uint16_t qh = load_u16_unaligned(bp + 34 + 2 * ib);
    const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
    const float delta = (qh & 0x8000u) ? -9.f : -7.f;
    const float scale = d * (2.f * float((qh >> 12) & 7) + 1.f) * 0.125f * pre_scale;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      wv[j] = (float(g0 * 8) + delta) * scale;
      wv[j + 4] = (float(g1 * 8) + delta) * scale;
    }
    store_fp16x8(orow + sb * 256 + lane * 8, wv);
  }
}

__global__ void __launch_bounds__(256)
iq2_s_decode_fp16_all_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ grid,
                             const int* __restrict__ expert_offs, __half* __restrict__ out,
                             int E, int rows, int K, float pre_scale) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 82;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __half* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 82;
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
    const uint8_t signs = bp[34 + lane];
    const uint8_t scb = bp[74 + ib];
    const float scale = d * (float((scb >> (4 * (il >> 1))) & 0x0f) + 0.5f) * 0.25f * pre_scale;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0 * scale;
      wv[j + 4] = m1 * scale;
    }
    store_fp16x8(orow + sb * 256 + lane * 8, wv);
  }
}

__global__ void __launch_bounds__(256)
iq3_xxs_decode_fp16_all_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ grid,
                               const uint8_t* __restrict__ ksigns, const int* __restrict__ expert_offs,
                               __half* __restrict__ out, int E, int rows, int K, float pre_scale) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 98;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int ib = lane >> 2;
  const int il = lane & 3;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __half* orow = out + (size_t(e) * rows + r) * K;
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 98;
    const float d = load_f16_unaligned(bp);
    const uint32_t aux = load_u32_unaligned(bp + 66 + 4 * ib);
    const uint8_t signs = __ldg(ksigns + ((aux >> (7 * il)) & 127));
    const float scale = d * (float(aux >> 28) + 0.5f) * 0.5f * pre_scale;
    const int idx1 = int(bp[2 + 2 * lane]);
    const int idx2 = int(bp[2 + 2 * lane + 1]);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0 * scale;
      wv[j + 4] = m1 * scale;
    }
    store_fp16x8(orow + sb * 256 + lane * 8, wv);
  }
}

__global__ void __launch_bounds__(256)
iq4_nl_decode_fp16_all_kernel(const uint8_t* __restrict__ w, const int* __restrict__ expert_offs,
                              __half* __restrict__ out, int E, int rows, int K, float pre_scale) {
  const int e = blockIdx.y;
  if (expert_offs) {
    int prev = e > 0 ? expert_offs[e - 1] : 0;
    if (expert_offs[e] == prev) return;
  }
  const int n_blk = K >> 5;
  const size_t row_bytes = size_t(n_blk) * 18;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int half = lane >> 4;
  const int j = lane & 15;
  const int r = blockIdx.x * 8 + warp;
  if (r >= rows) return;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  __half* orow = out + (size_t(e) * rows + r) * K;
  for (int b = half; b < n_blk; b += 2) {
    const uint8_t* bp = wrow + b * 18;
    const float d = load_f16_unaligned(bp) * pre_scale;
    const uint8_t q = bp[2 + j];
    orow[b * 32 + j] = __float2half_rn(float(c_iq4nl_vals[q & 15]) * d);
    orow[b * 32 + j + 16] = __float2half_rn(float(c_iq4nl_vals[q >> 4]) * d);
  }
}

}  // namespace

extern "C" int build_expert_tiles(const void* offs, void* tile_row0, void* tile_row_end,
                                  void* tile_expert, int E, int BM, int max_tiles, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (E < 1 || E > 256) return int(cudaErrorInvalidValue);
  build_expert_tiles_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int*>(offs), reinterpret_cast<int*>(tile_row0),
      reinterpret_cast<int*>(tile_row_end), reinterpret_cast<int*>(tile_expert),
      E, BM, max_tiles);
  return int(cudaGetLastError());
}

extern "C" int build_expert_tiles_chunk(const void* offs, void* tile_row0, void* tile_row_end,
                                        void* tile_expert, int e_start, int e_count, int BM,
                                        int max_tiles, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (e_count < 1 || e_count > 256) return int(cudaErrorInvalidValue);
  build_expert_tiles_chunk_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int*>(offs), reinterpret_cast<int*>(tile_row0),
      reinterpret_cast<int*>(tile_row_end), reinterpret_cast<int*>(tile_expert),
      e_start, e_count, BM, max_tiles);
  return int(cudaGetLastError());
}

extern "C" int iq1_s_decode_fp16_all(const void* w, const void* grid, const void* expert_offs,
                                     void* out, int E, int rows, int K, float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq1_s_decode_fp16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int8_t*>(grid),
      reinterpret_cast<const int*>(expert_offs), reinterpret_cast<__half*>(out), E, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_decode_fp16_all(const void* w, const void* grid, const void* expert_offs,
                                     void* out, int E, int rows, int K, float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq2_s_decode_fp16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const int*>(expert_offs), reinterpret_cast<__half*>(out), E, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_decode_fp16_all(const void* w, const void* grid, const void* ksigns,
                                       const void* expert_offs, void* out, int E, int rows, int K,
                                       float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq3_xxs_decode_fp16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<__half*>(out), E, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_decode_fp16_all(const void* w, const void* expert_offs,
                                      void* out, int E, int rows, int K, float pre_scale, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq4_nl_decode_fp16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<__half*>(out), E, rows, K, pre_scale);
  return int(cudaGetLastError());
}

extern "C" int iq1_s_moe_gemv(const void* x, const void* w, const void* ids, const void* grid,
                              void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq1_s_moe_gemv_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const int8_t*>(grid),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq1_s_moe_gemv_f16(const void* x, const void* w, const void* ids, const void* grid,
                                  void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq1_s_moe_gemv_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const int8_t*>(grid),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq1_s_decode_bf16_all(const void* w, const void* grid, const void* expert_offs,
                                     void* out, int E, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq1_s_decode_bf16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int8_t*>(grid),
      reinterpret_cast<const int*>(expert_offs), reinterpret_cast<__nv_bfloat16*>(out), E, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_moe_gemv(const void* x, const void* w, const void* ids, const void* grid,
                              void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq2_s_moe_gemv_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_moe_gemv_f16(const void* x, const void* w, const void* ids, const void* grid,
                                  void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq2_s_moe_gemv_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_decode_bf16_all(const void* w, const void* grid, const void* expert_offs,
                                     void* out, int E, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq2_s_decode_bf16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const int*>(expert_offs), reinterpret_cast<__nv_bfloat16*>(out), E, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_moe_gemv(const void* x, const void* w, const void* ids, const void* grid,
                                const void* ksigns, void* y, int R, int act_div, int rows, int K,
                                void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq3_xxs_moe_gemv_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_moe_gemv_f16(const void* x, const void* w, const void* ids, const void* grid,
                                    const void* ksigns, void* y, int R, int act_div, int rows, int K,
                                    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq3_xxs_moe_gemv_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_decode_bf16_all(const void* w, const void* grid, const void* ksigns,
                                       const void* expert_offs, void* out, int E, int rows, int K,
                                       void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq3_xxs_decode_bf16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const uint8_t*>(grid),
      reinterpret_cast<const uint8_t*>(ksigns), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<__nv_bfloat16*>(out), E, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv(const void* x, const void* w, const void* ids,
                               void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq4_nl_moe_gemv_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv_f16(const void* x, const void* w, const void* ids,
                                   void* y, int R, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, R);
  iq4_nl_moe_gemv_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(ids), reinterpret_cast<float*>(y), R, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_decode_bf16_all(const void* w, const void* expert_offs,
                                      void* out, int E, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  dim3 grid_dim((rows + 7) / 8, E);
  iq4_nl_decode_bf16_all_kernel<<<grid_dim, 256, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(w), reinterpret_cast<const int*>(expert_offs),
      reinterpret_cast<__nv_bfloat16*>(out), E, rows, K);
  return int(cudaGetLastError());
}

// ====================================================================================================
// Expert-grouped IQ1_S / IQ2_S / IQ3_XXS / IQ4_NL verify GEMV (bm=4, bit-exact)
// ====================================================================================================
namespace {

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq1_s_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                              const int* __restrict__ perm, const int* __restrict__ tile_row0,
                              const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                              const int8_t* __restrict__ grid, float* __restrict__ y,
                              int max_tiles, int act_div, int rows, int K) {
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
  int ridx[4];
  const ActT* xptr[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 50;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 50;
    const float d = load_f16_unaligned(bp);
    const uint16_t qh = load_u16_unaligned(bp + 34 + 2 * ib);
    const int idx = int(bp[2 + lane]) | (((int(qh) >> (3 * il)) & 7) << 8);
    const float delta = (qh & 0x8000u) ? -9.f : -7.f;
    const float scale = d * (2.f * float((qh >> 12) & 7) + 1.f) * 0.125f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int g0 = int(int8_t((gv.x >> (8 * j)) & 0xffu));
      int g1 = int(int8_t((gv.y >> (8 * j)) & 0xffu));
      wv[j] = float(g0 * 8) + delta;
      wv[j + 4] = float(g1 * 8) + delta;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + sb * 256 + lane * 8, xv);
        float sub = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sub = fmaf(wv[j], xv[j], sub);
          sub = fmaf(wv[j + 4], xv[j + 4], sub);
        }
        acc[g] = fmaf(sub, scale, acc[g]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq2_s_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
                              const int* __restrict__ perm, const int* __restrict__ tile_row0,
                              const int* __restrict__ tile_row_end, const int* __restrict__ tile_expert,
                              const uint8_t* __restrict__ grid, float* __restrict__ y,
                              int max_tiles, int act_div, int rows, int K) {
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
  int ridx[4];
  const ActT* xptr[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 82;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 82;
    const float d = load_f16_unaligned(bp);
    const int qh = int(bp[66 + ib]);
    const int idx = int(bp[2 + lane]) | (((qh >> (2 * il)) & 3) << 8);
    const uint8_t signs = bp[34 + lane];
    const uint8_t scb = bp[74 + ib];
    const float scale = d * (float((scb >> (4 * (il >> 1))) & 0x0f) + 0.5f) * 0.25f;
    const uint2 gv = *reinterpret_cast<const uint2*>(grid + idx * 8);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((gv.x >> (8 * j)) & 0xffu);
      float m1 = float((gv.y >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + sb * 256 + lane * 8, xv);
        float sub = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sub = fmaf(wv[j], xv[j], sub);
          sub = fmaf(wv[j + 4], xv[j + 4], sub);
        }
        acc[g] = fmaf(sub, scale, acc[g]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int WARPS, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq3_xxs_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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
  int ridx[4];
  const ActT* xptr[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      ridx[g] = __ldg(perm + row0 + g);
      xptr[g] = x + size_t(ridx[g] / act_div) * K;
    } else {
      ridx[g] = 0;
      xptr[g] = x;
    }
  }

  const int n_sb = K >> 8;
  const size_t row_bytes = size_t(n_sb) * 98;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const int ib = lane >> 2;
  const int il = lane & 3;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int sb = 0; sb < n_sb; ++sb) {
    const uint8_t* bp = wrow + sb * 98;
    const float d = load_f16_unaligned(bp);
    const uint32_t aux = load_u32_unaligned(bp + 66 + 4 * ib);
    const uint8_t signs = __ldg(ksigns + ((aux >> (7 * il)) & 127));
    const float scale = d * (float(aux >> 28) + 0.5f) * 0.5f;
    const int idx1 = int(bp[2 + 2 * lane]);
    const int idx2 = int(bp[2 + 2 * lane + 1]);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(grid + idx1 * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(grid + idx2 * 4);
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = float((g1 >> (8 * j)) & 0xffu);
      float m1 = float((g2 >> (8 * j)) & 0xffu);
      if (signs & (1u << j)) m0 = -m0;
      if (signs & (1u << (j + 4))) m1 = -m1;
      wv[j] = m0;
      wv[j + 4] = m1;
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (g < cnt) {
        float xv[8];
        load_actx8(xptr[g] + sb * 256 + lane * 8, xv);
        float sub = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          sub = fmaf(wv[j], xv[j], sub);
          sub = fmaf(wv[j + 4], xv[j + 4], sub);
        }
        acc[g] = fmaf(sub, scale, acc[g]);
      }
    }
  }
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    if (g < cnt) {
      float tot = warp_reduce_sum(acc[g]);
      if (lane == 0) y[size_t(ridx[g]) * rows + r] = tot;
    }
  }
}

template <int WARPS, int BM, typename ActT = __nv_bfloat16>
__global__ void __launch_bounds__(WARPS * 32)
iq4_nl_moe_gemv_grouped_kernel(const ActT* __restrict__ x, const uint8_t* __restrict__ w,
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
  const size_t row_bytes = size_t(n_blk) * 18;
  const uint8_t* wrow = w + (size_t(e) * rows + r) * row_bytes;
  const int half = lane >> 4;
  const int j = lane & 15;

  float acc[BM];
#pragma unroll
  for (int g = 0; g < BM; ++g) acc[g] = 0.f;
  for (int b = half; b < n_blk; b += 2) {
    const uint8_t* bp = wrow + b * 18;
    const float d = load_f16_unaligned(bp);
    const uint8_t q = bp[2 + j];
    const float w0 = float(c_iq4nl_vals[q & 15]);
    const float w1 = float(c_iq4nl_vals[q >> 4]);
#pragma unroll
    for (int g = 0; g < BM; ++g) {
      if (g < cnt) {
        const float x0 = load_act1(xptr[g] + b * 32 + j);
        const float x1 = load_act1(xptr[g] + b * 32 + j + 16);
        acc[g] = fmaf(d, fmaf(w0, x0, w1 * x1), acc[g]);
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

}  // namespace

extern "C" int iq1_s_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                      const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                      const void* grid, void* y, int max_tiles, int act_div, int rows, int K,
                                      void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq1_s_moe_gemv_grouped_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const int8_t*>(grid), reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq1_s_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                          const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                          const void* grid, void* y, int max_tiles, int act_div, int rows, int K,
                                          void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq1_s_moe_gemv_grouped_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const int8_t*>(grid), reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                      const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                      const void* grid, void* y, int max_tiles, int act_div, int rows, int K,
                                      void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq2_s_moe_gemv_grouped_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq2_s_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                          const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                          const void* grid, void* y, int max_tiles, int act_div, int rows, int K,
                                          void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq2_s_moe_gemv_grouped_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                        const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                        const void* grid, const void* ksigns, void* y,
                                        int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq3_xxs_moe_gemv_grouped_kernel<WARPS, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq3_xxs_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                            const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                            const void* grid, const void* ksigns, void* y,
                                            int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq3_xxs_moe_gemv_grouped_kernel<WARPS, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<const uint8_t*>(grid), reinterpret_cast<const uint8_t*>(ksigns),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv_grouped(const void* x, const void* w, const void* perm,
                                       const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                       void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_nl_moe_gemv_grouped_kernel<WARPS, 4, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv_grouped_f16(const void* x, const void* w, const void* perm,
                                           const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                           void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_nl_moe_gemv_grouped_kernel<WARPS, 4, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv_grouped_bm8(const void* x, const void* w, const void* perm,
                                           const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                           void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_nl_moe_gemv_grouped_kernel<WARPS, 8, __nv_bfloat16><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

extern "C" int iq4_nl_moe_gemv_grouped_bm8_f16(const void* x, const void* w, const void* perm,
                                               const void* tile_row0, const void* tile_row_end, const void* tile_expert,
                                               void* y, int max_tiles, int act_div, int rows, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid_dim((rows + WARPS - 1) / WARPS, max_tiles);
  iq4_nl_moe_gemv_grouped_kernel<WARPS, 8, __half><<<grid_dim, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x), reinterpret_cast<const uint8_t*>(w),
      reinterpret_cast<const int*>(perm), reinterpret_cast<const int*>(tile_row0),
      reinterpret_cast<const int*>(tile_row_end), reinterpret_cast<const int*>(tile_expert),
      reinterpret_cast<float*>(y), max_tiles, act_div, rows, K);
  return int(cudaGetLastError());
}

namespace {

__global__ void __launch_bounds__(256)
sort_and_build_tiles_small_kernel(const int* __restrict__ ids, const int* __restrict__ slot_lut,
                                  int* __restrict__ perm,
                                  int* __restrict__ tile_row0, int* __restrict__ tile_row_end,
                                  int* __restrict__ tile_expert,
                                  int R, int E, int BM, int max_tiles) {
  __shared__ int sm_cnt[256];
  __shared__ int sm_off[256];
  __shared__ int sm_nt[256];
  const int tid = threadIdx.x;
  sm_cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < R; i += 256) {
    int e = ids[i];
    if (slot_lut != nullptr) e = (e >= 0) ? __ldg(slot_lut + e) : -1;
    if (e >= 0 && e < E) atomicAdd(&sm_cnt[e], 1);
  }
  __syncthreads();
  int c = (tid < E) ? sm_cnt[tid] : 0;
  int nt = (c + BM - 1) / BM;
  sm_off[tid] = c;
  sm_nt[tid] = nt;
  __syncthreads();
  for (int step = 1; step < 256; step <<= 1) {
    int vo = (tid >= step) ? sm_off[tid - step] : 0;
    int vn = (tid >= step) ? sm_nt[tid - step] : 0;
    __syncthreads();
    sm_off[tid] += vo;
    sm_nt[tid] += vn;
    __syncthreads();
  }
  int start = (tid > 0 && tid < E) ? sm_off[tid - 1] : 0;
  int end = (tid < E) ? sm_off[tid] : 0;
  if (tid < E) sm_cnt[tid] = start;
  __syncthreads();
  for (int i = tid; i < R; i += 256) {
    int e = ids[i];
    if (slot_lut != nullptr) e = (e >= 0) ? __ldg(slot_lut + e) : -1;
    if (e >= 0 && e < E) {
      int pos = atomicAdd(&sm_cnt[e], 1);
      perm[pos] = i;
    }
  }
  const int total = sm_nt[E - 1];
  if (tid < E && nt > 0) {
    const int t0 = sm_nt[tid] - nt;
    for (int j = 0; j < nt; ++j) {
      int r0 = start + j * BM;
      int r1 = r0 + BM;
      if (r1 > end) r1 = end;
      tile_row0[t0 + j] = r0;
      tile_row_end[t0 + j] = r1;
      tile_expert[t0 + j] = tid;
    }
  }
  for (int t = total + tid; t < max_tiles; t += 256) {
    tile_expert[t] = -1;
  }
}

}  // namespace

extern "C" int sort_and_build_tiles_small(const void* ids, void* perm,
                                          void* tile_row0, void* tile_row_end, void* tile_expert,
                                          int R, int E, int BM, int max_tiles, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (E < 1 || E > 256 || R < 1 || BM < 1) return int(cudaErrorInvalidValue);
  sort_and_build_tiles_small_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int*>(ids), nullptr, reinterpret_cast<int*>(perm),
      reinterpret_cast<int*>(tile_row0), reinterpret_cast<int*>(tile_row_end),
      reinterpret_cast<int*>(tile_expert), R, E, BM, max_tiles);
  return int(cudaGetLastError());
}

extern "C" int sort_and_build_tiles_small_lut(const void* ids, const void* slot_lut, void* perm,
                                              void* tile_row0, void* tile_row_end, void* tile_expert,
                                              int R, int E, int BM, int max_tiles, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (E < 1 || E > 256 || R < 1 || BM < 1) return int(cudaErrorInvalidValue);
  sort_and_build_tiles_small_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const int*>(ids), reinterpret_cast<const int*>(slot_lut),
      reinterpret_cast<int*>(perm), reinterpret_cast<int*>(tile_row0),
      reinterpret_cast<int*>(tile_row_end), reinterpret_cast<int*>(tile_expert),
      R, E, BM, max_tiles);
  return int(cudaGetLastError());
}
