// SPDX-License-Identifier: Apache-2.0
// Fused CUDA kernels for Inkling glue ops and skinny BF16 GEMVs:
//   1. skinny_bf16_gemv: [M, K] bf16 @ [N, K]^T bf16 -> [M, N] bf16 (M<=16, N<=64, K%8==0)
//      Fast warp-parallel GEMV for small-N projections (sink_proj, k/v_conv_proj).
//   2. ctrl_down_fused / ctrl_out_fused (single & qkv-3x): BF16 or FP32 controller weights.
//   3. mix_fused_cuda: single-launch depth mix.
//   4. rms_pair_cuda + router_gemv_sigmoid + router_topk8_128: fused MoE router.
//   5. gate_attn_cuda: fused att * sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

bool use_pdl() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("ITQ_PDL");
    int on = !(env != nullptr && env[0] == '0');
    if (on) {
      int device = 0, major = 0;
      cudaGetDevice(&device);
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      on = major >= 9;
    }
    cached = on;
  }
  return cached == 1;
}

template <typename... KArgs, typename... Args>
int launch_k(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  if (!use_pdl()) {
    kern<<<grid, block, smem, stream>>>(args...);
    return int(cudaGetLastError());
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kern, args...));
}

template <typename... KArgs, typename... Args>
int launch_plain(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  kern<<<grid, block, smem, stream>>>(args...);
  return int(cudaGetLastError());
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ void load8_bf16(const __nv_bfloat16* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load8_f16(const __half* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

template <typename T>
__device__ __forceinline__ void load8_16(const T* p, float (&v)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    load8_bf16(p, v);
  } else {
    load8_f16(p, v);
  }
}

template <typename T>
__device__ __forceinline__ float scalar16_to_f32(T x) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(x);
  } else {
    return x;
  }
}

template <typename T>
__device__ __forceinline__ T f32_to_16(float x) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __float2bfloat16_rn(x);
  } else {
    return __float2half_rn(x);
  }
}

template <typename T>
__device__ __forceinline__ void load4_16_scaled(const T* p, float scale, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    v[0] = f0.x * scale; v[1] = f0.y * scale; v[2] = f1.x * scale; v[3] = f1.y * scale;
  } else {
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    v[0] = f0.x * scale; v[1] = f0.y * scale; v[2] = f1.x * scale; v[3] = f1.y * scale;
  }
}

template <typename T>
__device__ __forceinline__ void load4_16(const T* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(h[0]);
    const float2 f1 = __bfloat1622float2(h[1]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
  } else {
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    const float2 f0 = __half22float2(h[0]);
    const float2 f1 = __half22float2(h[1]);
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
  }
}

template <typename T>
__device__ __forceinline__ void store4_16(T* p, const float (&v)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 o[2];
    o[0] = __floats2bfloat162_rn(v[0], v[1]);
    o[1] = __floats2bfloat162_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(o);
  } else {
    __half2 o[2];
    o[0] = __floats2half2_rn(v[0], v[1]);
    o[1] = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(o);
  }
}

template <typename T>
__device__ __forceinline__ void store8_16(T* p, const float (&v)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    __nv_bfloat162 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(o);
  } else {
    __half2 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    *reinterpret_cast<uint4*>(p) = *reinterpret_cast<const uint4*>(o);
  }
}

__device__ __forceinline__ void load8_f32(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// ============================================================================
// 1. Skinny BF16/FP16 GEMV: y [M, N] = x [M, K] @ w [N, K]^T
//    Optimized for K=2304 (288 threads = 9 warps, 1 uint4=8 elems/thread -> 0 loops!)
//    Grid: (N,) — reads weight row ONCE across all M <= 16 tokens!
// ============================================================================
template <typename T16, int MAX_M>
__global__ void __launch_bounds__(288)
skinny_bf16_gemv_2304_kernel(const T16* __restrict__ x, const T16* __restrict__ w,
                             T16* __restrict__ y, int M, int N, int x_stride) {
  __shared__ float sm[9][MAX_M];
  const int n = blockIdx.x;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;    // 0..8
  const int lane = tid & 31;
  const int k0 = tid * 8;

  // Load weight row once (128-bit coalesced!)
  float wv[8];
  load8_16(w + size_t(n) * 2304 + k0, wv);

  pdl_wait();

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float xv[8];
      load8_16(x + size_t(m) * x_stride + k0, xv);
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(xv[i], wv[i], s);
      acc[m] = warp_sum(s);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) sm[warp][m] = acc[m];
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww][lane];
    y[size_t(lane) * N + n] = f32_to_16<T16>(tot);
  }
  pdl_trigger();
}

// ============================================================================
// 2. Fused Loop Controllers (D=2304, rank=64; reads weights ONCE across all T<=32 tokens!)
//    ctrl_down_fused_kernel: Grid (64, N_CTRL) -> 192 CTAs for QKV, reads down ONCE!
//    ctrl_out_fused_kernel : Grid (72, N_CTRL) -> 216 CTAs for QKV, reads gain/forget ONCE!
// ============================================================================
template <typename WType, int N_CTRL, int MAX_T>
__global__ void __launch_bounds__(288)
ctrl_down_fused_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                       const float* __restrict__ msg,
                       const WType* __restrict__ down0, const WType* __restrict__ down1, const WType* __restrict__ down2,
                       float* __restrict__ g_out,
                       int T, int cur0_st, int cur1_st, int cur2_st, int msg_st, int msg_slot_off, float eps) {
  __shared__ float sm_c[9][MAX_T], sm_m[9][MAX_T], sm_sc[9][MAX_T], sm_sm[9][MAX_T];
  const int r = blockIdx.x;    // 0..63
  const int j = blockIdx.y;    // 0 .. N_CTRL - 1
  const int tid = threadIdx.x; // 0..287
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  const WType* down = (j == 0) ? down0 : (j == 1 ? down1 : down2);
  float wc[8], wm[8];
  if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
    load8_bf16(down + size_t(r) * 4608 + d0, wc);
    load8_bf16(down + size_t(r) * 4608 + 2304 + d0, wm);
  } else {
    load8_f32(down + size_t(r) * 4608 + d0, wc);
    load8_f32(down + size_t(r) * 4608 + 2304 + d0, wm);
  }

  pdl_wait();

  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);

  if constexpr (MAX_T <= 8) {
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
      if (t < T) {
        float cv[8], mv[8];
        load8_f32(cur_base + size_t(t) * cur_st + d0, cv);
        load8_f32(msg + size_t(t) * msg_st + size_t(msg_slot_off + j) * 2304 + d0, mv);
        float dc = 0.f, dm = 0.f, sc = 0.f, smv = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          dc = fmaf(wc[i], cv[i], dc);
          dm = fmaf(wm[i], mv[i], dm);
          sc = fmaf(cv[i], cv[i], sc);
          smv = fmaf(mv[i], mv[i], smv);
        }
        dc = warp_sum(dc);
        dm = warp_sum(dm);
        sc = warp_sum(sc);
        smv = warp_sum(smv);
        if (lane == 0) {
          sm_c[warp][t] = dc;
          sm_m[warp][t] = dm;
          sm_sc[warp][t] = sc;
          sm_sm[warp][t] = smv;
        }
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      float cv[8], mv[8];
      load8_f32(cur_base + size_t(t) * cur_st + d0, cv);
      load8_f32(msg + size_t(t) * msg_st + size_t(msg_slot_off + j) * 2304 + d0, mv);
      float dc = 0.f, dm = 0.f, sc = 0.f, smv = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        dc = fmaf(wc[i], cv[i], dc);
        dm = fmaf(wm[i], mv[i], dm);
        sc = fmaf(cv[i], cv[i], sc);
        smv = fmaf(mv[i], mv[i], smv);
      }
      dc = warp_sum(dc);
      dm = warp_sum(dm);
      sc = warp_sum(sc);
      smv = warp_sum(smv);
      if (lane == 0) {
        sm_c[warp][t] = dc;
        sm_m[warp][t] = dm;
        sm_sc[warp][t] = sc;
        sm_sm[warp][t] = smv;
      }
    }
  }
  __syncthreads();
  if (warp == 0 && lane < T) {
    float tc = 0.f, tm = 0.f, tsc = 0.f, tsm = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) {
      tc += sm_c[ww][lane];
      tm += sm_m[ww][lane];
      tsc += sm_sc[ww][lane];
      tsm += sm_sm[ww][lane];
    }
    const float inv_c = rsqrtf(tsc * (1.0f / 2304.0f) + eps);
    const float inv_m = rsqrtf(tsm * (1.0f / 2304.0f) + eps);
    g_out[(size_t(j) * T + lane) * 64 + r] = tc * inv_c + tm * inv_m;
  }
  pdl_trigger();
}

template <typename WType, int N_CTRL, int MAX_T>
__global__ void __launch_bounds__(128)
ctrl_out_fused_kernel(const float* __restrict__ cur0, const float* __restrict__ cur1, const float* __restrict__ cur2,
                      const float* __restrict__ msg, const float* __restrict__ g_in,
                      const WType* __restrict__ gain0, const WType* __restrict__ gain1, const WType* __restrict__ gain2,
                      const WType* __restrict__ forg0, const WType* __restrict__ forg1, const WType* __restrict__ forg2,
                      float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2,
                      int T, int cur0_st, int cur1_st, int cur2_st, int msg_st, int msg_slot_off) {
  __shared__ float sg[MAX_T][65];
  const int blk = blockIdx.x;  // 0..71 (32 rows per CTA)
  const int j = blockIdx.y;    // 0 .. N_CTRL - 1
  const int tid = threadIdx.x; // 0..127
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;

  pdl_wait();

  for (int idx = tid; idx < T * 64; idx += 128) {
    const int t = idx >> 6;
    const int k = idx & 63;
    sg[t][k] = g_in[(size_t(j) * T + t) * 64 + k];
  }
  __syncthreads();

  const WType* gain = (j == 0) ? gain0 : (j == 1 ? gain1 : gain2);
  const WType* forg = (j == 0) ? forg0 : (j == 1 ? forg1 : forg2);
  const float* cur_base = (j == 0) ? cur0 : (j == 1 ? cur1 : cur2);
  const int cur_st = (j == 0) ? cur0_st : (j == 1 ? cur1_st : cur2_st);
  float* out_base = (j == 0) ? out0 : (j == 1 ? out1 : out2);

  float g0[MAX_T <= 8 ? MAX_T : 1], g1[MAX_T <= 8 ? MAX_T : 1];
  if constexpr (MAX_T <= 8) {
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
      if (t < T) {
        g0[t] = sg[t][lane * 2];
        g1[t] = sg[t][lane * 2 + 1];
      }
    }
  }

  const int row_base = blk * 32 + warp * 8;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int d = row_base + r;
    float ga0, ga1, fo0, fo1;
    if constexpr (std::is_same_v<WType, __nv_bfloat16>) {
      const __nv_bfloat162 vg = *reinterpret_cast<const __nv_bfloat162*>(gain + size_t(d) * 64 + lane * 2);
      const __nv_bfloat162 vf = *reinterpret_cast<const __nv_bfloat162*>(forg + size_t(d) * 64 + lane * 2);
      const float2 fg = __bfloat1622float2(vg);
      const float2 ff = __bfloat1622float2(vf);
      ga0 = fg.x; ga1 = fg.y;
      fo0 = ff.x; fo1 = ff.y;
    } else {
      const float2 fg = *reinterpret_cast<const float2*>(gain + size_t(d) * 64 + lane * 2);
      const float2 ff = *reinterpret_cast<const float2*>(forg + size_t(d) * 64 + lane * 2);
      ga0 = fg.x; ga1 = fg.y;
      fo0 = ff.x; fo1 = ff.y;
    }
    float my_sg = 0.f, my_sf = 0.f;
    if constexpr (MAX_T <= 8) {
#pragma unroll
      for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
          const float sg_dot = warp_sum(fmaf(ga0, g0[t], ga1 * g1[t]));
          const float sf_dot = warp_sum(fmaf(fo0, g0[t], fo1 * g1[t]));
          if (lane == t) {
            my_sg = sg_dot;
            my_sf = sf_dot;
          }
        }
      }
    } else {
      for (int t = 0; t < T; ++t) {
        const float gt0 = sg[t][lane * 2];
        const float gt1 = sg[t][lane * 2 + 1];
        const float sg_dot = warp_sum(fmaf(ga0, gt0, ga1 * gt1));
        const float sf_dot = warp_sum(fmaf(fo0, gt0, fo1 * gt1));
        if (lane == t) {
          my_sg = sg_dot;
          my_sf = sf_dot;
        }
      }
    }
    if (lane < T) {
      const float ga = tanhf(my_sg);
      const float fo = tanhf(my_sf);
      const float c = cur_base[size_t(lane) * cur_st + d];
      const float m = msg[size_t(lane) * msg_st + size_t(msg_slot_off + j) * 2304 + d];
      out_base[size_t(lane) * 2304 + d] = c - fo * c + ga * m;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 3. Single-Launch Fused Depth Mix (D=2304, S <= 8 states, nq <= 4 queries)
//    Grid: (T,), Block: (288,) = 9 warps (8 floats/thread = 2304 elements!)
//    100% L1-resident across Pass 1 (rms+scores) and Pass 2 (weighted sum)!
// ============================================================================
struct StatePtrs {
  const float* p[8];
  int st[8];
};

template <int NQ>
__global__ void __launch_bounds__(288)
mix_fused_2304_kernel(StatePtrs sp, int S, const float* __restrict__ query,
                      float* __restrict__ out, int T) {
  __shared__ float sm_ss[9];
  __shared__ float sm_dot[NQ][9];
  __shared__ float rms_sc[8];
  __shared__ float scores[NQ][8];
  __shared__ float eff_w[NQ][8];

  const int t = blockIdx.x;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;    // 0..8
  const int lane = tid & 31;
  const int d0 = tid * 8;

  float qv[NQ][8];
#pragma unroll
  for (int q = 0; q < NQ; ++q) load8_f32(query + size_t(q) * 2304 + d0, qv[q]);

  pdl_wait();

  // Pass 1: RMS scale & query dot products for each state s = 0..S-1
  for (int s = 0; s < S; ++s) {
    float xv[8];
    load8_f32(sp.p[s] + size_t(t) * sp.st[s] + d0, xv);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
    ss = warp_sum(ss);
    if (lane == 0) sm_ss[warp] = ss;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float dt = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) dt = fmaf(xv[i], qv[q][i], dt);
      dt = warp_sum(dt);
      if (lane == 0) sm_dot[q][warp] = dt;
    }
    __syncthreads();
    if (tid == 0) {
      float tot_ss = 0.f;
#pragma unroll
      for (int ww = 0; ww < 9; ++ww) tot_ss += sm_ss[ww];
      const float sc = rsqrtf(tot_ss * (1.0f / 2304.0f) + 1e-6f);
      rms_sc[s] = sc;
      const float scale_d = sc * 0.020833333333333332f;  // 1 / sqrt(2304)
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        float tot_d = 0.f;
#pragma unroll
        for (int ww = 0; ww < 9; ++ww) tot_d += sm_dot[q][ww];
        scores[q][s] = tot_d * scale_d;
      }
    }
    __syncthreads();
  }

  // Softmax per query -> fold rms_sc[s] into effective weight eff_w[q][s]
  if (tid < NQ) {
    const int q = tid;
    float mx = scores[q][0];
    for (int s = 1; s < S; ++s) mx = fmaxf(mx, scores[q][s]);
    float ex[8];
    float sum = 0.f;
    for (int s = 0; s < S; ++s) {
      ex[s] = expf(scores[q][s] - mx);
      sum += ex[s];
    }
    const float inv = 1.0f / sum;
    for (int s = 0; s < S; ++s) eff_w[q][s] = ex[s] * inv * rms_sc[s];
  }
  __syncthreads();

  // Pass 2: weighted sum (all states are hot in L1 cache!)
  float acc[NQ][8];
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[q][i] = 0.f;
  }
  for (int s = 0; s < S; ++s) {
    float xv[8];
    load8_f32(sp.p[s] + size_t(t) * sp.st[s] + d0, xv);
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      const float w = eff_w[q][s];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[q][i] = fmaf(w, xv[i], acc[q][i]);
    }
  }
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    float4* dst = reinterpret_cast<float4*>(out + (size_t(t) * NQ + q) * 2304 + d0);
    dst[0] = make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
    dst[1] = make_float4(acc[q][4], acc[q][5], acc[q][6], acc[q][7]);
  }
}

// ============================================================================
// 4. Fused RMS Pair (D=2304) + Fused Router GEMV + Exact TopK-8 (E=128)
// ============================================================================
template <typename OutT>
__global__ void __launch_bounds__(288)
rms_pair_2304_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     float* __restrict__ y_f32, OutT* __restrict__ y_out,
                     int x_stride, float eps) {
  __shared__ float sm[9];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d0 = tid * 8;

  float wv[8];
  load8_f32(w + d0, wv);

  pdl_wait();

  float xv[8];
  load8_f32(x + size_t(t) * x_stride + d0, xv);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
  ss = warp_sum(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww];
    sm[0] = rsqrtf(tot * (1.0f / 2304.0f) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  float yf[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) yf[i] = xv[i] * inv * wv[i];

  float4* dst_f = reinterpret_cast<float4*>(y_f32 + size_t(t) * 2304 + d0);
  dst_f[0] = make_float4(yf[0], yf[1], yf[2], yf[3]);
  dst_f[1] = make_float4(yf[4], yf[5], yf[6], yf[7]);

  store8_16(y_out + size_t(t) * 2304 + d0, yf);
  pdl_trigger();
}

// Router GEMV: [T, 2304] f32 @ [128, 2304]^T f32 -> probs [T, 128] & sel [T, 128]
// Grid: (128,) for T<=32 -> reads 1.18 MB router weights ONCE across all T tokens!
template <int MAX_T>
__global__ void __launch_bounds__(288)
router_gemv_128_kernel(const float* __restrict__ h, const float* __restrict__ router,
                       const float* __restrict__ bias, float* __restrict__ probs,
                       float* __restrict__ sel, int T) {
  __shared__ float sm[9][MAX_T];
  const int e = blockIdx.x;  // 0..127
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d0 = tid * 8;

  float rv[8];
  load8_f32(router + size_t(e) * 2304 + d0, rv);
  const float b_e = bias ? __ldg(bias + e) : 0.f;

  pdl_wait();

  if constexpr (MAX_T <= 8) {
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
      if (t < T) {
        float hv[8];
        load8_f32(h + size_t(t) * 2304 + d0, hv);
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(hv[i], rv[i], s);
        const float ws = warp_sum(s);
        if (lane == 0) sm[warp][t] = ws;
      }
    }
  } else {
    for (int t = 0; t < T; ++t) {
      float hv[8];
      load8_f32(h + size_t(t) * 2304 + d0, hv);
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) s = fmaf(hv[i], rv[i], s);
      const float ws = warp_sum(s);
      if (lane == 0) sm[warp][t] = ws;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < T) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww][lane];
    const float p = 1.0f / (1.0f + expf(-tot));
    probs[lane * 128 + e] = p;
    sel[lane * 128 + e] = p + b_e;
  }
  pdl_trigger();
}

// Fast exact top-8 selection over 128 experts + exact pair-fold & fp64 reciprocal * w_scale!
// Grid: (T,), Block: (32,) (1 warp = 32 lanes x 4 experts = 128 experts!)
__global__ void __launch_bounds__(32)
router_topk8_128_kernel(const float* __restrict__ probs, const float* __restrict__ sel,
                        int* __restrict__ out_ids, float* __restrict__ out_w, float w_scale) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31

  pdl_wait();

  float sv[4], pv[4];
  int idv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane * 4 + i;
    sv[i] = sel[t * 128 + e];
    pv[i] = probs[t * 128 + e];
    idv[i] = e;
  }

  int top_ids[8];
  float top_p[8];

  // 8 rounds of warp-argmax over 128 elements (exact tie-break: smaller index wins, matching torch.topk!)
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float best_v = sv[0];
    int best_i = idv[0];
    int best_local = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > best_v) {
        best_v = sv[i];
        best_i = idv[i];
        best_local = i;
      }
    }
    float w_v = best_v;
    int w_i = best_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
    const int win_lane = w_i >> 2;
    const int win_slot = w_i & 3;
    float my_p = (win_slot == 0) ? pv[0] : (win_slot == 1 ? pv[1] : (win_slot == 2 ? pv[2] : pv[3]));
    float win_p = __shfl_sync(0xffffffffu, my_p, win_lane);
    if (lane == win_lane) {
      if (win_slot == 0) sv[0] = -1e38f;
      else if (win_slot == 1) sv[1] = -1e38f;
      else if (win_slot == 2) sv[2] = -1e38f;
      else sv[3] = -1e38f;
    }
    top_ids[k] = w_i;
    top_p[k] = win_p;
  }

  if (lane == 0) {
    // Exact _router_weights pair fold & fp64 reciprocal matching glue.py!
    const float total = ((top_p[0] + top_p[1]) + (top_p[4] + top_p[5]))
                      + ((top_p[2] + top_p[3]) + (top_p[6] + top_p[7]));
    const float recip = float(1.0 / (double(total) + 1e-20));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[t * 8 + k] = top_ids[k];
      out_w[t * 8 + k] = (top_p[k] * recip) * w_scale;
    }
  }
  pdl_trigger();
}

// Generalized CUDA-fused top-k + dynamic probability pruning (k_eff in 1..8, prune_ratio >= 0, k_min >= 1)
// Used for --trust-me-bro levels 2 & 3 with zero PyTorch fallback and 100% CUDA-graph compatibility!
__global__ void __launch_bounds__(32)
router_topk_pruned_128_kernel(const float* __restrict__ probs, const float* __restrict__ sel,
                              int* __restrict__ out_ids, float* __restrict__ out_w,
                              float w_scale, int k_eff, float prune_ratio, int k_min) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;

  pdl_wait();

  float sv[4], pv[4];
  int idv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = lane * 4 + i;
    sv[i] = sel[t * 128 + e];
    pv[i] = probs[t * 128 + e];
    idv[i] = e;
  }

  int top_ids[8];
  float top_p[8];
  for (int k = 0; k < k_eff; ++k) {
    float best_v = sv[0];
    int best_i = idv[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > best_v) {
        best_v = sv[i];
        best_i = idv[i];
      }
    }
    float w_v = best_v;
    int w_i = best_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
    const int win_lane = w_i >> 2;
    const int win_slot = w_i & 3;
    float my_p = (win_slot == 0) ? pv[0] : (win_slot == 1 ? pv[1] : (win_slot == 2 ? pv[2] : pv[3]));
    float win_p = __shfl_sync(0xffffffffu, my_p, win_lane);
    if (lane == win_lane) {
      if (win_slot == 0) sv[0] = -1e38f;
      else if (win_slot == 1) sv[1] = -1e38f;
      else if (win_slot == 2) sv[2] = -1e38f;
      else sv[3] = -1e38f;
    }
    top_ids[k] = w_i;
    top_p[k] = win_p;
  }

  if (lane == 0) {
    float p_max = top_p[0];
    for (int k = 1; k < k_eff; ++k) p_max = fmaxf(p_max, top_p[k]);
    const float thr = prune_ratio * p_max;
    double total = 0.0;
    for (int k = 0; k < k_eff; ++k) {
      if (prune_ratio > 0.0f && k >= k_min && top_p[k] < thr) {
        top_ids[k] = -1;
        top_p[k] = 0.0f;
      } else {
        total += double(top_p[k]);
      }
    }
    const float recip = float(1.0 / (total + 1e-20));
    for (int k = 0; k < k_eff; ++k) {
      out_ids[int64_t(t) * k_eff + k] = top_ids[k];
      out_w[int64_t(t) * k_eff + k] = (top_p[k] * recip) * w_scale;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 5. Fused gate_attn: out [T, 3072] 16-bit = att [T, 3072] 16-bit/f32 * sigmoid(gate [T, 3072] 16-bit)
// ============================================================================
template <typename AttT, typename OutT>
__global__ void __launch_bounds__(256)
gate_attn_3072_kernel(const AttT* __restrict__ att, const OutT* __restrict__ gate,
                      OutT* __restrict__ out, int T) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total_vec = T * (3072 / 4);
  if (idx >= total_vec) return;
  const int elem = idx * 4;
  pdl_wait();
  float a[4], g[4];
  if constexpr (std::is_same_v<AttT, float>) {
    const float4 fa = *reinterpret_cast<const float4*>(att + elem);
    a[0] = fa.x; a[1] = fa.y; a[2] = fa.z; a[3] = fa.w;
  } else {
    load4_16(att + elem, a);
  }
  load4_16(gate + elem, g);

  float ov[4] = {
      a[0] / (1.0f + expf(-g[0])),
      a[1] / (1.0f + expf(-g[1])),
      a[2] / (1.0f + expf(-g[2])),
      a[3] / (1.0f + expf(-g[3])),
  };
  store4_16(out + elem, ov);
  pdl_trigger();
}


// ============================================================================
// 6. Prefill Exact-FP32 Glue Kernels:
//    - router_logits_topk8_128_kernel: sigmoid + bias + exact warp top-8 on [T, 128] logits
//    - inv_rms_rows_2304_kernel: exact FP32 per-row inv_rms for D=2304
//    - ctrl_up_blend_f32_kernel: fused exact FP32 tanh(g@gain^T), tanh(g@forget^T) + blend
// ============================================================================
__global__ void __launch_bounds__(32)
router_logits_topk8_128_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                               int* __restrict__ out_ids, float* __restrict__ out_w, float w_scale) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31

  pdl_wait();

  float sv[4], pv[4];
  int idv[4];
  const float4 lv = *reinterpret_cast<const float4*>(logits + int64_t(t) * 128 + lane * 4);
  const float lg[4] = {lv.x, lv.y, lv.z, lv.w};
  float bv[4] = {0.f, 0.f, 0.f, 0.f};
  if (bias) {
    const float4 b4 = *reinterpret_cast<const float4*>(bias + lane * 4);
    bv[0] = b4.x; bv[1] = b4.y; bv[2] = b4.z; bv[3] = b4.w;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float p = 1.0f / (1.0f + expf(-lg[i]));
    pv[i] = p;
    sv[i] = p + bv[i];
    idv[i] = lane * 4 + i;
  }

  int top_ids[8];
  float top_p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float best_v = sv[0];
    int best_i = idv[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > best_v) {
        best_v = sv[i];
        best_i = idv[i];
      }
    }
    float w_v = best_v;
    int w_i = best_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
    const int win_lane = w_i >> 2;
    const int win_slot = w_i & 3;
    float my_p = (win_slot == 0) ? pv[0] : (win_slot == 1 ? pv[1] : (win_slot == 2 ? pv[2] : pv[3]));
    float win_p = __shfl_sync(0xffffffffu, my_p, win_lane);
    if (lane == win_lane) {
      if (win_slot == 0) sv[0] = -1e38f;
      else if (win_slot == 1) sv[1] = -1e38f;
      else if (win_slot == 2) sv[2] = -1e38f;
      else sv[3] = -1e38f;
    }
    top_ids[k] = w_i;
    top_p[k] = win_p;
  }

  if (lane == 0) {
    const float total = ((top_p[0] + top_p[1]) + (top_p[4] + top_p[5]))
                      + ((top_p[2] + top_p[3]) + (top_p[6] + top_p[7]));
    const float inv = float(double(w_scale) / (double(total) + 1e-20));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      out_ids[int64_t(t) * 8 + k] = top_ids[k];
      out_w[int64_t(t) * 8 + k] = top_p[k] * inv;
    }
  }
}

__global__ void __launch_bounds__(32)
router_logits_topk_pruned_128_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                     int* __restrict__ out_ids, float* __restrict__ out_w,
                                     float w_scale, int k_eff, float prune_ratio, int k_min) {
  const int t = blockIdx.x;
  const int lane = threadIdx.x;

  pdl_wait();

  float sv[4], pv[4];
  int idv[4];
  const float4 lv = *reinterpret_cast<const float4*>(logits + int64_t(t) * 128 + lane * 4);
  const float lg[4] = {lv.x, lv.y, lv.z, lv.w};
  float bv[4] = {0.f, 0.f, 0.f, 0.f};
  if (bias) {
    const float4 b4 = *reinterpret_cast<const float4*>(bias + lane * 4);
    bv[0] = b4.x; bv[1] = b4.y; bv[2] = b4.z; bv[3] = b4.w;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float p = 1.0f / (1.0f + expf(-lg[i]));
    pv[i] = p;
    sv[i] = p + bv[i];
    idv[i] = lane * 4 + i;
  }

  int top_ids[8];
  float top_p[8];
  for (int k = 0; k < k_eff; ++k) {
    float best_v = sv[0];
    int best_i = idv[0];
#pragma unroll
    for (int i = 1; i < 4; ++i) {
      if (sv[i] > best_v) {
        best_v = sv[i];
        best_i = idv[i];
      }
    }
    float w_v = best_v;
    int w_i = best_i;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w_v, off);
      const int oi = __shfl_xor_sync(0xffffffffu, w_i, off);
      if (ov > w_v || (ov == w_v && oi < w_i)) {
        w_v = ov;
        w_i = oi;
      }
    }
    const int win_lane = w_i >> 2;
    const int win_slot = w_i & 3;
    float my_p = (win_slot == 0) ? pv[0] : (win_slot == 1 ? pv[1] : (win_slot == 2 ? pv[2] : pv[3]));
    float win_p = __shfl_sync(0xffffffffu, my_p, win_lane);
    if (lane == win_lane) {
      if (win_slot == 0) sv[0] = -1e38f;
      else if (win_slot == 1) sv[1] = -1e38f;
      else if (win_slot == 2) sv[2] = -1e38f;
      else sv[3] = -1e38f;
    }
    top_ids[k] = w_i;
    top_p[k] = win_p;
  }

  if (lane == 0) {
    float p_max = top_p[0];
    for (int k = 1; k < k_eff; ++k) p_max = fmaxf(p_max, top_p[k]);
    const float thr = prune_ratio * p_max;
    double total = 0.0;
    for (int k = 0; k < k_eff; ++k) {
      if (prune_ratio > 0.0f && k >= k_min && top_p[k] < thr) {
        top_ids[k] = -1;
        top_p[k] = 0.0f;
      } else {
        total += double(top_p[k]);
      }
    }
    const float inv = float(double(w_scale) / (total + 1e-20));
    for (int k = 0; k < k_eff; ++k) {
      out_ids[int64_t(t) * k_eff + k] = top_ids[k];
      out_w[int64_t(t) * k_eff + k] = top_p[k] * inv;
    }
  }
}

__global__ void __launch_bounds__(288)
inv_rms_rows_2304_kernel(const float* __restrict__ x, float* __restrict__ inv_out,
                         int64_t x_stride, float eps) {
  __shared__ float sm[9];
  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int d0 = tid * 8;

  pdl_wait();

  float xv[8];
  load8_f32(x + int64_t(n) * x_stride + d0, xv);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
  ss = warp_sum(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot += sm[ww];
    inv_out[n] = rsqrtf(tot * (1.0f / 2304.0f) + eps);
  }
}

// Fused exact-FP32 controller up-projection + tanh + blend:
//   ga = tanh(g @ gain^T), fo = tanh(g @ forget^T), out = cur - fo * cur + ga * msg
// Grid: (36, (T + 31) / 32), Block: (256,), R = 64, D = 2304
__global__ void __launch_bounds__(256, 2)
ctrl_up_blend_f32_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                         const float* __restrict__ g, const float* __restrict__ gain,
                         const float* __restrict__ forget, float* __restrict__ out,
                         int64_t st_cur, int64_t st_msg, int T) {
  __shared__ float sm_g[32][65];
  __shared__ float sm_gain[64][65];
  __shared__ float sm_forget[64][65];

  const int d0 = blockIdx.x * 64;
  const int t0 = blockIdx.y * 32;
  const int tid = threadIdx.x;

  // Load g [32, 64] -> sm_g[r][c]
  {
    const int r = tid >> 3;        // 0..31
    const int c0 = (tid & 7) * 8;  // 0, 8, ..., 56
    const int tr = t0 + r;
    if (tr < T) {
      const float4* gp = reinterpret_cast<const float4*>(g + int64_t(tr) * 64 + c0);
      const float4 v0 = gp[0];
      const float4 v1 = gp[1];
      sm_g[r][c0 + 0] = v0.x; sm_g[r][c0 + 1] = v0.y; sm_g[r][c0 + 2] = v0.z; sm_g[r][c0 + 3] = v0.w;
      sm_g[r][c0 + 4] = v1.x; sm_g[r][c0 + 5] = v1.y; sm_g[r][c0 + 6] = v1.z; sm_g[r][c0 + 7] = v1.w;
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) sm_g[r][c0 + i] = 0.f;
    }
  }

  // Load gain [64, 64] & forget [64, 64] transposed into sm_*[k][d]
  {
    const int ld = tid >> 2;        // 0..63
    const int lk0 = (tid & 3) * 16; // 0, 16, 32, 48
    const float4* gp = reinterpret_cast<const float4*>(gain + int64_t(d0 + ld) * 64 + lk0);
    const float4* fp = reinterpret_cast<const float4*>(forget + int64_t(d0 + ld) * 64 + lk0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 gv = gp[j];
      sm_gain[lk0 + j * 4 + 0][ld] = gv.x;
      sm_gain[lk0 + j * 4 + 1][ld] = gv.y;
      sm_gain[lk0 + j * 4 + 2][ld] = gv.z;
      sm_gain[lk0 + j * 4 + 3][ld] = gv.w;
      const float4 fv = fp[j];
      sm_forget[lk0 + j * 4 + 0][ld] = fv.x;
      sm_forget[lk0 + j * 4 + 1][ld] = fv.y;
      sm_forget[lk0 + j * 4 + 2][ld] = fv.z;
      sm_forget[lk0 + j * 4 + 3][ld] = fv.w;
    }
  }
  __syncthreads();

  const int tx = tid & 63;  // d in 0..63
  const int ty = tid >> 6;  // 0..3
  float ag[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float af[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 4
  for (int k = 0; k < 64; ++k) {
    const float wg = sm_gain[k][tx];
    const float wf = sm_forget[k][tx];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gv = sm_g[ty + i * 4][k];
      ag[i] = fmaf(gv, wg, ag[i]);
      af[i] = fmaf(gv, wf, af[i]);
    }
  }

  const int d = d0 + tx;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int t = t0 + ty + i * 4;
    if (t < T) {
      const float c = cur[int64_t(t) * st_cur + d];
      const float m = msg[int64_t(t) * st_msg + d];
      const float ga = tanhf(ag[i]);
      const float fo = tanhf(af[i]);
      out[int64_t(t) * 2304 + d] = c - fo * c + ga * m;
    }
  }
}

// ============================================================================
// 7. Fused DSpark Markov GRU Step (rank=256):
//    Replaces 14 sequential PyTorch ops (embed + cat + joint_dyn GEMV + add +
//    tanh/sigmoid GRU update + readout.tanh().to(bf16)) with ONE 5us kernel!
//    Grid: (B, 16), Block: (256,) = 16 half-warps (16 outputs/CTA, 32 cols/lane)
// ============================================================================
__device__ __forceinline__ float halfwarp_sum16_g(float v, unsigned mask) {
  v += __shfl_xor_sync(mask, v, 8);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

template <typename T16, typename IdT>
__global__ void __launch_bounds__(256)
markov_gru_step_256_kernel(
    const IdT* __restrict__ prev_ids,
    const T16* __restrict__ tok_emb,
    const float* __restrict__ state_in,
    const T16* __restrict__ w_dyn,  // [768, 512]
    const float* __restrict__ static_i,       // [B, 768]
    float* __restrict__ state_out,            // [B, 256]
    T16* __restrict__ readout_out,            // [B, 256]
    int static_stride) {
  __shared__ float sm_dyn[512];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int hw = tid >> 4;      // 0..15
  const int sub = tid & 15;     // 0..15
  const int r = blockIdx.y * 16 + hw;

  pdl_wait();

  const int64_t tok_id = int64_t(prev_ids[b]);
  sm_dyn[tid] = scalar16_to_f32(f32_to_16<T16>(state_in[int64_t(b) * 256 + tid]));
  sm_dyn[256 + tid] = scalar16_to_f32(tok_emb[tok_id * 256 + tid]);
  __syncthreads();

  const int k0 = sub * 32;
  const T16* wg = w_dyn + int64_t(r) * 512 + k0;
  const T16* wc = w_dyn + int64_t(256 + r) * 512 + k0;
  const T16* wr = w_dyn + int64_t(512 + r) * 512 + k0;

  float ag = 0.f, ac = 0.f, ar = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float xv[8], gv[8], cv[8], rv[8];
    const float4 x0 = *reinterpret_cast<const float4*>(&sm_dyn[k0 + c * 8]);
    const float4 x1 = *reinterpret_cast<const float4*>(&sm_dyn[k0 + c * 8 + 4]);
    xv[0] = x0.x; xv[1] = x0.y; xv[2] = x0.z; xv[3] = x0.w;
    xv[4] = x1.x; xv[5] = x1.y; xv[6] = x1.z; xv[7] = x1.w;
    load8_16(wg + c * 8, gv);
    load8_16(wc + c * 8, cv);
    load8_16(wr + c * 8, rv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ag = fmaf(xv[i], gv[i], ag);
      ac = fmaf(xv[i], cv[i], ac);
      ar = fmaf(xv[i], rv[i], ar);
    }
  }

  const unsigned mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  ag = halfwarp_sum16_g(ag, mask);
  ac = halfwarp_sum16_g(ac, mask);
  ar = halfwarp_sum16_g(ar, mask);

  if (sub == 0) {
    const float* st_row = static_i + int64_t(b) * static_stride;
    const float gate = ag + st_row[r];
    const float cand = tanhf(ac + st_row[256 + r]);
    const float read = ar + st_row[512 + r];
    const float s_old = state_in[int64_t(b) * 256 + r];
    const float sig = 1.0f / (1.0f + expf(-gate));
    state_out[int64_t(b) * 256 + r] = cand + sig * (s_old - cand);
    readout_out[int64_t(b) * 256 + r] = f32_to_16<T16>(tanhf(read));
  }
  pdl_trigger();
}

// ============================================================================
// 8. Top-K Markov Gather + Softcap + Draft Logit Scatter + Exact Gumbel/Greedy Sample
//    Reads ONLY K_cand (e.g. 512) rows of Q4 Markov head (~73 KB vs 55 MB!)
//    100% mathematically lossless for Track 3 exact speculative decoding!
// ============================================================================
__global__ void __launch_bounds__(256)
fill_rows_neginf_kernel(float* __restrict__ buf, const int* __restrict__ idx_map,
                        int B, int steps, int V_pad, int64_t stride0, int64_t stride1) {
  const int b = blockIdx.y;
  const int s = blockIdx.z;
  if (b >= B || s >= steps) return;
  const int row_idx = __ldg(idx_map + b);
  if (row_idx < 0) return;
  float* dst = buf + int64_t(row_idx) * stride0 + int64_t(s) * stride1;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int v4 = V_pad >> 2;
  const float ninf = -INFINITY;
  const float4 nf4 = make_float4(ninf, ninf, ninf, ninf);
  for (int i = tid; i < v4; i += gridDim.x * blockDim.x) {
    reinterpret_cast<float4*>(dst)[i] = nf4;
  }
  const int tail = (v4 << 2) + tid;
  if (tail < V_pad) dst[tail] = ninf;
}

template <typename T16, typename BaseT, typename IdxT>
__global__ void __launch_bounds__(512)
markov_topk_gather_sample_kernel(
    const T16* __restrict__ readout,             // [B, 256]
    const BaseT* __restrict__ base_vals,         // [B, K_cand]
    const IdxT* __restrict__ cand_ids,           // [B, K_cand]
    const uint8_t* __restrict__ w_q4,            // [V_unpad, 128] (2 nibbles/byte, offset 8 -> -8..7)
    const T16* __restrict__ w_s,                 // [V_unpad, 8] (group_size=32)
    const float* __restrict__ folded_bias,       // [V_unpad] or nullptr
    float* __restrict__ draft_logits,            // [max_reqs, steps, V_pad] or nullptr
    const int* __restrict__ idx_map,             // [B]
    const float* __restrict__ temps,             // [max_reqs]
    const int64_t* __restrict__ seeds,           // [max_reqs]
    const int64_t* __restrict__ sample_pos,      // [B]
    int64_t* __restrict__ out_tok,               // [B]
    int K_cand, int base_stride, int cand_stride,
    int64_t dl_stride0, int64_t dl_stride1, int step_col, float softcap, float draft_temp_scale) {
  __shared__ float sm_r[256];
  __shared__ double sm_best_sc[16];
  __shared__ int64_t sm_best_tk[16];

  const int b = blockIdx.x;
  const int tid = threadIdx.x;   // 0..511
  const int warp = tid >> 5;     // 0..15
  const int lane = tid & 31;     // 0..31

  pdl_wait();

  const int req_state = __ldg(idx_map + b);
  if (req_state < 0) {
    if (tid == 0) out_tok[b] = 0;
    pdl_trigger();
    return;
  }

  if (tid < 256) {
    sm_r[tid] = scalar16_to_f32(readout[int64_t(b) * 256 + tid]);
  }
  __syncthreads();

  const float temp = __ldg(temps + req_state) * draft_temp_scale;
  const uint64_t seed = uint64_t(__ldg(seeds + req_state));
  const uint64_t pos_m1 = uint64_t(__ldg(sample_pos + b) - 1);
  float* dl_row = draft_logits
      ? (draft_logits + int64_t(req_state) * dl_stride0 + int64_t(step_col) * dl_stride1)
      : nullptr;

  const BaseT* bv_row = base_vals + int64_t(b) * base_stride;
  const IdxT* id_row = cand_ids + int64_t(b) * cand_stride;

  // Each lane holds 8 elements of readout (lane*8 .. lane*8+7) corresponding to group g = lane>>2
  const int g = lane >> 2;
  float r8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) r8[i] = sm_r[lane * 8 + i];

  double best_sc = -1.0e300;
  int64_t best_tk = 0;

  for (int c = warp; c < K_cand; c += 16) {
    const int64_t tok = int64_t(__ldg(id_row + c));
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(w_q4 + tok * 128) + lane);
    const float sc = scalar16_to_f32(__ldg(w_s + tok * 8 + g));
    float part = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t by = (qw >> (8 * j)) & 0xffu;
      const float w0 = float(int(by & 0xfu) - 8);
      const float w1 = float(int(by >> 4) - 8);
      part = fmaf(w0, r8[2 * j], part);
      part = fmaf(w1, r8[2 * j + 1], part);
    }
    float delta = warp_sum(part * sc);
    if (lane == 0) {
      const float bv = scalar16_to_f32(__ldg(bv_row + c));
      float val = bv + delta;
      if (folded_bias) val += __ldg(folded_bias + tok);
      if (softcap > 0.0f) val = softcap * tanhf(val / softcap);
      if (dl_row) dl_row[tok] = val;
      double score;
      if (temp <= 0.0f) {
        score = double(val);
      } else {
        uint64_t z = seed ^ (pos_m1 * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(tok) * 0xbf58476d1ce4e5b9ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        const double u = double((z >> 11) | 1ULL) * (1.0 / 9007199254740992.0);
        score = double(val) / double(temp) - log(-log(u));
      }
      if (score > best_sc) {
        best_sc = score;
        best_tk = tok;
      }
    }
  }
  if (lane == 0) {
    sm_best_sc[warp] = best_sc;
    sm_best_tk[warp] = best_tk;
  }
  __syncthreads();
  if (tid == 0) {
    double bsc = sm_best_sc[0];
    int64_t btk = sm_best_tk[0];
#pragma unroll
    for (int w = 1; w < 16; ++w) {
      if (sm_best_sc[w] > bsc) {
        bsc = sm_best_sc[w];
        btk = sm_best_tk[w];
      }
    }
    out_tok[b] = btk;
  }
  pdl_trigger();
}

// ============================================================================
// 8. Split-K Paged Non-Causal BF16 Draft Attention (H = Hkv * 3, D = 128, 1 <= bl <= 8)
//    Replaces prepare_window (Triton copy) + PyTorch SDPA(attn_mask) for DSpark!
//    Eliminates 100% of KV copy traffic and saturates all SMs via Split-K.
// ============================================================================
constexpr int DRAFT_ATTN_MAX_SPLITS = 32;

__device__ __forceinline__ void load4_bf16_scaled(const __nv_bfloat16* p, float scale, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(h[0]);
  const float2 f1 = __bfloat1622float2(h[1]);
  v[0] = f0.x * scale;
  v[1] = f0.y * scale;
  v[2] = f1.x * scale;
  v[3] = f1.y * scale;
}

__device__ __forceinline__ void load4_bf16_smem(const __nv_bfloat16* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(h[0]);
  const float2 f1 = __bfloat1622float2(h[1]);
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

template <typename T16, typename PosT>
__global__ void __launch_bounds__(128)
flash_draft_local_g3_split_kernel(
    const T16* __restrict__ q,
    const T16* __restrict__ k_cur,
    const T16* __restrict__ v_cur,
    const PosT* __restrict__ positions,
    const int* __restrict__ block_table,
    const T16* __restrict__ cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B, int Hkv, int bl, int window, int page_size, int num_splits,
    int64_t q_s0, int64_t q_s1,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t pos_s0, int64_t bt_s0,
    int64_t c_s0, int64_t c_s1, int64_t c_s2) {
  __shared__ T16 sK[16][128];
  __shared__ T16 sV[16][128];

  const int split = blockIdx.x;
  const int hkv = blockIdx.y;
  const int req = blockIdx.z;
  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31

  const int total_rows = bl * 3;
  constexpr int MAX_R = 6;       // bl <= 8 -> bl*3 <= 24 -> <= 6 rows per warp
  constexpr float SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

  const int anchor = int(positions[int64_t(req) * bl * pos_s0]);
  const int p_start = (anchor > window) ? (anchor - window) : 0;
  const int p_end_all = (anchor > 0) ? anchor : 0;
  const int n_hist = (p_end_all > p_start) ? (p_end_all - p_start) : 0;

  const int chunk_raw = (n_hist + num_splits - 1) / num_splits;
  const int chunk = ((chunk_raw + 15) >> 4) << 4;
  const int s_begin = p_start + split * chunk;
  const int s_end = (s_begin + chunk < p_end_all) ? (s_begin + chunk) : p_end_all;
  const bool do_cur = (split == num_splits - 1);

  const int64_t part_base = (int64_t(req) * Hkv + hkv) * total_rows;

  // Fast exit if this split has zero committed tokens and is not the uncommitted-block split
  if (s_begin >= s_end && !do_cur) {
    if (lane == 0) {
#pragma unroll
      for (int ri = 0; ri < MAX_R; ++ri) {
        const int row_id = warp + ri * 4;
        if (row_id < total_rows) {
          const int64_t idx = (part_base + row_id) * num_splits + split;
          part_m[idx] = -INFINITY;
          part_l[idx] = 0.0f;
        }
      }
    }
    return;
  }

  // Load this warp's query rows into registers (scaled by 1/sqrt(128))
  float q_reg[MAX_R][4];
  float o_acc[MAX_R][4];
  float m_max[MAX_R];
  float l_sum[MAX_R];
  int n_my_rows = 0;
#pragma unroll
  for (int ri = 0; ri < MAX_R; ++ri) {
    const int row_id = warp + ri * 4;
    if (row_id < total_rows) {
      const int qb = row_id / 3;
      const int g = row_id - qb * 3;
      const int h = hkv * 3 + g;
      const T16* qp = q + int64_t(req * bl + qb) * q_s0 + int64_t(h) * q_s1 + lane * 4;
      load4_16_scaled(qp, SCALE, q_reg[ri]);
      n_my_rows = ri + 1;
    } else {
      q_reg[ri][0] = q_reg[ri][1] = q_reg[ri][2] = q_reg[ri][3] = 0.0f;
    }
    o_acc[ri][0] = o_acc[ri][1] = o_acc[ri][2] = o_acc[ri][3] = 0.0f;
    m_max[ri] = -INFINITY;
    l_sum[ri] = 0.0f;
  }

  const int t_idx = tid >> 3;   // 0..15 token in tile
  const int c_grp = tid & 7;    // 0..7 -> 16 16-bit elems (2 x uint4) per thread
  const int d_off = c_grp * 16;
  const int* bt_row = block_table + int64_t(req) * bt_s0;

  // 1. Process committed paged KV cache tokens in tiles of 16
  for (int pos_tile = s_begin; pos_tile < s_end; pos_tile += 16) {
    const int n_valid = (s_end - pos_tile < 16) ? (s_end - pos_tile) : 16;
    if (t_idx < n_valid) {
      const int p = pos_tile + t_idx;
      const int page_idx = p / page_size;
      const int slot = p - page_idx * page_size;
      const int64_t page = int64_t(__ldg(bt_row + page_idx));
      const T16* kp = cache + page * c_s0 + int64_t(hkv) * c_s1 + int64_t(slot) * c_s2 + d_off;
      const T16* vp = kp + 128;
      const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
      const uint4* vp4 = reinterpret_cast<const uint4*>(vp);
      uint4* sk4 = reinterpret_cast<uint4*>(&sK[t_idx][d_off]);
      uint4* sv4 = reinterpret_cast<uint4*>(&sV[t_idx][d_off]);
      sk4[0] = __ldg(kp4 + 0);
      sk4[1] = __ldg(kp4 + 1);
      sv4[0] = __ldg(vp4 + 0);
      sv4[1] = __ldg(vp4 + 1);
    }
    __syncthreads();

    for (int t = 0; t < n_valid; ++t) {
      float kv[4], vv[4];
      load4_16(&sK[t][lane * 4], kv);
      load4_16(&sV[t][lane * 4], vv);
#pragma unroll
      for (int ri = 0; ri < MAX_R; ++ri) {
        if (ri < n_my_rows) {
          float dot = fmaf(q_reg[ri][0], kv[0],
                      fmaf(q_reg[ri][1], kv[1],
                      fmaf(q_reg[ri][2], kv[2], q_reg[ri][3] * kv[3])));
          dot = warp_sum(dot);
          const float m_old = m_max[ri];
          const float m_new = fmaxf(m_old, dot);
          const float alpha = (l_sum[ri] == 0.0f) ? 0.0f : expf(m_old - m_new);
          const float p_w = expf(dot - m_new);
          l_sum[ri] = l_sum[ri] * alpha + p_w;
          m_max[ri] = m_new;
          o_acc[ri][0] = fmaf(p_w, vv[0], o_acc[ri][0] * alpha);
          o_acc[ri][1] = fmaf(p_w, vv[1], o_acc[ri][1] * alpha);
          o_acc[ri][2] = fmaf(p_w, vv[2], o_acc[ri][2] * alpha);
          o_acc[ri][3] = fmaf(p_w, vv[3], o_acc[ri][3] * alpha);
        }
      }
    }
    __syncthreads();
  }

  // 2. Last split appends the bl uncommitted draft-block K/V tokens
  if (do_cur) {
    if (t_idx < bl) {
      const int row_cur = req * bl + t_idx;
      const T16* kp = k_cur + int64_t(row_cur) * k_s0 + int64_t(hkv) * k_s1 + d_off;
      const T16* vp = v_cur + int64_t(row_cur) * v_s0 + int64_t(hkv) * v_s1 + d_off;
      const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
      const uint4* vp4 = reinterpret_cast<const uint4*>(vp);
      uint4* sk4 = reinterpret_cast<uint4*>(&sK[t_idx][d_off]);
      uint4* sv4 = reinterpret_cast<uint4*>(&sV[t_idx][d_off]);
      sk4[0] = __ldg(kp4 + 0);
      sk4[1] = __ldg(kp4 + 1);
      sv4[0] = __ldg(vp4 + 0);
      sv4[1] = __ldg(vp4 + 1);
    }
    __syncthreads();

    for (int t = 0; t < bl; ++t) {
      float kv[4], vv[4];
      load4_16(&sK[t][lane * 4], kv);
      load4_16(&sV[t][lane * 4], vv);
#pragma unroll
      for (int ri = 0; ri < MAX_R; ++ri) {
        if (ri < n_my_rows) {
          float dot = fmaf(q_reg[ri][0], kv[0],
                      fmaf(q_reg[ri][1], kv[1],
                      fmaf(q_reg[ri][2], kv[2], q_reg[ri][3] * kv[3])));
          dot = warp_sum(dot);
          const float m_old = m_max[ri];
          const float m_new = fmaxf(m_old, dot);
          const float alpha = (l_sum[ri] == 0.0f) ? 0.0f : expf(m_old - m_new);
          const float p_w = expf(dot - m_new);
          l_sum[ri] = l_sum[ri] * alpha + p_w;
          m_max[ri] = m_new;
          o_acc[ri][0] = fmaf(p_w, vv[0], o_acc[ri][0] * alpha);
          o_acc[ri][1] = fmaf(p_w, vv[1], o_acc[ri][1] * alpha);
          o_acc[ri][2] = fmaf(p_w, vv[2], o_acc[ri][2] * alpha);
          o_acc[ri][3] = fmaf(p_w, vv[3], o_acc[ri][3] * alpha);
        }
      }
    }
  }

  // Write partial (m, l, unnormalized o) to split workspace
#pragma unroll
  for (int ri = 0; ri < MAX_R; ++ri) {
    const int row_id = warp + ri * 4;
    if (row_id < total_rows) {
      const int64_t idx = (part_base + row_id) * num_splits + split;
      if (lane == 0) {
        part_m[idx] = m_max[ri];
        part_l[idx] = l_sum[ri];
      }
      float4* op = reinterpret_cast<float4*>(part_o + idx * 128 + lane * 4);
      *op = make_float4(o_acc[ri][0], o_acc[ri][1], o_acc[ri][2], o_acc[ri][3]);
    }
  }
}

template <typename T16>
__global__ void __launch_bounds__(128)
flash_draft_local_g3_reduce_kernel(
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    T16* __restrict__ out,
    int Hkv, int bl, int num_splits) {
  __shared__ float sm_w[DRAFT_ATTN_MAX_SPLITS];
  __shared__ float sm_inv_l;

  const int row_id = blockIdx.x;  // 0 .. bl*3 - 1
  const int hkv = blockIdx.y;
  const int req = blockIdx.z;
  const int d = threadIdx.x;      // 0..127

  const int total_rows = bl * 3;
  const int64_t base = ((int64_t(req) * Hkv + hkv) * total_rows + row_id) * num_splits;

  if (d < 32) {
    float mv = (d < num_splits) ? part_m[base + d] : -INFINITY;
    float lv = (d < num_splits) ? part_l[base + d] : 0.0f;
    float gm = mv;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
    const float w = (d < num_splits && lv > 0.0f) ? expf(mv - gm) : 0.0f;
    if (d < num_splits) sm_w[d] = w;
    float gl = warp_sum(lv * w);
    if (d == 0) sm_inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const float w = sm_w[s];
    if (w != 0.0f) {
      acc = fmaf(w, part_o[(base + s) * 128 + d], acc);
    }
  }

  const int qb = row_id / 3;
  const int g = row_id - qb * 3;
  const int h = hkv * 3 + g;
  const int64_t out_off = int64_t(req * bl + qb) * (Hkv * 3 * 128) + int64_t(h) * 128 + d;
  out[out_off] = f32_to_16<T16>(acc * sm_inv_l);
}

template <typename T16>
int run_skinny_16_gemv(const void* x, const void* w, void* y,
                       int M, int N, int K, int x_stride, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (K != 2304 || M < 1 || M > 16 || N < 1) return int(cudaErrorInvalidValue);
  auto xp = reinterpret_cast<const T16*>(x);
  auto wp = reinterpret_cast<const T16*>(w);
  auto yp = reinterpret_cast<T16*>(y);
  if (M <= 1) return launch_k(skinny_bf16_gemv_2304_kernel<T16, 1>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  if (M <= 4) return launch_k(skinny_bf16_gemv_2304_kernel<T16, 4>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  if (M <= 8) return launch_k(skinny_bf16_gemv_2304_kernel<T16, 8>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  return launch_k(skinny_bf16_gemv_2304_kernel<T16, 16>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
}

template <typename T16>
int run_rms_pair_route(const void* x, const void* norm_w, int x_stride, float eps,
                       const void* router, const void* bias, float w_scale,
                       void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel,
                       void* out_ids, void* out_w, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32) return int(cudaErrorInvalidValue);
  auto hf = reinterpret_cast<float*>(h_f32);
  auto hb = reinterpret_cast<T16*>(h_16);
  int err = launch_k(rms_pair_2304_kernel<T16>, dim3(T), dim3(288), 0, stream,
                     reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                     hf, hb, x_stride, eps);
  if (err) return err;
  auto rp = reinterpret_cast<const float*>(router);
  auto bp = reinterpret_cast<const float*>(bias);
  auto pp = reinterpret_cast<float*>(tmp_probs);
  auto sp = reinterpret_cast<float*>(tmp_sel);
  if (T <= 1) err = launch_k(router_gemv_128_kernel<1>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 4) err = launch_k(router_gemv_128_kernel<4>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 8) err = launch_k(router_gemv_128_kernel<8>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 16) err = launch_k(router_gemv_128_kernel<16>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else err = launch_k(router_gemv_128_kernel<32>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  if (err) return err;
  return launch_k(router_topk8_128_kernel, dim3(T), dim3(32), 0, stream,
                  pp, sp, reinterpret_cast<int*>(out_ids), reinterpret_cast<float*>(out_w), w_scale);
}

template <typename T16>
int run_rms_pair_route_pruned(const void* x, const void* norm_w, int x_stride, float eps,
                              const void* router, const void* bias, float w_scale,
                              void* h_f32, void* h_16, void* tmp_probs, void* tmp_sel,
                              void* out_ids, void* out_w, int T,
                              int k_eff, float prune_ratio, int k_min, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32 || k_eff < 1 || k_eff > 8) return int(cudaErrorInvalidValue);
  auto hf = reinterpret_cast<float*>(h_f32);
  auto hb = reinterpret_cast<T16*>(h_16);
  int err = launch_k(rms_pair_2304_kernel<T16>, dim3(T), dim3(288), 0, stream,
                     reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                     hf, hb, x_stride, eps);
  if (err) return err;
  auto rp = reinterpret_cast<const float*>(router);
  auto bp = reinterpret_cast<const float*>(bias);
  auto pp = reinterpret_cast<float*>(tmp_probs);
  auto sp = reinterpret_cast<float*>(tmp_sel);
  if (T <= 1) err = launch_k(router_gemv_128_kernel<1>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 4) err = launch_k(router_gemv_128_kernel<4>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 8) err = launch_k(router_gemv_128_kernel<8>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else if (T <= 16) err = launch_k(router_gemv_128_kernel<16>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  else err = launch_k(router_gemv_128_kernel<32>, dim3(128), dim3(288), 0, stream, hf, rp, bp, pp, sp, T);
  if (err) return err;
  return launch_k(router_topk_pruned_128_kernel, dim3(T), dim3(32), 0, stream,
                  pp, sp, reinterpret_cast<int*>(out_ids), reinterpret_cast<float*>(out_w),
                  w_scale, k_eff, prune_ratio, k_min);
}

template <typename T16>
int run_gate_attn(const void* att, int att_is_16, const void* gate, void* out,
                  int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  const int blocks = (T * (3072 / 4) + 255) / 256;
  if (T > 16) {
    if (att_is_16) {
      return launch_plain(gate_attn_3072_kernel<T16, T16>, dim3(blocks), dim3(256), 0, stream,
                          reinterpret_cast<const T16*>(att), reinterpret_cast<const T16*>(gate),
                          reinterpret_cast<T16*>(out), T);
    }
    return launch_plain(gate_attn_3072_kernel<float, T16>, dim3(blocks), dim3(256), 0, stream,
                        reinterpret_cast<const float*>(att), reinterpret_cast<const T16*>(gate),
                        reinterpret_cast<T16*>(out), T);
  }
  if (att_is_16) {
    return launch_k(gate_attn_3072_kernel<T16, T16>, dim3(blocks), dim3(256), 0, stream,
                    reinterpret_cast<const T16*>(att), reinterpret_cast<const T16*>(gate),
                    reinterpret_cast<T16*>(out), T);
  }
  return launch_k(gate_attn_3072_kernel<float, T16>, dim3(blocks), dim3(256), 0, stream,
                  reinterpret_cast<const float*>(att), reinterpret_cast<const T16*>(gate),
                  reinterpret_cast<T16*>(out), T);
}

template <typename T16>
int run_markov_gru_step_256(const void* prev_ids, int prev_is_i64,
                            const void* tok_emb, const void* state_in,
                            const void* w_dyn, const void* static_i,
                            void* state_out, void* readout_out,
                            int B, int static_stride, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (B < 1) return int(cudaErrorInvalidValue);
  auto te = reinterpret_cast<const T16*>(tok_emb);
  auto si = reinterpret_cast<const float*>(state_in);
  auto wd = reinterpret_cast<const T16*>(w_dyn);
  auto st = reinterpret_cast<const float*>(static_i);
  auto so = reinterpret_cast<float*>(state_out);
  auto ro = reinterpret_cast<T16*>(readout_out);
  if (prev_is_i64) {
    return launch_k(markov_gru_step_256_kernel<T16, int64_t>, dim3(B, 16), dim3(256), 0, stream,
                    reinterpret_cast<const int64_t*>(prev_ids), te, si, wd, st, so, ro, static_stride);
  }
  return launch_k(markov_gru_step_256_kernel<T16, int32_t>, dim3(B, 16), dim3(256), 0, stream,
                  reinterpret_cast<const int32_t*>(prev_ids), te, si, wd, st, so, ro, static_stride);
}

template <typename T16>
int run_markov_topk_gather_sample(
    const void* readout, const void* base_vals, int base_is_16,
    const void* cand_ids, int cand_is_i64,
    const void* w_q4, const void* w_s, const void* folded_bias,
    void* draft_logits, const void* idx_map, const void* temps,
    const void* seeds, const void* sample_pos, void* out_tok,
    int B, int K_cand, int base_stride, int cand_stride,
    long long dl_stride0, long long dl_stride1, int step_col, float softcap,
    float draft_temp_scale, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (B < 1 || K_cand < 1) return int(cudaErrorInvalidValue);
  auto ro = reinterpret_cast<const T16*>(readout);
  auto wq = reinterpret_cast<const uint8_t*>(w_q4);
  auto ws = reinterpret_cast<const T16*>(w_s);
  auto fb = reinterpret_cast<const float*>(folded_bias);
  auto dl = reinterpret_cast<float*>(draft_logits);
  auto im = reinterpret_cast<const int*>(idx_map);
  auto tp = reinterpret_cast<const float*>(temps);
  auto sd = reinterpret_cast<const int64_t*>(seeds);
  auto sp = reinterpret_cast<const int64_t*>(sample_pos);
  auto ot = reinterpret_cast<int64_t*>(out_tok);
  if (base_is_16) {
    if (cand_is_i64) {
      return launch_k(markov_topk_gather_sample_kernel<T16, T16, int64_t>, dim3(B), dim3(512), 0, stream,
                      ro, reinterpret_cast<const T16*>(base_vals), reinterpret_cast<const int64_t*>(cand_ids),
                      wq, ws, fb, dl, im, tp, sd, sp, ot, K_cand, base_stride, cand_stride,
                      int64_t(dl_stride0), int64_t(dl_stride1), step_col, softcap, draft_temp_scale);
    }
    return launch_k(markov_topk_gather_sample_kernel<T16, T16, int32_t>, dim3(B), dim3(512), 0, stream,
                    ro, reinterpret_cast<const T16*>(base_vals), reinterpret_cast<const int32_t*>(cand_ids),
                    wq, ws, fb, dl, im, tp, sd, sp, ot, K_cand, base_stride, cand_stride,
                    int64_t(dl_stride0), int64_t(dl_stride1), step_col, softcap, draft_temp_scale);
  } else {
    if (cand_is_i64) {
      return launch_k(markov_topk_gather_sample_kernel<T16, float, int64_t>, dim3(B), dim3(512), 0, stream,
                      ro, reinterpret_cast<const float*>(base_vals), reinterpret_cast<const int64_t*>(cand_ids),
                      wq, ws, fb, dl, im, tp, sd, sp, ot, K_cand, base_stride, cand_stride,
                      int64_t(dl_stride0), int64_t(dl_stride1), step_col, softcap, draft_temp_scale);
    }
    return launch_k(markov_topk_gather_sample_kernel<T16, float, int32_t>, dim3(B), dim3(512), 0, stream,
                    ro, reinterpret_cast<const float*>(base_vals), reinterpret_cast<const int32_t*>(cand_ids),
                    wq, ws, fb, dl, im, tp, sd, sp, ot, K_cand, base_stride, cand_stride,
                    int64_t(dl_stride0), int64_t(dl_stride1), step_col, softcap, draft_temp_scale);
  }
}

template <typename T16>
int run_flash_draft_local_g3(
    const void* q, const void* k_cur, const void* v_cur,
    const void* positions, int pos_is_i64,
    const void* block_table, const void* cache,
    void* part_m, void* part_l, void* part_o, void* out,
    int B, int Hkv, int bl, int window, int page_size, int num_splits,
    long long q_s0, long long q_s1,
    long long k_s0, long long k_s1,
    long long v_s0, long long v_s1,
    long long pos_s0, long long bt_s0,
    long long c_s0, long long c_s1, long long c_s2,
    void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (B < 1 || Hkv < 1 || bl < 1 || bl > 8 || window < 1 || page_size < 1 ||
      num_splits < 1 || num_splits > DRAFT_ATTN_MAX_SPLITS) {
    return int(cudaErrorInvalidValue);
  }
  auto qp = reinterpret_cast<const T16*>(q);
  auto kp = reinterpret_cast<const T16*>(k_cur);
  auto vp = reinterpret_cast<const T16*>(v_cur);
  auto btp = reinterpret_cast<const int*>(block_table);
  auto cp = reinterpret_cast<const T16*>(cache);
  auto pmp = reinterpret_cast<float*>(part_m);
  auto plp = reinterpret_cast<float*>(part_l);
  auto pop = reinterpret_cast<float*>(part_o);
  auto op = reinterpret_cast<T16*>(out);
  int err = 0;
  if (pos_is_i64) {
    err = launch_plain(flash_draft_local_g3_split_kernel<T16, int64_t>, dim3(num_splits, Hkv, B), dim3(128), 0, stream,
                       qp, kp, vp, reinterpret_cast<const int64_t*>(positions), btp, cp,
                       pmp, plp, pop, B, Hkv, bl, window, page_size, num_splits,
                       int64_t(q_s0), int64_t(q_s1), int64_t(k_s0), int64_t(k_s1),
                       int64_t(v_s0), int64_t(v_s1), int64_t(pos_s0), int64_t(bt_s0),
                       int64_t(c_s0), int64_t(c_s1), int64_t(c_s2));
  } else {
    err = launch_plain(flash_draft_local_g3_split_kernel<T16, int32_t>, dim3(num_splits, Hkv, B), dim3(128), 0, stream,
                       qp, kp, vp, reinterpret_cast<const int32_t*>(positions), btp, cp,
                       pmp, plp, pop, B, Hkv, bl, window, page_size, num_splits,
                       int64_t(q_s0), int64_t(q_s1), int64_t(k_s0), int64_t(k_s1),
                       int64_t(v_s0), int64_t(v_s1), int64_t(pos_s0), int64_t(bt_s0),
                       int64_t(c_s0), int64_t(c_s1), int64_t(c_s2));
  }
  if (err) return err;
  return launch_plain(flash_draft_local_g3_reduce_kernel<T16>, dim3(bl * 3, Hkv, B), dim3(128), 0, stream,
                      pmp, plp, pop, op, Hkv, bl, num_splits);
}

}  // namespace

extern "C" int inkling_skinny_bf16_gemv(const void* x, const void* w, void* y,
                                        int M, int N, int K, int x_stride, void* stream_pointer) {
  return run_skinny_16_gemv<__nv_bfloat16>(x, w, y, M, N, K, x_stride, stream_pointer);
}

extern "C" int inkling_skinny_f16_gemv(const void* x, const void* w, void* y,
                                       int M, int N, int K, int x_stride, void* stream_pointer) {
  return run_skinny_16_gemv<__half>(x, w, y, M, N, K, x_stride, stream_pointer);
}

extern "C" int inkling_ctrl_fused(int n_ctrl, int w_is_bf16,
                                  const void* cur0, const void* cur1, const void* cur2,
                                  const void* msg,
                                  const void* down0, const void* down1, const void* down2,
                                  const void* gain0, const void* gain1, const void* gain2,
                                  const void* forg0, const void* forg1, const void* forg2,
                                  void* g_ws, void* out0, void* out1, void* out2,
                                  int T, int cur0_st, int cur1_st, int cur2_st, int msg_st,
                                  int msg_slot_off, float eps, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32 || (n_ctrl != 1 && n_ctrl != 3)) return int(cudaErrorInvalidValue);
  auto c0 = reinterpret_cast<const float*>(cur0);
  auto c1 = reinterpret_cast<const float*>(cur1);
  auto c2 = reinterpret_cast<const float*>(cur2);
  auto mp = reinterpret_cast<const float*>(msg);
  auto gp = reinterpret_cast<float*>(g_ws);
  auto o0 = reinterpret_cast<float*>(out0);
  auto o1 = reinterpret_cast<float*>(out1);
  auto o2 = reinterpret_cast<float*>(out2);

#define LAUNCH_CTRL(WT, NC, MT) do { \
    auto d0 = reinterpret_cast<const WT*>(down0); \
    auto d1 = reinterpret_cast<const WT*>(NC == 3 ? down1 : down0); \
    auto d2 = reinterpret_cast<const WT*>(NC == 3 ? down2 : down0); \
    auto ga0 = reinterpret_cast<const WT*>(gain0); \
    auto ga1 = reinterpret_cast<const WT*>(NC == 3 ? gain1 : gain0); \
    auto ga2 = reinterpret_cast<const WT*>(NC == 3 ? gain2 : gain0); \
    auto f0 = reinterpret_cast<const WT*>(forg0); \
    auto f1 = reinterpret_cast<const WT*>(NC == 3 ? forg1 : forg0); \
    auto f2 = reinterpret_cast<const WT*>(NC == 3 ? forg2 : forg0); \
    int err = launch_k(ctrl_down_fused_kernel<WT, NC, MT>, dim3(64, NC), dim3(288), 0, stream, \
                       c0, c1, c2, mp, d0, d1, d2, gp, T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off, eps); \
    if (err) return err; \
    return launch_k(ctrl_out_fused_kernel<WT, NC, MT>, dim3(72, NC), dim3(128), 0, stream, \
                    c0, c1, c2, mp, gp, ga0, ga1, ga2, f0, f1, f2, o0, o1, o2, \
                    T, cur0_st, cur1_st, cur2_st, msg_st, msg_slot_off); \
  } while (0)

  if (w_is_bf16) {
    if (n_ctrl == 3) {
      if (T <= 1) LAUNCH_CTRL(__nv_bfloat16, 3, 1);
      if (T <= 4) LAUNCH_CTRL(__nv_bfloat16, 3, 4);
      if (T <= 8) LAUNCH_CTRL(__nv_bfloat16, 3, 8);
      if (T <= 16) LAUNCH_CTRL(__nv_bfloat16, 3, 16);
      LAUNCH_CTRL(__nv_bfloat16, 3, 32);
    } else {
      if (T <= 1) LAUNCH_CTRL(__nv_bfloat16, 1, 1);
      if (T <= 4) LAUNCH_CTRL(__nv_bfloat16, 1, 4);
      if (T <= 8) LAUNCH_CTRL(__nv_bfloat16, 1, 8);
      if (T <= 16) LAUNCH_CTRL(__nv_bfloat16, 1, 16);
      LAUNCH_CTRL(__nv_bfloat16, 1, 32);
    }
  } else {
    if (n_ctrl == 3) {
      if (T <= 1) LAUNCH_CTRL(float, 3, 1);
      if (T <= 4) LAUNCH_CTRL(float, 3, 4);
      if (T <= 8) LAUNCH_CTRL(float, 3, 8);
      if (T <= 16) LAUNCH_CTRL(float, 3, 16);
      LAUNCH_CTRL(float, 3, 32);
    } else {
      if (T <= 1) LAUNCH_CTRL(float, 1, 1);
      if (T <= 4) LAUNCH_CTRL(float, 1, 4);
      if (T <= 8) LAUNCH_CTRL(float, 1, 8);
      if (T <= 16) LAUNCH_CTRL(float, 1, 16);
      LAUNCH_CTRL(float, 1, 32);
    }
  }
#undef LAUNCH_CTRL
}

extern "C" int inkling_mix_fused(const void* const* ptrs, const int* strides, int S,
                                 const void* query, int nq, void* out, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || S < 1 || S > 8 || nq < 1 || nq > 4) return int(cudaErrorInvalidValue);
  StatePtrs sp;
  for (int s = 0; s < 8; ++s) {
    sp.p[s] = (s < S) ? reinterpret_cast<const float*>(ptrs[s]) : nullptr;
    sp.st[s] = (s < S) ? strides[s] : 0;
  }
  auto qp = reinterpret_cast<const float*>(query);
  auto op = reinterpret_cast<float*>(out);
  if (nq == 1) return launch_plain(mix_fused_2304_kernel<1>, dim3(T), dim3(288), 0, stream, sp, S, qp, op, T);
  if (nq == 2) return launch_plain(mix_fused_2304_kernel<2>, dim3(T), dim3(288), 0, stream, sp, S, qp, op, T);
  if (nq == 3) return launch_plain(mix_fused_2304_kernel<3>, dim3(T), dim3(288), 0, stream, sp, S, qp, op, T);
  return launch_plain(mix_fused_2304_kernel<4>, dim3(T), dim3(288), 0, stream, sp, S, qp, op, T);
}

extern "C" int inkling_rms_pair_route(const void* x, const void* norm_w, int x_stride, float eps,
                                      const void* router, const void* bias, float w_scale,
                                      void* h_f32, void* h_bf16, void* tmp_probs, void* tmp_sel,
                                      void* out_ids, void* out_w, int T, void* stream_pointer) {
  return run_rms_pair_route<__nv_bfloat16>(
      x, norm_w, x_stride, eps, router, bias, w_scale,
      h_f32, h_bf16, tmp_probs, tmp_sel, out_ids, out_w, T, stream_pointer);
}

extern "C" int inkling_rms_pair_route_f16(const void* x, const void* norm_w, int x_stride, float eps,
                                          const void* router, const void* bias, float w_scale,
                                          void* h_f32, void* h_f16, void* tmp_probs, void* tmp_sel,
                                          void* out_ids, void* out_w, int T, void* stream_pointer) {
  return run_rms_pair_route<__half>(
      x, norm_w, x_stride, eps, router, bias, w_scale,
      h_f32, h_f16, tmp_probs, tmp_sel, out_ids, out_w, T, stream_pointer);
}

extern "C" int inkling_rms_pair_route_pruned(const void* x, const void* norm_w, int x_stride, float eps,
                                             const void* router, const void* bias, float w_scale,
                                             void* h_f32, void* h_bf16, void* tmp_probs, void* tmp_sel,
                                             void* out_ids, void* out_w, int T,
                                             int k_eff, float prune_ratio, int k_min, void* stream_pointer) {
  return run_rms_pair_route_pruned<__nv_bfloat16>(
      x, norm_w, x_stride, eps, router, bias, w_scale,
      h_f32, h_bf16, tmp_probs, tmp_sel, out_ids, out_w, T,
      k_eff, prune_ratio, k_min, stream_pointer);
}

extern "C" int inkling_rms_pair_route_pruned_f16(const void* x, const void* norm_w, int x_stride, float eps,
                                                 const void* router, const void* bias, float w_scale,
                                                 void* h_f32, void* h_f16, void* tmp_probs, void* tmp_sel,
                                                 void* out_ids, void* out_w, int T,
                                                 int k_eff, float prune_ratio, int k_min, void* stream_pointer) {
  return run_rms_pair_route_pruned<__half>(
      x, norm_w, x_stride, eps, router, bias, w_scale,
      h_f32, h_f16, tmp_probs, tmp_sel, out_ids, out_w, T,
      k_eff, prune_ratio, k_min, stream_pointer);
}

extern "C" int inkling_gate_attn(const void* att, int att_is_bf16, const void* gate, void* out,
                                 int T, void* stream_pointer) {
  return run_gate_attn<__nv_bfloat16>(att, att_is_bf16, gate, out, T, stream_pointer);
}

extern "C" int inkling_gate_attn_f16(const void* att, int att_is_f16, const void* gate, void* out,
                                     int T, void* stream_pointer) {
  return run_gate_attn<__half>(att, att_is_f16, gate, out, T, stream_pointer);
}

extern "C" int inkling_rms_pair_2304(const void* x, const void* norm_w, int x_stride, float eps,
                                     void* h_f32, void* h_bf16, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  return launch_plain(rms_pair_2304_kernel<__nv_bfloat16>, dim3(T), dim3(288), 0, stream,
                  reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                  reinterpret_cast<float*>(h_f32), reinterpret_cast<__nv_bfloat16*>(h_bf16),
                  x_stride, eps);
}

extern "C" int inkling_rms_pair_2304_f16(const void* x, const void* norm_w, int x_stride, float eps,
                                         void* h_f32, void* h_f16, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  return launch_plain(rms_pair_2304_kernel<__half>, dim3(T), dim3(288), 0, stream,
                  reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                  reinterpret_cast<float*>(h_f32), reinterpret_cast<__half*>(h_f16),
                  x_stride, eps);
}

extern "C" int inkling_router_logits_topk8_128(const void* logits, const void* bias, float w_scale,
                                               void* out_ids, void* out_w, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  return launch_plain(router_logits_topk8_128_kernel, dim3(T), dim3(32), 0, stream,
                  reinterpret_cast<const float*>(logits), reinterpret_cast<const float*>(bias),
                  reinterpret_cast<int*>(out_ids), reinterpret_cast<float*>(out_w), w_scale);
}

extern "C" int inkling_router_logits_topk_pruned_128(const void* logits, const void* bias, float w_scale,
                                                     void* out_ids, void* out_w, int T,
                                                     int k_eff, float prune_ratio, int k_min, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || k_eff < 1 || k_eff > 8) return int(cudaErrorInvalidValue);
  return launch_plain(router_logits_topk_pruned_128_kernel, dim3(T), dim3(32), 0, stream,
                  reinterpret_cast<const float*>(logits), reinterpret_cast<const float*>(bias),
                  reinterpret_cast<int*>(out_ids), reinterpret_cast<float*>(out_w),
                  w_scale, k_eff, prune_ratio, k_min);
}

extern "C" int inkling_inv_rms_rows_2304(const void* x, void* inv_out, long long x_stride, float eps,
                                         int N, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (N < 1) return int(cudaErrorInvalidValue);
  return launch_plain(inv_rms_rows_2304_kernel, dim3(N), dim3(288), 0, stream,
                  reinterpret_cast<const float*>(x), reinterpret_cast<float*>(inv_out),
                  int64_t(x_stride), eps);
}

extern "C" int inkling_ctrl_up_blend_f32(const void* cur, const void* msg, const void* g,
                                         const void* gain, const void* forget, void* out,
                                         long long st_cur, long long st_msg, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  return launch_plain(ctrl_up_blend_f32_kernel, dim3(36, (T + 31) / 32), dim3(256), 0, stream,
                  reinterpret_cast<const float*>(cur), reinterpret_cast<const float*>(msg),
                  reinterpret_cast<const float*>(g), reinterpret_cast<const float*>(gain),
                  reinterpret_cast<const float*>(forget), reinterpret_cast<float*>(out),
                  int64_t(st_cur), int64_t(st_msg), T);
}

extern "C" int inkling_markov_gru_step_256(const void* prev_ids, int prev_is_i64,
                                           const void* tok_emb, const void* state_in,
                                           const void* w_dyn, const void* static_i,
                                           void* state_out, void* readout_out,
                                           int B, int static_stride, void* stream_pointer) {
  return run_markov_gru_step_256<__nv_bfloat16>(
      prev_ids, prev_is_i64, tok_emb, state_in, w_dyn, static_i,
      state_out, readout_out, B, static_stride, stream_pointer);
}

extern "C" int inkling_markov_gru_step_256_f16(const void* prev_ids, int prev_is_i64,
                                               const void* tok_emb, const void* state_in,
                                               const void* w_dyn, const void* static_i,
                                               void* state_out, void* readout_out,
                                               int B, int static_stride, void* stream_pointer) {
  return run_markov_gru_step_256<__half>(
      prev_ids, prev_is_i64, tok_emb, state_in, w_dyn, static_i,
      state_out, readout_out, B, static_stride, stream_pointer);
}

extern "C" int inkling_fill_rows_neginf(void* buf, const void* idx_map, int B, int steps, int V_pad,
                                        long long stride0, long long stride1, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (B < 1 || steps < 1 || V_pad < 1) return int(cudaErrorInvalidValue);
  const int blocks_x = std::min(256, std::max(1, ((V_pad >> 2) + 255) / 256));
  return launch_plain(fill_rows_neginf_kernel, dim3(blocks_x, B, steps), dim3(256), 0, stream,
                      reinterpret_cast<float*>(buf), reinterpret_cast<const int*>(idx_map),
                      B, steps, V_pad, int64_t(stride0), int64_t(stride1));
}

extern "C" int inkling_markov_topk_gather_sample(
    const void* readout, const void* base_vals, int base_is_bf16,
    const void* cand_ids, int cand_is_i64,
    const void* w_q4, const void* w_s, const void* folded_bias,
    void* draft_logits, const void* idx_map, const void* temps,
    const void* seeds, const void* sample_pos, void* out_tok,
    int B, int K_cand, int base_stride, int cand_stride,
    long long dl_stride0, long long dl_stride1, int step_col, float softcap,
    float draft_temp_scale, void* stream_pointer) {
  return run_markov_topk_gather_sample<__nv_bfloat16>(
      readout, base_vals, base_is_bf16, cand_ids, cand_is_i64,
      w_q4, w_s, folded_bias, draft_logits, idx_map, temps, seeds, sample_pos, out_tok,
      B, K_cand, base_stride, cand_stride, dl_stride0, dl_stride1,
      step_col, softcap, draft_temp_scale, stream_pointer);
}

extern "C" int inkling_markov_topk_gather_sample_f16(
    const void* readout, const void* base_vals, int base_is_f16,
    const void* cand_ids, int cand_is_i64,
    const void* w_q4, const void* w_s, const void* folded_bias,
    void* draft_logits, const void* idx_map, const void* temps,
    const void* seeds, const void* sample_pos, void* out_tok,
    int B, int K_cand, int base_stride, int cand_stride,
    long long dl_stride0, long long dl_stride1, int step_col, float softcap,
    float draft_temp_scale, void* stream_pointer) {
  return run_markov_topk_gather_sample<__half>(
      readout, base_vals, base_is_f16, cand_ids, cand_is_i64,
      w_q4, w_s, folded_bias, draft_logits, idx_map, temps, seeds, sample_pos, out_tok,
      B, K_cand, base_stride, cand_stride, dl_stride0, dl_stride1,
      step_col, softcap, draft_temp_scale, stream_pointer);
}

extern "C" int inkling_flash_draft_local_g3(
    const void* q, const void* k_cur, const void* v_cur,
    const void* positions, int pos_is_i64,
    const void* block_table, const void* cache,
    void* part_m, void* part_l, void* part_o, void* out,
    int B, int Hkv, int bl, int window, int page_size, int num_splits,
    long long q_s0, long long q_s1,
    long long k_s0, long long k_s1,
    long long v_s0, long long v_s1,
    long long pos_s0, long long bt_s0,
    long long c_s0, long long c_s1, long long c_s2,
    void* stream_pointer) {
  return run_flash_draft_local_g3<__nv_bfloat16>(
      q, k_cur, v_cur, positions, pos_is_i64, block_table, cache,
      part_m, part_l, part_o, out, B, Hkv, bl, window, page_size, num_splits,
      q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, pos_s0, bt_s0, c_s0, c_s1, c_s2, stream_pointer);
}

extern "C" int inkling_flash_draft_local_g3_f16(
    const void* q, const void* k_cur, const void* v_cur,
    const void* positions, int pos_is_i64,
    const void* block_table, const void* cache,
    void* part_m, void* part_l, void* part_o, void* out,
    int B, int Hkv, int bl, int window, int page_size, int num_splits,
    long long q_s0, long long q_s1,
    long long k_s0, long long k_s1,
    long long v_s0, long long v_s1,
    long long pos_s0, long long bt_s0,
    long long c_s0, long long c_s1, long long c_s2,
    void* stream_pointer) {
  return run_flash_draft_local_g3<__half>(
      q, k_cur, v_cur, positions, pos_is_i64, block_table, cache,
      part_m, part_l, part_o, out, B, Hkv, bl, window, page_size, num_splits,
      q_s0, q_s1, k_s0, k_s1, v_s0, v_s1, pos_s0, bt_s0, c_s0, c_s1, c_s2, stream_pointer);
}
