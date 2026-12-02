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
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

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

__device__ __forceinline__ void load8_f32(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// ============================================================================
// 1. Skinny BF16 GEMV: y [M, N] bf16 = x [M, K] bf16 @ w [N, K]^T bf16
//    Optimized for K=2304 (288 threads = 9 warps, 1 uint4=8 bf16/thread -> 0 loops!)
//    Grid: (N,) — reads weight row ONCE across all M <= 8 tokens!
// ============================================================================
template <int MAX_M>
__global__ void __launch_bounds__(288)
skinny_bf16_gemv_2304_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ y, int M, int N, int x_stride) {
  __shared__ float sm[9][MAX_M];
  const int n = blockIdx.x;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;    // 0..8
  const int lane = tid & 31;
  const int k0 = tid * 8;

  // Load weight row once (128-bit coalesced!)
  float wv[8];
  load8_bf16(w + size_t(n) * 2304 + k0, wv);

  pdl_wait();

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float xv[8];
      load8_bf16(x + size_t(m) * x_stride + k0, xv);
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
    y[size_t(lane) * N + n] = __float2bfloat16_rn(tot);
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
__global__ void __launch_bounds__(288)
rms_pair_2304_kernel(const float* __restrict__ x, const float* __restrict__ w,
                     float* __restrict__ y_f32, __nv_bfloat16* __restrict__ y_bf16,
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

  __nv_bfloat162 yb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) yb[i] = __floats2bfloat162_rn(yf[2 * i], yf[2 * i + 1]);
  *reinterpret_cast<uint4*>(y_bf16 + size_t(t) * 2304 + d0) = *reinterpret_cast<const uint4*>(yb);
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

// ============================================================================
// 5. Fused gate_attn: out [T, 3072] bf16 = att [T, 3072] bf16/f32 * sigmoid(gate [T, 3072] bf16)
// ============================================================================
template <typename AttT>
__global__ void __launch_bounds__(256)
gate_attn_3072_kernel(const AttT* __restrict__ att, const __nv_bfloat16* __restrict__ gate,
                      __nv_bfloat16* __restrict__ out, int T) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total_vec = T * (3072 / 4);
  if (idx >= total_vec) return;
  const int elem = idx * 4;
  pdl_wait();
  float a[4], g[4];
  if constexpr (std::is_same_v<AttT, __nv_bfloat16>) {
    const uint2 ra = *reinterpret_cast<const uint2*>(att + elem);
    const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ra);
    float2 f0 = __bfloat1622float2(ha[0]), f1 = __bfloat1622float2(ha[1]);
    a[0] = f0.x; a[1] = f0.y; a[2] = f1.x; a[3] = f1.y;
  } else {
    const float4 fa = *reinterpret_cast<const float4*>(att + elem);
    a[0] = fa.x; a[1] = fa.y; a[2] = fa.z; a[3] = fa.w;
  }
  const uint2 rg = *reinterpret_cast<const uint2*>(gate + elem);
  const __nv_bfloat162* hg = reinterpret_cast<const __nv_bfloat162*>(&rg);
  float2 g0 = __bfloat1622float2(hg[0]), g1 = __bfloat1622float2(hg[1]);
  g[0] = g0.x; g[1] = g0.y; g[2] = g1.x; g[3] = g1.y;

  __nv_bfloat162 o2[2];
  o2[0] = __floats2bfloat162_rn(a[0] / (1.0f + expf(-g[0])), a[1] / (1.0f + expf(-g[1])));
  o2[1] = __floats2bfloat162_rn(a[2] / (1.0f + expf(-g[2])), a[3] / (1.0f + expf(-g[3])));
  *reinterpret_cast<uint2*>(out + elem) = *reinterpret_cast<const uint2*>(o2);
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

}  // namespace

extern "C" int inkling_skinny_bf16_gemv(const void* x, const void* w, void* y,
                                        int M, int N, int K, int x_stride, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (K != 2304 || M < 1 || M > 16 || N < 1) return int(cudaErrorInvalidValue);
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x);
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w);
  auto yp = reinterpret_cast<__nv_bfloat16*>(y);
  if (M <= 1) return launch_k(skinny_bf16_gemv_2304_kernel<1>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  if (M <= 4) return launch_k(skinny_bf16_gemv_2304_kernel<4>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  if (M <= 8) return launch_k(skinny_bf16_gemv_2304_kernel<8>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
  return launch_k(skinny_bf16_gemv_2304_kernel<16>, dim3(N), dim3(288), 0, stream, xp, wp, yp, M, N, x_stride);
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
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 32) return int(cudaErrorInvalidValue);
  auto hf = reinterpret_cast<float*>(h_f32);
  auto hb = reinterpret_cast<__nv_bfloat16*>(h_bf16);
  int err = launch_k(rms_pair_2304_kernel, dim3(T), dim3(288), 0, stream,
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

extern "C" int inkling_gate_attn(const void* att, int att_is_bf16, const void* gate, void* out,
                                 int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  const int blocks = (T * (3072 / 4) + 255) / 256;
  if (T > 16) {
    if (att_is_bf16) {
      return launch_plain(gate_attn_3072_kernel<__nv_bfloat16>, dim3(blocks), dim3(256), 0, stream,
                          reinterpret_cast<const __nv_bfloat16*>(att), reinterpret_cast<const __nv_bfloat16*>(gate),
                          reinterpret_cast<__nv_bfloat16*>(out), T);
    }
    return launch_plain(gate_attn_3072_kernel<float>, dim3(blocks), dim3(256), 0, stream,
                        reinterpret_cast<const float*>(att), reinterpret_cast<const __nv_bfloat16*>(gate),
                        reinterpret_cast<__nv_bfloat16*>(out), T);
  }
  if (att_is_bf16) {
    return launch_k(gate_attn_3072_kernel<__nv_bfloat16>, dim3(blocks), dim3(256), 0, stream,
                    reinterpret_cast<const __nv_bfloat16*>(att), reinterpret_cast<const __nv_bfloat16*>(gate),
                    reinterpret_cast<__nv_bfloat16*>(out), T);
  }
  return launch_k(gate_attn_3072_kernel<float>, dim3(blocks), dim3(256), 0, stream,
                  reinterpret_cast<const float*>(att), reinterpret_cast<const __nv_bfloat16*>(gate),
                  reinterpret_cast<__nv_bfloat16*>(out), T);
}


extern "C" int inkling_rms_pair_2304(const void* x, const void* norm_w, int x_stride, float eps,
                                     void* h_f32, void* h_bf16, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  return launch_plain(rms_pair_2304_kernel, dim3(T), dim3(288), 0, stream,
                  reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(norm_w),
                  reinterpret_cast<float*>(h_f32), reinterpret_cast<__nv_bfloat16*>(h_bf16),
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
