// SPDX-License-Identifier: Apache-2.0
// Custom CUDA G=3 FlashDecoding kernel for Inkling 2 Mini:
//   - Zero 13/16 padding waste (exact G=3 query heads per KV head)
//   - Zero bias_table cuBLAS SGEMM & zero P-table global gathers (+sink shifted to sink column)
//   - Exact on-the-fly relative bias (n_rel=16 == 16 lanes/token!) fused into the same 16-lane QK reduction
//   - 128-bit coalesced uint4 BF16 KV loads (2 tokens/warp, 8 tokens/CTA per step)
//   - Single-pass path (S=1) for SWA layers / short contexts & adaptive split-KV (S=4/8/16/32) for deep 64k
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr float LOG2E = 1.4426950408889634074f;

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

__device__ __forceinline__ void load8_bf16_cs(const __nv_bfloat16* p, float (&v)[8]) {
  uint4 raw;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
               : "l"(p));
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

__device__ __forceinline__ float halfwarp_sum16(float v, unsigned mask) {
  v += __shfl_xor_sync(mask, v, 8);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

// ============================================================================
// Inkling G=3, D=128, n_rel=16 FlashDecoding Kernel
//   Grid: (requests, Hkv=8, S)
//   Block: 128 threads = 4 warps = 8 half-warps (16 lanes/token -> 8 tokens/step!)
//   If S == 1, writes normalized output directly to OUT (zero reduce launch!).
//   If S > 1, writes (m, l) in base-2 log units to ML and unnormalized acc to ACC.
// ============================================================================
template <typename QT, typename SinkT, int S, int PAGE>
__global__ void __launch_bounds__(128)
inkling_flash_decode_g3_kernel(
    const QT* __restrict__ Q,
    const __nv_bfloat16* __restrict__ CACHE,
    const int* __restrict__ BT,
    const int* __restrict__ SEQ,
    const int* __restrict__ QSL,
    const float* __restrict__ REL,
    const SinkT* __restrict__ SINK,
    const float* __restrict__ BIAS,
    float* __restrict__ ML,
    float* __restrict__ ACC,
    float* __restrict__ OUT,
    int stride_qt, int stride_qh,
    int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E) {
  __shared__ float sm_m[3][8];
  __shared__ float sm_l[3][8];
  __shared__ float sm_acc[8][3][128];  // 12 KB

  const int req = blockIdx.x;
  const int kvh = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;        // 0..127
  const int hw = tid >> 4;            // 0..7 (half-warp / token slot)
  const int sub = tid & 15;           // 0..15 (8 dims/lane -> 128 dims, 1 rel dim/lane -> 16 rel dims!)

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const int seq_len = SEQ[req];
  const int ctx = seq_len - q_len;
  const int k_end = seq_len;
  const int k_begin = (window > 0) ? max(0, ctx - window + 1) : 0;
  const int n = max(k_end - k_begin, 0);

  int s_begin = k_begin;
  int s_end = k_end;
  if constexpr (S > 1) {
    const int chunk = ((n + S - 1) / S + 7) / 8 * 8;
    s_begin = k_begin + split * chunk;
    s_end = min(k_end, s_begin + chunk);
  }

  if (s_begin >= s_end) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
      // ACC doesn't need zeroing since l == 0 and m == -1e30 -> weight == 0!
    } else {
      // No keys at all -> output is 0
      for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  // Load Q[3][8] (pre-scaled by scale * LOG2E!) and REL[3] (pre-scaled by LOG2E!) into registers
  const float scale2 = scale * LOG2E;
  float qv[3][8];
  float rel2[3];
  const int d0 = sub * 8;
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const int head = kvh * 3 + g;
    const QT* qp = Q + int64_t(q_start) * stride_qt + int64_t(head) * stride_qh + d0;
    if constexpr (std::is_same_v<QT, __nv_bfloat16>) {
      load8_bf16(qp, qv[g]);
    } else {
      load8_f32(qp, qv[g]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[g][i] *= scale2;
    rel2[g] = REL[int64_t(q_start) * stride_rel_t + int64_t(head) * stride_rel_h + sub] * LOG2E;
  }

  float m_i[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  float l_i[3] = {0.0f, 0.0f, 0.0f};
  float o_i[3][8];
#pragma unroll
  for (int g = 0; g < 3; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o_i[g][i] = 0.0f;
  }

  const int* bt_row = BT + int64_t(req) * stride_bt;
  const int rel_start = ctx - E + 1;  // kpos >= rel_start has d = ctx - kpos < E!
  const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;

  // Split the loop into TWO clean zero-branch phases:
  //   Phase 1: [s_begin, far_end) where d >= E (ZERO relative bias! 98.4% of 64k context!)
  //   Phase 2: [far_end, s_end)   where d < E  (fused on-the-fly rel . bias[d]!)
  const int far_end = (s_begin < rel_start) ? min(s_end, rel_start) : s_begin;

  // --- Phase 1: d >= E (no bias; streaming loads avoid L2 thrashing on 64k context) ---
  for (int k0 = s_begin; k0 < far_end; k0 += 8) {
    const int kpos = k0 + hw;
    if (kpos < far_end) {
      const int blk = __ldg(bt_row + (kpos >> 4));
      const int off = kpos & 15;
      const __nv_bfloat16* kv_p = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch
                                + int64_t(off) * stride_cn;
      float kv[8], vv[8];
      load8_bf16_cs(kv_p + d0, kv);
      load8_bf16_cs(kv_p + 128 + d0, vv);
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
        const float s = halfwarp_sum16(dot, hw_mask);
        const float m_new = fmaxf(m_i[g], s);
        const float alpha = exp2f(m_i[g] - m_new);
        const float p = exp2f(s - m_new);
        l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
        m_i[g] = m_new;
      }
    }
  }

  // --- Phase 2: d < E (fused on-the-fly rel . bias[d]) ---
  for (int k0 = far_end; k0 < s_end; k0 += 8) {
    const int kpos = k0 + hw;
    if (kpos < s_end) {
      const int blk = __ldg(bt_row + (kpos >> 4));
      const int off = kpos & 15;
      const __nv_bfloat16* kv_p = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch
                                + int64_t(off) * stride_cn;
      const int d = ctx - kpos;
      const float bv = (d >= 0 && d < E) ? __ldg(BIAS + int64_t(d) * 16 + sub) : 0.0f;
      float kv[8], vv[8];
      load8_bf16(kv_p + d0, kv);
      load8_bf16(kv_p + 128 + d0, vv);
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = rel2[g] * bv;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
        const float s = halfwarp_sum16(dot, hw_mask);
        const float m_new = fmaxf(m_i[g], s);
        const float alpha = exp2f(m_i[g] - m_new);
        const float p = exp2f(s - m_new);
        l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
        m_i[g] = m_new;
      }
    }
  }

  // Stage the 8 half-warps' partial (m, l, o) into SMEM and reduce cleanly across hw = 0..7!
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (sub == 0) {
      sm_m[g][hw] = m_i[g];
      sm_l[g][hw] = l_i[g];
    }
    float4* dst = reinterpret_cast<float4*>(&sm_acc[hw][g][d0]);
    dst[0] = make_float4(o_i[g][0], o_i[g][1], o_i[g][2], o_i[g][3]);
    dst[1] = make_float4(o_i[g][4], o_i[g][5], o_i[g][6], o_i[g][7]);
  }
  __syncthreads();

  // All 128 threads participate: thread `tid` owns dimension `tid` (0..127) for all g = 0..2!
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    float M = sm_m[g][0];
#pragma unroll
    for (int h = 1; h < 8; ++h) M = fmaxf(M, sm_m[g][h]);

    float L = 0.0f;
    float num = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const float lh = sm_l[g][h];
      if (lh > 0.0f) {
        const float w = exp2f(sm_m[g][h] - M);
        L = fmaf(lh, w, L);
        num = fmaf(sm_acc[h][g][tid], w, num);
      }
    }

    const int head = kvh * 3 + g;
    if constexpr (S == 1) {
      float sk;
      if constexpr (std::is_same_v<SinkT, __nv_bfloat16>) {
        sk = __bfloat162float(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
      } else {
        sk = SINK[int64_t(q_start) * stride_sink_t + head] * LOG2E;
      }
      const float big = fmaxf(M, sk);
      const float w_o = (L > 0.0f) ? exp2f(M - big) : 0.0f;
      const float w_s = exp2f(sk - big);
      const float den = fmaf(L, w_o, w_s);
      OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = (num * w_o) / den;
    } else {
      const int64_t slot = (int64_t(req) * 24 + head) * S + split;
      if (tid == 0) {
        ML[2 * slot] = M;
        ML[2 * slot + 1] = L;
      }
      ACC[slot * 128 + tid] = num;
    }
  }
  pdl_trigger();
}

// ============================================================================
// Split-KV Reduce Kernel (Grid: (requests, 24), Block: 128 threads = D)
// ============================================================================
template <typename SinkT, int S>
__global__ void __launch_bounds__(128)
inkling_flash_decode_reduce_kernel(
    const float* __restrict__ ML,
    const float* __restrict__ ACC,
    const int* __restrict__ QSL,
    const SinkT* __restrict__ SINK,
    float* __restrict__ OUT,
    int stride_sink_t, int stride_ot, int stride_oh) {
  __shared__ float sm_m[S];
  __shared__ float sm_l[S];
  __shared__ float sm_w[S];

  const int req = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;  // 0..127 (dimension d)

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    pdl_trigger();
    return;
  }

  const int64_t base_slot = (int64_t(req) * 24 + head) * S;
  if (tid < S) {
    sm_m[tid] = ML[2 * (base_slot + tid)];
    sm_l[tid] = ML[2 * (base_slot + tid) + 1];
  }
  __syncthreads();

  float sk;
  if constexpr (std::is_same_v<SinkT, __nv_bfloat16>) {
    sk = __bfloat162float(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
  } else {
    sk = SINK[int64_t(q_start) * stride_sink_t + head] * LOG2E;
  }

  float big = sk;
#pragma unroll
  for (int s = 0; s < S; ++s) big = fmaxf(big, sm_m[s]);

  if (tid < S) {
    sm_w[tid] = (sm_l[tid] > 0.0f) ? exp2f(sm_m[tid] - big) : 0.0f;
  }
  __syncthreads();

  float den = exp2f(sk - big);
  float num = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float w = sm_w[s];
    if (w > 0.0f) {
      den = fmaf(sm_l[s], w, den);
      num = fmaf(ACC[(base_slot + s) * 128 + tid], w, num);
    }
  }
  OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  pdl_trigger();
}

}  // namespace

extern "C" int inkling_flash_decode_g3(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16) return int(cudaErrorInvalidValue);

  auto cp = reinterpret_cast<const __nv_bfloat16*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);

#define LAUNCH_FD(QT, ST, SVAL) do { \
    int err = launch_k(inkling_flash_decode_g3_kernel<QT, ST, SVAL, 16>, \
                       dim3(requests, 8, SVAL), dim3(128), 0, stream, \
                       reinterpret_cast<const QT*>(Q), cp, bt, sq, ql, rl, \
                       reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
                       stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
                       stride_bt, stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, \
                       scale, window, E); \
    if (err || SVAL == 1) return err; \
    return launch_k(inkling_flash_decode_reduce_kernel<ST, SVAL>, \
                    dim3(requests, 24), dim3(128), 0, stream, \
                    ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
                    stride_sink_t, stride_ot, stride_oh); \
  } while (0)

#define DISPATCH_S(QT, ST) \
  if (splits == 1) LAUNCH_FD(QT, ST, 1); \
  if (splits == 4) LAUNCH_FD(QT, ST, 4); \
  if (splits == 8) LAUNCH_FD(QT, ST, 8); \
  if (splits == 16) LAUNCH_FD(QT, ST, 16); \
  if (splits == 32) LAUNCH_FD(QT, ST, 32); \
  if (splits == 64) LAUNCH_FD(QT, ST, 64); \
  return int(cudaErrorInvalidValue);

  if (q_is_bf16) {
    if (sink_is_bf16) { DISPATCH_S(__nv_bfloat16, __nv_bfloat16); }
    else { DISPATCH_S(__nv_bfloat16, float); }
  } else {
    if (sink_is_bf16) { DISPATCH_S(float, __nv_bfloat16); }
    else { DISPATCH_S(float, float); }
  }
#undef DISPATCH_S
#undef LAUNCH_FD
}
