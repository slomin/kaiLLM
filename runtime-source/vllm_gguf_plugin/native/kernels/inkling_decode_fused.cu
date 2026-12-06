// SPDX-License-Identifier: Apache-2.0
// Fused CUDA decode glue kernels for Inkling 2 Mini:
//   1. decode_pre_attn_fused_kernel:
//      Fuses k_conv + v_conv + post_projection(q, k, v, rel) + write_kv into 1 PDL CUDA launch
//      (replaces ~9 launches/layer -> 1 launch/layer = -384 launches/step, zero k/v intermediates!)
//   2. conv_add_2304_kernel:
//      Fuses 4-tap post_conv / ffn_post_conv + residual add into 1 PDL CUDA launch (-184 launches/step!)
//   3. attn_rms_2304_kernel:
//      Fuses 1x or 3x attention RMSNorm -> BF16 into 1 PDL CUDA launch (-96 launches/step!)
//   4. mix_2pass_p1 / mix_2pass_p2:
//      2-pass PDL CUDA depth mix (D=2304, S<=8, nq<=4) with full SM parallelism!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr float INV_SQRT5 = 0.44721359549995793928f;
constexpr float INV_SQRT9 = 0.33333333333333333333f;
constexpr float INV_48 = 1.0f / 48.0f;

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

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

__device__ __forceinline__ float halfwarp_sum16_lo(float v) {
  v += __shfl_xor_sync(0x0000ffffu, v, 8);
  v += __shfl_xor_sync(0x0000ffffu, v, 4);
  v += __shfl_xor_sync(0x0000ffffu, v, 2);
  v += __shfl_xor_sync(0x0000ffffu, v, 1);
  return v;
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(h[0]);
  const float2 f1 = __bfloat1622float2(h[1]);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

__device__ __forceinline__ void load4_f16(const __half* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

template <typename T>
__device__ __forceinline__ void load4_16(const T* p, float (&v)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    load4_bf16(p, v);
  } else {
    load4_f16(p, v);
  }
}

__device__ __forceinline__ void store4_bf16(__nv_bfloat16* p, const float (&v)[4]) {
  __nv_bfloat162 o[2];
  o[0] = __floats2bfloat162_rn(v[0], v[1]);
  o[1] = __floats2bfloat162_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(o);
}

__device__ __forceinline__ void store4_f16(__half* p, const float (&v)[4]) {
  __half2 o[2];
  o[0] = __floats2half2_rn(v[0], v[1]);
  o[1] = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = *reinterpret_cast<const uint2*>(o);
}

template <typename T>
__device__ __forceinline__ void store4_16(T* p, const float (&v)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    store4_bf16(p, v);
  } else {
    store4_f16(p, v);
  }
}

__device__ __forceinline__ float read_elem(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float read_elem(const __half* p) { return __half2float(*p); }
__device__ __forceinline__ float read_elem(const float* p) { return *p; }
__device__ __forceinline__ void write_elem(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
__device__ __forceinline__ void write_elem(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void write_elem(float* p, float v) { *p = v; }
template <typename StT>
__device__ __forceinline__ float round_st(float v) {
  if constexpr (std::is_same_v<StT, __nv_bfloat16>) return __bfloat162float(__float2bfloat16_rn(v));
  if constexpr (std::is_same_v<StT, __half>) return __half2float(__float2half_rn(v));
  return v;
}

// ============================================================================
// 1. SUPER-FUSED k_conv + v_conv + post_projection(q,k,v,rel) + write_kv
//    Grid: (T, 32), Block: 32 (1 warp per CTA)
//      blockIdx.y in 0..23  -> Q head h + REL head h
//      blockIdx.y in 24..31 -> KV head kvh (K conv+clip+write_kv + V conv+rms+write_kv)
// ============================================================================
template <typename ActT, typename StT, bool HasDyn, bool Full>
__global__ void __launch_bounds__(32)
decode_pre_attn_fused_kernel(
    const ActT* __restrict__ Q_in, int stride_qin,
    const ActT* __restrict__ KP_in, int stride_kp,
    const ActT* __restrict__ VP_in, int stride_vp,
    const ActT* __restrict__ REL_in, int stride_relin,
    const ActT* __restrict__ DK_in, int stride_dk,
    const ActT* __restrict__ DV_in, int stride_dv,
    const float* __restrict__ K_CONV,
    const float* __restrict__ V_CONV,
    const float* __restrict__ Q_CLIP,
    const float* __restrict__ REL_CLIP,
    const float* __restrict__ TAU,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const void* __restrict__ SIDX, int stride_sidx, int sidx_is_i64,
    ActT* __restrict__ CACHE, int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    const int64_t* __restrict__ SLOT_MAP,
    float* __restrict__ Q_out,
    float* __restrict__ REL_out,
    float qk_clip, float rel_clip_thr, float eps) {
  const int t = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31

  pdl_wait();

  if (b < 24) {
    // --- Query head h = b (128 dims -> 4 dims/lane) + REL head h = b (16 dims -> lanes 0..15) ---
    const int h = b;
    const int d0 = lane * 4;
    float qv[4];
    load4_16(Q_in + int64_t(t) * stride_qin + h * 128 + d0, qv);
    const float4 qc = *reinterpret_cast<const float4*>(Q_CLIP + h * 128 + d0);
    qv[0] *= qc.x; qv[1] *= qc.y; qv[2] *= qc.z; qv[3] *= qc.w;
    const float ss_q = warp_sum32(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
    float sq = fminf(1.0f, qk_clip / (sqrtf(ss_q) + 1.0e-6f));
    const float tau_v = Full ? __ldg(TAU + t) : 1.0f;
    sq *= tau_v;
    *reinterpret_cast<float4*>(Q_out + (int64_t(t) * 24 + h) * 128 + d0) =
        make_float4(qv[0] * sq, qv[1] * sq, qv[2] * sq, qv[3] * sq);

    if (lane < 16) {
      float rv = read_elem(REL_in + int64_t(t) * stride_relin + h * 16 + lane);
      rv *= __ldg(REL_CLIP + h * 16 + lane);
      const float ss_r = halfwarp_sum16_lo(rv * rv);
      float sr = fminf(1.0f, rel_clip_thr / (sqrtf(ss_r) + 1.0e-6f));
      sr *= tau_v;
      REL_out[(int64_t(t) * 24 + h) * 16 + lane] = rv * sr;
    }
    pdl_trigger();
    return;
  }

  // --- KV head kvh = b - 24 (K: 128 dims, V: 128 dims) ---
  const int kvh = b - 24;
  const int64_t sidx = sidx_is_i64
      ? reinterpret_cast<const int64_t*>(SIDX)[int64_t(t) * stride_sidx]
      : int64_t(reinterpret_cast<const int32_t*>(SIDX)[int64_t(t) * stride_sidx]);
  const int64_t slot = SLOT_MAP[t];
  const int c0 = kvh * 128 + lane * 4;
  constexpr float conv_scale = HasDyn ? INV_SQRT9 : INV_SQRT5;

  // Dynamic taps for this KV head (4 lags), shared across all 32 lanes
  float dkt[4], dvt[4];
  if constexpr (HasDyn) {
    load4_16(DK_in + int64_t(t) * stride_dk + kvh * 4, dkt);
    load4_16(DV_in + int64_t(t) * stride_dv + kvh * 4, dvt);
  }

  // --- K: 4-tap conv (offset 0) + clip_rows(qk_clip) + direct 16-bit store to KV cache ---
  float kxin[4];
  load4_16(KP_in + int64_t(t) * stride_kp + c0, kxin);
  float kv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    const float x = kxin[i];
    const float4 w = *reinterpret_cast<const float4*>(K_CONV + c * 4);
    StT* stp = ST + sidx * stride_sb + int64_t(c) * stride_sc;
    const float h2 = read_elem(stp + 2 * stride_sk);
    const float h1 = read_elem(stp + 1 * stride_sk);
    const float h0 = read_elem(stp + 0 * stride_sk);
    float acc = x * w.w;
    if constexpr (HasDyn) acc = fmaf(x, dkt[0], acc);
    acc = fmaf(h2, w.z, acc);
    if constexpr (HasDyn) acc = fmaf(h2, dkt[1], acc);
    acc = fmaf(h1, w.y, acc);
    if constexpr (HasDyn) acc = fmaf(h1, dkt[2], acc);
    acc = fmaf(h0, w.x, acc);
    if constexpr (HasDyn) acc = fmaf(h0, dkt[3], acc);
    write_elem(stp + 2 * stride_sk, x);
    write_elem(stp + 1 * stride_sk, h2);
    write_elem(stp + 0 * stride_sk, h1);
    kv[i] = (x + acc) * conv_scale;
  }
  const float ss_k = warp_sum32(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
  const float sk = fminf(1.0f, qk_clip / (sqrtf(ss_k) + 1.0e-6f));
#pragma unroll
  for (int i = 0; i < 4; ++i) kv[i] *= sk;

  // --- V: 4-tap conv (offset 1024) + rms(eps) + direct 16-bit store to KV cache ---
  float vxin[4];
  load4_16(VP_in + int64_t(t) * stride_vp + c0, vxin);
  float vv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    const float x = vxin[i];
    const float4 w = *reinterpret_cast<const float4*>(V_CONV + c * 4);
    StT* stp = ST + sidx * stride_sb + int64_t(1024 + c) * stride_sc;
    const float h2 = read_elem(stp + 2 * stride_sk);
    const float h1 = read_elem(stp + 1 * stride_sk);
    const float h0 = read_elem(stp + 0 * stride_sk);
    float acc = x * w.w;
    if constexpr (HasDyn) acc = fmaf(x, dvt[0], acc);
    acc = fmaf(h2, w.z, acc);
    if constexpr (HasDyn) acc = fmaf(h2, dvt[1], acc);
    acc = fmaf(h1, w.y, acc);
    if constexpr (HasDyn) acc = fmaf(h1, dvt[2], acc);
    acc = fmaf(h0, w.x, acc);
    if constexpr (HasDyn) acc = fmaf(h0, dvt[3], acc);
    write_elem(stp + 2 * stride_sk, x);
    write_elem(stp + 1 * stride_sk, h2);
    write_elem(stp + 0 * stride_sk, h1);
    vv[i] = (x + acc) * conv_scale;
  }
  const float ss_v = warp_sum32(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3]);
  const float inv_v = rsqrtf(ss_v * (1.0f / 128.0f) + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) vv[i] *= inv_v;

  if (slot >= 0) {
    const int64_t blk = slot >> 4;
    const int64_t off = slot & 15;
    ActT* dst = CACHE + blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn;
    store4_16(dst + lane * 4, kv);
    store4_16(dst + 128 + lane * 4, vv);
  }
  pdl_trigger();
}

// ============================================================================
// 2. Fused 4-tap Static Conv (C=2304) + Optional Residual Add
//    Grid: (T, 9), Block: 256 (exact 2304 channels)
// ============================================================================
template <typename InT, typename StT, bool HasRes>
__global__ void __launch_bounds__(256)
conv_add_2304_kernel(
    const InT* __restrict__ X, int stride_x,
    const float* __restrict__ W,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk,
    const void* __restrict__ SIDX, int stride_sidx, int sidx_is_i64,
    const float* __restrict__ RES, int stride_res,
    float* __restrict__ OUT, int offset) {
  const int t = blockIdx.x;
  const int c = blockIdx.y * 256 + threadIdx.x;  // 0..2303

  pdl_wait();

  const int64_t sidx = sidx_is_i64
      ? reinterpret_cast<const int64_t*>(SIDX)[int64_t(t) * stride_sidx]
      : int64_t(reinterpret_cast<const int32_t*>(SIDX)[int64_t(t) * stride_sidx]);
  const float x = read_elem(X + int64_t(t) * stride_x + c);
  const float4 w = *reinterpret_cast<const float4*>(W + c * 4);
  StT* stp = ST + sidx * stride_sb + int64_t(offset + c) * stride_sc;
  const float h2 = read_elem(stp + 2 * stride_sk);
  const float h1 = read_elem(stp + 1 * stride_sk);
  const float h0 = read_elem(stp + 0 * stride_sk);
  float acc = x * w.w;
  acc = fmaf(h2, w.z, acc);
  acc = fmaf(h1, w.y, acc);
  acc = fmaf(h0, w.x, acc);
  write_elem(stp + 2 * stride_sk, x);
  write_elem(stp + 1 * stride_sk, h2);
  write_elem(stp + 0 * stride_sk, h1);
  float y = (x + acc) * INV_SQRT5;
  if constexpr (HasRes) {
    y += RES[int64_t(t) * stride_res + c];
  }
  OUT[int64_t(t) * 2304 + c] = y;
  pdl_trigger();
}

// ============================================================================
// 1b. SUPER-FUSED Verify / Spec-Graph Pre-Attn (k_conv + v_conv + post_proj + write_kv)
//     Supports ConvGraphMetadata (verify + prefill requests in one CUDA graph!)
//     Grid: (max(T, num_reqs), 32), Block: 32
// ============================================================================
template <typename ActT, typename StT, bool HasDyn, bool Full>
__global__ void __launch_bounds__(32)
verify_pre_attn_fused_kernel(
    const ActT* __restrict__ Q_in, int stride_qin,
    const ActT* __restrict__ KP_in, int stride_kp,
    const ActT* __restrict__ VP_in, int stride_vp,
    const ActT* __restrict__ REL_in, int stride_relin,
    const ActT* __restrict__ DK_in, int stride_dk,
    const ActT* __restrict__ DV_in, int stride_dv,
    const float* __restrict__ K_CONV,
    const float* __restrict__ V_CONV,
    const float* __restrict__ Q_CLIP,
    const float* __restrict__ REL_CLIP,
    const float* __restrict__ TAU,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk, int width,
    const void* __restrict__ SLOTS, int stride_slots, int slots_is_i64,
    const int* __restrict__ OFFSETS,
    const int* __restrict__ SEQ,
    const int* __restrict__ ACCEPTED,
    const uint8_t* __restrict__ VERIFY,
    ActT* __restrict__ CACHE, int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    const int64_t* __restrict__ SLOT_MAP,
    float* __restrict__ Q_out,
    float* __restrict__ REL_out,
    float qk_clip, float rel_clip_thr, float eps,
    int T, int num_reqs) {
  const int bx = blockIdx.x;
  const int b = blockIdx.y;
  const int lane = threadIdx.x;

  pdl_wait();

  if (b < 24) {
    if (bx >= T) {
      pdl_trigger();
      return;
    }
    const int t = bx;
    const int h = b;
    const int d0 = lane * 4;
    float qv[4];
    load4_16(Q_in + int64_t(t) * stride_qin + h * 128 + d0, qv);
    const float4 qc = *reinterpret_cast<const float4*>(Q_CLIP + h * 128 + d0);
    qv[0] *= qc.x; qv[1] *= qc.y; qv[2] *= qc.z; qv[3] *= qc.w;
    const float ss_q = warp_sum32(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3]);
    float sq = fminf(1.0f, qk_clip / (sqrtf(ss_q) + 1.0e-6f));
    const float tau_v = Full ? __ldg(TAU + t) : 1.0f;
    sq *= tau_v;
    *reinterpret_cast<float4*>(Q_out + (int64_t(t) * 24 + h) * 128 + d0) =
        make_float4(qv[0] * sq, qv[1] * sq, qv[2] * sq, qv[3] * sq);

    if (lane < 16) {
      float rv = read_elem(REL_in + int64_t(t) * stride_relin + h * 16 + lane);
      rv *= __ldg(REL_CLIP + h * 16 + lane);
      const float ss_r = halfwarp_sum16_lo(rv * rv);
      float sr = fminf(1.0f, rel_clip_thr / (sqrtf(ss_r) + 1.0e-6f));
      sr *= tau_v;
      REL_out[(int64_t(t) * 24 + h) * 16 + lane] = rv * sr;
    }
    pdl_trigger();
    return;
  }

  if (bx >= num_reqs) {
    pdl_trigger();
    return;
  }
  const int r = bx;
  const int kvh = b - 24;
  const int start = OFFSETS[r];
  const int qlen = OFFSETS[r + 1] - start;
  const int64_t sidx = slots_is_i64
      ? reinterpret_cast<const int64_t*>(SLOTS)[int64_t(r) * stride_slots]
      : int64_t(reinterpret_cast<const int32_t*>(SLOTS)[int64_t(r) * stride_slots]);
  if (qlen <= 0 || sidx <= 0) {
    pdl_trigger();
    return;
  }
  const bool has_init = (SEQ[r] > qlen);
  const bool is_verify = (VERIFY != nullptr && VERIFY[r] != 0);
  int hist = 0;
  if (is_verify && ACCEPTED != nullptr) {
    const int a = ACCEPTED[r] - 1;
    const int mx_h = width - 3;
    hist = a < 0 ? 0 : (a > mx_h ? mx_h : a);
  }

  const int c0 = kvh * 128 + lane * 4;
  constexpr float conv_scale = HasDyn ? INV_SQRT9 : INV_SQRT5;

  float4 wk[4], wv[4];
  float kh0[4], kh1[4], kh2[4];
  float vh0[4], vh1[4], vh2[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + i;
    wk[i] = *reinterpret_cast<const float4*>(K_CONV + c * 4);
    wv[i] = *reinterpret_cast<const float4*>(V_CONV + c * 4);
    StT* kstp = ST + sidx * stride_sb + int64_t(c) * stride_sc;
    StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c) * stride_sc;
    if (has_init) {
      kh0[i] = read_elem(kstp + int64_t(hist + 0) * stride_sk);
      kh1[i] = read_elem(kstp + int64_t(hist + 1) * stride_sk);
      kh2[i] = read_elem(kstp + int64_t(hist + 2) * stride_sk);
      vh0[i] = read_elem(vstp + int64_t(hist + 0) * stride_sk);
      vh1[i] = read_elem(vstp + int64_t(hist + 1) * stride_sk);
      vh2[i] = read_elem(vstp + int64_t(hist + 2) * stride_sk);
    } else {
      kh0[i] = kh1[i] = kh2[i] = 0.0f;
      vh0[i] = vh1[i] = vh2[i] = 0.0f;
    }
    if (is_verify) {
      write_elem(kstp + 0 * stride_sk, kh1[i]);
      write_elem(kstp + 1 * stride_sk, kh2[i]);
      write_elem(vstp + 0 * stride_sk, vh1[i]);
      write_elem(vstp + 1 * stride_sk, vh2[i]);
    }
  }

  for (int pos = 0; pos < qlen; ++pos) {
    const int t = start + pos;
    if (t >= T) break;
    float dkt[4], dvt[4];
    if constexpr (HasDyn) {
      load4_16(DK_in + int64_t(t) * stride_dk + kvh * 4, dkt);
      load4_16(DV_in + int64_t(t) * stride_dv + kvh * 4, dvt);
    }

    float kxin[4], kv[4];
    load4_16(KP_in + int64_t(t) * stride_kp + c0, kxin);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = kxin[i];
      const float4 w = wk[i];
      float acc = x * w.w;
      if constexpr (HasDyn) acc = fmaf(x, dkt[0], acc);
      acc = fmaf(kh2[i], w.z, acc);
      if constexpr (HasDyn) acc = fmaf(kh2[i], dkt[1], acc);
      acc = fmaf(kh1[i], w.y, acc);
      if constexpr (HasDyn) acc = fmaf(kh1[i], dkt[2], acc);
      acc = fmaf(kh0[i], w.x, acc);
      if constexpr (HasDyn) acc = fmaf(kh0[i], dkt[3], acc);
      kv[i] = (x + acc) * conv_scale;
      kh0[i] = kh1[i];
      kh1[i] = kh2[i];
      kh2[i] = is_verify ? round_st<StT>(x) : x;
      if (is_verify && (2 + pos < width)) {
        StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
        write_elem(kstp + int64_t(2 + pos) * stride_sk, x);
      }
    }
    const float ss_k = warp_sum32(kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3]);
    const float sk = fminf(1.0f, qk_clip / (sqrtf(ss_k) + 1.0e-6f));
#pragma unroll
    for (int i = 0; i < 4; ++i) kv[i] *= sk;

    float vxin[4], vv[4];
    load4_16(VP_in + int64_t(t) * stride_vp + c0, vxin);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float x = vxin[i];
      const float4 w = wv[i];
      float acc = x * w.w;
      if constexpr (HasDyn) acc = fmaf(x, dvt[0], acc);
      acc = fmaf(vh2[i], w.z, acc);
      if constexpr (HasDyn) acc = fmaf(vh2[i], dvt[1], acc);
      acc = fmaf(vh1[i], w.y, acc);
      if constexpr (HasDyn) acc = fmaf(vh1[i], dvt[2], acc);
      acc = fmaf(vh0[i], w.x, acc);
      if constexpr (HasDyn) acc = fmaf(vh0[i], dvt[3], acc);
      vv[i] = (x + acc) * conv_scale;
      vh0[i] = vh1[i];
      vh1[i] = vh2[i];
      vh2[i] = is_verify ? round_st<StT>(x) : x;
      if (is_verify && (2 + pos < width)) {
        StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
        write_elem(vstp + int64_t(2 + pos) * stride_sk, x);
      }
    }
    const float ss_v = warp_sum32(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3]);
    const float inv_v = rsqrtf(ss_v * (1.0f / 128.0f) + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) vv[i] *= inv_v;

    const int64_t kv_slot = SLOT_MAP[t];
    if (kv_slot >= 0) {
      const int64_t blk = kv_slot >> 4;
      const int64_t off = kv_slot & 15;
      ActT* dst = CACHE + blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn;
      store4_16(dst + lane * 4, kv);
      store4_16(dst + 128 + lane * 4, vv);
    }
  }

  if (is_verify) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
      StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
      for (int col = 2 + qlen; col < width; ++col) {
        write_elem(kstp + int64_t(col) * stride_sk, 0.0f);
        write_elem(vstp + int64_t(col) * stride_sk, 0.0f);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      StT* kstp = ST + sidx * stride_sb + int64_t(c0 + i) * stride_sc;
      StT* vstp = ST + sidx * stride_sb + int64_t(1024 + c0 + i) * stride_sc;
      write_elem(kstp + 0 * stride_sk, kh0[i]);
      write_elem(kstp + 1 * stride_sk, kh1[i]);
      write_elem(kstp + 2 * stride_sk, kh2[i]);
      write_elem(vstp + 0 * stride_sk, vh0[i]);
      write_elem(vstp + 1 * stride_sk, vh1[i]);
      write_elem(vstp + 2 * stride_sk, vh2[i]);
      for (int col = 3; col < width; ++col) {
        write_elem(kstp + int64_t(col) * stride_sk, 0.0f);
        write_elem(vstp + int64_t(col) * stride_sk, 0.0f);
      }
    }
  }
  pdl_trigger();
}

// ============================================================================
// 2b. Fused Verify / Spec-Graph 4-tap Static Conv (C=2304) + Optional Residual Add
//     Grid: (num_reqs + 1, 9), Block: 256
// ============================================================================
template <typename InT, typename StT, bool HasRes>
__global__ void __launch_bounds__(256)
verify_conv_add_2304_kernel(
    const InT* __restrict__ X, int stride_x,
    const float* __restrict__ W,
    StT* __restrict__ ST, int64_t stride_sb, int64_t stride_sc, int64_t stride_sk, int width,
    const void* __restrict__ SLOTS, int stride_slots, int slots_is_i64,
    const int* __restrict__ OFFSETS,
    const int* __restrict__ SEQ,
    const int* __restrict__ ACCEPTED,
    const uint8_t* __restrict__ VERIFY,
    const float* __restrict__ RES, int stride_res,
    float* __restrict__ OUT, int offset, int T, int num_reqs) {
  const int r = blockIdx.x;
  const int c = blockIdx.y * 256 + threadIdx.x;

  pdl_wait();

  if (r == num_reqs) {
    const int t_end = OFFSETS[num_reqs] < 0 ? 0 : OFFSETS[num_reqs];
    for (int t = t_end; t < T; ++t) {
      OUT[int64_t(t) * 2304 + c] = HasRes ? RES[int64_t(t) * stride_res + c] : 0.0f;
    }
    pdl_trigger();
    return;
  }

  const int start = OFFSETS[r];
  const int qlen = OFFSETS[r + 1] - start;
  if (qlen <= 0) {
    pdl_trigger();
    return;
  }
  const int64_t sidx = slots_is_i64
      ? reinterpret_cast<const int64_t*>(SLOTS)[int64_t(r) * stride_slots]
      : int64_t(reinterpret_cast<const int32_t*>(SLOTS)[int64_t(r) * stride_slots]);
  const bool live_slot = (sidx > 0);
  const bool has_init = live_slot && (SEQ[r] > qlen);
  const bool is_verify = (VERIFY != nullptr && VERIFY[r] != 0);
  int hist = 0;
  if (is_verify && ACCEPTED != nullptr) {
    const int a = ACCEPTED[r] - 1;
    const int mx_h = width - 3;
    hist = a < 0 ? 0 : (a > mx_h ? mx_h : a);
  }

  const float4 w = *reinterpret_cast<const float4*>(W + c * 4);
  StT* stp = live_slot ? (ST + sidx * stride_sb + int64_t(offset + c) * stride_sc) : nullptr;
  float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
  if (has_init) {
    h0 = read_elem(stp + int64_t(hist + 0) * stride_sk);
    h1 = read_elem(stp + int64_t(hist + 1) * stride_sk);
    h2 = read_elem(stp + int64_t(hist + 2) * stride_sk);
  }
  if (live_slot && is_verify) {
    write_elem(stp + 0 * stride_sk, h1);
    write_elem(stp + 1 * stride_sk, h2);
  }

  for (int pos = 0; pos < qlen; ++pos) {
    const int t = start + pos;
    if (t >= T) break;
    const float x = read_elem(X + int64_t(t) * stride_x + c);
    float acc = x * w.w;
    acc = fmaf(h2, w.z, acc);
    acc = fmaf(h1, w.y, acc);
    acc = fmaf(h0, w.x, acc);
    float y = (x + acc) * INV_SQRT5;
    if constexpr (HasRes) {
      y += RES[int64_t(t) * stride_res + c];
    }
    OUT[int64_t(t) * 2304 + c] = y;
    h0 = h1;
    h1 = h2;
    h2 = is_verify ? round_st<StT>(x) : x;
    if (live_slot && is_verify && (2 + pos < width)) {
      write_elem(stp + int64_t(2 + pos) * stride_sk, x);
    }
  }

  if (live_slot) {
    if (is_verify) {
      for (int col = 2 + qlen; col < width; ++col) {
        write_elem(stp + int64_t(col) * stride_sk, 0.0f);
      }
    } else {
      write_elem(stp + 0 * stride_sk, h0);
      write_elem(stp + 1 * stride_sk, h1);
      write_elem(stp + 2 * stride_sk, h2);
      for (int col = 3; col < width; ++col) {
        write_elem(stp + int64_t(col) * stride_sk, 0.0f);
      }
    }
  }
  pdl_trigger();
}

// ============================================================================
// 3. Fused 1x or 3x Attention RMSNorm -> BF16 / FP16 (D=2304)
//    Grid: (T, N_IN), Block: 288 (9 warps, 8 dims/thread via float4)
// ============================================================================
template <typename OutT, int N_IN>
__global__ void __launch_bounds__(288)
attn_rms_2304_kernel(
    const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    int st0, int st1, int st2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    OutT* __restrict__ o0, OutT* __restrict__ o1, OutT* __restrict__ o2,
    float eps) {
  __shared__ float sm[9];
  const int t = blockIdx.x;
  const int j = blockIdx.y;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  const float* xp = (j == 0) ? x0 : (j == 1 ? x1 : x2);
  const int st = (j == 0) ? st0 : (j == 1 ? st1 : st2);
  const float* wp = (j == 0) ? w0 : (j == 1 ? w1 : w2);
  OutT* op = (j == 0) ? o0 : (j == 1 ? o1 : o2);

  pdl_wait();

  const float4 xa = *reinterpret_cast<const float4*>(xp + int64_t(t) * st + d0);
  const float4 xb = *reinterpret_cast<const float4*>(xp + int64_t(t) * st + d0 + 4);
  const float4 wa = *reinterpret_cast<const float4*>(wp + d0);
  const float4 wb = *reinterpret_cast<const float4*>(wp + d0 + 4);

  float ss = xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w
           + xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;
  ss = warp_sum32(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int ww = 0; ww < 9; ++ww) tot += sm[ww];
  const float inv = rsqrtf(tot * (1.0f / 2304.0f) + eps);

  if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
    __nv_bfloat162 ob[4];
    ob[0] = __floats2bfloat162_rn(xa.x * inv * wa.x, xa.y * inv * wa.y);
    ob[1] = __floats2bfloat162_rn(xa.z * inv * wa.z, xa.w * inv * wa.w);
    ob[2] = __floats2bfloat162_rn(xb.x * inv * wb.x, xb.y * inv * wb.y);
    ob[3] = __floats2bfloat162_rn(xb.z * inv * wb.z, xb.w * inv * wb.w);
    *reinterpret_cast<uint4*>(op + int64_t(t) * 2304 + d0) = *reinterpret_cast<const uint4*>(ob);
  } else {
    __half2 ob[4];
    ob[0] = __floats2half2_rn(xa.x * inv * wa.x, xa.y * inv * wa.y);
    ob[1] = __floats2half2_rn(xa.z * inv * wa.z, xa.w * inv * wa.w);
    ob[2] = __floats2half2_rn(xb.x * inv * wb.x, xb.y * inv * wb.y);
    ob[3] = __floats2half2_rn(xb.z * inv * wb.z, xb.w * inv * wb.w);
    *reinterpret_cast<uint4*>(op + int64_t(t) * 2304 + d0) = *reinterpret_cast<const uint4*>(ob);
  }
  pdl_trigger();
}

// ============================================================================
// 4. 2-Pass PDL Depth Mix (D=2304, S<=8, NQ<=4)
//    Pass 1: Grid (T, S), Block 288 -> inv_rms[t, s] & scores[t, q, s]
//    Pass 2: Grid (T, 9), Block 256 -> out[t, q, d]
// ============================================================================
struct MixPtrs {
  const float* p[8];
  int st[8];
};

template <int NQ>
__global__ void __launch_bounds__(288)
mix_p1_kernel(MixPtrs sp, const float* __restrict__ Q, float* __restrict__ INV_RMS, float* __restrict__ SCORES) {
  __shared__ float sm[1 + NQ][9];
  const int t = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = tid * 8;

  pdl_wait();

  const float* xp = sp.p[s] + int64_t(t) * sp.st[s] + d0;
  const float4 xa = *reinterpret_cast<const float4*>(xp);
  const float4 xb = *reinterpret_cast<const float4*>(xp + 4);
  float ss = xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w
           + xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;
  ss = warp_sum32(ss);
  if (lane == 0) sm[0][warp] = ss;

#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    const float4 qa = *reinterpret_cast<const float4*>(Q + q * 2304 + d0);
    const float4 qb = *reinterpret_cast<const float4*>(Q + q * 2304 + d0 + 4);
    float dot = xa.x * qa.x + xa.y * qa.y + xa.z * qa.z + xa.w * qa.w
              + xb.x * qb.x + xb.y * qb.y + xb.z * qb.z + xb.w * qb.w;
    dot = warp_sum32(dot);
    if (lane == 0) sm[1 + q][warp] = dot;
  }
  __syncthreads();

  if (tid == 0) {
    float tot_ss = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 9; ++ww) tot_ss += sm[0][ww];
    const float inv = rsqrtf(tot_ss * (1.0f / 2304.0f) + 1.0e-6f);
    INV_RMS[t * 8 + s] = inv;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      float tot_d = 0.0f;
#pragma unroll
      for (int ww = 0; ww < 9; ++ww) tot_d += sm[1 + q][ww];
      SCORES[(t * 4 + q) * 8 + s] = tot_d * inv * INV_48;
    }
  }
  pdl_trigger();
}

template <int NQ>
__global__ void __launch_bounds__(256)
mix_p2_kernel(MixPtrs sp, int S, const float* __restrict__ INV_RMS, const float* __restrict__ SCORES,
              float* __restrict__ OUT) {
  __shared__ float sw[NQ][8];
  const int t = blockIdx.x;
  const int d = blockIdx.y * 256 + threadIdx.x;

  pdl_wait();

  if (threadIdx.x < NQ) {
    const int q = threadIdx.x;
    float mx = -1.0e30f;
    float sc[8];
    for (int s = 0; s < S; ++s) {
      sc[s] = SCORES[(t * 4 + q) * 8 + s];
      mx = fmaxf(mx, sc[s]);
    }
    float sum = 0.0f;
    for (int s = 0; s < S; ++s) {
      sc[s] = expf(sc[s] - mx);
      sum += sc[s];
    }
    const float inv_sum = 1.0f / sum;
    for (int s = 0; s < S; ++s) {
      sw[q][s] = sc[s] * inv_sum * INV_RMS[t * 8 + s];
    }
  }
  __syncthreads();

  float acc[NQ];
#pragma unroll
  for (int q = 0; q < NQ; ++q) acc[q] = 0.0f;
  for (int s = 0; s < S; ++s) {
    const float xv = sp.p[s][int64_t(t) * sp.st[s] + d];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
      acc[q] = fmaf(sw[q][s], xv, acc[q]);
    }
  }
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    OUT[(int64_t(t) * NQ + q) * 2304 + d] = acc[q];
  }
  pdl_trigger();
}

template <typename ActT>
int run_decode_pre_attn_fused(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
#define LAUNCH_PA(STT, HD, FL) \
  return launch_k(decode_pre_attn_fused_kernel<ActT, STT, HD, FL>, dim3(T, 32), dim3(32), 0, stream, \
                  reinterpret_cast<const ActT*>(q_in), stride_qin, \
                  reinterpret_cast<const ActT*>(kp_in), stride_kp, \
                  reinterpret_cast<const ActT*>(vp_in), stride_vp, \
                  reinterpret_cast<const ActT*>(rel_in), stride_relin, \
                  reinterpret_cast<const ActT*>(dk_in), stride_dk, \
                  reinterpret_cast<const ActT*>(dv_in), stride_dv, \
                  reinterpret_cast<const float*>(k_conv), reinterpret_cast<const float*>(v_conv), \
                  reinterpret_cast<const float*>(q_clip), reinterpret_cast<const float*>(rel_clip), \
                  reinterpret_cast<const float*>(tau), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), \
                  sidx, stride_sidx, sidx_is_i64, \
                  reinterpret_cast<ActT*>(cache), int64_t(stride_cb), int64_t(stride_ch), int64_t(stride_cn), \
                  reinterpret_cast<const int64_t*>(slot_map), \
                  reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(rel_out), \
                  qk_clip, rel_clip_thr, eps)
  if (st_is_16) {
    if (has_dyn) {
      if (is_full) { LAUNCH_PA(ActT, true, true); }
      else { LAUNCH_PA(ActT, true, false); }
    } else {
      if (is_full) { LAUNCH_PA(ActT, false, true); }
      else { LAUNCH_PA(ActT, false, false); }
    }
  } else {
    if (has_dyn) {
      if (is_full) { LAUNCH_PA(float, true, true); }
      else { LAUNCH_PA(float, true, false); }
    } else {
      if (is_full) { LAUNCH_PA(float, false, true); }
      else { LAUNCH_PA(float, false, false); }
    }
  }
#undef LAUNCH_PA
}

template <typename OutT>
int run_attn_rms_2304(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    float eps, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || (n_in != 1 && n_in != 3)) return int(cudaErrorInvalidValue);
  if (T > 16) {
    if (n_in == 1) {
      attn_rms_2304_kernel<OutT, 1><<<dim3(T, 1), dim3(288), 0, stream>>>(
          reinterpret_cast<const float*>(x0), nullptr, nullptr, st0, 0, 0,
          reinterpret_cast<const float*>(w0), nullptr, nullptr,
          reinterpret_cast<OutT*>(o0), nullptr, nullptr, eps);
      return int(cudaGetLastError());
    }
    attn_rms_2304_kernel<OutT, 3><<<dim3(T, 3), dim3(288), 0, stream>>>(
        reinterpret_cast<const float*>(x0), reinterpret_cast<const float*>(x1), reinterpret_cast<const float*>(x2),
        st0, st1, st2,
        reinterpret_cast<const float*>(w0), reinterpret_cast<const float*>(w1), reinterpret_cast<const float*>(w2),
        reinterpret_cast<OutT*>(o0), reinterpret_cast<OutT*>(o1), reinterpret_cast<OutT*>(o2),
        eps);
    return int(cudaGetLastError());
  }
  if (n_in == 1) {
    return launch_k(attn_rms_2304_kernel<OutT, 1>, dim3(T, 1), dim3(288), 0, stream,
                    reinterpret_cast<const float*>(x0), nullptr, nullptr, st0, 0, 0,
                    reinterpret_cast<const float*>(w0), nullptr, nullptr,
                    reinterpret_cast<OutT*>(o0), nullptr, nullptr, eps);
  }
  return launch_k(attn_rms_2304_kernel<OutT, 3>, dim3(T, 3), dim3(288), 0, stream,
                  reinterpret_cast<const float*>(x0), reinterpret_cast<const float*>(x1), reinterpret_cast<const float*>(x2),
                  st0, st1, st2,
                  reinterpret_cast<const float*>(w0), reinterpret_cast<const float*>(w1), reinterpret_cast<const float*>(w2),
                  reinterpret_cast<OutT*>(o0), reinterpret_cast<OutT*>(o1), reinterpret_cast<OutT*>(o2),
                  eps);
}

template <typename ActT>
int run_verify_pre_attn_fused(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || num_reqs < 1 || width < 3) return int(cudaErrorInvalidValue);
  const int gx = T > num_reqs ? T : num_reqs;
#define LAUNCH_VPA(STT, HD, FL) \
  return launch_k(verify_pre_attn_fused_kernel<ActT, STT, HD, FL>, dim3(gx, 32), dim3(32), 0, stream, \
                  reinterpret_cast<const ActT*>(q_in), stride_qin, \
                  reinterpret_cast<const ActT*>(kp_in), stride_kp, \
                  reinterpret_cast<const ActT*>(vp_in), stride_vp, \
                  reinterpret_cast<const ActT*>(rel_in), stride_relin, \
                  reinterpret_cast<const ActT*>(dk_in), stride_dk, \
                  reinterpret_cast<const ActT*>(dv_in), stride_dv, \
                  reinterpret_cast<const float*>(k_conv), reinterpret_cast<const float*>(v_conv), \
                  reinterpret_cast<const float*>(q_clip), reinterpret_cast<const float*>(rel_clip), \
                  reinterpret_cast<const float*>(tau), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), width, \
                  slots, stride_slots, slots_is_i64, \
                  reinterpret_cast<const int*>(offsets), reinterpret_cast<const int*>(seq), \
                  reinterpret_cast<const int*>(accepted), reinterpret_cast<const uint8_t*>(verify), \
                  reinterpret_cast<ActT*>(cache), int64_t(stride_cb), int64_t(stride_ch), int64_t(stride_cn), \
                  reinterpret_cast<const int64_t*>(slot_map), \
                  reinterpret_cast<float*>(q_out), reinterpret_cast<float*>(rel_out), \
                  qk_clip, rel_clip_thr, eps, T, num_reqs)
  if (st_is_16) {
    if (has_dyn) {
      if (is_full) { LAUNCH_VPA(ActT, true, true); }
      else { LAUNCH_VPA(ActT, true, false); }
    } else {
      if (is_full) { LAUNCH_VPA(ActT, false, true); }
      else { LAUNCH_VPA(ActT, false, false); }
    }
  } else {
    if (has_dyn) {
      if (is_full) { LAUNCH_VPA(float, true, true); }
      else { LAUNCH_VPA(float, true, false); }
    } else {
      if (is_full) { LAUNCH_VPA(float, false, true); }
      else { LAUNCH_VPA(float, false, false); }
    }
  }
#undef LAUNCH_VPA
}

}  // namespace

extern "C" int inkling_decode_pre_attn_fused(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  return run_decode_pre_attn_fused<__nv_bfloat16>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_bf16, stride_sb, stride_sc, stride_sk, sidx, stride_sidx, sidx_is_i64,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, stream_pointer);
}

extern "C" int inkling_decode_pre_attn_fused_f16(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_f16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, void* stream_pointer) {
  return run_decode_pre_attn_fused<__half>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_f16, stride_sb, stride_sc, stride_sk, sidx, stride_sidx, sidx_is_i64,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, stream_pointer);
}

extern "C" int inkling_conv_add_2304(
    const void* x, int x_is_bf16, int stride_x,
    const void* w,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk,
    const void* sidx, int stride_sidx, int sidx_is_i64,
    const void* res, int stride_res,
    void* out, int offset, int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1) return int(cudaErrorInvalidValue);
  const bool has_res = (res != nullptr);
#define LAUNCH_CA(INT, STT, HR) \
  return launch_k(conv_add_2304_kernel<INT, STT, HR>, dim3(T, 9), dim3(256), 0, stream, \
                  reinterpret_cast<const INT*>(x), stride_x, \
                  reinterpret_cast<const float*>(w), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), \
                  sidx, stride_sidx, sidx_is_i64, \
                  reinterpret_cast<const float*>(res), stride_res, \
                  reinterpret_cast<float*>(out), offset)
#define DISPATCH_ST_CA(INT) \
  if (st_is_bf16 == 1) { \
    if (has_res) { LAUNCH_CA(INT, __nv_bfloat16, true); } else { LAUNCH_CA(INT, __nv_bfloat16, false); } \
  } else if (st_is_bf16 == 2) { \
    if (has_res) { LAUNCH_CA(INT, __half, true); } else { LAUNCH_CA(INT, __half, false); } \
  } else { \
    if (has_res) { LAUNCH_CA(INT, float, true); } else { LAUNCH_CA(INT, float, false); } \
  }
  if (x_is_bf16 == 1) { DISPATCH_ST_CA(__nv_bfloat16); }
  else if (x_is_bf16 == 2) { DISPATCH_ST_CA(__half); }
  else { DISPATCH_ST_CA(float); }
#undef DISPATCH_ST_CA
#undef LAUNCH_CA
}

extern "C" int inkling_attn_rms_2304(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    float eps, int T, void* stream_pointer) {
  return run_attn_rms_2304<__nv_bfloat16>(
      n_in, x0, x1, x2, st0, st1, st2, w0, w1, w2, o0, o1, o2, eps, T, stream_pointer);
}

extern "C" int inkling_attn_rms_2304_f16(
    int n_in,
    const void* x0, const void* x1, const void* x2, int st0, int st1, int st2,
    const void* w0, const void* w1, const void* w2,
    void* o0, void* o1, void* o2,
    float eps, int T, void* stream_pointer) {
  return run_attn_rms_2304<__half>(
      n_in, x0, x1, x2, st0, st1, st2, w0, w1, w2, o0, o1, o2, eps, T, stream_pointer);
}

extern "C" int inkling_mix_2pass(
    const void* const* ptrs, const int* strides, int S,
    const void* query, int nq, void* inv_rms, void* scores, void* out,
    int T, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 64 || S < 1 || S > 8 || nq < 1 || nq > 4) return int(cudaErrorInvalidValue);
  MixPtrs sp;
  for (int s = 0; s < 8; ++s) {
    sp.p[s] = (s < S) ? reinterpret_cast<const float*>(ptrs[s]) : nullptr;
    sp.st[s] = (s < S) ? strides[s] : 0;
  }
  auto qp = reinterpret_cast<const float*>(query);
  auto ip = reinterpret_cast<float*>(inv_rms);
  auto scp = reinterpret_cast<float*>(scores);
  auto op = reinterpret_cast<float*>(out);
#define LAUNCH_MIX(NQ) do { \
    int err = launch_k(mix_p1_kernel<NQ>, dim3(T, S), dim3(288), 0, stream, sp, qp, ip, scp); \
    if (err) return err; \
    return launch_k(mix_p2_kernel<NQ>, dim3(T, 9), dim3(256), 0, stream, sp, S, ip, scp, op); \
  } while (0)
  if (nq == 1) LAUNCH_MIX(1);
  if (nq == 2) LAUNCH_MIX(2);
  if (nq == 3) LAUNCH_MIX(3);
  LAUNCH_MIX(4);
#undef LAUNCH_MIX
}

extern "C" int inkling_verify_pre_attn_fused(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  return run_verify_pre_attn_fused<__nv_bfloat16>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_bf16, stride_sb, stride_sc, stride_sk, width,
      slots, stride_slots, slots_is_i64, offsets, seq, accepted, verify,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, num_reqs, stream_pointer);
}

extern "C" int inkling_verify_pre_attn_fused_f16(
    const void* q_in, int stride_qin,
    const void* kp_in, int stride_kp,
    const void* vp_in, int stride_vp,
    const void* rel_in, int stride_relin,
    const void* dk_in, int stride_dk,
    const void* dv_in, int stride_dv,
    const void* k_conv, const void* v_conv,
    const void* q_clip, const void* rel_clip, const void* tau,
    void* st, int st_is_f16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    void* cache, long long stride_cb, long long stride_ch, long long stride_cn,
    const void* slot_map,
    void* q_out, void* rel_out,
    float qk_clip, float rel_clip_thr, float eps,
    int has_dyn, int is_full, int T, int num_reqs, void* stream_pointer) {
  return run_verify_pre_attn_fused<__half>(
      q_in, stride_qin, kp_in, stride_kp, vp_in, stride_vp, rel_in, stride_relin,
      dk_in, stride_dk, dv_in, stride_dv, k_conv, v_conv, q_clip, rel_clip, tau,
      st, st_is_f16, stride_sb, stride_sc, stride_sk, width,
      slots, stride_slots, slots_is_i64, offsets, seq, accepted, verify,
      cache, stride_cb, stride_ch, stride_cn, slot_map, q_out, rel_out,
      qk_clip, rel_clip_thr, eps, has_dyn, is_full, T, num_reqs, stream_pointer);
}

extern "C" int inkling_verify_conv_add_2304(
    const void* x, int x_is_bf16, int stride_x,
    const void* w,
    void* st, int st_is_bf16, long long stride_sb, long long stride_sc, long long stride_sk, int width,
    const void* slots, int stride_slots, int slots_is_i64,
    const void* offsets, const void* seq, const void* accepted, const void* verify,
    const void* res, int stride_res,
    void* out, int offset, int T, int num_reqs, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || num_reqs < 1 || width < 3) return int(cudaErrorInvalidValue);
  const bool has_res = (res != nullptr);
#define LAUNCH_VCA(INT, STT, HR) \
  return launch_k(verify_conv_add_2304_kernel<INT, STT, HR>, dim3(num_reqs + 1, 9), dim3(256), 0, stream, \
                  reinterpret_cast<const INT*>(x), stride_x, \
                  reinterpret_cast<const float*>(w), \
                  reinterpret_cast<STT*>(st), int64_t(stride_sb), int64_t(stride_sc), int64_t(stride_sk), width, \
                  slots, stride_slots, slots_is_i64, \
                  reinterpret_cast<const int*>(offsets), reinterpret_cast<const int*>(seq), \
                  reinterpret_cast<const int*>(accepted), reinterpret_cast<const uint8_t*>(verify), \
                  reinterpret_cast<const float*>(res), stride_res, \
                  reinterpret_cast<float*>(out), offset, T, num_reqs)
#define DISPATCH_ST_VCA(INT) \
  if (st_is_bf16 == 1) { \
    if (has_res) { LAUNCH_VCA(INT, __nv_bfloat16, true); } else { LAUNCH_VCA(INT, __nv_bfloat16, false); } \
  } else if (st_is_bf16 == 2) { \
    if (has_res) { LAUNCH_VCA(INT, __half, true); } else { LAUNCH_VCA(INT, __half, false); } \
  } else { \
    if (has_res) { LAUNCH_VCA(INT, float, true); } else { LAUNCH_VCA(INT, float, false); } \
  }
  if (x_is_bf16 == 1) { DISPATCH_ST_VCA(__nv_bfloat16); }
  else if (x_is_bf16 == 2) { DISPATCH_ST_VCA(__half); }
  else { DISPATCH_ST_VCA(float); }
#undef DISPATCH_ST_VCA
#undef LAUNCH_VCA
}
