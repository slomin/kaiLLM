// SPDX-License-Identifier: Apache-2.0
// Blackwell CUDA fused glue kernels for Inkling-2-Mini (exact FP32 math):
//   1. inkling_depth_mix_f32: single-pass register depth mix (S<=8, NQ<=4, D=2304), 1 launch
//   2. inkling_ctrl_native_batch: lossless native repacked Q8_0 (int8+half) & BF16 loop controllers (1 or 3 ctrls)
//   3. inkling_rms_pair_cuda / inkling_rms3_bf16_cuda: vectorized float4 RMSNorm
//   4. inkling_router_top8_cuda: PDL-chained 128-CTA router GEMV + exact top-8 + float64-recip norm
//   5. inkling_post_proj_write_kv_cuda: single kernel fusing q/k/rel clip, v RMS, tau, and KV cache write
//   6. inkling_gate_attn_cuda: vectorized att * sigmoid(gate) -> bf16

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#else
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_trigger() {}
#endif

template <typename Kernel, typename... Args>
int launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
#if CUDART_VERSION >= 12000
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kernel, args...));
#else
  kernel<<<grid, block, smem, stream>>>(args...);
  return int(cudaGetLastError());
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float4& out) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float2 f0 = __bfloat1622float2(h[0]);
  float2 f1 = __bfloat1622float2(h[1]);
  out = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* dst, const float4& v) {
  __nv_bfloat162 h[2];
  h[0] = __floats2bfloat162_rn(v.x, v.y);
  h[1] = __floats2bfloat162_rn(v.z, v.w);
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(h);
}

// ============================================================================
// 1. Single-pass register depth mix (D = 2304, S <= 8, NQ <= 4)
//    Grid: (T,)  Block: 576 threads (18 warps), each thread holds float4/state
// ============================================================================
template <int S_MAX, int NQ_MAX>
__global__ void __launch_bounds__(576)
inkling_depth_mix_kernel(
    const float* p0, const float* p1, const float* p2, const float* p3,
    const float* p4, const float* p5, const float* p6, const float* p7,
    const float* __restrict__ query,  // [NQ, 2304]
    float* __restrict__ out,          // [T, NQ, 2304]
    int64_t stride_p, int64_t stride_q, int64_t stride_ot, int64_t stride_oq,
    int S, int NQ, float eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int col = tid * 4;
  const float* ptrs[8] = {p0, p1, p2, p3, p4, p5, p6, p7};

  float4 qv[NQ_MAX];
#pragma unroll
  for (int q = 0; q < NQ_MAX; ++q) {
    if (q < NQ) qv[q] = *reinterpret_cast<const float4*>(query + q * stride_q + col);
  }

  float4 xv[S_MAX];
  __shared__ float sm_ss[18][8];
  __shared__ float sm_dots[18][4][8];
  __shared__ float sm_wts[4][8];

  pdl_wait();

  for (int s = 0; s < S; ++s) {
    float4 x = *reinterpret_cast<const float4*>(ptrs[s] + int64_t(t) * stride_p + col);
    xv[s] = x;
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    ss = warp_sum(ss);
    if (lane == 0) sm_ss[warp][s] = ss;
#pragma unroll
    for (int q = 0; q < NQ_MAX; ++q) {
      if (q < NQ) {
        float d = x.x * qv[q].x + x.y * qv[q].y + x.z * qv[q].z + x.w * qv[q].w;
        d = warp_sum(d);
        if (lane == 0) sm_dots[warp][q][s] = d;
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    __shared__ float sm_rs[8];
    if (lane < S) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 18; ++w) tot += sm_ss[w][lane];
      sm_rs[lane] = rsqrtf(tot * (1.f / 2304.f) + eps);
    }
    __syncwarp();
    const float inv_sqrt_d = rsqrtf(2304.f);
    if (lane < NQ) {
      float sc[8];
      float mx = -1e30f;
      for (int s = 0; s < S; ++s) {
        float dsum = 0.f;
#pragma unroll
        for (int w = 0; w < 18; ++w) dsum += sm_dots[w][lane][s];
        sc[s] = dsum * sm_rs[s] * inv_sqrt_d;
        mx = fmaxf(mx, sc[s]);
      }
      float den = 0.f;
      float ex[8];
      for (int s = 0; s < S; ++s) {
        ex[s] = expf(sc[s] - mx);
        den += ex[s];
      }
      float inv_den = 1.f / den;
      for (int s = 0; s < S; ++s) {
        sm_wts[lane][s] = ex[s] * inv_den * sm_rs[s];
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int q = 0; q < NQ_MAX; ++q) {
    if (q < NQ) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int s = 0; s < S; ++s) {
        float w = sm_wts[q][s];
        acc.x = fmaf(w, xv[s].x, acc.x);
        acc.y = fmaf(w, xv[s].y, acc.y);
        acc.z = fmaf(w, xv[s].z, acc.z);
        acc.w = fmaf(w, xv[s].w, acc.w);
      }
      *reinterpret_cast<float4*>(out + int64_t(t) * stride_ot + q * stride_oq + col) = acc;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 2. Native Lossless Q8_0 / BF16 Loop Controllers (D = 2304, rank = 64)
// ============================================================================
__device__ __forceinline__ float dot_row_native_2304(
    const float* __restrict__ vec,
    const void* __restrict__ w_ptr,
    const __half* __restrict__ d_ptr,
    int is_q8, int row, int col_offset, int stride_cols,
    float& ss_acc) {
  float acc = 0.f;
  if (is_q8) {
    const int8_t* qs_row = reinterpret_cast<const int8_t*>(w_ptr) + int64_t(row) * stride_cols + col_offset;
    const __half* d_row = d_ptr + int64_t(row) * (stride_cols >> 5) + (col_offset >> 5);
    for (int ch = threadIdx.x; ch < 144; ch += blockDim.x) {
      const int c = ch * 16;
      const float sc = __half2float(__ldg(d_row + (ch >> 1)));
      const int4 q4 = *reinterpret_cast<const int4*>(qs_row + c);
      const float4 x0 = *reinterpret_cast<const float4*>(vec + c);
      const float4 x1 = *reinterpret_cast<const float4*>(vec + c + 4);
      const float4 x2 = *reinterpret_cast<const float4*>(vec + c + 8);
      const float4 x3 = *reinterpret_cast<const float4*>(vec + c + 12);
      ss_acc += (x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w)
              + (x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w)
              + (x2.x*x2.x + x2.y*x2.y + x2.z*x2.z + x2.w*x2.w)
              + (x3.x*x3.x + x3.y*x3.y + x3.z*x3.z + x3.w*x3.w);
      float sub = 0.f;
      sub = fmaf(float(int8_t(q4.x & 0xff)), x0.x, sub);
      sub = fmaf(float(int8_t((q4.x >> 8) & 0xff)), x0.y, sub);
      sub = fmaf(float(int8_t((q4.x >> 16) & 0xff)), x0.z, sub);
      sub = fmaf(float(int8_t((q4.x >> 24) & 0xff)), x0.w, sub);
      sub = fmaf(float(int8_t(q4.y & 0xff)), x1.x, sub);
      sub = fmaf(float(int8_t((q4.y >> 8) & 0xff)), x1.y, sub);
      sub = fmaf(float(int8_t((q4.y >> 16) & 0xff)), x1.z, sub);
      sub = fmaf(float(int8_t((q4.y >> 24) & 0xff)), x1.w, sub);
      sub = fmaf(float(int8_t(q4.z & 0xff)), x2.x, sub);
      sub = fmaf(float(int8_t((q4.z >> 8) & 0xff)), x2.y, sub);
      sub = fmaf(float(int8_t((q4.z >> 16) & 0xff)), x2.z, sub);
      sub = fmaf(float(int8_t((q4.z >> 24) & 0xff)), x2.w, sub);
      sub = fmaf(float(int8_t(q4.w & 0xff)), x3.x, sub);
      sub = fmaf(float(int8_t((q4.w >> 8) & 0xff)), x3.y, sub);
      sub = fmaf(float(int8_t((q4.w >> 16) & 0xff)), x3.z, sub);
      sub = fmaf(float(int8_t((q4.w >> 24) & 0xff)), x3.w, sub);
      acc = fmaf(sub, sc, acc);
    }
  } else {
    const __nv_bfloat16* w_row = reinterpret_cast<const __nv_bfloat16*>(w_ptr) + int64_t(row) * stride_cols + col_offset;
    for (int ch = threadIdx.x; ch < 288; ch += blockDim.x) {
      const int c = ch * 8;
      const uint4 raw = *reinterpret_cast<const uint4*>(w_row + c);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float4 x0 = *reinterpret_cast<const float4*>(vec + c);
      const float4 x1 = *reinterpret_cast<const float4*>(vec + c + 4);
      ss_acc += (x0.x*x0.x + x0.y*x0.y + x0.z*x0.z + x0.w*x0.w)
              + (x1.x*x1.x + x1.y*x1.y + x1.z*x1.z + x1.w*x1.w);
      float2 w0 = __bfloat1622float2(h[0]);
      float2 w1 = __bfloat1622float2(h[1]);
      float2 w2 = __bfloat1622float2(h[2]);
      float2 w3 = __bfloat1622float2(h[3]);
      acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
      acc = fmaf(w1.x, x0.z, acc); acc = fmaf(w1.y, x0.w, acc);
      acc = fmaf(w2.x, x1.x, acc); acc = fmaf(w2.y, x1.y, acc);
      acc = fmaf(w3.x, x1.z, acc); acc = fmaf(w3.y, x1.w, acc);
    }
  }
  return acc;
}

struct CtrlDesc {
  const float* cur;
  int64_t stride_cur;
  const float* msg;
  int64_t stride_msg;
  const void* down_w;
  const __half* down_d;
  int down_q8;
  const void* gain_w;
  const __half* gain_d;
  int gain_q8;
  const void* forget_w;
  const __half* forget_d;
  int forget_q8;
  float* out;
  int64_t stride_out;
};

struct CtrlBatch3 {
  CtrlDesc c[3];
};

__global__ void __launch_bounds__(128)
inkling_ctrl_down_batch_kernel(CtrlBatch3 batch, float* __restrict__ G, int n_ctrls, int rank, float eps) {
  const int cid = blockIdx.x / rank;
  const int r = blockIdx.x % rank;
  const int t = blockIdx.y;
  if (cid >= n_ctrls) return;
  const CtrlDesc& cd = batch.c[cid];

  pdl_wait();

  const float* cur_row = cd.cur + int64_t(t) * cd.stride_cur;
  const float* msg_row = cd.msg + int64_t(t) * cd.stride_msg;
  float ss_c = 0.f, ss_m = 0.f;
  float ac = dot_row_native_2304(cur_row, cd.down_w, cd.down_d, cd.down_q8, r, 0, 4608, ss_c);
  float am = dot_row_native_2304(msg_row, cd.down_w, cd.down_d, cd.down_q8, r, 2304, 4608, ss_m);

  ac = warp_sum(ac); am = warp_sum(am);
  ss_c = warp_sum(ss_c); ss_m = warp_sum(ss_m);
  __shared__ float sm[4][4];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sm[0][warp] = ac; sm[1][warp] = am;
    sm[2][warp] = ss_c; sm[3][warp] = ss_m;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot_ac = sm[0][0] + sm[0][1] + sm[0][2] + sm[0][3];
    float tot_am = sm[1][0] + sm[1][1] + sm[1][2] + sm[1][3];
    float tot_sc = sm[2][0] + sm[2][1] + sm[2][2] + sm[2][3];
    float tot_sm = sm[3][0] + sm[3][1] + sm[3][2] + sm[3][3];
    float rc = rsqrtf(tot_sc * (1.f / 2304.f) + eps);
    float rm = rsqrtf(tot_sm * (1.f / 2304.f) + eps);
    G[(int64_t(t) * n_ctrls + cid) * rank + r] = tot_ac * rc + tot_am * rm;
  }
  pdl_trigger();
}

__device__ __forceinline__ float dot_rank64_native(
    const float* __restrict__ sm_g,
    const void* __restrict__ w_ptr,
    const __half* __restrict__ d_ptr,
    int is_q8, int n) {
  float sum = 0.f;
  if (is_q8) {
    const int8_t* qs = reinterpret_cast<const int8_t*>(w_ptr) + int64_t(n) * 64;
    const __half* dp = d_ptr + int64_t(n) * 2;
    const float d0 = __half2float(__ldg(dp));
    const float d1 = __half2float(__ldg(dp + 1));
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int4 q4 = *reinterpret_cast<const int4*>(qs + k * 16);
      const float* gp = sm_g + k * 16;
      s0 = fmaf(float(int8_t(q4.x & 0xff)), gp[0], s0);
      s0 = fmaf(float(int8_t((q4.x >> 8) & 0xff)), gp[1], s0);
      s0 = fmaf(float(int8_t((q4.x >> 16) & 0xff)), gp[2], s0);
      s0 = fmaf(float(int8_t((q4.x >> 24) & 0xff)), gp[3], s0);
      s0 = fmaf(float(int8_t(q4.y & 0xff)), gp[4], s0);
      s0 = fmaf(float(int8_t((q4.y >> 8) & 0xff)), gp[5], s0);
      s0 = fmaf(float(int8_t((q4.y >> 16) & 0xff)), gp[6], s0);
      s0 = fmaf(float(int8_t((q4.y >> 24) & 0xff)), gp[7], s0);
      s0 = fmaf(float(int8_t(q4.z & 0xff)), gp[8], s0);
      s0 = fmaf(float(int8_t((q4.z >> 8) & 0xff)), gp[9], s0);
      s0 = fmaf(float(int8_t((q4.z >> 16) & 0xff)), gp[10], s0);
      s0 = fmaf(float(int8_t((q4.z >> 24) & 0xff)), gp[11], s0);
      s0 = fmaf(float(int8_t(q4.w & 0xff)), gp[12], s0);
      s0 = fmaf(float(int8_t((q4.w >> 8) & 0xff)), gp[13], s0);
      s0 = fmaf(float(int8_t((q4.w >> 16) & 0xff)), gp[14], s0);
      s0 = fmaf(float(int8_t((q4.w >> 24) & 0xff)), gp[15], s0);
    }
#pragma unroll
    for (int k = 2; k < 4; ++k) {
      const int4 q4 = *reinterpret_cast<const int4*>(qs + k * 16);
      const float* gp = sm_g + k * 16;
      s1 = fmaf(float(int8_t(q4.x & 0xff)), gp[0], s1);
      s1 = fmaf(float(int8_t((q4.x >> 8) & 0xff)), gp[1], s1);
      s1 = fmaf(float(int8_t((q4.x >> 16) & 0xff)), gp[2], s1);
      s1 = fmaf(float(int8_t((q4.x >> 24) & 0xff)), gp[3], s1);
      s1 = fmaf(float(int8_t(q4.y & 0xff)), gp[4], s1);
      s1 = fmaf(float(int8_t((q4.y >> 8) & 0xff)), gp[5], s1);
      s1 = fmaf(float(int8_t((q4.y >> 16) & 0xff)), gp[6], s1);
      s1 = fmaf(float(int8_t((q4.y >> 24) & 0xff)), gp[7], s1);
      s1 = fmaf(float(int8_t(q4.z & 0xff)), gp[8], s1);
      s1 = fmaf(float(int8_t((q4.z >> 8) & 0xff)), gp[9], s1);
      s1 = fmaf(float(int8_t((q4.z >> 16) & 0xff)), gp[10], s1);
      s1 = fmaf(float(int8_t((q4.z >> 24) & 0xff)), gp[11], s1);
      s1 = fmaf(float(int8_t(q4.w & 0xff)), gp[12], s1);
      s1 = fmaf(float(int8_t((q4.w >> 8) & 0xff)), gp[13], s1);
      s1 = fmaf(float(int8_t((q4.w >> 16) & 0xff)), gp[14], s1);
      s1 = fmaf(float(int8_t((q4.w >> 24) & 0xff)), gp[15], s1);
    }
    sum = s0 * d0 + s1 * d1;
  } else {
    const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_ptr) + int64_t(n) * 64;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4 raw = *reinterpret_cast<const uint4*>(w + k * 8);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float* gp = sm_g + k * 8;
      float2 w0 = __bfloat1622float2(h[0]);
      float2 w1 = __bfloat1622float2(h[1]);
      float2 w2 = __bfloat1622float2(h[2]);
      float2 w3 = __bfloat1622float2(h[3]);
      sum = fmaf(w0.x, gp[0], sum); sum = fmaf(w0.y, gp[1], sum);
      sum = fmaf(w1.x, gp[2], sum); sum = fmaf(w1.y, gp[3], sum);
      sum = fmaf(w2.x, gp[4], sum); sum = fmaf(w2.y, gp[5], sum);
      sum = fmaf(w3.x, gp[6], sum); sum = fmaf(w3.y, gp[7], sum);
    }
  }
  return sum;
}

// Grid: (72 * n_ctrls, T), Block: 32 threads (1 warp = 32 output channels -> 72 * 32 = 2304!)
__global__ void __launch_bounds__(32)
inkling_ctrl_out_batch_kernel(CtrlBatch3 batch, const float* __restrict__ G, int n_ctrls, int rank) {
  const int cid = blockIdx.x / 72;
  const int blk_n = blockIdx.x % 72;
  const int t = blockIdx.y;
  if (cid >= n_ctrls) return;
  const CtrlDesc& cd = batch.c[cid];

  __shared__ float sm_g[64];
  pdl_wait();
  const int64_t g_base = (int64_t(t) * n_ctrls + cid) * rank;
  sm_g[threadIdx.x] = G[g_base + threadIdx.x];
  sm_g[threadIdx.x + 32] = G[g_base + threadIdx.x + 32];
  __syncwarp();

  const int n = blk_n * 32 + threadIdx.x;
  const float ga = tanhf(dot_rank64_native(sm_g, cd.gain_w, cd.gain_d, cd.gain_q8, n));
  const float fo = tanhf(dot_rank64_native(sm_g, cd.forget_w, cd.forget_d, cd.forget_q8, n));
  const float c = cd.cur[int64_t(t) * cd.stride_cur + n];
  const float m = cd.msg[int64_t(t) * cd.stride_msg + n];
  cd.out[int64_t(t) * cd.stride_out + n] = c - fo * c + ga * m;
  pdl_trigger();
}

// ============================================================================
// 3. Vectorized RMSNorm kernels (D = 2304, 576 threads = 18 warps, float4)
// ============================================================================
__global__ void __launch_bounds__(576)
inkling_rms_pair_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out_f32, __nv_bfloat16* __restrict__ out_bf16,
    int64_t stride_x, float eps) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int col = tid * 4;
  const float4 wv = *reinterpret_cast<const float4*>(w + col);
  pdl_wait();
  const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * stride_x + col);
  float ss = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
  ss = warp_sum(ss);
  __shared__ float sm[18];
  const int warp = tid >> 5, lane = tid & 31;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  __shared__ float inv_rms;
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) tot += sm[i];
    inv_rms = rsqrtf(tot * (1.f / 2304.f) + eps);
  }
  __syncthreads();
  const float r = inv_rms;
  float4 y = make_float4(xv.x * r * wv.x, xv.y * r * wv.y, xv.z * r * wv.z, xv.w * r * wv.w);
  if (out_f32) *reinterpret_cast<float4*>(out_f32 + int64_t(t) * 2304 + col) = y;
  if (out_bf16) store_bf16x4(out_bf16 + int64_t(t) * 2304 + col, y);
  pdl_trigger();
}

__global__ void __launch_bounds__(576)
inkling_rms3_bf16_kernel(
    const float* x0, const float* x1, const float* x2,
    int64_t sx0, int64_t sx1, int64_t sx2,
    const float* w0, const float* w1, const float* w2,
    __nv_bfloat16* y0, __nv_bfloat16* y1, __nv_bfloat16* y2,
    float eps) {
  const int idx = blockIdx.x;
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int col = tid * 4;
  const float* x = (idx == 0) ? x0 : (idx == 1 ? x1 : x2);
  const int64_t sx = (idx == 0) ? sx0 : (idx == 1 ? sx1 : sx2);
  const float* w = (idx == 0) ? w0 : (idx == 1 ? w1 : w2);
  __nv_bfloat16* y = (idx == 0) ? y0 : (idx == 1 ? y1 : y2);

  const float4 wv = *reinterpret_cast<const float4*>(w + col);
  pdl_wait();
  const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * sx + col);
  float ss = xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w;
  ss = warp_sum(ss);
  __shared__ float sm[18];
  const int warp = tid >> 5, lane = tid & 31;
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  __shared__ float inv_rms;
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) tot += sm[i];
    inv_rms = rsqrtf(tot * (1.f / 2304.f) + eps);
  }
  __syncthreads();
  const float r = inv_rms;
  float4 out = make_float4(xv.x * r * wv.x, xv.y * r * wv.y, xv.z * r * wv.z, xv.w * r * wv.w);
  store_bf16x4(y + int64_t(t) * 2304 + col, out);
  pdl_trigger();
}

// ============================================================================
// 4. Router GEMV (128 CTAs/token -> 1,500 GB/s) + PDL-chained Top-8 + Norm*w_scale
// ============================================================================
__global__ void __launch_bounds__(128)
inkling_router_gemv_kernel(
    const float* __restrict__ h,
    const float* __restrict__ router,
    float* __restrict__ logits,
    int64_t stride_h) {
  const int e = blockIdx.x;
  const int t = blockIdx.y;
  const float* w_row = router + int64_t(e) * 2304;
  pdl_wait();
  const float* x_row = h + int64_t(t) * stride_h;
  float acc = 0.f;
  for (int c = threadIdx.x * 4; c < 2304; c += 512) {
    float4 xv = *reinterpret_cast<const float4*>(x_row + c);
    float4 wv = *reinterpret_cast<const float4*>(w_row + c);
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
    acc = fmaf(xv.z, wv.z, acc);
    acc = fmaf(xv.w, wv.w, acc);
  }
  acc = warp_sum(acc);
  __shared__ float sm[4];
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    logits[int64_t(t) * 128 + e] = sm[0] + sm[1] + sm[2] + sm[3];
  }
  pdl_trigger();
}

__global__ void __launch_bounds__(128)
inkling_router_top8_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ ids,
    float* __restrict__ weights,
    float w_scale, int k_keep) {
  const int t = blockIdx.x;
  const int e = threadIdx.x;
  const float b = bias ? __ldg(bias + e) : 0.f;
  pdl_wait();
  const float lg = logits[int64_t(t) * 128 + e];
  const float prob = 1.f / (1.f + expf(-lg));
  float score = prob + b;

  __shared__ float sm_val[4];
  __shared__ int sm_idx[4];
  __shared__ int top_e[8];
  __shared__ float top_p[8];

  const int warp = e >> 5;
  const int lane = e & 31;

  for (int k = 0; k < k_keep; ++k) {
    float v = score;
    int idx = e;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, off);
      int oi = __shfl_xor_sync(0xffffffffu, idx, off);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      sm_val[warp] = v;
      sm_idx[warp] = idx;
    }
    __syncthreads();
    if (e == 0) {
      float bv = sm_val[0];
      int bi = sm_idx[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (sm_val[w] > bv || (sm_val[w] == bv && sm_idx[w] < bi)) {
          bv = sm_val[w];
          bi = sm_idx[w];
        }
      }
      top_e[k] = bi;
    }
    __syncthreads();
    if (e == top_e[k]) {
      top_p[k] = prob;
      score = -1e30f;
    }
    __syncthreads();
  }

  if (e < k_keep) {
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i < k_keep) sum += top_p[i];
    }
    float recip = float(1.0 / (double(sum) + 1e-20));
    ids[int64_t(t) * k_keep + e] = top_e[e];
    weights[int64_t(t) * k_keep + e] = top_p[e] * recip * w_scale;
  }
  pdl_trigger();
}

// ============================================================================
// 5. Fused post_projection + write_kv (replaces 8 kernels x 48 visits!)
// ============================================================================
__global__ void __launch_bounds__(128)
inkling_post_proj_write_kv_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ rel_in,
    const float* __restrict__ q_clip,
    const float* __restrict__ rel_clip,
    const float* __restrict__ tau,
    const int64_t* __restrict__ slot_map,
    __nv_bfloat16* __restrict__ cache,
    __nv_bfloat16* __restrict__ q_out,
    float* __restrict__ rel_out,
    __nv_bfloat16* __restrict__ k_contig,
    __nv_bfloat16* __restrict__ v_contig,
    int64_t stride_q, int64_t stride_k, int64_t stride_v, int64_t stride_rel,
    int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int page_size, float qk_clip_thr, float rel_clip_thr, float eps, int full) {
  const int bid = blockIdx.x;
  const int t = blockIdx.y;
  const int d = threadIdx.x;
  const int warp = d >> 5;
  const int lane = d & 31;
  __shared__ float sm[4];

  pdl_wait();

  if (bid < 24) {
    const int h = bid;
    float x = __bfloat162float(q_in[int64_t(t) * stride_q + h * 128 + d]) * q_clip[h * 128 + d];
    float ss = warp_sum(x * x);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float sc = fminf(1.f, qk_clip_thr / (sqrtf(tot) + 1e-6f));
    if (full) sc *= tau[t];
    q_out[(int64_t(t) * 24 + h) * 128 + d] = __float2bfloat16_rn(x * sc);
  } else if (bid < 32) {
    const int kvh = bid - 24;
    float x = k_in[int64_t(t) * stride_k + kvh * 128 + d];
    float ss = warp_sum(x * x);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float sc = fminf(1.f, qk_clip_thr / (sqrtf(tot) + 1e-6f));
    __nv_bfloat16 bv = __float2bfloat16_rn(x * sc);
    const int64_t slot = slot_map[t];
    if (slot >= 0) {
      const int64_t blk = slot / page_size;
      const int64_t off = slot % page_size;
      cache[blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn + d] = bv;
    }
    if (k_contig) k_contig[(int64_t(t) * 8 + kvh) * 128 + d] = bv;
  } else if (bid < 40) {
    const int kvh = bid - 32;
    float x = v_in[int64_t(t) * stride_v + kvh * 128 + d];
    float ss = warp_sum(x * x);
    if (lane == 0) sm[warp] = ss;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float sc = rsqrtf(tot * (1.f / 128.f) + eps);
    __nv_bfloat16 bv = __float2bfloat16_rn(x * sc);
    const int64_t slot = slot_map[t];
    if (slot >= 0) {
      const int64_t blk = slot / page_size;
      const int64_t off = slot % page_size;
      cache[blk * stride_cb + int64_t(kvh) * stride_ch + off * stride_cn + 128 + d] = bv;
    }
    if (v_contig) v_contig[(int64_t(t) * 8 + kvh) * 128 + d] = bv;
  } else if (d < 16) {
    const int h = bid - 40;
    float x = __bfloat162float(rel_in[int64_t(t) * stride_rel + h * 16 + d]) * rel_clip[h * 16 + d];
    float ss = x * x;
    ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
    ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
    float sc = fminf(1.f, rel_clip_thr / (sqrtf(ss) + 1e-6f));
    if (full) sc *= tau[t];
    rel_out[(int64_t(t) * 24 + h) * 16 + d] = x * sc;
  }
  pdl_trigger();
}

// ============================================================================
// 6. Fused gate_attn: out_bf16 = bf16(att_f32 * sigmoid(gate_bf16))
// ============================================================================
__global__ void __launch_bounds__(256)
inkling_gate_attn_kernel(
    const float* __restrict__ att,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int n_vec4) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_vec4) return;
  pdl_wait();
  const float4 a = *reinterpret_cast<const float4*>(att + int64_t(idx) * 4);
  float4 g;
  load_bf16x4(gate + int64_t(idx) * 4, g);
  float4 y;
  y.x = a.x / (1.f + expf(-g.x));
  y.y = a.y / (1.f + expf(-g.y));
  y.z = a.z / (1.f + expf(-g.z));
  y.w = a.w / (1.f + expf(-g.w));
  store_bf16x4(out + int64_t(idx) * 4, y);
  pdl_trigger();
}

// ============================================================================
// 7. Tiny BF16 GEMV/GEMM (K=2304, N<=128, T<=32): sink_proj / k_conv_proj / v_conv_proj
//    Grid: (N,)  Block: 288 threads (9 warps), 1 uint4 weight load per thread
// ============================================================================
__global__ void __launch_bounds__(288)
inkling_bf16_tiny_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,  // [T, 2304]
    const __nv_bfloat16* __restrict__ w,  // [N, 2304]
    __nv_bfloat16* __restrict__ out,      // [T, N]
    int64_t stride_x, int T, int N) {
  __shared__ float sm[4][9];
  const int n = blockIdx.x;
  const int tid = threadIdx.x;  // 0..287
  const int warp = tid >> 5;    // 0..8
  const int lane = tid & 31;

  // Preload weights before PDL wait so weight fetch overlaps with upstream RMS/proj
  const uint4 wr = *reinterpret_cast<const uint4*>(w + int64_t(n) * 2304 + tid * 8);
  const __nv_bfloat162* wh = reinterpret_cast<const __nv_bfloat162*>(&wr);
  float2 wf0 = __bfloat1622float2(wh[0]);
  float2 wf1 = __bfloat1622float2(wh[1]);
  float2 wf2 = __bfloat1622float2(wh[2]);
  float2 wf3 = __bfloat1622float2(wh[3]);

  pdl_wait();

  for (int t0 = 0; t0 < T; t0 += 4) {
    const int rem = (T - t0 < 4) ? (T - t0) : 4;
    float acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      if (dt < rem) {
        const uint4 xr = *reinterpret_cast<const uint4*>(x + int64_t(t0 + dt) * stride_x + tid * 8);
        const __nv_bfloat162* xh = reinterpret_cast<const __nv_bfloat162*>(&xr);
        float2 xf0 = __bfloat1622float2(xh[0]);
        float2 xf1 = __bfloat1622float2(xh[1]);
        float2 xf2 = __bfloat1622float2(xh[2]);
        float2 xf3 = __bfloat1622float2(xh[3]);
        acc[dt] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y, fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                  fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y, fmaf(xf3.x, wf3.x, xf3.y * wf3.y)))))));
      }
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      if (dt < rem) {
        float s = warp_sum(acc[dt]);
        if (lane == 0) sm[dt][warp] = s;
      }
    }
    __syncthreads();
    if (tid < rem) {
      float tot = 0.f;
#pragma unroll
      for (int wp = 0; wp < 9; ++wp) tot += sm[tid][wp];
      out[int64_t(t0 + tid) * N + n] = __float2bfloat16_rn(tot);
    }
    if (t0 + 4 < T) __syncthreads();
  }
  pdl_trigger();
}

// ============================================================================
// 8. Fused unweighted RMS + concat -> FP16 [T, 4608] for prefill G.control
//    Grid: (2, T)  Block: 576 threads (18 warps)
// ============================================================================
__global__ void __launch_bounds__(576)
inkling_rms_concat_f16_kernel(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    __half* __restrict__ out,
    int64_t stride_cur, int64_t stride_msg, float eps) {
  __shared__ float sm[18];
  const int which = blockIdx.x;  // 0 = cur, 1 = msg
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* src = (which == 0) ? (cur + int64_t(t) * stride_cur) : (msg + int64_t(t) * stride_msg);

  pdl_wait();
  const float4 v = *reinterpret_cast<const float4*>(src + tid * 4);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  ss = warp_sum(ss);
  if (lane == 0) sm[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float s = (lane < 18) ? sm[lane] : 0.f;
    s = warp_sum(s);
    if (lane == 0) sm[0] = rsqrtf(s * (1.f / 2304.f) + eps);
  }
  __syncthreads();
  const float rs = sm[0];
  __half2 h[2];
  h[0] = __floats2half2_rn(v.x * rs, v.y * rs);
  h[1] = __floats2half2_rn(v.z * rs, v.w * rs);
  *reinterpret_cast<uint2*>(out + int64_t(t) * 4608 + which * 2304 + tid * 4) = *reinterpret_cast<const uint2*>(h);
  pdl_trigger();
}

}  // namespace

extern "C" int inkling_depth_mix_f32(
    const void* p0, const void* p1, const void* p2, const void* p3,
    const void* p4, const void* p5, const void* p6, const void* p7,
    const void* query, void* out,
    long long stride_p, long long stride_q, long long stride_ot, long long stride_oq,
    int T, int S, int NQ, float eps, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0 || S < 1 || S > 8 || NQ < 1 || NQ > 4) return int(cudaErrorInvalidValue);
  return launch_pdl(inkling_depth_mix_kernel<8, 4>, dim3(T), dim3(576), 0, stream,
      reinterpret_cast<const float*>(p0), reinterpret_cast<const float*>(p1),
      reinterpret_cast<const float*>(p2), reinterpret_cast<const float*>(p3),
      reinterpret_cast<const float*>(p4), reinterpret_cast<const float*>(p5),
      reinterpret_cast<const float*>(p6), reinterpret_cast<const float*>(p7),
      reinterpret_cast<const float*>(query), reinterpret_cast<float*>(out),
      int64_t(stride_p), int64_t(stride_q), int64_t(stride_ot), int64_t(stride_oq),
      S, NQ, eps);
}

extern "C" int inkling_ctrl_native_batch(
    int n_ctrls, int T, int rank, float eps,
    const void* const* curs, const long long* stride_curs,
    const void* const* msgs, const long long* stride_msgs,
    const void* const* down_ws, const void* const* down_ds, const int* down_q8s,
    const void* const* gain_ws, const void* const* gain_ds, const int* gain_q8s,
    const void* const* forget_ws, const void* const* forget_ds, const int* forget_q8s,
    void* const* outs, const long long* stride_outs,
    void* g_buf, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (n_ctrls < 1 || n_ctrls > 3 || T <= 0 || rank != 64) return int(cudaErrorInvalidValue);
  CtrlBatch3 b{};
  for (int i = 0; i < n_ctrls; ++i) {
    b.c[i].cur = reinterpret_cast<const float*>(curs[i]);
    b.c[i].stride_cur = int64_t(stride_curs[i]);
    b.c[i].msg = reinterpret_cast<const float*>(msgs[i]);
    b.c[i].stride_msg = int64_t(stride_msgs[i]);
    b.c[i].down_w = down_ws[i];
    b.c[i].down_d = reinterpret_cast<const __half*>(down_ds[i]);
    b.c[i].down_q8 = down_q8s[i];
    b.c[i].gain_w = gain_ws[i];
    b.c[i].gain_d = reinterpret_cast<const __half*>(gain_ds[i]);
    b.c[i].gain_q8 = gain_q8s[i];
    b.c[i].forget_w = forget_ws[i];
    b.c[i].forget_d = reinterpret_cast<const __half*>(forget_ds[i]);
    b.c[i].forget_q8 = forget_q8s[i];
    b.c[i].out = reinterpret_cast<float*>(outs[i]);
    b.c[i].stride_out = int64_t(stride_outs[i]);
  }
  int rc = launch_pdl(inkling_ctrl_down_batch_kernel, dim3(rank * n_ctrls, T), dim3(128), 0, stream,
                      b, reinterpret_cast<float*>(g_buf), n_ctrls, rank, eps);
  if (rc) return rc;
  return launch_pdl(inkling_ctrl_out_batch_kernel, dim3(72 * n_ctrls, T), dim3(32), 0, stream,
                    b, reinterpret_cast<const float*>(g_buf), n_ctrls, rank);
}

extern "C" int inkling_rms_pair_cuda(
    const void* x, const void* w, void* out_f32, void* out_bf16,
    long long stride_x, int T, float eps, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0) return 0;
  return launch_pdl(inkling_rms_pair_kernel, dim3(T), dim3(576), 0, stream,
      reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(w),
      reinterpret_cast<float*>(out_f32), reinterpret_cast<__nv_bfloat16*>(out_bf16),
      int64_t(stride_x), eps);
}

extern "C" int inkling_rms3_bf16_cuda(
    const void* x0, const void* x1, const void* x2,
    long long sx0, long long sx1, long long sx2,
    const void* w0, const void* w1, const void* w2,
    void* y0, void* y1, void* y2,
    int T, float eps, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0) return 0;
  return launch_pdl(inkling_rms3_bf16_kernel, dim3(3, T), dim3(576), 0, stream,
      reinterpret_cast<const float*>(x0), reinterpret_cast<const float*>(x1), reinterpret_cast<const float*>(x2),
      int64_t(sx0), int64_t(sx1), int64_t(sx2),
      reinterpret_cast<const float*>(w0), reinterpret_cast<const float*>(w1), reinterpret_cast<const float*>(w2),
      reinterpret_cast<__nv_bfloat16*>(y0), reinterpret_cast<__nv_bfloat16*>(y1), reinterpret_cast<__nv_bfloat16*>(y2),
      eps);
}

extern "C" int inkling_router_top8_cuda(
    const void* h, const void* router, const void* bias,
    void* logits_buf, void* ids_out, void* w_out,
    long long stride_h, int T, float w_scale, int k_keep, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0) return 0;
  if (k_keep < 1 || k_keep > 8) return int(cudaErrorInvalidValue);
  int rc = launch_pdl(inkling_router_gemv_kernel, dim3(128, T), dim3(128), 0, stream,
      reinterpret_cast<const float*>(h), reinterpret_cast<const float*>(router),
      reinterpret_cast<float*>(logits_buf), int64_t(stride_h));
  if (rc) return rc;
  return launch_pdl(inkling_router_top8_kernel, dim3(T), dim3(128), 0, stream,
      reinterpret_cast<const float*>(logits_buf), reinterpret_cast<const float*>(bias),
      reinterpret_cast<int*>(ids_out), reinterpret_cast<float*>(w_out), w_scale, k_keep);
}

extern "C" int inkling_post_proj_write_kv_cuda(
    const void* q_in, const void* k_in, const void* v_in, const void* rel_in,
    const void* q_clip, const void* rel_clip, const void* tau, const void* slot_map,
    void* cache, void* q_out, void* rel_out, void* k_contig, void* v_contig,
    long long stride_q, long long stride_k, long long stride_v, long long stride_rel,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int T, int page_size, float qk_clip_thr, float rel_clip_thr, float eps, int full,
    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0) return 0;
  return launch_pdl(inkling_post_proj_write_kv_kernel, dim3(64, T), dim3(128), 0, stream,
      reinterpret_cast<const __nv_bfloat16*>(q_in), reinterpret_cast<const float*>(k_in),
      reinterpret_cast<const float*>(v_in), reinterpret_cast<const __nv_bfloat16*>(rel_in),
      reinterpret_cast<const float*>(q_clip), reinterpret_cast<const float*>(rel_clip),
      reinterpret_cast<const float*>(tau), reinterpret_cast<const int64_t*>(slot_map),
      reinterpret_cast<__nv_bfloat16*>(cache), reinterpret_cast<__nv_bfloat16*>(q_out),
      reinterpret_cast<float*>(rel_out), reinterpret_cast<__nv_bfloat16*>(k_contig),
      reinterpret_cast<__nv_bfloat16*>(v_contig),
      int64_t(stride_q), int64_t(stride_k), int64_t(stride_v), int64_t(stride_rel),
      int64_t(stride_cb), int64_t(stride_ch), int64_t(stride_cn),
      page_size, qk_clip_thr, rel_clip_thr, eps, full);
}

extern "C" int inkling_gate_attn_cuda(
    const void* att, const void* gate, void* out, int total_elems, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (total_elems <= 0) return 0;
  int n_vec4 = total_elems >> 2;
  int blocks = (n_vec4 + 255) / 256;
  return launch_pdl(inkling_gate_attn_kernel, dim3(blocks), dim3(256), 0, stream,
      reinterpret_cast<const float*>(att), reinterpret_cast<const __nv_bfloat16*>(gate),
      reinterpret_cast<__nv_bfloat16*>(out), n_vec4);
}

extern "C" int inkling_bf16_tiny_gemv_cuda(
    const void* x, const void* w, void* out,
    long long stride_x, int T, int N, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0 || N <= 0) return 0;
  return launch_pdl(inkling_bf16_tiny_gemv_kernel, dim3(N), dim3(288), 0, stream,
      reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<const __nv_bfloat16*>(w),
      reinterpret_cast<__nv_bfloat16*>(out), int64_t(stride_x), T, N);
}

extern "C" int inkling_rms_concat_f16_cuda(
    const void* cur, const void* msg, void* out,
    long long stride_cur, long long stride_msg, int T, float eps, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (T <= 0) return 0;
  return launch_pdl(inkling_rms_concat_f16_kernel, dim3(2, T), dim3(576), 0, stream,
      reinterpret_cast<const float*>(cur), reinterpret_cast<const float*>(msg),
      reinterpret_cast<__half*>(out), int64_t(stride_cur), int64_t(stride_msg), eps);
}
