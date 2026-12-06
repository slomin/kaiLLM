// SPDX-License-Identifier: Apache-2.0
// Inkling dense MoE compensators (vllm_gguf_plugin/inkling/comp.py), decode-size batches.
//
//   K1   inkling_comp_in     z[t, j]   = act_j( sum_i W1[row(j), i] h[t, i] )
//   K2   inkling_comp_out    out[t, i] = y[t, i] + ( sum_{j < r} W2[i, j] z[t, j]  +  sum_{j < rp} W2[i, r + poff + j] z[t, r + j] )
//   K12  inkling_comp_fused  both stages in ONE launch per layer visit (the default while the grid fits the device's
//        SMs): every block computes its z rows, the blocks meet at a device-side barrier, then every block adds its
//        output columns.  Same arithmetic, same bits as K1 followed by K2.
//
// W1 [r + P rp, D] = [A; PA_0; ...; PA_{P-1}] and W2 [D, r + P rp] = [B | PB_0 | ... | PB_{P-1}], BF16 as stored in the
// GGUF (no float32 copy); row(j) = j for the shared rows j < r, r + poff + (j - r) for the rows of the visit's loop pass
// (poff = pass * rp); act = SiLU (x / (1 + exp(-x)), torch's formula) for j < r, identity for the pass rows.
// h [T, D] = the float32 ffn_norm output, y [T, D] = the experts' float32 output.  float32 math on the BF16 values
// (widened exactly): fmaf chains in a fixed order, so a token's result does not depend on the batch around it.
// The summation orders are written at the kernels.
// Programmatic dependent launch as itq_kernels.cu (sm_90+, KAILLM_INKLING_COMP_PDL=0 disables): both kernels wait for
// the previous kernel before they read anything.
//
// "Early" launches (inkling_comp_in_early / inkling_comp_out_early; comp.py's overlap mode): the two stages are launched
// INSIDE the experts' kernel sequence, each right after an expert GEMV that calls launch_dependents at its start
// (itq_moe_gemv_all with its trigger on), so they run while that GEMV runs:
//   K1 early   after the gate_up GEMV: z = act(W1 h).  Its inputs (h, W1) were complete before that GEMV started.
//   K2 early   after the down GEMV:    c = W2 z (no y).  z is complete: the down GEMV is a plain launch, it started
//              after every earlier kernel had finished.  The caller adds y + c once the experts are done: the same
//              float32 sum as K2's out = y + (shared + pass).
// An early kernel does not wait at its start; it waits (griddepcontrol.wait) at its END, so its completion implies the
// GEMV's completion and the next kernel's own wait still covers the GEMV's output.  z and c must be buffers that no
// kernel of the experts' sequence can alias (comp.py allocates them before the experts are called).
// Without the trigger (or before sm_90) an early kernel simply runs after the GEMV: same results.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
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

bool use_pdl() {   // default on for sm_90+; KAILLM_INKLING_COMP_PDL=0 disables
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("KAILLM_INKLING_COMP_PDL");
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

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// 8 BF16 values (16 bytes) -> float32, exactly (float bits = bf16 bits << 16)
__device__ __forceinline__ void bf16x8(const uint4 v, float w[8]) {
  w[0] = __uint_as_float(v.x << 16);
  w[1] = __uint_as_float(v.x & 0xffff0000u);
  w[2] = __uint_as_float(v.y << 16);
  w[3] = __uint_as_float(v.y & 0xffff0000u);
  w[4] = __uint_as_float(v.z << 16);
  w[5] = __uint_as_float(v.z & 0xffff0000u);
  w[6] = __uint_as_float(v.w << 16);
  w[7] = __uint_as_float(v.w & 0xffff0000u);
}

// A GPU thread runs in order: a load followed by its use stalls the thread for the memory round trip.  Both kernels
// therefore issue their loads in waves (all of a row's weight chunks, all the tokens' inputs of a chunk) before the
// arithmetic that reads them: one round trip per wave instead of one per value.
//
// K1.  One block = up to TB tokens x 8 warps x RW rows per warp.  One token (TB = 1): every lane loads its 9 chunks
// of h itself, with the first row's weights.  More tokens: the block stages its tokens' h rows in shared memory once.
// Per row a lane loads ALL its weight chunks first (a cold row costs one memory round trip per warp).  Lane l owns the
// 8-column chunks l, l + 32, ...; inside a chunk element k goes to partial sum k & 3; a lane's sum = (p0 + p1) + (p2 +
// p3); the 32 lane sums go through the xor-shuffle tree (16, 8, 4, 2, 1).  The order does not depend on TB, RW or the
// batch around a token.
constexpr int CW = 9;   // chunks per load wave and lane (D = 2304: the whole row)

template <int TB>
__device__ __forceinline__ void fma_chunk(const uint4 v, const float4 (&lo)[TB], const float4 (&hi)[TB],
                                          float (&acc)[TB][4]) {
  float w[8];
  bf16x8(v, w);
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    acc[t][0] = fmaf(w[0], lo[t].x, acc[t][0]);
    acc[t][1] = fmaf(w[1], lo[t].y, acc[t][1]);
    acc[t][2] = fmaf(w[2], lo[t].z, acc[t][2]);
    acc[t][3] = fmaf(w[3], lo[t].w, acc[t][3]);
    acc[t][0] = fmaf(w[4], hi[t].x, acc[t][0]);
    acc[t][1] = fmaf(w[5], hi[t].y, acc[t][1]);
    acc[t][2] = fmaf(w[6], hi[t].z, acc[t][2]);
    acc[t][3] = fmaf(w[7], hi[t].w, acc[t][3]);
  }
}

// CWV = weight chunks per load wave (CW: the whole row in one wave; the early launch takes 3: a third of the registers
// per thread, so a block fits an SM beside the GEMV's blocks; the FMA order is the same for every CWV).
template <int TB, int RW, int CWV = CW>
__global__ void __launch_bounds__(256)
comp_in_kernel(const float* __restrict__ h, long long hs, int T, int D, const __nv_bfloat16* __restrict__ w1, int r,
               int rp, int poff, float* __restrict__ z, int early) {
  extern __shared__ __align__(16) float hsm[];             // TB x D (TB > 1)
  if (!early) pdl_wait();
  pdl_trigger();
  const int R = r + rp;
  const int t0 = blockIdx.y * TB, tn = min(TB, T - t0);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int chunks = D >> 3;
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (TB > 1) {
    // stage the block's h rows (zeros for the rows past the batch: the arithmetic below runs for all TB)
    const int quads = D >> 2;
    for (int c0 = threadIdx.x; c0 < quads; c0 += 3 * blockDim.x) {
      float4 v[TB][3];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          v[t][u] = (t < tn && c4 < quads) ? __ldg(reinterpret_cast<const float4*>(h + size_t(t0 + t) * hs) + c4) : zero4;
        }
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          if (c4 < quads) reinterpret_cast<float4*>(hsm + size_t(t) * D)[c4] = v[t][u];
        }
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < RW; ++q) {
    const int jj = (blockIdx.x * warps + warp) * RW + q;
    if (jj < R) {                                          // uniform over the warp
      const int row = jj + (jj >= r ? poff : 0);
      const __nv_bfloat16* wr = w1 + size_t(row) * D;
      float acc[TB][4];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[t][k] = 0.f;
      for (int c = lane; c < chunks; c += 32 * CWV) {
        uint4 wv[CWV];
#pragma unroll
        for (int u = 0; u < CWV; ++u) {
          const int cc = c + 32 * u;
          wv[u] = cc < chunks ? __ldg(reinterpret_cast<const uint4*>(wr + (size_t(cc) << 3))) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (TB == 1) {
          float4 lo[CWV][1], hi[CWV][1];                   // the lane's h chunks, in the same wave as the weights
          const float4* hp = reinterpret_cast<const float4*>(h + size_t(t0) * hs);
#pragma unroll
          for (int u = 0; u < CWV; ++u) {
            const int cc = c + 32 * u;
            lo[u][0] = cc < chunks ? __ldg(hp + 2 * cc) : zero4;
            hi[u][0] = cc < chunks ? __ldg(hp + 2 * cc + 1) : zero4;
          }
#pragma unroll
          for (int u = 0; u < CWV; ++u) fma_chunk<1>(wv[u], lo[u], hi[u], acc);
        } else {
#pragma unroll
          for (int u = 0; u < CWV; ++u) {
            const int cc = c + 32 * u;
            if (cc < chunks) {
              float4 lo[TB], hi[TB];
#pragma unroll
              for (int t = 0; t < TB; ++t) {
                const float4* hp = reinterpret_cast<const float4*>(hsm + size_t(t) * D + (size_t(cc) << 3));
                lo[t] = hp[0];
                hi[t] = hp[1];
              }
              fma_chunk<TB>(wv[u], lo, hi, acc);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float s = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0 && t < tn) z[size_t(t0 + t) * R + jj] = jj < r ? s / (1.0f + expf(-s)) : s;
      }
    }
  }
  if (early) pdl_wait();                                   // this kernel's end implies the previous kernel's end
}

// K2.  One thread = one output column x up to TG tokens; the block stages its tokens' z rows in shared memory (zeros
// past the batch).  A thread loads its weights in one wave (its y values, the pass columns and 16 shared chunks: the
// whole row at rank 128 / 16), and per chunk the z values of all its tokens before the FMAs.  Shared part: element j goes to partial sum j & 3,
// sum = (p0 + p1) + (p2 + p3); pass part the same; out = y + (shared + pass).
constexpr int SW = 16;   // shared-part chunks per load wave (r = 128: all of them, with the pass chunks)
constexpr int PW = 4;    // pass-part chunks in the first wave (rp <= 32: all of them)

template <int TG>
__device__ __forceinline__ void dot_chunk(const uint4 v, const float* __restrict__ zs, int R, int col,
                                          float (&acc)[TG][4]) {
  float4 lo[TG], hi[TG];
#pragma unroll
  for (int t = 0; t < TG; ++t) {
    const float4* zp = reinterpret_cast<const float4*>(zs + t * R + col);
    lo[t] = zp[0];
    hi[t] = zp[1];
  }
  fma_chunk<TG>(v, lo, hi, acc);
}

template <int TG>
__global__ void __launch_bounds__(128)
comp_out_kernel(const float* __restrict__ y, long long ys, const float* __restrict__ z,
                const __nv_bfloat16* __restrict__ w2, int r_all, int r, int rp, int poff, float* __restrict__ out,
                long long os, int T, int D, int early) {
  extern __shared__ __align__(16) float zs[];              // TG rows of z (r + rp each; r + rp is a multiple of 8)
  if (!early) pdl_wait();                                  // z (K1) and y are complete (early: z is, y is not read)
  pdl_trigger();
  const int R = r + rp;
  const int t0 = blockIdx.y * TG, tn = min(TG, T - t0);
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const int quads = (TG * R) >> 2, valid = (tn * R) >> 2;
  const float4* zg = reinterpret_cast<const float4*>(z + size_t(t0) * R);
  for (int c0 = threadIdx.x; c0 < quads; c0 += 4 * blockDim.x) {
    float4 v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c4 = c0 + u * blockDim.x;
      v[u] = c4 < valid ? __ldg(zg + c4) : zero4;
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c4 = c0 + u * blockDim.x;
      if (c4 < quads) reinterpret_cast<float4*>(zs)[c4] = v[u];
    }
  }
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D) {
    if (early) pdl_wait();
    return;
  }
  const __nv_bfloat16* row = w2 + size_t(i) * r_all;
  const __nv_bfloat16* prow = row + r + poff;
  float yv[TG];
#pragma unroll
  for (int t = 0; t < TG; ++t) yv[t] = (!early && t < tn) ? __ldg(y + size_t(t0 + t) * ys + i) : 0.f;
  float as[TG][4], ap[TG][4];
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int k = 0; k < 4; ++k) { as[t][k] = 0.f; ap[t][k] = 0.f; }
  const int sc = r >> 3, pc = rp >> 3;
  uint4 pv[PW];
#pragma unroll
  for (int u = 0; u < PW; ++u) pv[u] = u < pc ? __ldg(reinterpret_cast<const uint4*>(prow + 8 * u)) : make_uint4(0, 0, 0, 0);
  for (int c = 0; c < sc; c += SW) {
    uint4 wv[SW];
#pragma unroll
    for (int u = 0; u < SW; ++u)
      wv[u] = c + u < sc ? __ldg(reinterpret_cast<const uint4*>(row + 8 * (c + u))) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < SW; ++u)
      if (c + u < sc) dot_chunk<TG>(wv[u], zs, R, 8 * (c + u), as);
  }
#pragma unroll
  for (int u = 0; u < PW; ++u)
    if (u < pc) dot_chunk<TG>(pv[u], zs, R, r + 8 * u, ap);
  for (int c = PW; c < pc; ++c)                            // pass ranks above 32
    dot_chunk<TG>(__ldg(reinterpret_cast<const uint4*>(prow + 8 * c)), zs, R, r + 8 * c, ap);
#pragma unroll
  for (int t = 0; t < TG; ++t)
    if (t < tn) {
      const float c = ((as[t][0] + as[t][1]) + (as[t][2] + as[t][3])) + ((ap[t][0] + ap[t][1]) + (ap[t][2] + ap[t][3]));
      out[size_t(t0 + t) * os + i] = early ? c : yv[t] + c;       // early: the caller adds y + c
    }
  if (early) pdl_wait();                                   // this kernel's end implies the previous kernel's end
}

// K12.  One launch: stage 1 = K1 (comp_in_kernel<TB, 1>: block bx computes z rows 8 bx .. 8 bx + 7 for its tokens),
// barrier, stage 2 = K2 (thread = output column 128 bx + (tid & 127) x the 4 tokens of subgroup tid >> 7).  The
// barrier is cooperative groups' grid barrier on a device word that needs no reset: the first block adds 2^31 - (n -
// 1), the others 1, and a block waits until the top bit differs from the one it saw when it arrived.  All n blocks
// must be resident at once, so the launcher only takes grids of at most one block per SM (a block is 256 threads and
// at most 96 KB of shared memory: one always fits an SM).  No early launch_dependents: a dependent kernel must not
// take SM slots before every block of this grid runs.  The weights of stage 2 are loaded BEFORE the barrier, so their
// memory round trip overlaps the wait.
template <int TB>
__global__ void __launch_bounds__(256)
comp_fused_kernel(const float* __restrict__ h, long long hs, const float* __restrict__ y, long long ys,
                  const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ w2, int r_all, int r, int rp,
                  int poff, float* z, float* __restrict__ out, long long os, int T, int D, unsigned int* barrier) {
  extern __shared__ __align__(16) float sm[];              // TB x D (h rows, TB > 1), then TB x (r + rp) (z rows)
  constexpr int TG = TB < 4 ? TB : 4;
  pdl_wait();
  const int R = r + rp;
  const int t0 = blockIdx.y * TB, tn = min(TB, T - t0);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int chunks = D >> 3;
  const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
  // ---- stage 1 (the code of comp_in_kernel<TB, 1>) ----
  if constexpr (TB > 1) {
    const int quads = D >> 2;
    for (int c0 = threadIdx.x; c0 < quads; c0 += 3 * blockDim.x) {
      float4 v[TB][3];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          v[t][u] = (t < tn && c4 < quads) ? __ldg(reinterpret_cast<const float4*>(h + size_t(t0 + t) * hs) + c4) : zero4;
        }
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int u = 0; u < 3; ++u) {
          const int c4 = c0 + u * blockDim.x;
          if (c4 < quads) reinterpret_cast<float4*>(sm + size_t(t) * D)[c4] = v[t][u];
        }
    }
    __syncthreads();
  }
  {
    const int jj = blockIdx.x * 8 + warp;
    if (jj < R) {                                          // uniform over the warp
      const int row = jj + (jj >= r ? poff : 0);
      const __nv_bfloat16* wr = w1 + size_t(row) * D;
      float acc[TB][4];
#pragma unroll
      for (int t = 0; t < TB; ++t)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[t][k] = 0.f;
      for (int c = lane; c < chunks; c += 32 * CW) {
        uint4 wv[CW];
#pragma unroll
        for (int u = 0; u < CW; ++u) {
          const int cc = c + 32 * u;
          wv[u] = cc < chunks ? __ldg(reinterpret_cast<const uint4*>(wr + (size_t(cc) << 3))) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (TB == 1) {
          float4 lo[CW][1], hi[CW][1];
          const float4* hp = reinterpret_cast<const float4*>(h + size_t(t0) * hs);
#pragma unroll
          for (int u = 0; u < CW; ++u) {
            const int cc = c + 32 * u;
            lo[u][0] = cc < chunks ? __ldg(hp + 2 * cc) : zero4;
            hi[u][0] = cc < chunks ? __ldg(hp + 2 * cc + 1) : zero4;
          }
#pragma unroll
          for (int u = 0; u < CW; ++u) fma_chunk<1>(wv[u], lo[u], hi[u], acc);
        } else {
#pragma unroll
          for (int u = 0; u < CW; ++u) {
            const int cc = c + 32 * u;
            if (cc < chunks) {
              float4 lo[TB], hi[TB];
#pragma unroll
              for (int t = 0; t < TB; ++t) {
                const float4* hp = reinterpret_cast<const float4*>(sm + size_t(t) * D + (size_t(cc) << 3));
                lo[t] = hp[0];
                hi[t] = hp[1];
              }
              fma_chunk<TB>(wv[u], lo, hi, acc);
            }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TB; ++t) {
        float s = (acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3]);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0 && t < tn) z[size_t(t0 + t) * R + jj] = jj < r ? s / (1.0f + expf(-s)) : s;
      }
    }
  }
  // ---- stage 2's loads that do not depend on z: this thread's output column and tokens ----
  const int i = blockIdx.x * 128 + (threadIdx.x & 127);
  const int ts = (threadIdx.x >> 7) * 4;                  // first token of the thread, within the block
  const bool act = i < D && ts < tn;
  const __nv_bfloat16* row = w2 + size_t(act ? i : 0) * r_all;
  const __nv_bfloat16* prow = row + r + poff;
  const int sc = r >> 3, pc = rp >> 3;
  float yv[TG];
  uint4 pv[PW], wv0[SW];
#pragma unroll
  for (int t = 0; t < TG; ++t) yv[t] = (act && ts + t < tn) ? __ldg(y + size_t(t0 + ts + t) * ys + i) : 0.f;
#pragma unroll
  for (int u = 0; u < PW; ++u)
    pv[u] = (act && u < pc) ? __ldg(reinterpret_cast<const uint4*>(prow + 8 * u)) : make_uint4(0, 0, 0, 0);
#pragma unroll
  for (int u = 0; u < SW; ++u)
    wv0[u] = (act && u < sc) ? __ldg(reinterpret_cast<const uint4*>(row + 8 * u)) : make_uint4(0, 0, 0, 0);
  // ---- barrier: every block has written its z rows ----
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned int n = gridDim.x * gridDim.y;
    const unsigned int add = (blockIdx.x + blockIdx.y == 0) ? 0x80000000u - (n - 1u) : 1u;
    const unsigned int old = atomicAdd(barrier, add);
    while ((((old ^ *reinterpret_cast<volatile unsigned int*>(barrier)) & 0x80000000u) == 0u)) {}
    __threadfence();
  }
  __syncthreads();
  // ---- stage 2 (the code of comp_out_kernel<TG>): the block's z rows into shared memory, then the dots ----
  {
    const int quads = (TB * R) >> 2, valid = (tn * R) >> 2;
    const float4* zg = reinterpret_cast<const float4*>(z + size_t(t0) * R);
    for (int c0 = threadIdx.x; c0 < quads; c0 += 4 * blockDim.x) {
      float4 v[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c4 = c0 + u * blockDim.x;
        v[u] = c4 < valid ? zg[c4] : zero4;                // plain loads: z was written by other blocks of this grid
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int c4 = c0 + u * blockDim.x;
        if (c4 < quads) reinterpret_cast<float4*>(sm)[c4] = v[u];
      }
    }
  }
  __syncthreads();
  if (!act) return;
  const float* zs = sm + size_t(ts) * R;
  float as[TG][4], ap[TG][4];
#pragma unroll
  for (int t = 0; t < TG; ++t)
#pragma unroll
    for (int k = 0; k < 4; ++k) { as[t][k] = 0.f; ap[t][k] = 0.f; }
#pragma unroll
  for (int u = 0; u < SW; ++u)
    if (u < sc) dot_chunk<TG>(wv0[u], zs, R, 8 * u, as);
  for (int c = SW; c < sc; c += SW) {                      // ranks above 128
    uint4 wv[SW];
#pragma unroll
    for (int u = 0; u < SW; ++u)
      wv[u] = c + u < sc ? __ldg(reinterpret_cast<const uint4*>(row + 8 * (c + u))) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < SW; ++u)
      if (c + u < sc) dot_chunk<TG>(wv[u], zs, R, 8 * (c + u), as);
  }
#pragma unroll
  for (int u = 0; u < PW; ++u)
    if (u < pc) dot_chunk<TG>(pv[u], zs, R, r + 8 * u, ap);
  for (int c = PW; c < pc; ++c)                            // pass ranks above 32
    dot_chunk<TG>(__ldg(reinterpret_cast<const uint4*>(prow + 8 * c)), zs, R, r + 8 * c, ap);
#pragma unroll
  for (int t = 0; t < TG; ++t)
    if (ts + t < tn)
      out[size_t(t0 + ts + t) * os + i] = yv[t] +
          (((as[t][0] + as[t][1]) + (as[t][2] + as[t][3])) + ((ap[t][0] + ap[t][1]) + (ap[t][2] + ap[t][3])));
}

int sm_count() {
  static int cached = 0;
  if (!cached) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&cached, cudaDevAttrMultiProcessorCount, device);
    if (cached <= 0) cached = 1;
  }
  return cached;
}

int max_smem_optin() {
  static int cached = 0;
  if (!cached) {
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&cached, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    if (cached <= 0) cached = 48 * 1024;
  }
  return cached;
}

inline int pick_tb(int T, int D) {
  const size_t lim = static_cast<size_t>(max_smem_optin());
  int tb = T >= 5 ? 8 : T >= 3 ? 4 : T;  // tokens per block: 1, 2, 4, 8
  while (tb > 1 && sizeof(float) * size_t(tb) * size_t(D) > lim) tb >>= 1;
  return tb;
}

template <int TB>
int launch_fused(const float* h, long long hs, const float* y, long long ys, const __nv_bfloat16* w1,
                 const __nv_bfloat16* w2, int r_all, int r, int rp, int poff, float* z, float* out, long long os, int T,
                 int D, unsigned int* barrier, int max_blocks, cudaStream_t stream) {
  const int R = r + rp;
  const size_t smem = sizeof(float) * (TB > 1 ? TB * size_t(D) : size_t(R));
  const int gx = std::max((R + 7) / 8, (D + 127) / 128), gy = (T + TB - 1) / TB;
  const size_t smem_cap = std::min<size_t>(96 * 1024, static_cast<size_t>(max_smem_optin()));
  if (smem > smem_cap || gx * gy > std::min(sm_count(), max_blocks)) return -1;
  auto kern = comp_fused_kernel<TB>;
  static int configured = 0;
  if (configured < int(smem)) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    configured = int(smem);
  }
  return launch_k(kern, dim3(gx, gy), dim3(256), smem, stream, h, hs, y, ys, w1, w2, r_all, r, rp, poff, z, out, os, T, D,
                  barrier);
}

template <int TB, int RW>
int launch_in(const float* h, long long hs, int T, int D, const __nv_bfloat16* w1, int r, int rp, int poff, float* z,
              int early, cudaStream_t stream) {
  constexpr int WARPS = 8;
  const size_t smem = TB > 1 ? sizeof(float) * TB * size_t(D) : 0;
  auto kern = comp_in_kernel<TB, RW>;
  static int configured = 0;
  if (configured < int(smem)) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    configured = int(smem);
  }
  const int R = r + rp;
  return launch_k(kern, dim3((R + WARPS * RW - 1) / (WARPS * RW), (T + TB - 1) / TB), dim3(32 * WARPS), smem, stream,
                  h, hs, T, D, w1, r, rp, poff, z, early);
}

}  // namespace

// K1.  h [T, D] float32 (row stride h_stride floats), w1 BF16 [r + P rp, D], z [T, r + rp] float32 (contiguous).
// rows_per_warp: 1, 2 or 4 (0: 1).  Returns 0, a CUDA error, or -1 when the shapes / alignment
// are not the ones the kernels read (the caller then runs the matmul path).
extern "C" int inkling_comp_in(const void* h, long long h_stride, int T, int D, const void* w1, int r, int rp, int poff,
                               void* z, int rows_per_warp, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || D < 8 || D % 8 || D > 4096 || r < 0 || rp < 0 || r + rp < 1 || (h_stride % 4) || !aligned16(h)
      || !aligned16(w1))
    return -1;
  const int tb = pick_tb(T, D);                           // tokens per block: 1, 2, 4, 8 (clamped to SMEM opt-in)
  const int rw = rows_per_warp ? rows_per_warp : 1;
  auto hp = reinterpret_cast<const float*>(h);
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w1);
  auto zp = reinterpret_cast<float*>(z);
#define L(TB, RW) if (tb == TB && rw == RW) return launch_in<TB, RW>(hp, h_stride, T, D, wp, r, rp, poff, zp, 0, stream);
#define LT(TB) L(TB, 1) L(TB, 2) L(TB, 4)
  LT(1) LT(2) LT(4) LT(8)
#undef LT
#undef L
  return -1;
}

// K2.  y / out [T, D] float32 (row strides in floats), z [T, r + rp], w2 BF16 [D, r_all] (r_all = r + P rp).
extern "C" int inkling_comp_out(const void* y, long long y_stride, const void* z, const void* w2, int r_all, int r, int rp,
                                int poff, void* out, long long out_stride, int T, int D, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || D < 1 || r < 0 || rp < 0 || r + rp < 1 || r % 8 || rp % 8 || r_all % 8 || r + poff + rp > r_all
      || r + rp > 1024 || !aligned16(w2))
    return -1;
  const int R = r + rp;
  auto yp = reinterpret_cast<const float*>(y);
  auto zp = reinterpret_cast<const float*>(z);
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w2);
  auto op = reinterpret_cast<float*>(out);
  constexpr int BLOCK = 128;
  const int tg = T >= 3 ? 4 : T;                          // tokens per thread: 1, 2, 4
#define L(TG) if (tg == TG) return launch_k(comp_out_kernel<TG>, dim3((D + BLOCK - 1) / BLOCK, (T + TG - 1) / TG), \
                                            dim3(BLOCK), sizeof(float) * TG * R, stream, yp, y_stride, zp, wp, r_all, r, \
                                            rp, poff, op, out_stride, T, D, 0);
  L(1) L(2) L(4)
#undef L
  return -1;
}

// K1 early (see the head of this file): the same sums as inkling_comp_in, launched right after the gate_up expert
// GEMV.  tiling 0 (the default of comp.py): one token per block and no shared memory, 3 weight chunks per load wave: a
// block needs little of an SM, so it runs beside the GEMV's blocks.  tiling 1: inkling_comp_in's blocks (up to 8
// tokens per block, their h rows in shared memory: 74 KB at 8 tokens).  z must not alias any buffer of the kernels
// still running.
extern "C" int inkling_comp_in_early(const void* h, long long h_stride, int T, int D, const void* w1, int r, int rp,
                                     int poff, void* z, int tiling, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || T > 65535 || D < 8 || D % 8 || D > 4096 || r < 0 || rp < 0 || r + rp < 1 || (h_stride % 4)
      || !aligned16(h) || !aligned16(w1))
    return -1;
  auto hp = reinterpret_cast<const float*>(h);
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w1);
  auto zp = reinterpret_cast<float*>(z);
  if (tiling == 1) {
    const int tb = pick_tb(T, D);
#define L(TB) if (tb == TB) return launch_in<TB, 1>(hp, h_stride, T, D, wp, r, rp, poff, zp, 1, stream);
    L(1) L(2) L(4) L(8)
#undef L
    return -1;
  }
  constexpr int WARPS = 8;
  const int R = r + rp;
  return launch_k(comp_in_kernel<1, 1, 3>, dim3((R + WARPS - 1) / WARPS, T), dim3(32 * WARPS), 0, stream, hp, h_stride,
                  T, D, wp, r, rp, poff, zp, 1);
}

// K2 early: c [T, D] float32 (row stride c_stride floats) = the compensator term alone (shared + pass, K2's order),
// launched right after the down expert GEMV; z complete.  The caller adds y + c.
extern "C" int inkling_comp_out_early(const void* z, const void* w2, int r_all, int r, int rp, int poff, void* c,
                                      long long c_stride, int T, int D, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || D < 1 || r < 0 || rp < 0 || r + rp < 1 || r % 8 || rp % 8 || r_all % 8 || r + poff + rp > r_all
      || r + rp > 1024 || !aligned16(w2))
    return -1;
  const int R = r + rp;
  auto zp = reinterpret_cast<const float*>(z);
  auto wp = reinterpret_cast<const __nv_bfloat16*>(w2);
  auto cp = reinterpret_cast<float*>(c);
  constexpr int BLOCK = 128;
  const int tg = T >= 3 ? 4 : T;                          // tokens per thread: 1, 2, 4
#define L(TG) if (tg == TG) return launch_k(comp_out_kernel<TG>, dim3((D + BLOCK - 1) / BLOCK, (T + TG - 1) / TG), \
                                            dim3(BLOCK), sizeof(float) * TG * R, stream, \
                                            static_cast<const float*>(nullptr), 0LL, zp, wp, r_all, r, rp, poff, cp, \
                                            c_stride, T, D, 1);
  L(1) L(2) L(4)
#undef L
  return -1;
}

// K12.  The inputs of K1 and K2 together; z [T, r + rp] is scratch between the stages; barrier: one device uint32 that
// starts at 0 and is used by no other running kernel.  max_blocks: an upper bound on the grid besides the SM count
// (0: none).  -1 when the grid does not fit (the caller then launches K1 and K2).
extern "C" int inkling_comp_fused(const void* h, long long h_stride, const void* y, long long y_stride, const void* w1,
                                  const void* w2, int r_all, int r, int rp, int poff, void* z, void* out,
                                  long long out_stride, int T, int D, void* barrier, int max_blocks,
                                  void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (T < 1 || D < 8 || D % 8 || D > 4096 || r < 0 || rp < 0 || r + rp < 1 || r % 8 || rp % 8 || r_all % 8
      || r + poff + rp > r_all || r + rp > 1024 || r + rp > D || (h_stride % 4) || !aligned16(h) || !aligned16(w1)
      || !aligned16(w2) || !aligned16(z) || !barrier)
    return -1;
  const int tb = pick_tb(T, D);                           // tokens per block: 1, 2, 4, 8 (clamped to SMEM opt-in)
  const int cap = max_blocks > 0 ? max_blocks : 1 << 30;
#define L(TB) if (tb == TB) return launch_fused<TB>(reinterpret_cast<const float*>(h), h_stride, \
      reinterpret_cast<const float*>(y), y_stride, reinterpret_cast<const __nv_bfloat16*>(w1), \
      reinterpret_cast<const __nv_bfloat16*>(w2), r_all, r, rp, poff, reinterpret_cast<float*>(z), \
      reinterpret_cast<float*>(out), out_stride, T, D, reinterpret_cast<unsigned int*>(barrier), cap, stream);
  L(1) L(2) L(4) L(8)
#undef L
  return -1;
}
