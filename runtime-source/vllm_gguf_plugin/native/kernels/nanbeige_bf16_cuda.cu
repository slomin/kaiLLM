// SPDX-License-Identifier: Apache-2.0
// Blackwell sm_120 (and sm_80+/sm_90+) bandwidth-saturated BF16 GEMV & fused
// QKV / SwiGLU kernels for dense BF16 decode (1 <= M <= 8, K % 8 == 0):
//   1. nanbeige_bf16_gemv:               [M, K] bf16 @ [N, K]^T bf16 -> [M, N] bf16
//   2. nanbeige_bf16_qkv_split:          [M, K] bf16 @ (Wq, Wk, Wv)^T -> (Q, K, V) bf16
//   3. nanbeige_bf16_gate_up_silu_split: [M, K] bf16 @ (Wg, Wu)^T -> silu(g)*u [M, I] bf16
// Uses 1 row/block with 4 warps splitting K (zero tail waves on 170-SM sm_120),
// 128-bit non-allocating streaming weight loads with 256B L2 prefetch on sm_90+,
// 2x K-unrolling, FP32 accumulation matching cuBLAS, and Hopper/Blackwell PDL.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint4 r;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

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
    const char* env = std::getenv("KAILLM_NANBEIGE_PDL");
    int on = !(env != nullptr && env[0] == '0');
    if (on) {
      int dev = 0, maj = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
      on = maj >= 9;
    }
    cached = on;
  }
  return cached == 1;
}

template <typename... KArgs, typename... Args>
int launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
  if (!use_pdl()) {
    kern<<<grid, block, 0, stream>>>(args...);
    return int(cudaGetLastError());
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kern, args...));
}

__device__ __forceinline__ float dot8_bf16(uint4 a, uint4 b) {
  const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 af = __bfloat1622float2(ah[i]);
    const float2 bf = __bfloat1622float2(bh[i]);
    s = fmaf(af.x, bf.x, s);
    s = fmaf(af.y, bf.y, s);
  }
  return s;
}

template <int M_VAL, int SW>
__global__ __launch_bounds__(SW * 32)
void bf16_gemv_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,   // [M, K]
    const __nv_bfloat16* __restrict__ W,   // [N, K]
    __nv_bfloat16* __restrict__ Y,         // [M, N]
    int N, int K
) {
  const int row = blockIdx.x;
  if (row >= N) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k8 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W) + (size_t)row * k8;

  float acc[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

  constexpr int STRIDE = SW * 32;
  pdl_wait();
  int k = tid;
  for (; k + STRIDE < k8; k += 2 * STRIDE) {
    const uint4 w0 = ld_stream_u4(W4 + k);
    const uint4 w1 = ld_stream_u4(W4 + k + STRIDE);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const uint4 x0 = X4[(size_t)m * k8 + k];
      const uint4 x1 = X4[(size_t)m * k8 + k + STRIDE];
      acc[m] += dot8_bf16(x0, w0) + dot8_bf16(x1, w1);
    }
  }
  for (; k < k8; k += STRIDE) {
    const uint4 w0 = ld_stream_u4(W4 + k);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      acc[m] += dot8_bf16(X4[(size_t)m * k8 + k], w0);
    }
  }
  pdl_trigger();

  __shared__ float smem[M_VAL][SW];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[m][warp] = v;
  }
  __syncthreads();
  if (warp == 0 && lane < M_VAL) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < SW; ++w) tot += smem[lane][w];
    Y[(size_t)lane * N + row] = __float2bfloat16_rn(tot);
  }
}

template <int M_VAL, int SW>
__global__ __launch_bounds__(SW * 32)
void bf16_qkv_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K]
    const __nv_bfloat16* __restrict__ Wq,   // [Nq, K]
    const __nv_bfloat16* __restrict__ Wk,   // [Nk, K]
    const __nv_bfloat16* __restrict__ Wv,   // [Nv, K]
    __nv_bfloat16* __restrict__ Q,          // [M, Nq]
    __nv_bfloat16* __restrict__ Ko,         // [M, Nk]
    __nv_bfloat16* __restrict__ Vo,         // [M, Nv]
    int Nq, int Nk, int Nv, int K
) {
  const int g_row = blockIdx.x;
  const int Nqk = Nq + Nk;
  const int Ntot = Nqk + Nv;
  if (g_row >= Ntot) return;

  const __nv_bfloat16* W_base;
  __nv_bfloat16* Y_base;
  int row, N_out;
  if (g_row < Nq) {
    W_base = Wq; Y_base = Q; row = g_row; N_out = Nq;
  } else if (g_row < Nqk) {
    W_base = Wk; Y_base = Ko; row = g_row - Nq; N_out = Nk;
  } else {
    W_base = Wv; Y_base = Vo; row = g_row - Nqk; N_out = Nv;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k8 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* W4 = reinterpret_cast<const uint4*>(W_base) + (size_t)row * k8;

  float acc[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

  constexpr int STRIDE = SW * 32;
  pdl_wait();
  int k = tid;
  for (; k + STRIDE < k8; k += 2 * STRIDE) {
    const uint4 w0 = ld_stream_u4(W4 + k);
    const uint4 w1 = ld_stream_u4(W4 + k + STRIDE);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const uint4 x0 = X4[(size_t)m * k8 + k];
      const uint4 x1 = X4[(size_t)m * k8 + k + STRIDE];
      acc[m] += dot8_bf16(x0, w0) + dot8_bf16(x1, w1);
    }
  }
  for (; k < k8; k += STRIDE) {
    const uint4 w0 = ld_stream_u4(W4 + k);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      acc[m] += dot8_bf16(X4[(size_t)m * k8 + k], w0);
    }
  }
  pdl_trigger();

  __shared__ float smem[M_VAL][SW];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    float v = acc[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[m][warp] = v;
  }
  __syncthreads();
  if (warp == 0 && lane < M_VAL) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < SW; ++w) tot += smem[lane][w];
    Y_base[(size_t)lane * N_out + row] = __float2bfloat16_rn(tot);
  }
}

template <int M_VAL, int SW>
__global__ __launch_bounds__(SW * 32)
void bf16_gate_up_silu_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K]
    const __nv_bfloat16* __restrict__ Wg,   // [I, K]
    const __nv_bfloat16* __restrict__ Wu,   // [I, K]
    __nv_bfloat16* __restrict__ Y,          // [M, I]
    int I, int K
) {
  const int row = blockIdx.x;
  if (row >= I) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k8 = K >> 3;
  const uint4* X4 = reinterpret_cast<const uint4*>(X);
  const uint4* Wg4 = reinterpret_cast<const uint4*>(Wg) + (size_t)row * k8;
  const uint4* Wu4 = reinterpret_cast<const uint4*>(Wu) + (size_t)row * k8;

  float ag[M_VAL], au[M_VAL];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    ag[m] = 0.0f;
    au[m] = 0.0f;
  }

  constexpr int STRIDE = SW * 32;
  pdl_wait();
  int k = tid;
  for (; k + STRIDE < k8; k += 2 * STRIDE) {
    const uint4 wg0 = ld_stream_u4(Wg4 + k);
    const uint4 wu0 = ld_stream_u4(Wu4 + k);
    const uint4 wg1 = ld_stream_u4(Wg4 + k + STRIDE);
    const uint4 wu1 = ld_stream_u4(Wu4 + k + STRIDE);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const uint4 x0 = X4[(size_t)m * k8 + k];
      const uint4 x1 = X4[(size_t)m * k8 + k + STRIDE];
      ag[m] += dot8_bf16(x0, wg0) + dot8_bf16(x1, wg1);
      au[m] += dot8_bf16(x0, wu0) + dot8_bf16(x1, wu1);
    }
  }
  for (; k < k8; k += STRIDE) {
    const uint4 wg0 = ld_stream_u4(Wg4 + k);
    const uint4 wu0 = ld_stream_u4(Wu4 + k);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
      const uint4 x0 = X4[(size_t)m * k8 + k];
      ag[m] += dot8_bf16(x0, wg0);
      au[m] += dot8_bf16(x0, wu0);
    }
  }
  pdl_trigger();

  __shared__ float smem_g[M_VAL][SW];
  __shared__ float smem_u[M_VAL][SW];
#pragma unroll
  for (int m = 0; m < M_VAL; ++m) {
    float g = ag[m];
    float u = au[m];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      g += __shfl_xor_sync(0xffffffffu, g, off);
      u += __shfl_xor_sync(0xffffffffu, u, off);
    }
    if (lane == 0) {
      smem_g[m][warp] = g;
      smem_u[m][warp] = u;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M_VAL) {
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int w = 0; w < SW; ++w) {
      g += smem_g[lane][w];
      u += smem_u[lane][w];
    }
    const float silu = g / (1.0f + __expf(-g));
    Y[(size_t)lane * I + row] = __float2bfloat16_rn(silu * u);
  }
}

}  // namespace

extern "C" {

int nanbeige_bf16_gemv(const void* X, const void* W, void* Y, int M, int N, int K, void* stream) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  constexpr int SW = 4;
  dim3 blk(SW * 32);
  dim3 grd(N);
  auto go = [&](auto m_tag) {
    constexpr int MV = decltype(m_tag)::value;
    return launch_pdl(bf16_gemv_splitk_kernel<MV, SW>, grd, blk, st,
                      reinterpret_cast<const __nv_bfloat16*>(X),
                      reinterpret_cast<const __nv_bfloat16*>(W),
                      reinterpret_cast<__nv_bfloat16*>(Y), N, K);
  };
  switch (M) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 3: return go(std::integral_constant<int, 3>{});
    case 4: return go(std::integral_constant<int, 4>{});
    case 5: return go(std::integral_constant<int, 5>{});
    case 6: return go(std::integral_constant<int, 6>{});
    case 7: return go(std::integral_constant<int, 7>{});
    case 8: return go(std::integral_constant<int, 8>{});
    default: return -1;
  }
}

int nanbeige_bf16_qkv_split(
    const void* X,
    const void* Wq, const void* Wk, const void* Wv,
    void* Q, void* Ko, void* Vo,
    int M, int Nq, int Nk, int Nv, int K, void* stream
) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  constexpr int SW = 4;
  dim3 blk(SW * 32);
  dim3 grd(Nq + Nk + Nv);
  auto go = [&](auto m_tag) {
    constexpr int MV = decltype(m_tag)::value;
    return launch_pdl(bf16_qkv_splitk_kernel<MV, SW>, grd, blk, st,
                      reinterpret_cast<const __nv_bfloat16*>(X),
                      reinterpret_cast<const __nv_bfloat16*>(Wq),
                      reinterpret_cast<const __nv_bfloat16*>(Wk),
                      reinterpret_cast<const __nv_bfloat16*>(Wv),
                      reinterpret_cast<__nv_bfloat16*>(Q),
                      reinterpret_cast<__nv_bfloat16*>(Ko),
                      reinterpret_cast<__nv_bfloat16*>(Vo),
                      Nq, Nk, Nv, K);
  };
  switch (M) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 3: return go(std::integral_constant<int, 3>{});
    case 4: return go(std::integral_constant<int, 4>{});
    case 5: return go(std::integral_constant<int, 5>{});
    case 6: return go(std::integral_constant<int, 6>{});
    case 7: return go(std::integral_constant<int, 7>{});
    case 8: return go(std::integral_constant<int, 8>{});
    default: return -1;
  }
}

int nanbeige_bf16_gate_up_silu_split(
    const void* X, const void* Wg, const void* Wu, void* Y,
    int M, int I, int K, void* stream
) {
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  constexpr int SW = 4;
  dim3 blk(SW * 32);
  dim3 grd(I);
  auto go = [&](auto m_tag) {
    constexpr int MV = decltype(m_tag)::value;
    return launch_pdl(bf16_gate_up_silu_splitk_kernel<MV, SW>, grd, blk, st,
                      reinterpret_cast<const __nv_bfloat16*>(X),
                      reinterpret_cast<const __nv_bfloat16*>(Wg),
                      reinterpret_cast<const __nv_bfloat16*>(Wu),
                      reinterpret_cast<__nv_bfloat16*>(Y), I, K);
  };
  switch (M) {
    case 1: return go(std::integral_constant<int, 1>{});
    case 2: return go(std::integral_constant<int, 2>{});
    case 3: return go(std::integral_constant<int, 3>{});
    case 4: return go(std::integral_constant<int, 4>{});
    case 5: return go(std::integral_constant<int, 5>{});
    case 6: return go(std::integral_constant<int, 6>{});
    case 7: return go(std::integral_constant<int, 7>{});
    case 8: return go(std::integral_constant<int, 8>{});
    default: return -1;
  }
}

}  // extern "C"
