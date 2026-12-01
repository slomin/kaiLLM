// SPDX-License-Identifier: Apache-2.0
// Fast CUDA ITQ MoE Kernels:
//   1. itq_decode_i8_all_128b: WARPS=4, 128B cache-line coalesced streaming stores
//   2. itq_moe_gemv_splitk: intra-CTA Split-K (WARPS=4, SK=2, PF=2) decode GEMV
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr uint32_t HASH_MUL = 0x9E3779B1u;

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

template <int TB>
__device__ __forceinline__ int lut(const int* __restrict__ table, uint32_t s) {
  return table[(s * HASH_MUL) >> (32 - TB)];
}

__host__ __device__ constexpr bool fmt_v2(int F) { return F >= 32; }
__host__ __device__ constexpr int fmt_step_bits(int F) { return F >= 32 ? F - 32 : F; }
__host__ __device__ constexpr int fmt_steps_per_row(int F) { return F >= 32 ? 8 : 4; }
__host__ __device__ constexpr int fmt_words(int F) { return F >= 32 ? 4 * (F - 32) : 2 * F; }

template <int BPS>
__host__ __device__ constexpr bool two_words() {
  constexpr int B = fmt_step_bits(BPS), SPR = fmt_steps_per_row(BPS), TBITS = 32 * fmt_words(BPS);
  for (int r = 0; r < 16; ++r)
    if (((((SPR * r + 1) * B - 16 + TBITS) % TBITS) & 31) + (SPR - 1) * B + 16 > 64) return false;
  return true;
}

template <int BPS>
__device__ __forceinline__ int window_start(int r) {
  constexpr int B = fmt_step_bits(BPS), SPR = fmt_steps_per_row(BPS), TBITS = 32 * fmt_words(BPS);
  return ((SPR * r + 1) * B - 16 + TBITS) % TBITS;
}

template <int BPS>
struct TileWords {
  uint32_t w0, w1;
};

template <int BPS>
__device__ __forceinline__ TileWords<BPS> load_tile_words(const uint32_t* __restrict__ tile, int r, bool valid) {
  constexpr int TW = fmt_words(BPS);
  TileWords<BPS> t;
  t.w0 = (valid && r < TW) ? __ldg(tile + r) : 0u;
  t.w1 = (TW > 16 && valid && r + 16 < TW) ? __ldg(tile + r + 16) : 0u;
  return t;
}

template <int BPS, int TB>
__device__ __forceinline__ void decode_row_words(const TileWords<BPS>& t, int r, int lane_base,
                                                 const int* __restrict__ table, int (&w)[4]) {
  if constexpr (!fmt_v2(BPS)) {
    uint32_t st[4];
    if constexpr (BPS == 8) {
      const uint32_t prev = __shfl_sync(0xffffffffu, t.w0, lane_base | ((r + 15) & 15));
      st[0] = __funnelshift_r(prev, t.w0, 24) & 0xffffu;
      st[1] = t.w0 & 0xffffu;
      st[2] = (t.w0 >> 8) & 0xffffu;
      st[3] = (t.w0 >> 16) & 0xffffu;
    } else if constexpr (BPS == 4) {
      const uint32_t ww = __shfl_sync(0xffffffffu, t.w0, lane_base | (r >> 1));
      const uint32_t mine = (r & 1) ? (ww >> 16) : (ww & 0xffffu);
      const uint32_t prev = __shfl_sync(0xffffffffu, mine, lane_base | ((r + 15) & 15));
      const uint32_t win = (mine << 16) | prev;
      st[0] = (win >> 4) & 0xffffu;
      st[1] = (win >> 8) & 0xffffu;
      st[2] = (win >> 12) & 0xffffu;
      st[3] = win >> 16;
    } else {
      constexpr int TW = fmt_words(BPS);
      const int ws = window_start<BPS>(r);
      const int wi = ws >> 5, o = ws & 31;
      uint32_t v[3] = {0u, 0u, 0u};
      constexpr int NW = two_words<BPS>() ? 2 : 3;
#pragma unroll
      for (int j = 0; j < NW; ++j) {
        const int idx = (wi + j) % TW;
        const uint32_t a = __shfl_sync(0xffffffffu, t.w0, lane_base | (idx & 15));
        if constexpr (TW > 16) {
          const uint32_t b = __shfl_sync(0xffffffffu, t.w1, lane_base | (idx & 15));
          v[j] = idx < 16 ? a : b;
        } else {
          v[j] = a;
        }
      }
      const uint32_t x0 = __funnelshift_r(v[0], v[1], o);
      const uint32_t x1 = __funnelshift_r(v[1], v[2], o);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int s = k * BPS;
        const uint32_t win = s + 16 <= 32 ? x0 >> s : s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s);
        st[k] = win & 0xffffu;
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = lut<TB>(table, st[k]);
  } else {
    constexpr int B = fmt_step_bits(BPS), TW = fmt_words(BPS);
    const int ws = window_start<BPS>(r);
    const int wi = ws >> 5, o = ws & 31;
    uint32_t v[3] = {0u, 0u, 0u};
    constexpr int NW = two_words<BPS>() ? 2 : 3;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
      const int idx = (wi + j) % TW;
      const uint32_t a = __shfl_sync(0xffffffffu, t.w0, lane_base | (idx & 15));
      if constexpr (TW > 16) {
        const uint32_t b = __shfl_sync(0xffffffffu, t.w1, lane_base | (idx & 15));
        v[j] = idx < 16 ? a : b;
      } else {
        v[j] = a;
      }
    }
    const uint32_t x0 = __funnelshift_r(v[0], v[1], o);
    const uint32_t x1 = __funnelshift_r(v[1], v[2], o);
    const uint32_t x2 = (7 * B + 16 > 64) ? __funnelshift_r(v[2], 0u, o) : 0u;
    int e[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int s = k * B;
      const uint32_t win = s + 16 <= 32 ? x0 >> s
                         : s + 16 <= 64 ? (s >= 32 ? x1 >> (s - 32) : __funnelshift_r(x0, x1, s))
                         : s >= 64 ? x2 >> (s - 64) : __funnelshift_r(x1, x2, s - 32);
      e[k] = lut<TB>(table, win & 0xffffu);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = int(__byte_perm(uint32_t(e[2 * k]), uint32_t(e[2 * k + 1]), 0x5410));
  }
}

// ============================================================================
// 1. itq_decode_i8_all_128b: WARPS=4, 128B full-cache-line streaming stores
// ============================================================================
template <int BPS, int TB>
__device__ __forceinline__ void decode_oct_item(const uint32_t* __restrict__ ebase, int base_tile,
                                                int r, int half, int lane_base, const int* __restrict__ table,
                                                uint4* my_stile) {
  constexpr int TW = fmt_words(BPS);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const TileWords<BPS> tw = load_tile_words<BPS>(ebase + size_t(base_tile + g * 2 + half) * TW, r, true);
    int wd[4];
    decode_row_words<BPS, TB>(tw, r, lane_base, table, wd);
    my_stile[r * 8 + g * 2 + half] = make_uint4(uint32_t(wd[0]), uint32_t(wd[1]), uint32_t(wd[2]), uint32_t(wd[3]));
  }
}

__device__ __noinline__ void decode_oct_rare(int f, const uint32_t* __restrict__ ebase, int base_tile,
                                             int r, int half, int lane_base,
                                             const int* __restrict__ t4, const int* __restrict__ t2,
                                             uint4* my_stile) {
  switch (f) {
    case 4:  decode_oct_item<4, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
    case 10: decode_oct_item<10, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
    case 12: decode_oct_item<12, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
    case 35: decode_oct_item<35, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
    case 36: decode_oct_item<36, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
    default: break;
  }
}

__global__ void __launch_bounds__(128)
itq_decode_i8_all_128b_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                              const int* __restrict__ fmt, const int* __restrict__ table4_g,
                              const int* __restrict__ table2_g, int8_t* __restrict__ w8,
                              int E, int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);
  uint4* s_tiles = reinterpret_cast<uint4*>(t2 + (table2_g ? 1024 : 0));

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const int rt = m >> 4, ct = n >> 4, octs = ct >> 3;
  const int octs_per_exp = rt * octs;
  const int total_octs = E * octs_per_exp;
  uint4* my_stile = s_tiles + warp * 128;

  for (int item = blockIdx.x * 4 + warp; item < total_octs; item += gridDim.x * 4) {
    const int e = item / octs_per_exp;
    const int rem = item - e * octs_per_exp;
    const int rb = rem / octs;
    const int o = rem - rb * octs;
    const int base_tile = rb * ct + o * 8;
    const int f = __ldg(fmt + e);
    if (f == 0) continue;
    const uint32_t* ebase = words + __ldg(woff + e);
    switch (f) {
      case 5:  decode_oct_item<5, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 6:  decode_oct_item<6, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 7:  decode_oct_item<7, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 8:  decode_oct_item<8, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 9:  decode_oct_item<9, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 11: decode_oct_item<11, 12>(ebase, base_tile, r, half, lane_base, t4, my_stile); break;
      case 37: decode_oct_item<37, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 38: decode_oct_item<38, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 39: decode_oct_item<39, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      case 40: decode_oct_item<40, 10>(ebase, base_tile, r, half, lane_base, t2, my_stile); break;
      default: decode_oct_rare(f, ebase, base_tile, r, half, lane_base, t4, t2, my_stile); break;
    }
    __syncwarp();
    const int row_lo = lane >> 3;
    const int c8 = lane & 7;
    int8_t* dst = w8 + (size_t(e) * m + size_t(rb * 16 + row_lo)) * n + size_t(o * 8 + c8) * 16;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      __stcs(reinterpret_cast<uint4*>(dst + size_t(k * 4) * n), my_stile[(row_lo + k * 4) * 8 + c8]);
    }
  }
}

// ============================================================================
// 2. Intra-CTA Split-K Decode GEMV (WARPS=4, SK=2, PF=2 — bit-exact)
// ============================================================================
template <int BPS, int TB, int PF>
__device__ __forceinline__ float gemv_slice_single(const uint32_t* __restrict__ ebase, int rb, int ct,
                                                   int p_begin, int p_end, const int* __restrict__ table,
                                                   const int* __restrict__ xq, const float* __restrict__ xs,
                                                   int nb, int b, int lane) {
  constexpr int TW = fmt_words(BPS);
  const int r = lane & 15, half = lane >> 4, lane_base = lane & 16;
  const uint32_t* rowtiles = ebase + size_t(rb) * ct * TW;
  float acc = 0.f;
  for (int q = p_begin; q < p_end; q += 2 * PF) {
    TileWords<BPS> wbuf[PF][2];
    int pidx[PF];
    bool valid[PF];
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int p = q + half + 2 * i;
      valid[i] = p < p_end;
      pidx[i] = valid[i] ? p : 0;
#pragma unroll
      for (int t = 0; t < 2; ++t)
        wbuf[i][t] = load_tile_words<BPS>(rowtiles + size_t(2 * pidx[i] + t) * TW, r, valid[i]);
    }
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      int part = 0;
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        int w[4];
        decode_row_words<BPS, TB>(wbuf[i][t], r, lane_base, table, w);
        const int4 xv = __ldg(reinterpret_cast<const int4*>(xq) + (size_t(pidx[i]) * nb + b) * 2 + t);
        part = __dp4a(w[0], xv.x, part);
        part = __dp4a(w[1], xv.y, part);
        part = __dp4a(w[2], xv.z, part);
        part = __dp4a(w[3], xv.w, part);
      }
      if (valid[i]) acc += float(part) * __ldg(xs + size_t(pidx[i]) * nb + b);
    }
  }
  return acc;
}

__device__ __noinline__ float gemv_slice_rare(int f, const uint32_t* __restrict__ ebase, int rb, int ct,
                                              int p_begin, int p_end, const int* __restrict__ t4,
                                              const int* __restrict__ t2, const int* __restrict__ xq,
                                              const float* __restrict__ xs, int nb, int b, int lane) {
  switch (f) {
    case 4:  return gemv_slice_single<4, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 10: return gemv_slice_single<10, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 12: return gemv_slice_single<12, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane);
    case 35: return gemv_slice_single<35, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    case 36: return gemv_slice_single<36, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane);
    default: return 0.f;
  }
}

__global__ void __launch_bounds__(128)
itq_moe_gemv_sk2_kernel(const uint32_t* __restrict__ words, const long long* __restrict__ woff,
                        const int* __restrict__ fmt, const float* __restrict__ wscale, const int* __restrict__ ids,
                        int rows, int act_div, const int* __restrict__ table4_g, const int* __restrict__ table2_g,
                        const int* __restrict__ xq, const float* __restrict__ xs, int nb, float* __restrict__ y,
                        int m, int n) {
  extern __shared__ int smem_raw[];
  int* t4 = smem_raw;
  int* t2 = t4 + (table4_g ? 4096 : 0);
  float* red = reinterpret_cast<float*>(t2 + (table2_g ? 1024 : 0));  // [2 groups][2 sk][16]

  if (table4_g) for (int i = threadIdx.x; i < 4096; i += 128) t4[i] = table4_g[i];
  if (table2_g) for (int i = threadIdx.x; i < 1024; i += 128) t2[i] = table2_g[i];
  __syncthreads();
  pdl_trigger();
  pdl_wait();

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int grp = warp >> 1;  // 0..1
  const int ks = warp & 1;    // 0..1
  const int r = lane & 15, half = lane >> 4;
  const int rt = m >> 4, ct = n >> 4, pairs = ct >> 1;
  const int items = rows * rt;

  const int chunk = (pairs + 1) >> 1;
  const int p_begin = ks * chunk;
  const int p_end = (ks == 0) ? (chunk < pairs ? chunk : pairs) : pairs;

  const int total_iters = (items + gridDim.x * 2 - 1) / (gridDim.x * 2);
  for (int it = 0; it < total_iters; ++it) {
    const int item = (it * gridDim.x + blockIdx.x) * 2 + grp;
    float total = 0.f;
    int row = 0, rb = 0, e = -1;
    if (item < items) {
      row = item / rt;
      rb = item - row * rt;
      e = __ldg(ids + row);
      if (e >= 0 && p_begin < p_end) {
        const int b = row / act_div;
        const int f = __ldg(fmt + e);
        if (f != 0) {
          const uint32_t* ebase = words + __ldg(woff + e);
          float acc = 0.f;
          switch (f) {
            case 5:  acc = gemv_slice_single<5, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 6:  acc = gemv_slice_single<6, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 7:  acc = gemv_slice_single<7, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 8:  acc = gemv_slice_single<8, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 9:  acc = gemv_slice_single<9, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 11: acc = gemv_slice_single<11, 12, 2>(ebase, rb, ct, p_begin, p_end, t4, xq, xs, nb, b, lane); break;
            case 37: acc = gemv_slice_single<37, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 38: acc = gemv_slice_single<38, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 39: acc = gemv_slice_single<39, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            case 40: acc = gemv_slice_single<40, 10, 2>(ebase, rb, ct, p_begin, p_end, t2, xq, xs, nb, b, lane); break;
            default: acc = gemv_slice_rare(f, ebase, rb, ct, p_begin, p_end, t4, t2, xq, xs, nb, b, lane); break;
          }
          total = acc + __shfl_xor_sync(0xffffffffu, acc, 16);
        }
      }
    }
    if (half == 0) red[(grp * 2 + ks) * 16 + r] = total;
    __syncthreads();
    if (ks == 0 && half == 0 && item < items && e >= 0) {
      const float sum = red[(grp * 2 + 0) * 16 + r] + red[(grp * 2 + 1) * 16 + r];
      y[size_t(row) * m + rb * 16 + r] = sum * __ldg(wscale + e);
    }
    if (it + 1 < total_iters) __syncthreads();
  }
}

}  // namespace

extern "C" int itq_decode_i8_all_128b(const void* words, const void* woff, const void* fmt,
                                      const void* table4, const void* table2, void* w8,
                                      int E, int m, int n, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 128 || E < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0)) + sizeof(uint4) * 4 * 128;
  const int total_octs = E * (m >> 4) * (n >> 7);
  const int blocks = std::max(1, std::min(sm_count() * 6, (total_octs + 3) / 4));
  itq_decode_i8_all_128b_kernel<<<blocks, 128, smem, stream>>>(
      reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
      reinterpret_cast<const int*>(fmt), reinterpret_cast<const int*>(table4),
      reinterpret_cast<const int*>(table2), reinterpret_cast<int8_t*>(w8), E, m, n);
  return int(cudaGetLastError());
}

extern "C" int itq_moe_gemv_sk2(const void* words, const void* woff, const void* fmt, const void* wscale,
                                const void* ids, int rows, int act_div, const void* table4, const void* table2,
                                const void* xq, const void* xs, int nb, void* y, int m, int n,
                                void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (m % 16 || n % 32 || rows < 1 || act_div < 1 || nb < 1 || (!table4 && !table2)) return int(cudaErrorInvalidValue);
  const int items = rows * (m >> 4);
  const size_t smem = sizeof(int) * ((table4 ? 4096 : 0) + (table2 ? 1024 : 0)) + sizeof(float) * 64;
  const int blocks = std::max(1, std::min(sm_count() * 4, (items + 1) / 2));
  return launch_k(itq_moe_gemv_sk2_kernel, dim3(blocks), dim3(128), smem, stream,
                  reinterpret_cast<const uint32_t*>(words), reinterpret_cast<const long long*>(woff),
                  reinterpret_cast<const int*>(fmt), reinterpret_cast<const float*>(wscale),
                  reinterpret_cast<const int*>(ids), rows, act_div,
                  reinterpret_cast<const int*>(table4), reinterpret_cast<const int*>(table2),
                  reinterpret_cast<const int*>(xq), reinterpret_cast<const float*>(xs), nb,
                  reinterpret_cast<float*>(y), m, n);
}
