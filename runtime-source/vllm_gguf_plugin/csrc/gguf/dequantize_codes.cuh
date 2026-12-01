// IQ codes kernels (checked by tests/gpu/test_iq_mmq.py).
// The IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S experts as exact int8 codes (one per value, in value order) and
// float32 sub-block scales, code * scale == dequantize.cuh's float value bit for bit:
//   IQ1_S / IQ1_M  code 8 (g + delta) in {-9, -7, -1, 1, 7, 9}, scale d (2 l + 1) / 8 per 32 (IQ1_S) / 16 (IQ1_M)
//   IQ2_*          code +-grid (8 / 25 / 43, the sign bits applied), scale d (0.5 + l) / 4 per 32 (IQ2_XXS) / 16
// for the int8 tensor-core prefill GEMM (triton/fused_moe/iq_mmq.py i8w_moe_gemm): an int8 workspace is half the
// BF16 one of the dequantize path, and the GEMM reads it with coalesced, pipelined loads.  Same thread mapping as the
// dequantize kernels (one warp per 256 values, 8 values per thread, one 8-byte store), DQ_IQ_ROWS warps per block.
// Output: one buffer, the m x n codes then the m x n / group float32 scales.

static __device__ __forceinline__ void codes_store8(int8_t* c, const int8_t* v) {
  *reinterpret_cast<uint2*>(c) = *reinterpret_cast<const uint2*>(v);
}

static __global__ void codes_block_iq2_xxs(const void* __restrict__ vx, int8_t* __restrict__ cc,
                                           float* __restrict__ ss, const int64_t nb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= nb) return;
  const block_iq2_xxs* x = (const block_iq2_xxs*)vx;
  const int il = threadIdx.x / 8;  // 0...3
  const int ib = threadIdx.x % 8;  // 0...7
  const uint16_t* q2 = x[i].qs + 4 * ib;
  const uint8_t* aux8 = (const uint8_t*)q2;
  const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[il]);
  const uint32_t aux32 = q2[2] | (q2[3] << 16);
  const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
  alignas(8) int8_t v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (signs & kmask_iq2xs[j]) ? (int8_t)(-(int)grid[j]) : (int8_t)grid[j];
  codes_store8(cc + i * QK_K + 32 * ib + 8 * il, v);
  if (il == 0) ss[i * 8 + ib] = __half2float(x[i].d) * (0.5f + (aux32 >> 28)) * 0.25f;
}

static __global__ void codes_block_iq2_xs(const void* __restrict__ vx, int8_t* __restrict__ cc,
                                          float* __restrict__ ss, const int64_t nb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= nb) return;
  const block_iq2_xs* x = (const block_iq2_xs*)vx;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  const uint16_t* q2 = x[i].qs + 4 * ib;
  const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q2[il] & 511));
  const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
  alignas(8) int8_t v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (signs & kmask_iq2xs[j]) ? (int8_t)(-(int)grid[j]) : (int8_t)grid[j];
  codes_store8(cc + i * QK_K + 32 * ib + 8 * il, v);
  if (il % 2 == 0)
    ss[i * 16 + 2 * ib + il / 2] =
        __half2float(x[i].d) * (0.5f + ((x[i].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
}

static __global__ void codes_block_iq2_s(const void* __restrict__ vx, int8_t* __restrict__ cc,
                                         float* __restrict__ ss, const int64_t nb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= nb) return;
  const block_iq2_s* x = (const block_iq2_s*)vx;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  const uint8_t* grid = (const uint8_t*)(iq2s_grid + (x[i].qs[4 * ib + il] | ((x[i].qh[ib] << (8 - 2 * il)) & 0x300)));
  const uint8_t signs = x[i].qs[QK_K / 8 + 4 * ib + il];
  alignas(8) int8_t v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (signs & kmask_iq2xs[j]) ? (int8_t)(-(int)grid[j]) : (int8_t)grid[j];
  codes_store8(cc + i * QK_K + 32 * ib + 8 * il, v);
  if (il % 2 == 0)
    ss[i * 16 + 2 * ib + il / 2] =
        __half2float(x[i].d) * (0.5f + ((x[i].scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
}

static __global__ void codes_block_iq1_s(const void* __restrict__ vx, int8_t* __restrict__ cc,
                                         float* __restrict__ ss, const int64_t nb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= nb) return;
  const block_iq1_s* x = (const block_iq1_s*)vx;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  const int dl = (x[i].qh[ib] & 0x8000) ? -9 : -7;  // 8 delta
  uint32_t grid32[2];
  const int8_t* q = (const int8_t*)grid32;
  grid32[0] = iq1s_grid_gpu[x[i].qs[4 * ib + il] | (((x[i].qh[ib] >> 3 * il) & 7) << 8)];
  grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
  grid32[0] &= 0x0f0f0f0f;
  alignas(8) int8_t v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (int8_t)(8 * q[j] + dl);
  codes_store8(cc + i * QK_K + 32 * ib + 8 * il, v);
  if (il == 0) {
    const float d = __half2float(x[i].d) * (2 * ((x[i].qh[ib] >> 12) & 7) + 1);
    ss[i * 8 + ib] = d * 0.125f;
  }
}

static __global__ void codes_block_iq1_m(const void* __restrict__ vx, int8_t* __restrict__ cc,
                                         float* __restrict__ ss, const int64_t nb) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.y + threadIdx.y;
  if (i >= nb) return;
  const block_iq1_m* x = (const block_iq1_m*)vx;
  const int il = threadIdx.x / 8;
  const int ib = threadIdx.x % 8;
  const uint16_t* sc = (const uint16_t*)x[i].scales;
  const int dl = (x[i].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2))) ? -9 : -7;
  uint32_t grid32[2];
  const int8_t* q = (const int8_t*)grid32;
  grid32[0] = iq1s_grid_gpu[x[i].qs[4 * ib + il] | (((x[i].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
  grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
  grid32[0] &= 0x0f0f0f0f;
  alignas(8) int8_t v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = (int8_t)(8 * q[j] + dl);
  codes_store8(cc + i * QK_K + 32 * ib + 8 * il, v);
  if (il % 2 == 0) {
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int ib16 = 2 * ib + il / 2;
    const float d = __half2float(scale.f16) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    ss[i * 16 + ib16] = d * 0.125f;
  }
}

// values per scale (0: not a codes type)
static inline int ggml_iq_codes_group(int64_t type) {
  switch (type) {
    case 16:  // IQ2_XXS
    case 19:  // IQ1_S
      return 32;
    case 17:  // IQ2_XS
    case 22:  // IQ2_S
    case 29:  // IQ1_M
      return 16;
    default:
      return 0;
  }
}

static void ggml_iq_codes_cuda(int64_t type, const void* vx, int8_t* cc, float* ss, const int64_t k,
                               cudaStream_t stream) {
  const int64_t nb = k / QK_K;
  switch (type) {
    case 16:
      codes_block_iq2_xxs<<<(nb + DQ_IQ_ROWS - 1) / DQ_IQ_ROWS, dim3(32, DQ_IQ_ROWS), 0, stream>>>(vx, cc, ss, nb);
      break;
    case 17:
      codes_block_iq2_xs<<<(nb + DQ_IQ_ROWS - 1) / DQ_IQ_ROWS, dim3(32, DQ_IQ_ROWS), 0, stream>>>(vx, cc, ss, nb);
      break;
    case 19:
      codes_block_iq1_s<<<(nb + DQ_IQ_ROWS - 1) / DQ_IQ_ROWS, dim3(32, DQ_IQ_ROWS), 0, stream>>>(vx, cc, ss, nb);
      break;
    case 22:
      codes_block_iq2_s<<<(nb + DQ_IQ_ROWS - 1) / DQ_IQ_ROWS, dim3(32, DQ_IQ_ROWS), 0, stream>>>(vx, cc, ss, nb);
      break;
    case 29:
      codes_block_iq1_m<<<(nb + DQ_IQ_ROWS - 1) / DQ_IQ_ROWS, dim3(32, DQ_IQ_ROWS), 0, stream>>>(vx, cc, ss, nb);
      break;
    default:
      break;
  }
}
