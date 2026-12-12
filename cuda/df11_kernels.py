"""Decoders for standard DFloat11 files. Df11Fast is ours; Df11Official launches the
official kernel (decode.ptx from the dfloat11 package) exactly as dfloat11 0.5.0 does,
for comparisons. _target, _launch, time_kernel and Df11Official are copied from
WeightLab/idx8-kernels, cuda/kernels.py.

Df11Fast: a faster decoder for standard DFloat11 files: same inputs as DFloat11's own kernel
(decode.cu: luts, encoded_exponent, sign_mantissa, output_positions, gaps), same output,
bit for bit. reference.py is its CPU reference.

What differs from decode.cu (Apache-2.0, LeanModels/DFloat11), which this does not copy
(version 2, df11_decode_fast2, the default):
- up to three codes per lookup of `bits` bits (tables.multi_lut), in both passes (count,
  then decode), with tables.multi_lut_prefix to keep only the codes that start inside
  the window; DF11's tables for longer codes;
- a warp-shuffle prefix sum instead of a scan over shared memory;
- sign/mantissa bytes are read in a coalesced write-out, four weights per 8-byte store,
  instead of by each thread at its own position.
Version 1 (df11_decode_fast) decodes each window once, keeping each thread's exponents
in a row of shared memory while it counts them; the rows cost occupancy (README).
The grouping is the format's: one thread per 8-byte window, 512 windows per CUDA block,
the block's first output at output_positions[block].
"""
import math

import cupy as cp
import numpy as np

from tables import multi_lut, multi_lut_prefix

_max_shared = {}


def _target(unit, out):
    """Where to decode: the caller's buffer (any CUDA array of >= n uint16, e.g. a
    torch tensor via DLPack), or the unit's own, allocated on first use only."""
    if out is not None:
        return out
    if unit._out is None:
        unit._out = cp.empty(unit.n, cp.uint16)
    return unit._out


def _launch(fn, grid, block, args, shared, stream):
    if shared > 48 * 1024 and _max_shared.get(id(fn), 0) < shared:
        if cp.cuda.runtime.is_hip:                  # AMD: no opt-in; a fixed limit per work-group
            limit = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["sharedMemPerBlock"]
            if shared > limit:
                raise ValueError(f"{shared} bytes of shared memory, over this GPU's {limit}: use fewer threads")
        else:
            fn.max_dynamic_shared_size_bytes = shared   # opt in above the 48 KB default
        _max_shared[id(fn)] = shared
    if stream is None:
        fn(grid, block, args, shared_mem=shared)
    else:
        with stream:
            fn(grid, block, args, shared_mem=shared)


def time_kernel(fn, repeat=20, warmup=3):
    """(median, minimum) kernel time in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    cp.cuda.Device().synchronize()
    times = []
    for _ in range(repeat):
        a, b = cp.cuda.Event(), cp.cuda.Event()
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(cp.cuda.get_elapsed_time(a, b))
    return float(np.median(times)), float(np.min(times))


SRC = r'''
// Shuffles within groups of 32 lanes: a CUDA warp, or half of an AMD wave64 (the
// width argument splits the wave; HIP's non-sync shuffles take no mask). Kernels
// here call such a group a warp: lane = tid & 31, warp = tid >> 5.
#if defined(__HIP__) || defined(__HIPCC_RTC__)
#define SHFL_UP32(v, o)   __shfl_up((v), (o), 32)
#define SHFL_DOWN32(v, o) __shfl_down((v), (o), 32)
#else
#define SHFL_UP32(v, o)   __shfl_up_sync(0xffffffffu, (v), (o))
#define SHFL_DOWN32(v, o) __shfl_down_sync(0xffffffffu, (v), (o))
#endif
typedef unsigned int u32;
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
typedef unsigned long long u64;

__device__ __forceinline__ u32 bswap32(u32 x) { return __byte_perm(x, 0, 0x0123); }

extern "C" __global__ void df11_decode_fast(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps,
    u16* __restrict__ outputs, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int row_len, int stage_len)
{
    constexpr int MS = 3;
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;                                   // 16 KiB
    u16* s_mcum = (u16*)(smem + 4096 * 4);                      // 8 KiB
    int* s_warp = (int*)(smem + 4096 * 6);                      // 32 x 4 bytes
    u8*  s_lut  = smem + 4096 * 6 + 128;
    u8*  s_row  = s_lut + ((lut_bytes + 15) & ~15);
    u8*  s_stage = s_row + ((T * row_len + 15) & ~15);
    for (int k = tid; k < 4096; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    // This thread's window: 8 bytes, and 4 more for the last code (big-endian bits).
    const i64 t = (i64)blockIdx.x * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    const u32 two = ((u32)gaps[gi] << 8) | gaps[gi + 1];        // gaps is padded (decode.cu reads it too)
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    // Decode every code that starts in [gap, 64) of the window, once, into the row.
    u8* row = s_row + tid * row_len;
    int cnt = 0;
    if (b0 < n_bytes) {
        u64 buf = hi << gap;
        int nb = 64 - gap, pos = gap;
        bool refilled = false;
        while (pos < 64) {
            if (nb < 32 && !refilled) { buf |= (u64)margin << (32 - nb); nb += 32; refilled = true; }
            const u32 x = (u32)(buf >> 52);
            const u32 m = s_mlut[x];
            int k = (int)(m >> 28);
            if (k) {
                int l = (int)(m >> 24) & 15;
                if (pos + l > 64) {                             // keep the codes that start inside
                    const u32 c = s_mcum[x];
                    const int l1 = c & 15, l12 = (c >> 4) & 15;
                    int kk = 1, step = l1;
                    if (k >= 2 && pos + l1 < 64) { kk = 2; step = l12; }
                    if (k >= 3 && pos + l12 < 64) { kk = 3; step = l; }
                    k = kk; l = step;
                }
                #pragma unroll
                for (int j = 0; j < MS; ++j) row[cnt + j] = (u8)(m >> (8 * j));
                buf <<= l; nb -= l; pos += l; cnt += k;
                continue;
            }
            const u32 w = (u32)(buf >> 32);
            int table = 0, shift = 24;
            u8 v = s_lut[(w >> 24) & 0xFF];
            while (v >= 240 && shift > 0) {
                table = 256 - v;
                shift -= 8;
                v = s_lut[table * 256 + ((w >> shift) & 0xFF)];
            }
            const int l = s_lens[v];
            row[cnt++] = v;
            buf <<= l; nb -= l; pos += l;
        }
    }

    // Exclusive prefix sum of the counts over the block (warp shuffles, then warp totals).
    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;                // exclusive warp offsets
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;

    // The block writes outputs [first, last): last = min(next group's first, n_elements).
    const i64 first = position_offsets[blockIdx.x];
    const i64 last = min((i64)position_offsets[blockIdx.x + 1], n_elements);
    const int n_out = (int)max((i64)0, last - first);
    for (int j = 0; j < cnt; ++j) {
        const int idx = ex + j;
        if (idx < n_out && idx < stage_len) s_stage[idx] = row[j];
    }
    __syncthreads();

    // Coalesced write-out: a scalar head up to a multiple of 4 outputs, then four per step.
    const int head = min(n_out, (int)((4 - (first & 3)) & 3));
    if (tid < head) {
        const u32 sm = sign_mantissa[first + tid];
        outputs[first + tid] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[tid] << 7) | (sm & 0x7F));
    }
    for (int k = head + tid * 4; k < n_out; k += T * 4) {
        const i64 g = first + k;                                // a multiple of 4
        if (k + 4 <= n_out) {
            const u32 sm4 = *(const u32*)(sign_mantissa + g);
            u64 o = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                o |= (u64)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F)) << (16 * j);
            }
            *(u64*)(outputs + g) = o;
        } else {
            for (int j = 0; k + j < n_out; ++j) {
                const u32 sm = sign_mantissa[g + j];
                outputs[g + j] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F));
            }
        }
    }
}

// Version 2: two passes, like decode.cu, so no per-thread rows: count the codes of the
// window (up to three per lookup), prefix-sum, then decode again straight into the
// staging buffer. Lookup tables of `bits` bits (11 by default: 8 + 4 KiB), so a block
// needs about 26 KiB of shared memory for Qwen3 units, as few as decode.cu's.
template <bool WRITE>
__device__ __forceinline__ int window_pass(u64 hi, u32 margin, int gap, int bits,
    const u32* s_mlut, const u16* s_mcum, const u8* s_lut, const u8* s_lens,
    u8* stage, int ex, int n_out)
{
    constexpr int MS = 3;
    u64 buf = hi << gap;
    int nb = 64 - gap, pos = gap, cnt = 0;
    bool refilled = false;
    const int shift = 64 - bits;
    while (pos < 64) {
        if (nb < 32 && !refilled) { buf |= (u64)margin << (32 - nb); nb += 32; refilled = true; }
        const u32 x = (u32)(buf >> shift);
        const u32 m = s_mlut[x];
        int k = (int)(m >> 28);
        if (k) {
            int l = (int)(m >> 24) & 15;
            if (pos + l > 64) {                             // keep the codes that start inside
                const u32 c = s_mcum[x];
                const int l1 = c & 15, l12 = (c >> 4) & 15;
                int kk = 1, step = l1;
                if (k >= 2 && pos + l1 < 64) { kk = 2; step = l12; }
                if (k >= 3 && pos + l12 < 64) { kk = 3; step = l; }
                k = kk; l = step;
            }
            if (WRITE) {
                #pragma unroll
                for (int j = 0; j < MS; ++j)
                    if (j < k && ex + cnt + j < n_out) stage[ex + cnt + j] = (u8)(m >> (8 * j));
            }
            buf <<= l; nb -= l; pos += l; cnt += k;
            continue;
        }
        const u32 w = (u32)(buf >> 32);
        int table = 0, sh = 24;
        u8 v = s_lut[(w >> 24) & 0xFF];
        while (v >= 240 && sh > 0) {
            table = 256 - v;
            sh -= 8;
            v = s_lut[table * 256 + ((w >> sh) & 0xFF)];
        }
        if (WRITE && ex + cnt < n_out) stage[ex + cnt] = v;
        const int l = s_lens[v];
        buf <<= l; nb -= l; pos += l; ++cnt;
    }
    return cnt;
}

extern "C" __global__ void df11_decode_fast2(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps,
    u16* __restrict__ outputs, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps)
{
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_stage = s_lut + ((lut_bytes + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 t = (i64)blockIdx.x * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    // decode.cu reads gaps[gi + 1] even for the last window, one byte past the array;
    // here that byte counts as 0 (it only ever holds padding bits).
    const u32 lo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | lo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    const int cnt = live ? window_pass<false>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, 0, 0, 0) : 0;

    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;

    const i64 first = position_offsets[blockIdx.x];
    const i64 last = min((i64)position_offsets[blockIdx.x + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live) window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, s_stage, ex, n_out);
    __syncthreads();

    const int head = min(n_out, (int)((4 - (first & 3)) & 3));
    if (tid < head) {
        const u32 sm = sign_mantissa[first + tid];
        outputs[first + tid] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[tid] << 7) | (sm & 0x7F));
    }
    for (int k = head + tid * 4; k < n_out; k += T * 4) {
        const i64 g = first + k;
        if (k + 4 <= n_out) {
            const u32 sm4 = *(const u32*)(sign_mantissa + g);
            u64 o = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 sm = (sm4 >> (8 * j)) & 0xFF;
                o |= (u64)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F)) << (16 * j);
            }
            *(u64*)(outputs + g) = o;
        } else {
            for (int j = 0; k + j < n_out; ++j) {
                const u32 sm = sign_mantissa[g + j];
                outputs[g + j] = (u16)(((sm & 0x80) << 8) | ((u32)s_stage[k + j] << 7) | (sm & 0x7F));
            }
        }
    }
}

// ---- fused decode + matvec for standard DF11 files (df11_fused_matvec + df11_fused_fixup) ----
// y = W x for one matrix of a DF11 unit (flat range [m_start, m_end), rows of in_f), batch 1.
// One CUDA block per window group, as the decoder: it decodes its group into shared memory
// (the two passes of df11_decode_fast2), never writes the weights, and multiplies them by x
// row segment by row segment. A row that lies wholly in the group is summed and written
// (BF16, round to nearest even); a row that began in an earlier group leaves its partial sum
// in slot 0 of the group, a row that goes on in a later group in slot 1 (reference.py
// fused_segments). df11_fused_fixup then adds each split row's partials in group order.
// Every sum has a fixed order: the same bits on every run.

__device__ __forceinline__ float bf16_bits_to_f32(u32 b) { return __uint_as_float(b << 16); }
__device__ __forceinline__ u16 f32_to_bf16_rne(float v) {
    const u32 f = __float_as_uint(v);           // no NaN in these sums
    return (u16)((f + 0x7FFFu + ((f >> 16) & 1u)) >> 16);
}

extern "C" __global__ void df11_fused_matvec(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps,
    int g_first, i64 m_start, i64 m_end, int in_f,
    const u16* __restrict__ x, u16* __restrict__ y, float* __restrict__ partials, int flip_sign)
{
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    float* s_red = (float*)s_warp;                               // reused after the scan
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_stage = s_lut + ((lut_bytes + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 g = (i64)g_first + blockIdx.x;                     // the window group
    const i64 t = g * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    const u32 glo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | glo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    const int cnt = live ? window_pass<false>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, 0, 0, 0) : 0;
    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;
    const i64 first = position_offsets[g];
    const i64 last = min((i64)position_offsets[g + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live) window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, s_stage, ex, n_out);
    __syncthreads();                                            // stage filled; s_warp free

    if (flip_sign == 2) return;                                 // tests only: decode, no multiply
    // the matrix-local range this group holds, and its rows
    const i64 lo = max(first, m_start) - m_start;
    const i64 hi_e = min(first + n_out, m_end) - m_start;
    if (lo >= hi_e) return;                                     // uniform across the block
    const u32 flip = flip_sign ? 0x8000u : 0u;
    const u8* stage = s_stage + (m_start - first);              // stage[k] is matrix element k
    for (i64 r = lo / in_f; r <= (hi_e - 1) / in_f; ++r) {
        const i64 row0 = r * in_f;
        const i64 a = max(lo, row0), b = min(hi_e, row0 + in_f);
        float acc = 0.f;
        for (i64 k = a + tid; k < b; k += T) {
            const u32 sm = sign_mantissa[m_start + k];
            const u32 w = (((sm & 0x80u) << 8) ^ flip) | ((u32)stage[k] << 7) | (sm & 0x7Fu);
            acc = fmaf(bf16_bits_to_f32(w), bf16_bits_to_f32(x[k - row0]), acc);
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += SHFL_DOWN32(acc, o);
        if (lane == 0) s_red[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float sum = 0.f;
            for (int w8 = 0; w8 < (T >> 5); ++w8) sum += s_red[w8];
            const bool before = row0 < lo, after = row0 + in_f > hi_e;
            if (!before && !after) y[r] = f32_to_bf16_rne(sum);
            else partials[2 * (i64)blockIdx.x + (before ? 0 : 1)] = sum;
        }
        __syncthreads();                                        // s_red reused by the next row
    }
}

// Chunked variant: the group's matrix range is cut into chunks of 256 weights that never
// cross a row; warp w takes chunks w, w + 16, ... (8 weights per lane, one warp reduction
// per chunk, no block-wide barrier per row); then thread j adds the chunk sums of the
// group's row j in chunk order. Same split between groups and slots as df11_fused_matvec.
extern "C" __global__ void df11_fused_matvec2(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps,
    int g_first, i64 m_start, i64 m_end, int in_f,
    const u16* __restrict__ x, u16* __restrict__ y, float* __restrict__ partials, int flip_sign)
{
    constexpr int CH = 256;
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_stage = s_lut + ((lut_bytes + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 g = (i64)g_first + blockIdx.x;                     // the window group
    const i64 t = g * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    const u32 glo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | glo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    const int cnt = live ? window_pass<false>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, 0, 0, 0) : 0;
    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;
    const i64 first = position_offsets[g];
    const i64 last = min((i64)position_offsets[g + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live) window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, s_stage, ex, n_out);
    __syncthreads();                                            // stage filled; s_warp free

    float* s_chunk = (float*)(s_stage + ((stage_len + 15) & ~15));   // one sum per chunk

    const i64 lo = max(first, m_start) - m_start;
    const i64 hi_e = min(first + n_out, m_end) - m_start;
    if (lo >= hi_e) return;                                     // uniform across the block
    const u32 flip = flip_sign ? 0x8000u : 0u;
    const u8* stage = s_stage + (m_start - first);              // stage[k] is matrix element k
    const i64 r_lo = lo / in_f, r_hi = (hi_e - 1) / in_f;
    const int nw = T >> 5;

    // chunks, row by row: row r covers columns [ca, cb) here; its chunks are the 256-column
    // blocks [256 j, 256 (j + 1)) that meet it, numbered in order
    int cid = 0;
    for (i64 r = r_lo; r <= r_hi; ++r) {
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        for (int j = ca / CH; j * CH < cb; ++j, ++cid) {
            if (cid % nw != warp) continue;
            const int c0 = max(ca, j * CH), c1 = min(cb, (j + 1) * CH);
            float acc = 0.f;
            const int k0 = j * CH + lane * 8;                   // this lane's 8 columns
            if (k0 >= c0 && k0 + 8 <= c1) {
                const uint4 xv = *(const uint4*)(x + k0);       // in_f and k0 are multiples of 8
                const u32 xs[4] = {xv.x, xv.y, xv.z, xv.w};
                #pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const i64 kk = row0 + k0 + q;
                    const u32 sm = sign_mantissa[m_start + kk];
                    const u32 w = (((sm & 0x80u) << 8) ^ flip) | ((u32)stage[kk] << 7) | (sm & 0x7Fu);
                    const u32 xb = (q & 1) ? (xs[q >> 1] >> 16) : (xs[q >> 1] & 0xFFFFu);
                    acc = fmaf(bf16_bits_to_f32(w), bf16_bits_to_f32(xb), acc);
                }
            } else {
                for (int q = 0; q < 8; ++q) {
                    const int c = k0 + q;
                    if (c < c0 || c >= c1) continue;
                    const i64 kk = row0 + c;
                    const u32 sm = sign_mantissa[m_start + kk];
                    const u32 w = (((sm & 0x80u) << 8) ^ flip) | ((u32)stage[kk] << 7) | (sm & 0x7Fu);
                    acc = fmaf(bf16_bits_to_f32(w), bf16_bits_to_f32(x[c]), acc);
                }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += SHFL_DOWN32(acc, o);
            if (lane == 0) s_chunk[cid] = acc;
        }
    }
    __syncthreads();
    // thread j: row r_lo + j, its chunks in order
    const i64 r = r_lo + tid;
    if (r <= r_hi) {
        int c_first = 0;
        for (i64 rr = r_lo; rr < r; ++rr) {
            const i64 q0 = rr * in_f;
            const int qa = (int)(max(lo, q0) - q0), qb = (int)(min(hi_e, q0 + in_f) - q0);
            c_first += (qb - 1) / CH - qa / CH + 1;
        }
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        const int n_c = (cb - 1) / CH - ca / CH + 1;
        float sum = 0.f;
        for (int c = 0; c < n_c; ++c) sum += s_chunk[c_first + c];
        const bool before = row0 < lo, after = row0 + in_f > hi_e;
        if (!before && !after) y[r] = f32_to_bf16_rne(sum);
        else partials[2 * (i64)blockIdx.x + (before ? 0 : 1)] = sum;
    }
}

// Variant 3: the chunks of variant 2, read as variant 1 reads (lane l takes weights
// l, l + 32, ... of the chunk, so a warp's loads are consecutive bytes).
extern "C" __global__ void df11_fused_matvec3(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps,
    int g_first, i64 m_start, i64 m_end, int in_f,
    const u16* __restrict__ x, u16* __restrict__ y, float* __restrict__ partials, int flip_sign)
{
    constexpr int CH = 256;
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_stage = s_lut + ((lut_bytes + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 g = (i64)g_first + blockIdx.x;                     // the window group
    const i64 t = g * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    const u32 glo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | glo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    const int cnt = live ? window_pass<false>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, 0, 0, 0) : 0;
    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;
    const i64 first = position_offsets[g];
    const i64 last = min((i64)position_offsets[g + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live) window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, s_stage, ex, n_out);
    __syncthreads();                                            // stage filled; s_warp free

    float* s_chunk = (float*)(s_stage + ((stage_len + 15) & ~15));   // one sum per chunk

    const i64 lo = max(first, m_start) - m_start;
    const i64 hi_e = min(first + n_out, m_end) - m_start;
    if (lo >= hi_e) return;                                     // uniform across the block
    const u32 flip = flip_sign ? 0x8000u : 0u;
    const u8* stage = s_stage + (m_start - first);              // stage[k] is matrix element k
    const i64 r_lo = lo / in_f, r_hi = (hi_e - 1) / in_f;
    const int nw = T >> 5;

    // chunks, row by row: row r covers columns [ca, cb) here; its chunks are the 256-column
    // blocks [256 j, 256 (j + 1)) that meet it, numbered in order
    int cid = 0;
    for (i64 r = r_lo; r <= r_hi; ++r) {
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        for (int j = ca / CH; j * CH < cb; ++j, ++cid) {
            if (cid % nw != warp) continue;
            const int c0 = max(ca, j * CH), c1 = min(cb, (j + 1) * CH);
            float acc = 0.f;
            #pragma unroll
            for (int it = 0; it < CH / 32; ++it) {              // lanes read consecutive weights
                const int c = j * CH + it * 32 + lane;
                if (c < c0 || c >= c1) continue;
                const i64 kk = row0 + c;
                const u32 sm = sign_mantissa[m_start + kk];
                const u32 w = (((sm & 0x80u) << 8) ^ flip) | ((u32)stage[kk] << 7) | (sm & 0x7Fu);
                acc = fmaf(bf16_bits_to_f32(w), bf16_bits_to_f32(x[c]), acc);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += SHFL_DOWN32(acc, o);
            if (lane == 0) s_chunk[cid] = acc;
        }
    }
    __syncthreads();
    // thread j: row r_lo + j, its chunks in order
    const i64 r = r_lo + tid;
    if (r <= r_hi) {
        int c_first = 0;
        for (i64 rr = r_lo; rr < r; ++rr) {
            const i64 q0 = rr * in_f;
            const int qa = (int)(max(lo, q0) - q0), qb = (int)(min(hi_e, q0 + in_f) - q0);
            c_first += (qb - 1) / CH - qa / CH + 1;
        }
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        const int n_c = (cb - 1) / CH - ca / CH + 1;
        float sum = 0.f;
        for (int c = 0; c < n_c; ++c) sum += s_chunk[c_first + c];
        const bool before = row0 < lo, after = row0 + in_f > hi_e;
        if (!before && !after) y[r] = f32_to_bf16_rne(sum);
        else partials[2 * (i64)blockIdx.x + (before ? 0 : 1)] = sum;
    }
}

// Variant 4 (2026-10-19): variant 3 with one decode pass. Pass 1 writes each window's symbols into its thread's row in
// shared memory while counting them (as df11_decode_fast, version 1, did, but with the `bits`-bit tables of version 2);
// pass 2 copies the row into the stage at the prefix offset. The stage, and so every output, is variant 3's.
// results/fused4/PREDICTIONS.md.
extern "C" __global__ void df11_fused_matvec4(
    const u8*  __restrict__ luts, int n_luts,
    const u8*  __restrict__ codes, i64 n_bytes,
    const u8*  __restrict__ sign_mantissa,
    const u32* __restrict__ position_offsets,
    const u8*  __restrict__ gaps, i64 n_elements,
    const u32* __restrict__ mlut, const u16* __restrict__ mcum,
    int bits, int stage_len, i64 n_gaps,
    int g_first, i64 m_start, i64 m_end, int in_f,
    const u16* __restrict__ x, u16* __restrict__ y, float* __restrict__ partials, int flip_sign, int row_len)
{
    constexpr int CH = 256;
    extern __shared__ __align__(16) u8 smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ntab = 1 << bits;
    const int lut_bytes = n_luts * 256;
    u32* s_mlut = (u32*)smem;
    u16* s_mcum = (u16*)(smem + ntab * 4);
    int* s_warp = (int*)(smem + ntab * 6);
    u8*  s_lut  = smem + ntab * 6 + 128;
    u8*  s_rows = s_lut + ((lut_bytes + 15) & ~15);              // row_len bytes per thread: its window's symbols
    u8*  s_stage = s_rows + ((T * row_len + 15) & ~15);
    for (int k = tid; k < ntab; k += T) { s_mlut[k] = mlut[k]; s_mcum[k] = mcum[k]; }
    for (int k = tid; k < lut_bytes; k += T) s_lut[k] = luts[k];
    const u8* s_lens = s_lut + lut_bytes - 256;

    const i64 g = (i64)g_first + blockIdx.x;                     // the window group
    const i64 t = g * T + tid;
    const i64 b0 = t * 8;
    u64 hi = 0;
    u32 margin = 0;
    if (b0 + 12 <= n_bytes) {
        const u32 w0 = *(const u32*)(codes + b0), w1 = *(const u32*)(codes + b0 + 4);
        hi = ((u64)bswap32(w0) << 32) | bswap32(w1);
        margin = bswap32(*(const u32*)(codes + b0 + 8));
    } else {
        for (int j = 0; j < 12; ++j) {
            const u32 v = (b0 + j < n_bytes) ? codes[b0 + j] : 0u;
            if (j < 8) hi |= (u64)v << (56 - 8 * j); else margin |= v << (24 - 8 * (j - 8));
        }
    }
    const i64 gi = t * 5 / 8;
    const u32 glo = gi + 1 < n_gaps ? gaps[gi + 1] : 0u;
    const u32 two = gi < n_gaps ? (((u32)gaps[gi] << 8) | glo) : 0u;
    const int gap = (two >> (11 - (int)(t * 5 % 8))) & 0x1F;
    __syncthreads();                                            // tables loaded

    const bool live = b0 < n_bytes;
    u8* row = s_rows + tid * row_len;
    // the only decode: symbols into this thread's row while counting (row_len >= every window's count + 3)
    const int cnt = live ? window_pass<true>(hi, margin, gap, bits, s_mlut, s_mcum, s_lut, s_lens, row, 0, row_len) : 0;
    int incl = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = SHFL_UP32(incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_warp[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        const int nw = T >> 5;
        int wv = lane < nw ? s_warp[lane] : 0, winc = wv;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = SHFL_UP32(winc, o);
            if (lane >= o) winc += v;
        }
        if (lane < nw) s_warp[lane] = winc - wv;
    }
    __syncthreads();
    const int ex = s_warp[warp] + incl - cnt;
    const i64 first = position_offsets[g];
    const i64 last = min((i64)position_offsets[g + 1], n_elements);
    const int n_out = (int)min((i64)stage_len, max((i64)0, last - first));
    if (live)                                                   // copy instead of the second decode
        for (int j = 0; j < cnt; ++j)
            if (ex + j < n_out) s_stage[ex + j] = row[j];
    __syncthreads();                                            // stage filled; s_warp free
    if (flip_sign == 2) return;                                 // timing only: decode, no multiply

    float* s_chunk = (float*)(s_stage + ((stage_len + 15) & ~15));   // one sum per chunk

    const i64 lo = max(first, m_start) - m_start;
    const i64 hi_e = min(first + n_out, m_end) - m_start;
    if (lo >= hi_e) return;                                     // uniform across the block
    const u32 flip = flip_sign ? 0x8000u : 0u;
    const u8* stage = s_stage + (m_start - first);              // stage[k] is matrix element k
    const i64 r_lo = lo / in_f, r_hi = (hi_e - 1) / in_f;
    const int nw = T >> 5;

    // chunks, row by row: row r covers columns [ca, cb) here; its chunks are the 256-column
    // blocks [256 j, 256 (j + 1)) that meet it, numbered in order
    int cid = 0;
    for (i64 r = r_lo; r <= r_hi; ++r) {
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        for (int j = ca / CH; j * CH < cb; ++j, ++cid) {
            if (cid % nw != warp) continue;
            const int c0 = max(ca, j * CH), c1 = min(cb, (j + 1) * CH);
            float acc = 0.f;
            #pragma unroll
            for (int it = 0; it < CH / 32; ++it) {              // lanes read consecutive weights
                const int c = j * CH + it * 32 + lane;
                if (c < c0 || c >= c1) continue;
                const i64 kk = row0 + c;
                const u32 sm = sign_mantissa[m_start + kk];
                const u32 w = (((sm & 0x80u) << 8) ^ flip) | ((u32)stage[kk] << 7) | (sm & 0x7Fu);
                acc = fmaf(bf16_bits_to_f32(w), bf16_bits_to_f32(x[c]), acc);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += SHFL_DOWN32(acc, o);
            if (lane == 0) s_chunk[cid] = acc;
        }
    }
    __syncthreads();
    // thread j: row r_lo + j, its chunks in order
    const i64 r = r_lo + tid;
    if (r <= r_hi) {
        int c_first = 0;
        for (i64 rr = r_lo; rr < r; ++rr) {
            const i64 q0 = rr * in_f;
            const int qa = (int)(max(lo, q0) - q0), qb = (int)(min(hi_e, q0 + in_f) - q0);
            c_first += (qb - 1) / CH - qa / CH + 1;
        }
        const i64 row0 = r * in_f;
        const int ca = (int)(max(lo, row0) - row0), cb = (int)(min(hi_e, row0 + in_f) - row0);
        const int n_c = (cb - 1) / CH - ca / CH + 1;
        float sum = 0.f;
        for (int c = 0; c < n_c; ++c) sum += s_chunk[c_first + c];
        const bool before = row0 < lo, after = row0 + in_f > hi_e;
        if (!before && !after) y[r] = f32_to_bf16_rne(sum);
        else partials[2 * (i64)blockIdx.x + (before ? 0 : 1)] = sum;
    }
}

// Adds each split row's partial sums, in group order (reference.py fused_row_groups).
extern "C" __global__ void df11_fused_fixup(
    const u32* __restrict__ position_offsets, int g_first, int g_last,
    i64 m_start, int out_f, int in_f, const float* __restrict__ partials, u16* __restrict__ y)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= out_f) return;
    const i64 s = m_start + (i64)r * in_f, e = s + in_f - 1;
    // the last group whose first output is <= p, among g_first..g_last
    int lo = g_first, hi = g_last;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((i64)position_offsets[mid] <= s) lo = mid; else hi = mid - 1; }
    const int gs = lo;
    lo = gs; hi = g_last;
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((i64)position_offsets[mid] <= e) lo = mid; else hi = mid - 1; }
    const int ge = lo;
    if (gs == ge) return;                                       // written by df11_fused_matvec
    float sum = 0.f;
    for (int gg = gs; gg <= ge; ++gg)
        sum += partials[2 * (i64)(gg - g_first) + (s < (i64)position_offsets[gg] ? 0 : 1)];
    y[r] = f32_to_bf16_rne(sum);
}
'''

_mod, _fns = None, {}


def kernel(name="df11_decode_fast"):
    global _mod
    if _mod is None:
        _mod = cp.RawModule(code=SRC, backend="nvrtc", options=("-std=c++14",))
    if name not in _fns:
        _fns[name] = _mod.get_function(name)
    return _fns[name]


class Df11Fast:
    """A standard DF11 unit (its five fields, as numpy arrays) on the GPU. version 2
    (default): df11_decode_fast2, two passes, `bits`-bit tables; version 1:
    df11_decode_fast, one pass with per-thread rows (the first GPU run: 0.82x the
    official kernel on an A40, limited by shared memory). 512 threads per block, as the
    format's output_positions require."""
    THREADS = 512

    def __init__(self, t, version=2, bits=11):
        assert version in (1, 2) and (version == 2 or bits == 12) and 8 <= bits <= 12
        self.version, self.bits = version, bits
        luts = t["luts"]
        self.n_luts = luts.size // 256
        self.luts = cp.asarray(luts)
        enc = t["encoded_exponent"]
        self.n_bytes = enc.size
        self.codes = cp.asarray(enc)
        self.sm = cp.asarray(t["sign_mantissa"])
        op = t["output_positions"].view("<u4")
        self.op = cp.asarray(op)
        g = t["gaps"]
        self.gaps = cp.asarray(np.concatenate([g, np.zeros(2, np.uint8)]))   # decode.cu reads one byte past
        self.n = t["sign_mantissa"].size
        self.mlut = cp.asarray(multi_lut(luts, 3, bits))
        self.mcum = cp.asarray(multi_lut_prefix(luts, bits))
        lens = luts.reshape(-1, 256)[-1]
        sym = {int(v) for v in luts.reshape(-1, 256)[:-1].ravel() if v < 240}
        lmin = min(int(lens[s]) for s in sym if lens[s] > 0)
        self.row_len = math.ceil(64 / lmin) + 3                 # codes starting in 64 bits, + spare for 3-code writes
        self.stage_len = int((op[1:].astype(np.int64) - op[:-1]).max())
        self.grid = (op.size - 1,)
        if version == 1:
            self.shared = (4096 * 6 + 128 + ((self.n_luts * 256 + 15) & ~15)
                           + ((self.THREADS * self.row_len + 15) & ~15) + self.stage_len)
        else:
            self.shared = (1 << bits) * 6 + 128 + ((self.n_luts * 256 + 15) & ~15) + self.stage_len
        self._out = None

    def decode(self, out=None, stream=None):
        if out is None:
            if self._out is None:
                self._out = cp.empty(self.n, cp.uint16)
            out = self._out
        args = (self.luts, np.int32(self.n_luts), self.codes, np.int64(self.n_bytes), self.sm, self.op,
                self.gaps, out, np.int64(self.n), self.mlut, self.mcum)
        if self.version == 1:
            _launch(kernel("df11_decode_fast"), self.grid, (self.THREADS,),
                    args + (np.int32(self.row_len), np.int32(self.stage_len)), self.shared, stream)
        else:
            _launch(kernel("df11_decode_fast2"), self.grid, (self.THREADS,),
                    args + (np.int32(self.bits), np.int32(self.stage_len), np.int64(self.gaps.size)),
                    self.shared, stream)
        return out


class Df11Official:
    """A DF11 unit resident on the GPU, decoded by the official kernel with the
    official launch configuration (dfloat11 0.5.0, get_hook)."""
    THREADS, BYTES_PER_THREAD = 512, 8
    _decode = None

    def __init__(self, t):
        if cp.cuda.runtime.is_hip:
            raise RuntimeError("the official DF11 kernel is NVIDIA PTX (decode.ptx): no AMD build")
        if Df11Official._decode is None:
            # Locate the file without importing the package: importing
            # dfloat11 pulls in torch and transformers, which are not needed.
            import importlib.util, os
            spec = importlib.util.find_spec("dfloat11")
            ptx = os.path.join(os.path.dirname(spec.origin), "decode.ptx")
            Df11Official._decode = cp.RawModule(path=ptx).get_function("decode")
        op = t["output_positions"].view("<u4")
        self.n_luts = t["luts"].size // 256
        self.luts = cp.asarray(t["luts"])
        self.enc = cp.asarray(t["encoded_exponent"])
        self.sm = cp.asarray(t["sign_mantissa"])
        self.op = cp.asarray(t["output_positions"])
        self.gaps = cp.asarray(t["gaps"])
        self.n = t["sign_mantissa"].size
        self.n_bytes = t["encoded_exponent"].size
        self._out = None
        self.grid = (math.ceil(self.n_bytes / (self.THREADS * self.BYTES_PER_THREAD)),)
        self.shared = self.THREADS * 4 + 4 + int((op[1:].astype(np.int64) - op[:-1]).max()) * 2

    def decode(self, out=None, stream=None):
        o = _target(self, out)
        _launch(Df11Official._decode, self.grid, (self.THREADS,),
                (self.luts, self.enc, self.sm, self.op, self.gaps, o,
                 np.uint32(self.n_luts), np.uint32(self.n_bytes), np.uint32(self.n)),
                self.shared, stream)
        return o


class Df11FusedMatvec:
    """y = W x (batch 1) for the matrices of one standard DF11 unit, decoded inside the
    matvec: df11_fused_matvec (one CUDA block per window group) then df11_fused_fixup
    (rows split between groups). BF16 in and out, fp32 sums in a fixed order.
    fast: the unit's Df11Fast (version 2), whose tables it uses; matrices: (flat start
    in the unit, out_features, in_features) of each matrix."""
    FIXUP_THREADS = 256

    CHUNK = 256

    def __init__(self, fast, matrices, variant=2):
        assert fast.version == 2 and variant in (1, 2, 3, 4)
        if variant == 4 and fast.row_len > 40:
            variant = 3                         # a code shorter than 2 bits: rows too long for the shared memory
        self.f, self.variant = fast, variant
        self.name = {1: "df11_fused_matvec", 2: "df11_fused_matvec2", 3: "df11_fused_matvec3",
                     4: "df11_fused_matvec4"}[variant]
        min_in = min(in_f for _, _, in_f in matrices)
        assert variant == 1 or all(in_f % 8 == 0 for _, _, in_f in matrices)
        # chunk sums: at most one chunk per 256 weights plus one per row boundary, per group
        n_chunks = fast.stage_len // self.CHUNK + fast.stage_len // min_in + 4
        assert variant == 1 or fast.stage_len // min_in + 2 <= fast.THREADS, "more rows per group than threads"
        self.shared = fast.shared + (15 + 4 * n_chunks if variant >= 2 else 0) \
            + (((fast.THREADS * fast.row_len + 15) & ~15) if variant == 4 else 0)
        op = cp.asnumpy(fast.op).astype(np.int64)
        self.plans = []
        for ms, out_f, in_f in matrices:
            me = ms + out_f * in_f
            assert me <= fast.n
            g0 = int(np.searchsorted(op, ms, side="right")) - 1
            g1 = int(np.searchsorted(op, me - 1, side="right")) - 1
            self.plans.append((ms, me, out_f, in_f, g0, g1, cp.zeros(2 * (g1 - g0 + 1), cp.float32)))

    def __call__(self, i, x_ptr, y_ptr, stream=None, flip_sign=False, decode_only=False):
        """Matrix i: x_ptr, y_ptr device addresses of in_features / out_features BF16
        values. flip_sign (tests only): a deliberately wrong decode. decode_only (timing
        only, variants 1 and 4): the decode passes without the multiply; y is not written."""
        assert not decode_only or self.variant in (1, 4)
        f = self.f
        ms, me, out_f, in_f, g0, g1, partials = self.plans[i]
        assert self.variant != 2 or int(x_ptr) % 16 == 0, "variant 2 reads x 16 bytes at a time"
        _launch(kernel(self.name), (g1 - g0 + 1,), (f.THREADS,),
                (f.luts, np.int32(f.n_luts), f.codes, np.int64(f.n_bytes), f.sm, f.op, f.gaps,
                 np.int64(f.n), f.mlut, f.mcum, np.int32(f.bits), np.int32(f.stage_len),
                 np.int64(f.gaps.size), np.int32(g0), np.int64(ms), np.int64(me), np.int32(in_f),
                 np.uint64(x_ptr), np.uint64(y_ptr), partials, np.int32(2 if decode_only else 1 if flip_sign else 0))
                + ((np.int32(f.row_len),) if self.variant == 4 else ()),
                self.shared, stream)
        _launch(kernel("df11_fused_fixup"), (math.ceil(out_f / self.FIXUP_THREADS),), (self.FIXUP_THREADS,),
                (f.op, np.int32(g0), np.int32(g1), np.int64(ms), np.int32(out_f), np.int32(in_f),
                 partials, np.uint64(y_ptr)), 0, stream)
