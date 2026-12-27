#pragma once

// Dense products of a few tokens (up to 8 columns: the verification of a draft) on RDNA2: a wave takes several rows, a lane
// whole groups of 32 weights (lane, lane + 32, ...). The group's q8_1 blocks (one a column) are loaded once for all rows
// (gate and up too), each row's 32 weights are unpacked once for all columns, then 8 dp4a a column. The grids of the IQ
// types are read from shared memory.

#include "common.cuh"
#include "vecdotq.cuh"
#include "unary.cuh"

#include <cstring>
#include <type_traits>

#if defined(GGML_USE_HIP)

static constexpr __host__ __device__ bool mmvq_tok_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ2_S || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS;
}

// the weights as bytes in v; the dot product: ds.x*(a0*d0 + a1*d1) - b*ds.y, d0 / d1 the sums of v[0..3] / v[4..7]
// (one scale for all 32 values: ds.x*a0*(d0 + d1))
// Q2_K, Q3_K: ds.x*(a0*d0 + a1*d1 - b*s0 - b1*s1), s0 / s1 the sums of the activations of v[0..3] / v[4..7]
struct mmvq_tok_dec {
    int   v[8];
    float a0, a1, b, b1;
};

template <ggml_type type>
static constexpr __host__ __device__ bool mmvq_tok_half_sums() {
    return type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K;
}

template <ggml_type type>
static constexpr __device__ bool mmvq_tok_two_scales() {
    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS;
}

// the types with a grid: its words are read from shared memory (a gather of 32 lanes from the cache takes many cycles)
template <ggml_type type>
static constexpr __host__ __device__ int mmvq_tok_grid_words() {
    return type == GGML_TYPE_IQ3_S ? 512 : type == GGML_TYPE_IQ3_XXS ? 256 : type == GGML_TYPE_IQ2_S ? 2048 :
           type == GGML_TYPE_IQ2_XS ? 1024 : type == GGML_TYPE_IQ2_XXS ? 512 : 0;
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_tok_grid_init(uint32_t * grid, const int tid, const int nthreads) {
    constexpr int n = mmvq_tok_grid_words<type>();
    const uint32_t * src = nullptr;
    if constexpr (type == GGML_TYPE_IQ3_S) {
        src = (const uint32_t *) iq3s_grid;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        src = (const uint32_t *) iq3xxs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        src = (const uint32_t *) iq2xs_grid;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        src = (const uint32_t *) iq2xxs_grid;
    } else {
        src = (const uint32_t *) iq2s_grid;
    }
    for (int i = tid; i < n; i += nthreads) {
        grid[i] = src[i];
    }
}

static __device__ __forceinline__ uint32_t mmvq_tok_u32(const void * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));   // any alignment
    return v;
}

// what a lane reads of a row for its 32 weights
struct mmvq_tok_raw {
    uint32_t q[8];
    uint32_t h[8];
    uint32_t signs, sc, dm;
};

template <ggml_type type>
static __device__ __forceinline__ void mmvq_tok_load(const char * __restrict__ vrow, const int sb, mmvq_tok_raw & o) {
    const int kb = sb / 8;
    const int s  = sb % 8;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
        const block_t * b = (const block_t *) vrow + kb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.q[k] = ((const uint32_t *) (b->qs + 32*(s/2)))[k];
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                o.h[k] = ((const uint32_t *) b->qh)[k];
            }
        }
        const uint8_t * q = b->scales;
        int sc, m;
        if (s < 4) {
            sc = q[s] & 63;
            m  = q[s + 4] & 63;
        } else {
            sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4);
            m  = (q[s + 4] >>  4) | ((q[s]     >> 6) << 4);
        }
        o.sc    = sc;
        o.signs = m;
        o.dm    = mmvq_tok_u32(&b->dm);
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        const block_q2_K * b = (const block_q2_K *) vrow + kb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.q[k] = ((const uint32_t *) (b->qs + 32*(s/4)))[k];
        }
        o.sc = *(const uint16_t *) (b->scales + 2*s);
        o.dm = mmvq_tok_u32(&b->dm);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        const block_q3_K * b = (const block_q3_K *) vrow + kb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.q[k] = mmvq_tok_u32(b->qs + 32*(s/4) + 4*k);
            o.h[k] = mmvq_tok_u32(b->hmask + 4*k);
        }
        // the scales of the 16-value blocks 2*s and 2*s + 1
        const uint32_t lo = *(const uint16_t *) (b->scales + 2*(s % 4)) >> (4*(s/4));
        const uint32_t hi = *(const uint16_t *) (b->scales + 8 + 2*(s % 2)) >> (2*(s/2));
        o.sc = (lo & 0x0F0F) | ((hi & 0x0303) << 4);
        o.dm = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *) vrow + sb;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.q[k] = mmvq_tok_u32(b->qs + 4*k);
        }
        o.dm = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s * b = (const block_iq3_s *) vrow + kb;
        o.q[0]  = mmvq_tok_u32(b->qs + 8*s + 0);
        o.q[1]  = mmvq_tok_u32(b->qs + 8*s + 4);
        o.h[0]  = b->qh[s];
        o.signs = mmvq_tok_u32(b->signs + 4*s);
        o.sc    = b->scales[s/2];
        o.dm    = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs * b = (const block_iq3_xxs *) vrow + kb;
        o.q[0]  = mmvq_tok_u32(b->qs + 8*s + 0);
        o.q[1]  = mmvq_tok_u32(b->qs + 8*s + 4);
        o.signs = mmvq_tok_u32(b->qs + QK_K/4 + 4*s);
        o.dm    = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs * b = (const block_iq4_xs *) vrow + kb;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.q[k] = mmvq_tok_u32(b->qs + 16*s + 4*k);
        }
        o.sc = ((b->scales_l[s/2] >> (4*(s & 1))) & 0x0F) | (((b->scales_h >> (2*s)) & 0x03) << 4);
        o.dm = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * b = (const block_iq2_xs *) vrow + kb;
        o.q[0] = mmvq_tok_u32(b->qs + 4*s + 0);
        o.q[1] = mmvq_tok_u32(b->qs + 4*s + 2);
        o.sc   = b->scales[s];
        o.dm   = *(const uint16_t *) &b->d;
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs * b = (const block_iq2_xxs *) vrow + kb;
        o.q[0]  = mmvq_tok_u32(b->qs + 4*s + 0);
        o.signs = mmvq_tok_u32(b->qs + 4*s + 2);
        o.dm    = *(const uint16_t *) &b->d;
    } else {
        static_assert(type == GGML_TYPE_IQ2_S, "mmvq_tok type");
        const block_iq2_s * b = (const block_iq2_s *) vrow + kb;
        o.q[0]  = mmvq_tok_u32(b->qs + 4*s);
        o.h[0]  = b->qh[s];
        o.signs = mmvq_tok_u32(b->qs + QK_K/8 + 4*s);
        o.sc    = b->scales[s];
        o.dm    = *(const uint16_t *) &b->d;
    }
}

template <ggml_type type>
static __device__ __forceinline__ void mmvq_tok_decode(const mmvq_tok_raw & r, const int sb, const uint32_t * grid, mmvq_tok_dec & o) {
    const int s = sb % 8;
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        const int sh = 4*(s & 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.v[k] = (r.q[k] >> sh) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                o.v[k] |= ((r.h[k] >> s) & 0x01010101) << 4;
            }
        }
        half2 hdm;
        memcpy(&hdm, &r.dm, sizeof(hdm));
        const float2 dm = __half22float2(hdm);
        o.a0 = dm.x * r.sc;
        o.a1 = o.a0;
        o.b  = dm.y * r.signs;
        return;
    }
    if constexpr (type == GGML_TYPE_Q2_K) {
        const int sh = 2*(s & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.v[k] = (r.q[k] >> sh) & 0x03030303;
        }
        half2 hdm;
        memcpy(&hdm, &r.dm, sizeof(hdm));
        const float2 dm = __half22float2(hdm);
        o.a0 = dm.x * (int) (r.sc         & 0xF);
        o.b  = dm.y * (int) ((r.sc >>  4) & 0xF);
        o.a1 = dm.x * (int) ((r.sc >>  8) & 0xF);
        o.b1 = dm.y * (int) ((r.sc >> 12) & 0xF);
        return;
    }
    ggml_half hd;
    const uint16_t d16 = (uint16_t) r.dm;
    memcpy(&hd, &d16, sizeof(hd));
    const float d = __half2float(hd);
    o.b = 0.0f;
    if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.v[k] = r.q[k];
        }
        o.a0 = d;
        o.a1 = d;
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        // 0 .. 7, the offset of 4 by the activations' sums
        const int sh = 2*(s & 3);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            o.v[k] = ((r.q[k] >> sh) & 0x03030303) | (((r.h[k] >> s) & 0x01010101) << 2);
        }
        o.a0 = d * ((int) (r.sc & 0xFF) - 32);
        o.a1 = d * ((int) (r.sc >>   8) - 32);
        o.b  = 4.0f*o.a0;
        o.b1 = 4.0f*o.a1;
    } else if constexpr (type == GGML_TYPE_IQ3_S) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t q = (r.q[k/4] >> (8*(k % 4))) & 0xFF;
            o.v[k] = ggml_cuda_neg_bytes(grid[q | (((r.h[0] >> k) & 1) << 8)], (r.signs >> (4*k)) & 0xF);
        }
        o.a0 = d * (1 + 2*((r.sc >> (4*(s & 1))) & 0x0F));
        o.a1 = o.a0;
    } else if constexpr (type == GGML_TYPE_IQ3_XXS) {
#pragma unroll
        for (int k = 0; k < 8; k += 2) {
            const uint32_t s8 = ggml_cuda_ksigns8(r.signs >> (7*k/2));
            const uint32_t q  = r.q[k/4] >> (8*(k % 4));
            o.v[k + 0] = ggml_cuda_neg_bytes(grid[q & 0xFF],        s8);
            o.v[k + 1] = ggml_cuda_neg_bytes(grid[(q >> 8) & 0xFF], s8 >> 4);
        }
        // (ls*sum + sum/2)/2, without the integer divisions' rounding
        o.a0 = d * (0.5f*(r.signs >> 28) + 0.25f);
        o.a1 = o.a0;
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g = ((r.q[0] >> (8*l)) & 0xFF) | (((r.h[0] >> (2*l)) & 3) << 8);
            o.v[2*l + 0] = ggml_cuda_neg_bytes(grid[2*g + 0], (r.signs >> (8*l))     & 0xF);
            o.v[2*l + 1] = ggml_cuda_neg_bytes(grid[2*g + 1], (r.signs >> (8*l + 4)) & 0xF);
        }
        o.a0 = d * (0.25f*(r.sc & 0x0F) + 0.125f);
        o.a1 = d * (0.25f*(r.sc >>   4) + 0.125f);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int2 v = get_int_from_table_16(r.q[k], kvalues_iq4nl);
            o.v[k + 0] = v.x;
            o.v[k + 4] = v.y;
        }
        o.a0 = d * ((int) r.sc - 32);
        o.a1 = o.a0;
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q  = (r.q[l/2] >> (16*(l % 2))) & 0xFFFF;
            const uint32_t g  = q & 0x1FF;
            const uint32_t s8 = ggml_cuda_ksigns8(q >> 9);
            o.v[2*l + 0] = ggml_cuda_neg_bytes(grid[2*g + 0], s8);
            o.v[2*l + 1] = ggml_cuda_neg_bytes(grid[2*g + 1], s8 >> 4);
        }
        o.a0 = d * (0.25f*(r.sc & 0x0F) + 0.125f);
        o.a1 = d * (0.25f*(r.sc >>   4) + 0.125f);
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g  = (r.q[0] >> (8*l)) & 0xFF;
            const uint32_t s8 = ggml_cuda_ksigns8((r.signs >> (7*l)) & 0x7F);
            o.v[2*l + 0] = ggml_cuda_neg_bytes(grid[2*g + 0], s8);
            o.v[2*l + 1] = ggml_cuda_neg_bytes(grid[2*g + 1], s8 >> 4);
        }
        o.a0 = d * 0.125f * ((r.signs >> 27) | 1);
        o.a1 = o.a0;
    }
}

struct mmvq_tok_act {
    int    q[8];
    float2 ds;
    float  s0, s1;   // mmvq_tok_half_sums
};

template <ggml_type type>
static __device__ __forceinline__ float mmvq_tok_dot(const mmvq_tok_dec & w, const mmvq_tok_act & u) {
    int d0 = 0, d1 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        d0 = ggml_cuda_dp4a(w.v[k],     u.q[k],     d0);
        d1 = ggml_cuda_dp4a(w.v[k + 4], u.q[k + 4], d1);
    }
    if constexpr (mmvq_tok_two_scales<type>()) {
        return u.ds.x * (w.a0*d0 + w.a1*d1);
    } else if constexpr (mmvq_tok_half_sums<type>()) {
        return u.ds.x * ((w.a0*d0 + w.a1*d1) - (w.b*u.s0 + w.b1*u.s1));
    } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        return u.ds.x * (w.a0*(d0 + d1)) - w.b*u.ds.y;
    } else {
        return u.ds.x * (w.a0*(d0 + d1));
    }
}

// sums of R rows (and of the same rows of the gate) for every column, reduced over the wave
template <ggml_type type, int ncols, int R, bool has_gate>
static __device__ __forceinline__ void mmvq_tok_rows(const void * __restrict__ vx, const void * __restrict__ vgate,
        const block_q8_1 * __restrict__ y, const int row0, const int nrows, const int nsb, const size_t row_bytes,
        const int stride_col_y, const uint32_t * grid, float (&sx)[R][ncols], float (&sg)[R][ncols]) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sx[r][j] = 0.0f;
            sg[r][j] = 0.0f;
        }
    }
    const char * rx[R];
    const char * rg[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t off = (size_t) (row0 + r < nrows ? row0 + r : nrows - 1) * row_bytes;
        rx[r] = (const char *) vx + off;
        rg[r] = (const char *) vgate + off;
    }
    for (int sb = lane; sb < nsb; sb += 32) {
        mmvq_tok_act u[ncols];
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            const block_q8_1 * b = y + (size_t) j*stride_col_y + sb;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                u[j].q[k] = get_int_b4(b->qs, k);
            }
            u[j].ds = __half22float2(b->ds);
            if constexpr (mmvq_tok_half_sums<type>()) {
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s0 = ggml_cuda_dp4a(0x01010101, u[j].q[k],     s0);
                    s1 = ggml_cuda_dp4a(0x01010101, u[j].q[k + 4], s1);
                }
                u[j].s0 = s0;
                u[j].s1 = s1;
            }
        }
        mmvq_tok_raw raw[R][has_gate ? 2 : 1];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            mmvq_tok_load<type>(rx[r], sb, raw[r][0]);
            if constexpr (has_gate) {
                mmvq_tok_load<type>(rg[r], sb, raw[r][1]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            mmvq_tok_dec w;
            mmvq_tok_decode<type>(raw[r][0], sb, grid, w);
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                sx[r][j] += mmvq_tok_dot<type>(w, u[j]);
            }
            if constexpr (has_gate) {
                mmvq_tok_decode<type>(raw[r][1], sb, grid, w);
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    sg[r][j] += mmvq_tok_dot<type>(w, u[j]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < ncols; ++j) {
            sx[r][j] = warp_reduce_sum<32>(sx[r][j]);
            if constexpr (has_gate) {
                sg[r][j] = warp_reduce_sum<32>(sg[r][j]);
            }
        }
    }
}

// fusion: none, or a SwiGLU gate (without biases), its result as q8_1 blocks too (fusion.q8_dst, as mul_mat_vec_q)
template <ggml_type type, int ncols, int R, bool has_gate>
__launch_bounds__(128, 1)
static __global__ void mul_mat_vec_q_tok(const void * __restrict__ vx_arg, const block_q8_1 * __restrict__ y, float * __restrict__ dst_arg,
        const int ncols_x, const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst_arg,
        const ggml_cuda_mm_fusion_args_device fusion) {
    static_assert(QK8_1 % R == 0, "rows a wave");
    constexpr int grid_words = mmvq_tok_grid_words<type>();
    __shared__ uint32_t grid[grid_words > 0 ? grid_words : 1];
    if constexpr (grid_words > 0) {
        mmvq_tok_grid_init<type>(grid, threadIdx.x, 128);
        __syncthreads();
    }
    const int lane = threadIdx.x % 32;
    int row0 = R*(4*blockIdx.x + threadIdx.x / 32);
    if (row0 >= nrows) {
        return;
    }
    const void * vx = vx_arg;
    float * dst = dst_arg;
    int stride_col_dst = stride_col_dst_arg;
    if constexpr (R == 1 && !has_gate) {
        // several matrices in one launch (ggml_cuda_mul_mat_vec_q_multi): the row selects the matrix
        if (fusion.multi_n > 0) {
            int m = 0;
            while (m + 1 < fusion.multi_n && (uint32_t) row0 >= fusion.multi_row_end[m]) {
                m++;
            }
            const int shift = m > 0 ? (int) fusion.multi_row_end[m - 1] : 0;
            vx  = fusion.multi_x[m];
            dst = fusion.multi_dst[m];
            stride_col_dst = (int) fusion.multi_row_end[m] - shift;
            row0 -= shift;
        }
    }
    float sx[R][ncols];
    float sg[R][ncols];
    mmvq_tok_rows<type, ncols, R, has_gate>(vx, fusion.gate, y, row0, nrows, ncols_x / 32,
            (size_t) stride_row_x * ggml_cuda_type_traits<type>::bs, stride_col_y, grid, sx, sg);
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (lane == r && row0 + r < nrows) {
#pragma unroll
            for (int j = 0; j < ncols; ++j) {
                float v = sx[r][j];
                if constexpr (has_gate) {
                    v *= ggml_cuda_op_silu_single(sg[r][j]);
                }
                dst[(size_t) j*stride_col_dst + row0 + r] = v;
            }
        }
    }
    if constexpr (has_gate) {
        if (fusion.q8_dst) {
            // the last wave to finish the rows of a q8_1 block quantizes them, the block of the last rows writes the padding
            const int  ib    = row0 / QK8_1;
            unsigned * count = fusion.q8_count + ib;
            ggml_cuda_fence_release_device();
            unsigned prev = 0;
            if (lane == 0) {
                prev = atomicAdd(count, 1u);
            }
            prev = __shfl_sync(0xffffffff, prev, 0, 32);
            if (prev == QK8_1 / R - 1) {
                ggml_cuda_fence_acquire_device();
#pragma unroll
                for (int j = 0; j < ncols; ++j) {
                    const float  xi   = dst[(size_t) j*stride_col_dst + ib*QK8_1 + lane];
                    const float  amax = warp_reduce_max<QK8_1>(fabsf(xi));
                    const float  sum  = warp_reduce_sum<QK8_1>(xi);
                    const float  d    = amax / 127.0f;
                    block_q8_1 * yq   = (block_q8_1 *) fusion.q8_dst + (size_t) j*fusion.q8_stride;
                    yq[ib].qs[lane] = amax == 0.0f ? 0 : roundf(xi / d);
                    if (lane == 0) {
                        yq[ib].ds = make_half2(d, sum);
                    }
                    if (ib == nrows/QK8_1 - 1) {
                        for (uint32_t b = nrows/QK8_1; b < fusion.q8_stride; ++b) {
                            yq[b].qs[lane] = 0;
                            if (lane == 0) {
                                yq[b].ds = make_half2(0.0f, 0.0f);
                            }
                        }
                    }
                }
                if (lane == 0) {
                    *count = 0;
                }
            }
        }
    }
}

// true: launched. GGML_CUDA_MMVQ_TOK=0: never
template <ggml_type type, int ncols>
static bool mmvq_tok_launch(const void * vx, const void * vy, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        cudaStream_t stream) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_MMVQ_TOK"); return e == nullptr || atoi(e) != 0; }();
    const bool gate = fusion.gate != nullptr;
    // Q8_0: long rows only (us at 3 columns, before / now: 10240 x 320 14.6 / 8.0, 8192 x 256 12.6 / 7.3, 4096 x 2048 15.9 /
    // 11.8; equal where the memory is the limit)
    constexpr bool q8 = type == GGML_TYPE_Q8_0;
    if (q8 && (gate || ncols_x < 4096 || nrows > 2048)) {
        return false;
    }
    // these gain from 2048 x 2048 on (1536 x 1024: ~1 us lost)
    if ((type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS) && (int64_t) ncols_x*nrows < (1 << 22)) {
        return false;
    }
    if (!on || (fusion.multi_n > 0 && !(q8 && nrows <= 1024)) || fusion.shared_up || fusion.x_bias || fusion.gate_bias || fusion.x_scale || fusion.gate_scale ||
            (gate && fusion.glu_op != GGML_GLU_OP_SWIGLU) || (!gate && fusion.q8_dst)) {
        return false;
    }
    const auto launch = [&](auto r_tag, auto gate_tag) {
        constexpr int  R = decltype(r_tag)::value;
        constexpr bool G = decltype(gate_tag)::value;
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(
                dim3((nrows + 4*R - 1) / (4*R), 1, 1), dim3(128, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(mul_mat_vec_q_tok<type, ncols, R, G>, launch_params, vx, (const block_q8_1 *) vy, dst,
                ncols_x, nrows, stride_row_x, stride_col_y, stride_col_dst, fusion);
    };
    if constexpr (q8) {
        if (nrows <= 1024) {
            launch(std::integral_constant<int, 1>{}, std::false_type{});
            return true;
        }
    } else if (gate) {
        launch(std::integral_constant<int, 2>{}, std::true_type{});
        return true;
    }
    if constexpr (ncols >= 3 && !q8) {
        // 4 rows a wave: long rows only (5 columns, us, 2 / 4 rows: 19968 x 6656 IQ3_S 212 / 148, 6656 x 256 Q4_K 11 / 16)
        if (nrows >= 1024) {
            launch(std::integral_constant<int, 4>{}, std::false_type{});
            return true;
        }
    }
    launch(std::integral_constant<int, 2>{}, std::false_type{});
    return true;
}

#endif // defined(GGML_USE_HIP)
