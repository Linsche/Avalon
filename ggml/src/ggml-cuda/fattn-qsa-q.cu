#include "fattn-qsa-q.cuh"
#include "fattn-common.cuh"
#include "fattn-tile.cuh"
#include "convert.cuh"

#ifdef GGML_USE_HIP

// RDNA2 (no matrix cores): the QSA prompt attention by query instead of by tile. The tile kernel computes every cell of
// its tile's union list for each of its 8 queries (~6200 cells at 25k, of which a query chose ~2050); here a wave takes
// one query and a group of the Q heads of one K/V head (all 12 of Qwen3.8's, any GQA ratio by groups of up to 16) and
// reads only the cells that query chose, compacted from the tile mask.
//   QK: a lane per cell, the K rows staged through the wave's LDS by slices of 64 dims (coalesced loads), q from SGPRs
//   PV: a lane per 8 dims, the probabilities of two cells packed as a half2 and broadcast with readlane

#if defined(RDNA2)
#define QSA_Q_DEVICE 1
#else
#define QSA_Q_DEVICE 0
#endif

static constexpr int qsa_q_D   = 256;
static constexpr int qsa_q_WPB = 2;    // waves per block

typedef _Float16 qsa_q_h2 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ qsa_q_h2 qsa_q_as_h2(uint32_t x) { return __builtin_bit_cast(qsa_q_h2, x); }

// query t of tile t/ncols: the cells of its tile's list it chose (a finite mask value), and that value
static __global__ void k_qsa_q_lists(const half * __restrict__ mask, const int32_t * __restrict__ lists, int32_t * __restrict__ cells,
        half * __restrict__ bias, int32_t * __restrict__ counts, const int64_t n_list, const int64_t n_tiles, const int ncols,
        const int64_t cap, const int64_t t0, const int64_t n_q) {
#if QSA_Q_DEVICE
    const int lane = threadIdx.x & 31;
    const int64_t tl = (int64_t) blockIdx.x * qsa_q_WPB + (threadIdx.x >> 5);   // in the slice of queries from t0
    if (tl >= n_q) {
        return;
    }
    const int64_t t     = t0 + tl;
    const int64_t tile  = t / ncols;
    const half *  m     = mask + t*n_list;   // [n_list, ncols, n_tiles]: (tile*ncols + j)*n_list
    const int32_t * l   = lists + n_list*tile;
    const int32_t count = lists[n_list*n_tiles + tile];
    int32_t * out_c = cells + tl*cap;
    half    * out_b = bias ? bias + tl*cap : nullptr;
    int n = 0;
    for (int i0 = 0; i0 < count; i0 += 32) {
        const int  i  = i0 + lane;
        const half v  = i < count ? m[i] : __float2half(-INFINITY);
        const bool on = __half2float(v) != -INFINITY;
        const uint64_t b = __ballot(on);
        if (on) {
            const int k = n + __popcll(b & ((1ull << lane) - 1));
            if (k < cap) {
                out_c[k] = l[i];
                if (out_b) {
                    out_b[k] = v;
                }
            }
        }
        n += __popcll(b);
    }
    if (lane == 0) {
        counts[tl] = n < cap ? n : (int) cap;
    }
#else
    GGML_UNUSED_VARS(mask, lists, cells, bias, counts, n_list, n_tiles, ncols, cap, n_q);
    NO_DEVICE_CODE;
#endif
}

// Q (F32, any strides) -> F16 [n_q, n_head, D], times the scale
static __global__ void k_qsa_q_conv(const char * __restrict__ Q, _Float16 * __restrict__ Qh, const size_t nb1, const size_t nb2,
        const int n_head, const float scale) {
#if QSA_Q_DEVICE
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n_head*qsa_q_D; i += blockDim.x) {
        const int h = i / qsa_q_D, d = i % qsa_q_D;
        Qh[((size_t) t*n_head + h)*qsa_q_D + d] = (_Float16) (((const float *) (Q + t*nb1 + h*nb2))[d] * scale);
    }
#else
    GGML_UNUSED_VARS(Q, Qh, nb1, nb2, n_head, scale);
    NO_DEVICE_CODE;
#endif
}

// G: the Q heads of a wave (a divisor of the GQA ratio); grid y: K/V head x group of G heads
template <int G>
static __global__ void __launch_bounds__(32*qsa_q_WPB) k_qsa_q_attn(const _Float16 * __restrict__ Qh, const char * __restrict__ K,
        const char * __restrict__ V, const int32_t * __restrict__ cells, const half * __restrict__ bias,
        const int32_t * __restrict__ counts, float * __restrict__ dst, const size_t sk1, const size_t sk2, const size_t sv1,
        const size_t sv2, const int64_t cap, const int n_q, const int n_head, const int ratio) {
#if QSA_Q_DEVICE
    constexpr int D = qsa_q_D;
    __shared__ uint4 ks[qsa_q_WPB][32][9];   // 32 rows of 64 dims (8 x 16 B) + 16 B of padding
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int t    = blockIdx.x*qsa_q_WPB + wave;
    const int n_grp = ratio / G;
    const int g     = blockIdx.y / n_grp;                  // K/V head
    const int h0    = g*ratio + (blockIdx.y % n_grp)*G;    // first Q head
    if (t >= n_q) {
        return;
    }
    const uint32_t * qb  = (const uint32_t *) (Qh + ((size_t) t*n_head + h0)*D);   // uniform: scalar loads
    const int32_t  * lst = cells + (size_t) t*cap;
    const half     * bs  = bias ? bias + (size_t) t*cap : nullptr;
    const int        n   = counts[t];

    float m[G], l[G], acc[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
            acc[h][d] = 0.0f;
        }
    }

    const int sub = lane >> 3, part = lane & 7;   // in the staging: row sub of 4, 16-byte part of 8
    for (int c0 = 0; c0 < n; c0 += 32) {
        const bool  live = c0 + lane < n;
        const int   cell = live ? lst[c0 + lane] : 0;
        const float b    = live ? (bs ? __half2float(bs[c0 + lane]) : 0.0f) : -INFINITY;
        const int   nlive = min(n - c0, 32);

        float s[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            s[h] = 0.0f;
        }
#pragma unroll 1
        for (int ds = 0; ds < D/64; ++ds) {
            uint4 tmp[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int c = __builtin_amdgcn_ds_bpermute((r*4 + sub) << 2, cell);
                tmp[r] = ((const uint4 *) (K + c*sk1 + g*sk2 + ds*128))[part];
            }
            __builtin_amdgcn_wave_barrier();
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                ks[wave][r*4 + sub][part] = tmp[r];
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint4 kk = ks[wave][lane][j];
                const int d8 = ds*8 + j;
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint32_t * q = qb + h*(D/2) + d8*4;
                    s[h] = __builtin_amdgcn_fdot2(qsa_q_as_h2(kk.x), qsa_q_as_h2(q[0]), s[h], false);
                    s[h] = __builtin_amdgcn_fdot2(qsa_q_as_h2(kk.y), qsa_q_as_h2(q[1]), s[h], false);
                    s[h] = __builtin_amdgcn_fdot2(qsa_q_as_h2(kk.z), qsa_q_as_h2(q[2]), s[h], false);
                    s[h] = __builtin_amdgcn_fdot2(qsa_q_as_h2(kk.w), qsa_q_as_h2(q[3]), s[h], false);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
        }

        // online softmax; the probabilities of two cells packed (even lane: its own low, the next one's high)
        uint32_t pp[G];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float sv = s[h] + b;
            float mx = sv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, o, 32));
            }
            const float mn = fmaxf(m[h], mx);
            const float al = mn == -INFINITY ? 1.0f : __expf(m[h] - mn);
            const float p  = mn == -INFINITY ? 0.0f : __expf(sv - mn);
            m[h] = mn;
            l[h] = l[h]*al + p;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                acc[h][d] *= al;
            }
            const float pn = __shfl_xor(p, 1, 32);
            qsa_q_h2 ph;
            ph.x = (_Float16) p;
            ph.y = (_Float16) pn;
            pp[h] = __builtin_bit_cast(uint32_t, ph);
        }

        // PV: a lane per 8 dims; the next pair of rows loaded while this one is computed
        const char * vb_ = V + g*sv2 + lane*16;
        int ca = __builtin_amdgcn_readlane(cell, 0), cb = __builtin_amdgcn_readlane(cell, 1);
        uint4 va = *(const uint4 *) (vb_ + ca*sv1), vb = *(const uint4 *) (vb_ + cb*sv1);
        for (int c = 0; c < nlive; c += 2) {
            const uint4 xa = va, xb = vb;
            if (c + 2 < nlive) {
                ca = __builtin_amdgcn_readlane(cell, c + 2);
                cb = __builtin_amdgcn_readlane(cell, c + 3);
                va = *(const uint4 *) (vb_ + ca*sv1);
                vb = *(const uint4 *) (vb_ + cb*sv1);
            }
            uint32_t vp[8];
            vp[0] = __builtin_amdgcn_perm(xb.x, xa.x, 0x05040100); vp[1] = __builtin_amdgcn_perm(xb.x, xa.x, 0x07060302);
            vp[2] = __builtin_amdgcn_perm(xb.y, xa.y, 0x05040100); vp[3] = __builtin_amdgcn_perm(xb.y, xa.y, 0x07060302);
            vp[4] = __builtin_amdgcn_perm(xb.z, xa.z, 0x05040100); vp[5] = __builtin_amdgcn_perm(xb.z, xa.z, 0x07060302);
            vp[6] = __builtin_amdgcn_perm(xb.w, xa.w, 0x05040100); vp[7] = __builtin_amdgcn_perm(xb.w, xa.w, 0x07060302);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const qsa_q_h2 p2 = qsa_q_as_h2(__builtin_amdgcn_readlane(pp[h], c));
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    acc[h][d] = __builtin_amdgcn_fdot2(qsa_q_as_h2(vp[d]), p2, acc[h][d], false);
                }
            }
        }
    }

#pragma unroll
    for (int h = 0; h < G; ++h) {
        float sum = l[h];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor(sum, o, 32);
        }
        const float inv = sum > 0.0f ? 1.0f/sum : 0.0f;
        float4 * o = (float4 *) (dst + ((size_t) t*n_head + h0 + h)*D + 8*lane);
        o[0] = make_float4(acc[h][0]*inv, acc[h][1]*inv, acc[h][2]*inv, acc[h][3]*inv);
        o[1] = make_float4(acc[h][4]*inv, acc[h][5]*inv, acc[h][6]*inv, acc[h][7]*inv);
    }
#else
    GGML_UNUSED_VARS(Qh, K, V, cells, bias, counts, dst, sk1, sk2, sv1, sv2, cap, n_q, n_head, ratio);
    NO_DEVICE_CODE;
#endif
}

// diagnostic reference: F32 throughout (scores, softmax, P*V), a block per (query, Q head), the same compacted cells
static __global__ void k_qsa_q_ref(const char * __restrict__ Q, const char * __restrict__ K, const char * __restrict__ V,
        const int32_t * __restrict__ cells, const half * __restrict__ bias, const int32_t * __restrict__ counts,
        float * __restrict__ dst, const size_t q1, const size_t q2, const size_t sk1, const size_t sk2, const size_t sv1,
        const size_t sv2, const int64_t cap, const int n_head, const int ratio, const float scale) {
#if QSA_Q_DEVICE
    constexpr int D = qsa_q_D;
    extern __shared__ float sm[];
    float * q  = sm;
    float * sc = sm + D;
    const int t = blockIdx.x, h = blockIdx.y, g = h / ratio, tid = threadIdx.x;
    q[tid] = ((const float *) (Q + t*q1 + h*q2))[tid] * scale;
    __syncthreads();
    const int n = counts[t];
    for (int i = tid; i < n; i += D) {
        const half * k = (const half *) (K + cells[(size_t) t*cap + i]*sk1 + g*sk2);
        float s = 0.0f;
        for (int d = 0; d < D; ++d) {
            s += q[d]*__half2float(k[d]);
        }
        sc[i] = s + (bias ? __half2float(bias[(size_t) t*cap + i]) : 0.0f);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = 0; i < n; ++i) {
        mx = fmaxf(mx, sc[i]);
    }
    float sum = 0.0f, o = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float p = expf(sc[i] - mx);
        sum += p;
        o   += p*__half2float(((const half *) (V + cells[(size_t) t*cap + i]*sv1 + g*sv2))[tid]);
    }
    dst[((size_t) t*n_head + h)*D + tid] = n > 0 ? o/sum : 0.0f;
#else
    GGML_UNUSED_VARS(Q, K, V, cells, bias, counts, dst, q1, q2, sk1, sk2, sv1, sv2, cap, n_head, ratio, scale);
    NO_DEVICE_CODE;
#endif
}

bool ggml_cuda_fattn_qsa_q_applies(const ggml_tensor * dst) {
    static const bool on = !getenv("GGML_CUDA_QSA_PERQ") || atoi(getenv("GGML_CUDA_QSA_PERQ")) != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return on && GGML_CUDA_CC_IS_RDNA2(cc) && mask && mask->op == GGML_OP_QSA_SELECT &&
        ggml_get_op_params_i32(mask, 1) == GGML_QSA_SELECT_TILE_MASK && ggml_is_contiguous(mask) && mask->type == GGML_TYPE_F16 &&
        dst->src[4] == nullptr && max_bias == 0.0f && logit_softcap == 0.0f && Q->type == GGML_TYPE_F32 &&
        Q->ne[0] == qsa_q_D && K->ne[0] == qsa_q_D && V->ne[0] == qsa_q_D && Q->ne[2] % K->ne[2] == 0 &&
        Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 && ggml_is_contiguous(dst) &&
        mask->ne[2]*mask->ne[1] >= Q->ne[1];
}

// out: the result there instead of in dst; reference: the F32 reference kernel
static void qsa_q_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * out, bool reference) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sel  = mask->src[0];
    const ggml_tensor * lists = mask->src[4];

    const int64_t n_q     = Q->ne[1];
    const int     n_head  = (int) Q->ne[2];
    const int64_t n_list  = mask->ne[0];
    const int     ncols   = (int) mask->ne[1];
    const int64_t n_tiles = mask->ne[2];
    const int64_t cap     = std::min<int64_t>(n_list, GGML_PAD(sel->ne[0], 32));

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // the K/V as F16 into the node's extra memory, as launch_fattn
    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    const char * K_data = (const char *) K->data;
    const char * V_data = (const char *) V->data;
    size_t sk1 = K->nb[1], sk2 = K->nb[2], sv1 = V->nb[1], sv2 = V->nb[2];
    auto to_f16 = [&](const ggml_tensor * T, const char * & data, size_t & s1, size_t & s2, uintptr_t where) {
        if (T->type == GGML_TYPE_F16) {
            return;
        }
        half * out = (half *) where;
        GGML_ASSERT(where != 0);
        const size_t ts = ggml_type_size(T->type);
        GGML_ASSERT(T->nb[0] == ts);
        to_fp16_nc_cuda_t conv = ggml_get_to_fp16_nc_cuda(T->type);
        conv(data, out, T->ne[0], T->ne[1], T->ne[2], T->ne[3], T->nb[1]/ts, T->nb[2]/ts, T->nb[3]/ts, stream);
        data = (const char *) out;
        s1   = T->ne[0]*sizeof(half);
        s2   = T->ne[1]*s1;
    };
    to_f16(K, K_data, sk1, sk2, f16_extra.K);
    if (V_is_K_view && V->type != GGML_TYPE_F16) {
        V_data = K_data;
        sv1    = sk1;
        sv2    = sk2;
    } else {
        to_f16(V, V_data, sv1, sv2, f16_extra.V);
    }
    GGML_ASSERT(sk1 % 16 == 0 && sk2 % 16 == 0 && sv1 % 16 == 0 && sv2 % 16 == 0);

    // by slices of queries: the pool memory stays ~25 MB whatever the batch (by positions the mask is 0 / -inf: no bias)
    const bool    need_bias = mask->src[2] && mask->src[2]->type != GGML_TYPE_I32;
    // the Q heads of a K/V head by groups of the largest of these that divides the ratio (registers: up to 16 per wave)
    const int ratio = n_head / (int) K->ne[2];
    int heads = 1;
    for (const int c : {16, 12, 8, 6, 4, 2}) {
        if (ratio % c == 0) {
            heads = c;
            break;
        }
    }
    const int64_t n_slice   = std::min<int64_t>(n_q, 1024);
    ggml_cuda_pool_alloc<_Float16> Qh(pool, n_slice*n_head*qsa_q_D);
    ggml_cuda_pool_alloc<int32_t>  cells(pool, n_slice*cap);
    ggml_cuda_pool_alloc<half>     bias(pool);
    ggml_cuda_pool_alloc<int32_t>  counts(pool, n_slice);
    if (need_bias) {
        bias.alloc(n_slice*cap);
    }
    float * dst_f = out ? out : (float *) dst->data;
    for (int64_t t0 = 0; t0 < n_q; t0 += n_slice) {
        const int64_t nq = std::min(n_slice, n_q - t0);
        const char *  Qs = (const char *) Q->data + t0*Q->nb[1];
        float *       Os = dst_f + t0*n_head*qsa_q_D;
        const unsigned nb = (unsigned) ((nq + qsa_q_WPB - 1) / qsa_q_WPB);
        k_qsa_q_lists<<<nb, 32*qsa_q_WPB, 0, stream>>>((const half *) mask->data, (const int32_t *) lists->data, cells.get(),
            need_bias ? bias.get() : nullptr, counts.get(), n_list, n_tiles, ncols, cap, t0, nq);
        if (reference) {
            k_qsa_q_ref<<<dim3((unsigned) nq, (unsigned) n_head, 1), qsa_q_D, (qsa_q_D + cap)*sizeof(float), stream>>>(
                Qs, K_data, V_data, cells.get(), need_bias ? bias.get() : nullptr, counts.get(), Os, Q->nb[1], Q->nb[2], sk1, sk2,
                sv1, sv2, cap, n_head, ratio, scale);
        } else {
            k_qsa_q_conv<<<(unsigned) nq, 256, 0, stream>>>(Qs, Qh.get(), Q->nb[1], Q->nb[2], n_head, scale);
            const dim3 grid(nb, (unsigned) (K->ne[2]*(ratio/heads)), 1);
#define QSA_Q_ATTN(GH) k_qsa_q_attn<GH><<<grid, 32*qsa_q_WPB, 0, stream>>>(Qh.get(), K_data, V_data, cells.get(), \
                need_bias ? bias.get() : nullptr, counts.get(), Os, sk1, sk2, sv1, sv2, cap, (int) nq, n_head, ratio)
            switch (heads) {
                case 16: QSA_Q_ATTN(16); break;
                case 12: QSA_Q_ATTN(12); break;
                case  8: QSA_Q_ATTN( 8); break;
                case  6: QSA_Q_ATTN( 6); break;
                case  4: QSA_Q_ATTN( 4); break;
                case  2: QSA_Q_ATTN( 2); break;
                default: QSA_Q_ATTN( 1); break;
            }
#undef QSA_Q_ATTN
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

// GGML_CUDA_QSA_PERQ_CHECK=1 (diagnostic, synchronizes: GGML_CUDA_DISABLE_GRAPHS=1): this kernel and the tile kernel
// against the F32 reference, the tile kernel's result kept
static void qsa_q_check(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n = ggml_nelements(dst);
    ggml_cuda_pool_alloc<float> alt(ctx.pool(), n), ref(ctx.pool(), n);
    qsa_q_run(ctx, dst, alt.get(), false);
    qsa_q_run(ctx, dst, ref.get(), true);
    const fwht_gate_args * gate = ctx.fattn_gate;   // the raw output, the caller gates it
    ctx.fattn_gate = nullptr;
    ggml_cuda_flash_attn_ext_tile(ctx, dst);
    ctx.fattn_gate = gate;
    std::vector<float> a(n), b(n), r(n);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), alt.get(), n*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(r.data(), ref.get(), n*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), dst->data, n*sizeof(float), cudaMemcpyDeviceToHost, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    double ea = 0, eb = 0, sr = 0;
    for (int64_t i = 0; i < n; ++i) {
        ea += ((double) a[i] - r[i])*((double) a[i] - r[i]);
        eb += ((double) b[i] - r[i])*((double) b[i] - r[i]);
        sr += (double) r[i]*r[i];
    }
    fprintf(stderr, "qsa perq check %s: %lld queries, nmse against f32: by query %.3e, tile %.3e\n", dst->name,
        (long long) dst->src[0]->ne[1], ea/std::max(sr, 1e-30), eb/std::max(sr, 1e-30));
}

void ggml_cuda_fattn_qsa_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool check = getenv("GGML_CUDA_QSA_PERQ_CHECK") && atoi(getenv("GGML_CUDA_QSA_PERQ_CHECK")) != 0;
    if (check) {
        qsa_q_check(ctx, dst);
        return;
    }
    qsa_q_run(ctx, dst, nullptr, false);
}

#else

bool ggml_cuda_fattn_qsa_q_applies(const ggml_tensor * dst) {
    GGML_UNUSED(dst);
    return false;
}

void ggml_cuda_fattn_qsa_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fatal error");
}

#endif // GGML_USE_HIP
