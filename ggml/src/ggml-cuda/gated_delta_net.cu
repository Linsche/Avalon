#include "gated_delta_net.cuh"
#include "ssm-conv.cuh"
#include "ggml-cuda/common.cuh"

#include "gdn-body.cuh"
#include "mk.cuh"
#include "gdn-wmma.cuh"
#include "ggml-backend-impl.h"

template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp, bool replay = false, bool blocked = false>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const gated_delta_net_args a) {
    gated_delta_net_body<S_v, KDA, keep_rs_t, cols_per_warp, replay, blocked>(a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.y,
                                                                               blockDim.y, threadIdx.x);
}

// RDNA2, a prompt batch (S_v 128, scalar gate, no replay): four lanes per column, each holding 32 consecutive state rows
// of two columns in registers (a wave: 4 row groups x 8 lanes x 2 columns, a block of 4 waves 64 columns). The q / k rows,
// v, gate and beta are staged in LDS gdn_quad_ht tokens at a time, the next chunk read into registers while this one
// computes, so a token needs no barrier and its k / q rows are read once for two columns. The layout of Strata's
// gdn_rec_quad2c_kernel (src/prefill/kernels.cu); the sums are added in another order than gated_delta_net_body's.
constexpr int gdn_quad_ht  = 4;    // tokens per staged chunk
constexpr int gdn_quad_cb  = 64;   // columns per block
constexpr int gdn_quad_nt  = 128;  // threads per block
constexpr int gdn_quad_rs  = 36;   // staged row group stride (32 rows + 4 pad: the 4 groups' reads in other LDS banks)

template <bool keep_rs_t>
__global__ void __launch_bounds__(gdn_quad_nt, 1) gated_delta_net_quad_cuda(const gated_delta_net_args a) {
    constexpr int S  = 128;
    constexpr int HT = gdn_quad_ht;
    constexpr int CB = gdn_quad_cb;
    constexpr int PF = HT * 2 * S / 4 / gdn_quad_nt;   // float4 of q / k each thread reads per chunk (2)

    __shared__ __align__(16) float sqk[2][HT][2][4 * gdn_quad_rs];   // [buffer][token][q | k][row group][row]
    __shared__ float sgb[2][2][HT];                                  // [buffer][gate | beta][token]
    __shared__ float sv[2][HT][CB];                                  // [buffer][token][column]

    const uint32_t h_idx = blockIdx.x, sequence = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int grp = lane >> 3;                                      // the lane's row group: rows 32*grp .. 32*grp + 31
    const int cl0 = wave * 16 + (lane & 7), cl1 = cl0 + 8;          // the lane's two columns in the block
    const int col0 = blockIdx.z * CB + cl0, col1 = blockIdx.z * CB + cl1;

    const int64_t T  = a.n_tokens;
    const int64_t H  = a.H;
    const uint32_t iq1 = fastmodulo(h_idx, a.neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, a.rq3_magic);

    const int64_t state_in_offset = (a.state_ids != nullptr ? (int64_t) a.state_ids[sequence] * a.state_row_stride
                                                            : (int64_t) sequence * H * S * S) + h_idx * S * S;
    float * state = a.state + (sequence * H + h_idx) * S * S;
    const float * cs = a.curr_state + state_in_offset;
    float * attn = a.dst + (sequence * T * H + h_idx) * S;

    const float * qb = a.q + iq3 * a.sq3 + iq1 * a.sq1;
    const float * kb = a.k + iq3 * a.sq3 + iq1 * a.sq1;
    const float * vb = a.v + sequence * a.sv3 + h_idx * a.sv1;
    const int64_t gb0 = sequence * a.sb3 + h_idx * a.sb1;

    // state stored transposed: M[col][i] = S[i][col]
    float s0[32], s1[32];
    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < 32; ++r) {
        s0[r] = cs[col0 * S + grp * 32 + r];
        s1[r] = cs[col1 * S + grp * 32 + r];
    }

    float4 pf[PF];
    float pv[2][HT];
    float pgb = 0.0f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < PF; ++u) {
            const int i = tid + u * gdn_quad_nt;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int64_t t = t0 + tt;
            pf[u] = t < T ? *(const float4 *) ((part ? kb : qb) + t * a.sq2 + r4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (grp == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[0][tt] = t < T ? vb[t * a.sv2 + col0] : 0.0f;
                pv[1][tt] = t < T ? vb[t * a.sv2 + col1] : 0.0f;
            }
        }
        if (tid < 2 * HT) {
            const int64_t t = t0 + (tid % HT);
            pgb = t < T ? (tid < HT ? a.g : a.beta)[gb0 + t * a.sb2] : 0.0f;
        }
    };

    const int src0 = lane & 7;
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) {
        fetch(0);
    }
    for (int64_t c = 0; c < nch; ++c) {
        const int b = (int) (c & 1);
        if (grp == 0) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                sv[b][tt][cl0] = pv[0][tt];
                sv[b][tt][cl1] = pv[1][tt];
            }
        }
#pragma unroll
        for (int u = 0; u < PF; ++u) {
            const int i = tid + u * gdn_quad_nt;
            const int tt = i / (2 * S / 4), rem = i % (2 * S / 4), part = rem / (S / 4), r4 = rem % (S / 4);
            const int row = r4 * 4;
            *(float4 *) &sqk[b][tt][part][(row >> 5) * gdn_quad_rs + (row & 31)] = pf[u];
        }
        if (tid < 2 * HT) {
            sgb[b][tid / HT][tid % HT] = pgb;
        }
        // the buffer b was last read two chunks ago, before the previous chunk's barrier
        __syncthreads();
        if (c + 1 < nch) {
            fetch(c + 1);
        }
        const int64_t t0 = c * HT;
        const int nt = (int) (T - t0 < HT ? T - t0 : HT);
        for (int tt = 0; tt < nt; ++tt) {
            float k[32], q[32];
            {
                const float4 * k4 = (const float4 *) &sqk[b][tt][1][grp * gdn_quad_rs];
                const float4 * q4 = (const float4 *) &sqk[b][tt][0][grp * gdn_quad_rs];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 kk = k4[j], qq = q4[j];
                    k[4*j] = kk.x; k[4*j + 1] = kk.y; k[4*j + 2] = kk.z; k[4*j + 3] = kk.w;
                    q[4*j] = qq.x; q[4*j + 1] = qq.y; q[4*j + 2] = qq.z; q[4*j + 3] = qq.w;
                }
            }
            const float g_val = expf(sgb[b][0][tt]);
            float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                kv0 = fmaf(s0[r], k[r], kv0);
                kv1 = fmaf(s1[r], k[r], kv1);
            }
            const float kvc0 = __shfl_sync(0xffffffff, kv0, src0, 32) + __shfl_sync(0xffffffff, kv0, src0 + 8, 32) +
                               __shfl_sync(0xffffffff, kv0, src0 + 16, 32) + __shfl_sync(0xffffffff, kv0, src0 + 24, 32);
            const float kvc1 = __shfl_sync(0xffffffff, kv1, src0, 32) + __shfl_sync(0xffffffff, kv1, src0 + 8, 32) +
                               __shfl_sync(0xffffffff, kv1, src0 + 16, 32) + __shfl_sync(0xffffffff, kv1, src0 + 24, 32);
            const float beta_val = sgb[b][1][tt];
            const float d0 = (sv[b][tt][cl0] - g_val * kvc0) * beta_val;
            const float d1 = (sv[b][tt][cl1] - g_val * kvc1) * beta_val;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                s0[r] = fmaf(g_val, s0[r], k[r] * d0);
                s1[r] = fmaf(g_val, s1[r], k[r] * d1);
                o0 = fmaf(s0[r], q[r], o0);
                o1 = fmaf(s1[r], q[r], o1);
            }
            const float x = __shfl_sync(0xffffffff, o0, src0, 32) + __shfl_sync(0xffffffff, o0, src0 + 8, 32) +
                            __shfl_sync(0xffffffff, o0, src0 + 16, 32) + __shfl_sync(0xffffffff, o0, src0 + 24, 32);
            const float y = __shfl_sync(0xffffffff, o1, src0, 32) + __shfl_sync(0xffffffff, o1, src0 + 8, 32) +
                            __shfl_sync(0xffffffff, o1, src0 + 16, 32) + __shfl_sync(0xffffffff, o1, src0 + 24, 32);
            if (grp == 0) {
                attn[(t0 + tt) * S * H + col0] = x * a.scale;
                attn[(t0 + tt) * S * H + col1] = y * a.scale;
            }
            if constexpr (keep_rs_t) {
                // slot 0 = the most recent state, slot s = s tokens back
                const int64_t slot = T - 1 - (t0 + tt);
                if (slot >= 0 && slot < a.K) {
                    float * st = state + slot * a.state_slot_stride;
#pragma unroll
                    for (int r = 0; r < 32; ++r) {
                        st[col0 * S + grp * 32 + r] = s0[r];
                        st[col1 * S + grp * 32 + r] = s1[r];
                    }
                }
            }
        }
    }
    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            state[col0 * S + grp * 32 + r] = s0[r];
            state[col1 * S + grp * 32 + r] = s1[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const int32_t * state_ids, int64_t state_row_stride,
        const gdn_replay_args & rp, cudaStream_t stream, ggml_cuda_mk * mk = nullptr, const ggml_cuda_gdn_hh * hh = nullptr) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled. A single token keeps one column per warp:
    // its pass is mostly the read of the state, probably better spread over four times more CTAs (replay, RDNA3:
    // one-token passes -0.4 %; from 3 tokens on, four columns are as fast or faster)
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = n_tokens == 1 ? 1 : gdn_cols_per_warp;
    // RDNA2, a prompt batch whose value heads share key heads (qwen4exp: 48 over 16): a lane holds consecutive rows, k and q read as float4
    // RX 6800, 2048 tokens: 3.97 -> 3.49 ms, 9536 tokens: 22.3 -> 16.2 ms; slower with a key head per value head. GGML_CUDA_GDN_BLOCKED=0: off
    static const bool blocked_on = !getenv("GGML_CUDA_GDN_BLOCKED") || atoi(getenv("GGML_CUDA_GDN_BLOCKED")) != 0;
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool blocked = blocked_on && hh == nullptr && GGML_CUDA_CC_IS_RDNA2(cc) && S_v == 128 && n_tokens >= 64 && neqk1 < H &&
        (uintptr_t) q_d % 16 == 0 && (uintptr_t) k_d % 16 == 0 && sq1 % 4 == 0 && sq2 % 4 == 0 && sq3 % 4 == 0;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    gated_delta_net_args a;
    a.q = q_d; a.k = k_d; a.v = v_d; a.g = g_d; a.beta = b_d; a.curr_state = s_d; a.dst = dst_d; a.state = state_d;
    static const int st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    a.st_slc = st_slc;
    a.H = H; a.n_tokens = n_tokens; a.n_seqs = n_seqs; a.sq1 = sq1; a.sq2 = sq2; a.sq3 = sq3; a.sv1 = sv1; a.sv2 = sv2; a.sv3 = sv3;
    a.sb1 = sb1; a.sb2 = sb2; a.sb3 = sb3;
    a.neqk1_magic = init_fastdiv_values(neqk1); a.rq3_magic = init_fastdiv_values(rq3);
    a.scale = scale; a.state_slot_stride = state_slot_stride; a.K = K; a.state_ids = state_ids; a.state_row_stride = state_row_stride;
    a.rp = rp; a.gz = (int) grid_dims.z; a.nwarps = num_warps;
    a.hh_q = hh ? hh->q : nullptr; a.hh_g = hh ? hh->g : nullptr; a.hh_v = hh ? hh->v : nullptr;
    a.hh_r = hh ? hh->r : 0; a.hh_vc = hh ? hh->vc : 0;
    a.hh_sq_tok = hh ? hh->sq_tok : 0; a.hh_sg_tok = hh ? hh->sg_tok : 0; a.hh_sv_tok = hh ? hh->sv_tok : 0;
    a.hh_sv_step = hh ? hh->sv_step : 0; a.hh_sv_head = hh ? hh->sv_head : 0;
    // the multi-task kernel takes it (mk.cuh): S_v 128, four columns and four warps, no KDA, replay or kept states
    if (mk && S_v == 128 && !KDA && !keep_rs_t && !replay && cols_per_warp == gdn_cols_per_warp && num_warps == 4 &&
            warp_size == 32 && ggml_cuda_mk_add_gdn(mk, a)) {
        return;
    }
    ggml_cuda_mk_direct(mk, stream);

    // RDNA2 prompt batch: the quad kernel (above). GGML_CUDA_GDN_QUAD=0: the blocked body
    static const bool quad_on = !getenv("GGML_CUDA_GDN_QUAD") || atoi(getenv("GGML_CUDA_GDN_QUAD")) != 0;
    if constexpr (!KDA && !replay) {
        if (blocked && quad_on && warp_size == 32) {
            const ggml_cuda_kernel_launch_params quad_params = ggml_cuda_kernel_launch_params(
                dim3(H, n_seqs, S_v / gdn_quad_cb), dim3(gdn_quad_nt, 1, 1), 0, stream);
            ggml_cuda_kernel_launch(gated_delta_net_quad_cuda<keep_rs_t>, quad_params, a);
            return;
        }
    }

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<16, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<16, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        case 32:
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<32, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<32, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        case 64: {
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<64, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<64, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        }
        case 128: {
            if (blocked) {
                ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, gdn_cols_per_warp, replay, true>, launch_params, a);
                break;
            }
            ggml_cuda_kernel_launch(cols_per_warp == 1 ? gated_delta_net_cuda<128, KDA, keep_rs_t, 1, replay> : gated_delta_net_cuda<128, KDA, keep_rs_t, gdn_cols_per_warp, replay>, launch_params, a);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_elided_rescued(ggml_backend_cuda_context * cuda_ctx, const ggml_tensor * node);   // ggml-cuda.cu

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache, int mode = 0) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    // q and k left by the convolution in the first channels of its output (ggml_cuda_op_ssm_conv_cached, qk_inplace):
    // a row of the output per token, the heads where the norm's own tensor would have them
    const ggml_tensor * qk_in = nullptr;
    if (src_q->view_src != nullptr && src_q->view_src == src_k->view_src) {
        const auto it = ctx.conv_qk_inplace.find(src_q->view_src);
        if (it != ctx.conv_qk_inplace.end()) {
            qk_in = it->second;
            q_d = (const float *) qk_in->data + src_q->view_offs / sizeof(float);
            k_d = (const float *) qk_in->data + src_k->view_offs / sizeof(float);
        }
    }
    // q and k computed by the chunked kernels' prep from the conv's input (CUDA, GGML_CUDA_GDN_QK_FUSE)
    const ggml_backend_cuda_context::gdn_qk_fuse * qk_fuse = nullptr;
    if (src_q->view_src != nullptr && src_q->view_src == src_k->view_src) {
        const auto it = ctx.gdn_qk_fused.find(src_q->view_src);
        if (it != ctx.gdn_qk_fused.end()) {
            qk_fuse = &it->second;
        }
    }
    GGML_ASSERT((qk_in != nullptr || qk_fuse != nullptr || src_q->view_src == nullptr || !(src_q->view_src->flags & GGML_TENSOR_FLAG_ELIDED) ||
                 ggml_cuda_elided_rescued(&ctx, src_q->view_src)) && "q and k not written: the convolution did not leave them in its output");
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    // the state's GET_ROWS left to this kernel (ggml_cuda_gdn_state_gather): read the cache rows
    const int32_t * state_ids        = nullptr;
    int64_t         state_row_stride = 0;
    if (const ggml_tensor * gather = ggml_cuda_gdn_state_gather_of(ctx, src_state)) {
        s_d              = (const float *) gather->src[0]->data;
        state_ids        = (const int32_t *) gather->src[1]->data;
        state_row_stride = (int64_t) (gather->src[0]->nb[1] / sizeof(float));
    }

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state) || state_ids != nullptr);

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = qk_in != nullptr ? qk_in->ne[0] : nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const bool wmma = ggml_cuda_gdn_wmma_usable(dst);
    // v as a conv output with a row tail (graph_optimize gives one only to a batch the chunked kernels take)
    const bool v_tail = dst->src[2]->view_src != nullptr && (dst->src[2]->view_src->flags & GGML_TENSOR_FLAG_ROW_TAIL) != 0;
    GGML_ASSERT((!v_tail || wmma) && "a conv output with a row tail read by a kernel that does not know it");

    gdn_replay_args rp = { nullptr, nullptr, 0, 0, neqk1 };
    if (const ggml_tensor * stash = dst->src[6]) {
        GGML_ASSERT(!keep_rs && n_seqs == 1);
        rp.stash = (float *) stash->data;
        rp.ctl   = (const int *) dst->src[7]->data;
        rp.row   = stash->ne[0];
        rp.w     = stash->ne[1] / 2;
        // the commits made at the start of the graph (ggml_cuda_gdn_precommit): the prefix alone, then the window
        // on the committed state, read where the commit wrote it
        rp.mode  = mode;
        if (mode != 0) {
            GGML_ASSERT(cache != nullptr && !wmma && !kda && n_seqs == 1);
        }
        if (mode == 1) {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, /*n_tokens=*/0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
            return;
        }
        if (mode == 2) {
            s_d              = state_d;
            state_ids        = nullptr;
            state_row_stride = 0;
        }
        // the replayed k rows are read by key head with the q/k head size
        GGML_ASSERT(src_k->ne[0] == S_v);
        if (wmma) {
            // a batch longer than a window is never deferred (llama_memory_recurrent::gdn_ctl_take): the kept tokens
            // of the previous window replayed on the input state alone (no token of the batch), the state after them
            // written where the batch's state goes; then the chunked kernels from there
            GGML_ASSERT(!kda && n_tokens > rp.w);
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, /*n_tokens=*/0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
            s_d              = state_d;
            state_ids        = nullptr;
            state_row_stride = 0;
        } else if (kda) {
            launch_gated_delta_net<true, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        } else {
            launch_gated_delta_net<false, false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        }
        if (!wmma) {
            return;
        }
    }

    if (wmma) {
        // a long batch of one sequence: the chunked recurrence on the matrix cores (gdn-wmma.cu), its T and P in the
        // scheduler's scratch (GGML_SCHED_SCRATCH_SRC) when it gave one, else pool memory
        ggml_cuda_gdn_wmma_args wa = { q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, nullptr, n_tokens,
                                       sq1, sq2, sv1, sv2, sb1, sb2, state_ids, state_row_stride };
        if (qk_fuse != nullptr) {
            GGML_ASSERT(src_q->view_offs % 16 == 0 && src_k->view_offs % 16 == 0 && src_v->ne[1] == 32 && wmma);
            wa.qk_x     = qk_fuse->x;
            wa.qk_xs    = qk_fuse->xs;
            wa.qk_w     = qk_fuse->w;
            wa.qk_ws    = qk_fuse->ws;
            wa.qk_side  = qk_fuse->side;
            wa.qk_q0    = (int64_t) (src_q->view_offs / sizeof(float));
            wa.qk_k0    = (int64_t) (src_k->view_offs / sizeof(float));
            wa.qk_eps   = qk_fuse->eps;
            wa.qk_scale = qk_fuse->scale;
            // GGML_CUDA_GDN_PREP_SLIDE (on by default, 0: off): the conv's window slides over a warp's tokens (the same bits)
            static const bool qk_slide = !getenv("GGML_CUDA_GDN_PREP_SLIDE") || atoi(getenv("GGML_CUDA_GDN_PREP_SLIDE")) != 0;
            wa.qk_slide = qk_slide;
            if (qk_fuse->v_out != nullptr && src_v->view_src == qk_fuse->v_out) {   // GGML_CUDA_GDN_V_FUSE
                wa.v_fuse = true;
                wa.v_c0   = (int64_t) (src_v->view_offs / sizeof(float));
                wa.v_silu = qk_fuse->silu;
            }
        }
        // q, k and v written in FP16 by the conv (its output, their one source)
        wa.f16 = qk_in != nullptr && ctx.conv_out_f16.count(qk_in) > 0;
        // its output in FP16 for the gated norm after it (planned at its node: ggml_cuda_gdn_out16_plan)
#ifdef GGML_USE_HIP
        wa.o16 = wa.f16 && ctx.gdn_o16 == dst;
#else
        wa.o16 = ctx.gdn_o16 == dst;   // TC2 (checked by the plan)
#endif
        ctx.gdn_o16      = nullptr;
        ctx.gdn_o16_done = wa.o16 ? dst : nullptr;
        GGML_ASSERT(!wa.f16 || (dst->src[2]->view_src == qk_in && v_tail));
        static bool said = false;
        if (wa.f16 && !said) {
            said = true;
            GGML_LOG_INFO("%s: q, k and v in FP16 from the convolution%s\n", __func__, wa.o16 ? ", output in FP16 for the gated norm" : "");
        }
        const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
        wa.hv = (int) dst->src[2]->ne[1];
        const size_t        need      = ggml_cuda_gdn_wmma_scratch_size(n_tokens, wa.hv);
        ggml_cuda_pool_alloc<char> pool_scratch(ctx.pool());
        wa.scratch = scratch_t && ggml_nbytes(scratch_t) >= need ? scratch_t->data : (void *) pool_scratch.alloc(need);
#ifdef GGML_USE_HIP
        wa.v_tail_T  = v_tail ? n_tokens : 0;
        wa.v_tail_ck = ggml_cuda_ssm_conv_long_t();
        wa.v_tail    = nullptr;
        if (v_tail) {   // the rows past the batch's: the scratch of the conv's window (graph_optimize), at v's channels
            const ggml_tensor * out  = dst->src[2]->view_src;
            const ggml_tensor * ssm  = out->op == GGML_OP_SSM_CONV ? out : out->src[0];
            GGML_ASSERT(ssm != nullptr && ssm->op == GGML_OP_SSM_CONV && ssm->src[0] != nullptr);
            const ggml_tensor * tail = ssm->src[0]->src[GGML_SCHED_SCRATCH_SRC];
            GGML_ASSERT(tail != nullptr && tail->data != nullptr && sv2 == out->ne[0]);
            wa.v_tail = (const float *) tail->data + (v_d - (const float *) out->data);
            if (wa.f16) {   // q and k left in the tail rows too (no k_conv_qk_untail)
                const int ck = (int) wa.v_tail_ck;
                GGML_ASSERT(ck >= 4 && (ck & (ck - 1)) == 0);
                wa.tail_sh  = __builtin_ctz((unsigned) ck);
                wa.tail_l16 = (int) (3 * ((n_tokens + ck - 1) / ck) + 16);
                wa.q_tail = (const float *) tail->data + (q_d - (const float *) out->data);
                wa.k_tail = (const float *) tail->data + (k_d - (const float *) out->data);
            }
        }
#else
        GGML_ASSERT(!v_tail);
#endif
        ggml_cuda_gdn_wmma_launch(wa, stream);
        return;
    }

    if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        } else {
            launch_gated_delta_net<true, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream);
        } else {
            ggml_cuda_gdn_hh hh;
            const bool use_hh = ctx.gdn_hh.count(dst) > 0 && ggml_cuda_gdn_hh_match(dst, &hh);
            static bool said = false;
            if (use_hh && !said) {
                said = true;
                GGML_LOG_INFO("%s: the delta product's PADs read in place (%d updates a token, %d of %d value columns)\n",
                        __func__, hh.r, hh.vc, (int) S_v);
            }
            launch_gated_delta_net<false, false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, state_ids, state_row_stride, rp, stream, ctx.mk,
                use_hh ? &hh : nullptr);
        }
    }
}

// the commits of all layers in one launch (ggml_cuda_gdn_commit_async): the replay of a layer kernel without its
// window (mode 1), the layer from blockIdx.y
constexpr int gdn_commit_max_layers = 96;
struct gdn_commit_layers {
    float * state[gdn_commit_max_layers];
    float * stash[gdn_commit_max_layers];
};

template <int S_v>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_commit_cuda(const gated_delta_net_args a0, const gdn_commit_layers L, const int n_layers, const int lpb) {
    // lpb layers per block, one after the other: few blocks, all resident at once, so that the draft's small kernels
    // on another queue still find room on the CUs
    for (int l = blockIdx.y * lpb; l < (int) (blockIdx.y + 1) * lpb && l < n_layers; l++) {
        gated_delta_net_args a = a0;
        a.curr_state = L.state[l];
        a.state      = L.state[l];
        a.rp.stash   = L.stash[l];
        gated_delta_net_body<S_v, false, false, gdn_cols_per_warp, true>(a, blockIdx.x, 0, blockIdx.z, threadIdx.y,
                                                                         blockDim.y, threadIdx.x);
    }
}

static struct {
    cudaStream_t stream  = nullptr;
    cudaEvent_t  done    = nullptr;
    bool         pending = false;
} g_gdn_commit[GGML_CUDA_MAX_DEVICES];

bool ggml_cuda_gdn_commit_async(int device, float * const * states, float * const * stashes, int n_layers,
        int S_v, int H, int n_k_heads, int64_t row, int64_t w, int n_prefix, int half) {
    // under HRX only by default (a stream of its own is a hardware queue more under ROCm, untried on RDNA2):
    // GGML_CUDA_GDN_COMMIT_ASYNC=0 off, 2 under any runtime
    static const int  mode_env = getenv("GGML_CUDA_GDN_COMMIT_ASYNC") ? atoi(getenv("GGML_CUDA_GDN_COMMIT_ASYNC")) : 1;
    static const bool on       = mode_env >= 2 || (mode_env == 1 && ggml_cuda_runtime_is_hrx());
    if (!on || n_layers <= 0 || n_layers > gdn_commit_max_layers || S_v != 128 || n_prefix <= 0 ||
            device < 0 || device >= GGML_CUDA_MAX_DEVICES || H % n_k_heads != 0) {
        return false;
    }
    auto & c = g_gdn_commit[device];
    ggml_cuda_set_device(device);
    if (c.stream == nullptr) {
        // normal priority, no queue of its own asked (ggml_cuda_stream_create): under HRX the primary queue
        if (ggml_cuda_stream_create(&c.stream, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            c.stream = nullptr;
            return false;
        }
        GGML_LOG_INFO("%s: the gated delta nets' deferred commits on a stream of their own, as soon as the tokens are accepted\n", __func__);
    }
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int nsm       = ggml_cuda_info().devices[device].nsm;
    // as launch_gated_delta_net for a window of several tokens (the same arithmetic as the replay inside the layer kernel)
    int num_warps = 4;
    while (num_warps > 1 && H * (S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    gated_delta_net_args a = {};
    a.H = H; a.n_tokens = 0; a.n_seqs = 1;
    a.neqk1_magic = init_fastdiv_values(n_k_heads); a.rq3_magic = init_fastdiv_values(1);
    a.scale = 1.0f / sqrtf((float) S_v); a.K = 1;
    static const int st_slc = [] { const char * e = getenv("GGML_CUDA_GDN_STORE_SLC"); return e == nullptr ? 1 : atoi(e); }();
    a.st_slc = st_slc;
    a.rp.ctl = nullptr; a.rp.row = row; a.rp.w = w; a.rp.n_k_heads = n_k_heads; a.rp.mode = 1;
    a.rp.imm[0] = n_prefix; a.rp.imm[1] = half;
    // GGML_CUDA_GDN_COMMIT_LPB: layers per block (1: a block per layer and column block)
    static const int lpb_env = getenv("GGML_CUDA_GDN_COMMIT_LPB") ? atoi(getenv("GGML_CUDA_GDN_COMMIT_LPB")) : 0;
    const int lpb = lpb_env > 0 ? std::min(lpb_env, n_layers) : n_layers;
    dim3 grid(H, (n_layers + lpb - 1) / lpb, (S_v + gdn_cols_per_warp * num_warps - 1) / (gdn_cols_per_warp * num_warps));
    dim3 block(warp_size <= S_v ? warp_size : S_v, num_warps, 1);
    a.gz = (int) grid.z; a.nwarps = num_warps;
    gdn_commit_layers L;
    for (int l = 0; l < n_layers; l++) {
        L.state[l] = states[l];
        L.stash[l] = stashes[l];
    }
    gated_delta_net_commit_cuda<128><<<grid, block, 0, c.stream>>>(a, L, n_layers, lpb);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(c.done, c.stream));
    c.pending = true;
    return true;
}

void ggml_cuda_gdn_commit_join(int device, cudaStream_t stream, const ggml_cgraph * cgraph) {
    auto & c = g_gdn_commit[device];
    if (!c.pending) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, c.done, 0));
            c.pending = false;
            return;
        }
    }
}

void ggml_cuda_gdn_commit_wait(int device) {
    auto & c = g_gdn_commit[device];
    if (c.stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaEventSynchronize(c.done));
    }
}

// whether launch_gated_delta_net records this node's kernel in the multi-task kernel (its conditions, mk.cuh)
bool ggml_cuda_gdn_mk_recordable(const ggml_tensor * dst) {
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * g = dst->src[3];
    const int64_t S_v = v->ne[0], H = v->ne[1], n_tokens = v->ne[2], n_seqs = v->ne[3];
    if (ggml_cuda_gdn_wmma_usable(dst)) {
        return false; // the chunked kernels run alone
    }
    if (S_v != 128 || g->ne[0] == S_v || ggml_get_op_params_i32(dst, 0) > 1 || dst->src[6] != nullptr || n_tokens == 1 ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size != 32) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (gdn_cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    return num_warps == 4;
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, ctx.gdn_precommit && dst->src[6] != nullptr ? 2 : 0);
}

void ggml_cuda_op_gated_delta_net_commit(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache, 1);
}

const ggml_tensor * ggml_cuda_gdn_state_gather_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * state) {
    return ggml_cuda_gathered_rows_of(ctx, state);
}

// through reshapes and views at offset 0: the tensor they show
static const ggml_tensor * gdn_hh_root(const ggml_tensor * t) {
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0 && t->view_src) {
        t = t->view_src;
    }
    return t;
}

// a PAD of F32 by these sizes (lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3), not circular
static bool gdn_hh_pad(const ggml_tensor * p, const int32_t (&pads)[8]) {
    if (!p || p->op != GGML_OP_PAD || p->type != GGML_TYPE_F32 || p->src[0]->type != GGML_TYPE_F32 ||
            p->src[0]->nb[0] != sizeof(float) || !ggml_is_contiguous(p) || ggml_get_op_params_i32(p, 8) != 0) {
        return false;
    }
    for (int k = 0; k < 8; k++) {
        if (ggml_get_op_params_i32(p, k) != pads[k]) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_gdn_hh_match(const ggml_tensor * dst, ggml_cuda_gdn_hh * hh) {
    static const bool on = !getenv("GGML_CUDA_GDN_HH") || atoi(getenv("GGML_CUDA_GDN_HH")) != 0;
    if (!on || dst->op != GGML_OP_GATED_DELTA_NET || dst->src[6] != nullptr || ggml_get_op_params_i32(dst, 0) > 1) {
        return false;
    }
    const ggml_tensor * src_k = dst->src[1];
    const ggml_tensor * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3];
    const int64_t S_v = src_v->ne[0], H = src_v->ne[1], n_tokens = src_v->ne[2];
    if (src_v->ne[3] != 1 || src_g->ne[0] != 1 || n_tokens >= 64 || ggml_cuda_gdn_wmma_usable(dst)) {
        return false;
    }
    const ggml_tensor * pq = gdn_hh_root(dst->src[0]);
    const ggml_tensor * pg = gdn_hh_root(src_g);
    const ggml_tensor * pv = gdn_hh_root(src_v);
    if (!pq || pq->op != GGML_OP_PAD || !pg || !pv) {
        return false;
    }
    const int r = ggml_get_op_params_i32(pq, 4) + 1;
    const ggml_tensor * qs = pq->src[0];
    const ggml_tensor * gs = pg->src[0];
    const ggml_tensor * vs = pv->src[0];
    if (r < 2 || n_tokens % r != 0 || !gdn_hh_pad(pq, { 0, 0, 0, 0, r - 1, 0, 0, 0 }) ||
            !gdn_hh_pad(pg, { 0, 0, 0, r - 1, 0, 0, 0, 0 }) || !gdn_hh_pad(pv, { 0, (int32_t) (S_v - vs->ne[0]), 0, 0, 0, 0, 0, 0 })) {
        return false;
    }
    const int64_t T = n_tokens / r;
    // q: [S_v, H, 1, T] with k's head stride; the decay [H, 1, T]; v [vc, H, r, T]; none of them left unwritten
    if (qs->ne[0] != S_v || qs->ne[1] != H || qs->ne[2] != 1 || qs->ne[3] != T || qs->nb[1] != src_k->nb[1] ||
            gs->ne[0] != H || gs->ne[1] != 1 || gs->ne[2] != T || gs->ne[3] != 1 ||
            vs->ne[0] < 1 || vs->ne[0] > S_v || vs->ne[1] != H || vs->ne[2] != r || vs->ne[3] != T ||
            (gdn_hh_root(qs)->flags & GGML_TENSOR_FLAG_ELIDED) || (gdn_hh_root(vs)->flags & GGML_TENSOR_FLAG_ELIDED)) {
        return false;
    }
    hh->pq = pq; hh->pg = pg; hh->pv = pv;
    hh->q = (const float *) qs->data; hh->g = (const float *) gs->data; hh->v = (const float *) vs->data;
    hh->r = r; hh->vc = (int) vs->ne[0];
    hh->sq_tok  = qs->nb[3] / sizeof(float);
    hh->sg_tok  = gs->nb[2] / sizeof(float);
    hh->sv_head = vs->nb[1] / sizeof(float);
    hh->sv_step = vs->nb[2] / sizeof(float);
    hh->sv_tok  = vs->nb[3] / sizeof(float);
    return true;
}
