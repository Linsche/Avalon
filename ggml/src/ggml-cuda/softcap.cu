#include "softcap.cuh"

static __global__ void softcap_f32(const float * x, float * dst, const float scale, const float softcap, const int k) {
    ggml_cuda_pdl_lc();
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    ggml_cuda_pdl_sync();
    dst[i] = tanhf(scale * x[i]) * softcap;
}

static void softcap_f32_cuda(const float * x, float * dst, const float scale, const float softcap, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(softcap_f32, launch_params, x, dst, scale, softcap, k);
}

// fused GGML_OP_SCALE + GGML_UNARY_OP_TANH + GGML_OP_SCALE
void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src) {
    const ggml_tensor * src0 = src->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    float scale;
    float softcap;
    memcpy(&scale,   (float *) src->op_params + 0, sizeof(float));
    memcpy(&softcap, (float *) dst->op_params + 0, sizeof(float));

    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);
}

// relu(softcap * tanh(scale * x))^2, and the q8_1 of the result (the bytes quantize_q8_1 writes; rows of ne0, a
// multiple of QK8_1, without padding) when y_q8 is given: a thread per value, a warp per q8_1 block
static __global__ void softcap_relu_sqr_f32(const float * x, float * dst, block_q8_1 * y_q8, const float scale,
        const float softcap, const int64_t k) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    float v = fmaxf(tanhf(scale * x[i]) * softcap, 0.0f);
    v = v * v;
    dst[i] = v;
    if (y_q8) {
        float amax = v;   // v >= 0
        float sum  = v;
        amax = warp_reduce_max<QK8_1>(amax);
        sum  = warp_reduce_sum<QK8_1>(sum);
        const float d = amax / 127.0f;
        block_q8_1 & b = y_q8[i / QK8_1];
        b.qs[i % QK8_1] = amax == 0.0f ? 0 : roundf(v / d);
        if (i % QK8_1 == 0) {
            b.ds = make_half2(d, sum);
        }
    }
}

void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in,
        const ggml_tensor * scale_out, ggml_tensor * sqr, void * q8) {
    const ggml_tensor * src0 = scale_in->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && sqr->type == GGML_TYPE_F32);
    const int64_t k = ggml_nelements(src0);
    GGML_ASSERT(!q8 || k % QK8_1 == 0);
    float scale;
    float softcap;
    memcpy(&scale,   (const float *) scale_in->op_params  + 0, sizeof(float));
    memcpy(&softcap, (const float *) scale_out->op_params + 0, sizeof(float));
    const int64_t num_blocks = (k + CUDA_SOFTCAP_BLOCK_SIZE - 1) / CUDA_SOFTCAP_BLOCK_SIZE;
    softcap_relu_sqr_f32<<<(unsigned) num_blocks, CUDA_SOFTCAP_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) src0->data, (float *) sqr->data, (block_q8_1 *) q8, scale, softcap, k);
    CUDA_CHECK(cudaGetLastError());
}
