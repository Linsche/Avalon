#include "common.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void ggml_cuda_op_softcap(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * src);

// fused SCALE + TANH + SCALE + RELU + SQR (a relu clamp, then the square: NemoChonk's FFN activation), and the q8_1 of
// the result for the product after it when q8 is given (ggml_cuda_q8_1_produce)
void ggml_cuda_op_softcap_relu_sqr(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in,
        const ggml_tensor * scale_out, ggml_tensor * sqr, void * q8);
