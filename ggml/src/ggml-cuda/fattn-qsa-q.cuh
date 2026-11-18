#pragma once

#include "common.cuh"

// RDNA2: the QSA prompt attention (a tile mask of ggml_qsa_select_tiles) by query, the cells each query chose only
// (GGML_CUDA_QSA_PERQ=0: the tile kernel)
bool ggml_cuda_fattn_qsa_q_applies(const ggml_tensor * dst);
void ggml_cuda_fattn_qsa_q(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
