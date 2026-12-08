#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ void unpack_i8x4(
    int32_t v, float scale,
    float& w0, float& w1, float& w2, float& w3) {
    w0 = static_cast<float>(static_cast<int8_t>(v & 0xFF)) * scale;
    w1 = static_cast<float>(static_cast<int8_t>((v >> 8) & 0xFF)) * scale;
    w2 = static_cast<float>(static_cast<int8_t>((v >> 16) & 0xFF)) * scale;
    w3 = static_cast<float>(static_cast<int8_t>((v >> 24) & 0xFF)) * scale;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Kernel 1: Fused W8A16 (INT8 g128) HC Up-Proj + Sigmoid + 4-Stream Mean
//   lowrank: [M, 256] bf16
//   xn:      [M, 4 * H] bf16
//   w_q:     [H, 4, 256] int8 (contiguous, pre-permuted from [4, H, 256])
//   w_s:     [H, 4, 2] float32 (group-128 scales)
//   out:     [M, H] bf16
template <int M_TILE, bool CHECK_M>
__global__ void hc_up_gate_mix_w8_small_m_kernel(
    const __nv_bfloat16* __restrict__ lowrank,
    const __nv_bfloat16* __restrict__ xn,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_s,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H) {
    constexpr int WARPS_PER_BLOCK = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (h >= H) return;

    const int m_base = CHECK_M ? (blockIdx.y * M_TILE) : 0;
    const int m_lim = CHECK_M ? min(M_TILE, M - m_base) : M_TILE;

    nv_bfloat162 low_r[M_TILE][4];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (!CHECK_M || m < m_lim) {
            const int4 v = *reinterpret_cast<const int4*>(
                lowrank + static_cast<size_t>(m_base + m) * 256 + lane * 8);
            *reinterpret_cast<int4*>(&low_r[m][0]) = v;
        }
    }

    float mixed[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) mixed[m] = 0.0f;

    const int grp = lane >> 4;  // 0 for lanes 0..15, 1 for lanes 16..31
    const size_t w_h_base = static_cast<size_t>(h) * 1024;
    const size_t s_h_base = static_cast<size_t>(h) * 8;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int2 wp = *reinterpret_cast<const int2*>(
            w_q + w_h_base + s * 256 + lane * 8);
        const float scale = w_s[s_h_base + s * 2 + grp];

        float w0, w1, w2, w3, w4, w5, w6, w7;
        unpack_i8x4(wp.x, scale, w0, w1, w2, w3);
        unpack_i8x4(wp.y, scale, w4, w5, w6, w7);

        float acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (!CHECK_M || m < m_lim) {
                float2 a01 = __bfloat1622float2(low_r[m][0]);
                float2 a23 = __bfloat1622float2(low_r[m][1]);
                float2 a45 = __bfloat1622float2(low_r[m][2]);
                float2 a67 = __bfloat1622float2(low_r[m][3]);
                float sum = a01.x * w0 + a01.y * w1 + a23.x * w2 + a23.y * w3
                          + a45.x * w4 + a45.y * w5 + a67.x * w6 + a67.y * w7;
                acc[m] = warp_reduce_sum(sum);
            }
        }

        if (lane == 0) {
            const size_t x_col = static_cast<size_t>(s) * H + h;
            const size_t x_stride = static_cast<size_t>(4) * H;
            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (!CHECK_M || m < m_lim) {
                    float g = 1.0f / (1.0f + __expf(-acc[m]));
                    float xv = __bfloat162float(
                        xn[static_cast<size_t>(m_base + m) * x_stride + x_col]);
                    mixed[m] += g * xv;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (!CHECK_M || m < m_lim) {
                out[static_cast<size_t>(m_base + m) * H + h] =
                    __float2bfloat16(mixed[m] * 0.25f);
            }
        }
    }
}

// Kernel 2: Fused W8A16 (INT8 g128) HC Down+Inject Proj + HC-SiLU
//   xn:        [M, K] bf16 (K = 4 * H = 8192, K % 512 == 0)
//   w_q:       [N, K] int8 (N = 260 or 256)
//   w_s:       [N, K/128] float32
//   lowrank:   [M, 256] bf16
//   injection: [M, 4] bf16 (nullable)
template <int M_TILE, bool CHECK_M>
__global__ void hc_down_silu_w8_small_m_kernel(
    const __nv_bfloat16* __restrict__ xn,
    const int8_t* __restrict__ w_q,
    const float* __restrict__ w_s,
    __nv_bfloat16* __restrict__ lowrank,
    __nv_bfloat16* __restrict__ injection,
    int M,
    int N,
    int K,
    int lowrank_dim) {
    constexpr int WARPS_PER_BLOCK = 4;
    const int n = blockIdx.x;
    if (n >= N) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_base = CHECK_M ? (blockIdx.y * M_TILE) : 0;
    const int m_lim = CHECK_M ? min(M_TILE, M - m_base) : M_TILE;

    const int num_groups = K >> 7;
    const int8_t* w_row = w_q + static_cast<size_t>(n) * K;
    const float* s_row = w_s + static_cast<size_t>(n) * num_groups;

    float acc[M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) acc[m] = 0.0f;

    for (int g = warp_id; g < num_groups; g += WARPS_PER_BLOCK) {
        const float scale = s_row[g];
        const int k_off = (g << 7) + (lane << 2);
        const int32_t wp = *reinterpret_cast<const int32_t*>(w_row + k_off);
        float w0, w1, w2, w3;
        unpack_i8x4(wp, scale, w0, w1, w2, w3);

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (!CHECK_M || m < m_lim) {
                const int2 xv = *reinterpret_cast<const int2*>(
                    xn + static_cast<size_t>(m_base + m) * K + k_off);
                nv_bfloat162 x01 = *reinterpret_cast<const nv_bfloat162*>(&xv.x);
                nv_bfloat162 x23 = *reinterpret_cast<const nv_bfloat162*>(&xv.y);
                float2 f01 = __bfloat1622float2(x01);
                float2 f23 = __bfloat1622float2(x23);
                acc[m] += w0 * f01.x + w1 * f01.y + w2 * f23.x + w3 * f23.y;
            }
        }
    }

    __shared__ float smem[WARPS_PER_BLOCK][M_TILE];
    #pragma unroll
    for (int m = 0; m < M_TILE; ++m) {
        if (!CHECK_M || m < m_lim) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[warp_id][m] = v;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            if (!CHECK_M || m < m_lim) {
                float total = smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m];
                if (n < lowrank_dim) {
                    float x = total * 0.25f;
                    float y = x / (1.0f + __expf(-x));
                    lowrank[static_cast<size_t>(m_base + m) * lowrank_dim + n] =
                        __float2bfloat16(y);
                } else if (injection != nullptr) {
                    injection[static_cast<size_t>(m_base + m) * 4 + (n - lowrank_dim)] =
                        __float2bfloat16(total);
                }
            }
        }
    }
}

PyObject* py_hc_up_gate_mix_w8(PyObject* /*self*/, PyObject* args) {
    unsigned long long low_p, xn_p, wq_p, ws_p, out_p, stream_p;
    int M, H;
    if (!PyArg_ParseTuple(args, "KKKKKiiK",
            &low_p, &xn_p, &wq_p, &ws_p, &out_p, &M, &H, &stream_p)) {
        return nullptr;
    }
    auto* low_ptr = reinterpret_cast<const __nv_bfloat16*>(low_p);
    auto* xn_ptr = reinterpret_cast<const __nv_bfloat16*>(xn_p);
    auto* wq_ptr = reinterpret_cast<const int8_t*>(wq_p);
    auto* ws_ptr = reinterpret_cast<const float*>(ws_p);
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out_p);
    auto stream = reinterpret_cast<cudaStream_t>(stream_p);

    dim3 block(128);
    int gx = (H + 3) / 4;
    if (M == 1) {
        hc_up_gate_mix_w8_small_m_kernel<1, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else if (M == 2) {
        hc_up_gate_mix_w8_small_m_kernel<2, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else if (M == 3) {
        hc_up_gate_mix_w8_small_m_kernel<3, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else if (M == 4) {
        hc_up_gate_mix_w8_small_m_kernel<4, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else if (M == 6) {
        hc_up_gate_mix_w8_small_m_kernel<6, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else if (M == 8) {
        hc_up_gate_mix_w8_small_m_kernel<8, false><<<dim3(gx, 1), block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    } else {
        dim3 grid(gx, (M + 7) / 8);
        hc_up_gate_mix_w8_small_m_kernel<8, true><<<grid, block, 0, stream>>>(
            low_ptr, xn_ptr, wq_ptr, ws_ptr, out_ptr, M, H);
    }
    Py_RETURN_NONE;
}

PyObject* py_hc_down_silu_w8(PyObject* /*self*/, PyObject* args) {
    unsigned long long xn_p, wq_p, ws_p, low_p, inj_p, stream_p;
    int M, N, K, lowrank_dim;
    if (!PyArg_ParseTuple(args, "KKKKKiiiiK",
            &xn_p, &wq_p, &ws_p, &low_p, &inj_p, &M, &N, &K, &lowrank_dim, &stream_p)) {
        return nullptr;
    }
    auto* xn_ptr = reinterpret_cast<const __nv_bfloat16*>(xn_p);
    auto* wq_ptr = reinterpret_cast<const int8_t*>(wq_p);
    auto* ws_ptr = reinterpret_cast<const float*>(ws_p);
    auto* low_ptr = reinterpret_cast<__nv_bfloat16*>(low_p);
    auto* inj_ptr = reinterpret_cast<__nv_bfloat16*>(inj_p);
    auto stream = reinterpret_cast<cudaStream_t>(stream_p);

    dim3 block(128);
    if (M == 1) {
        hc_down_silu_w8_small_m_kernel<1, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else if (M == 2) {
        hc_down_silu_w8_small_m_kernel<2, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else if (M == 3) {
        hc_down_silu_w8_small_m_kernel<3, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else if (M == 4) {
        hc_down_silu_w8_small_m_kernel<4, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else if (M == 6) {
        hc_down_silu_w8_small_m_kernel<6, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else if (M == 8) {
        hc_down_silu_w8_small_m_kernel<8, false><<<dim3(N, 1), block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    } else {
        dim3 grid(N, (M + 7) / 8);
        hc_down_silu_w8_small_m_kernel<8, true><<<grid, block, 0, stream>>>(
            xn_ptr, wq_ptr, ws_ptr, low_ptr, inj_ptr, M, N, K, lowrank_dim);
    }
    Py_RETURN_NONE;
}

PyMethodDef Methods[] = {
    {"hc_up_gate_mix_w8_cuda", py_hc_up_gate_mix_w8, METH_VARARGS, "Fused W8A16 HC up+sigmoid+gate_mix (sm86)"},
    {"hc_down_silu_w8_cuda", py_hc_down_silu_w8, METH_VARARGS, "Fused W8A16 HC down+inject+silu (sm86)"},
    {nullptr, nullptr, 0, nullptr},
};

struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "hc_w8_sm86_cuda",
    nullptr,
    -1,
    Methods,
};

}  // namespace

PyMODINIT_FUNC PyInit_hc_w8_sm86_cuda(void) {
    return PyModule_Create(&moduledef);
}
