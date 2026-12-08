#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Each warp computes 1 output row n for all M tokens (M <= MAX_M).
// W_q is [N, K] int8 (K % 128 == 0), W_s is [N, K/128] fp32.
// 32 lanes x 4 int8 = 128 bytes = 1 exact quantization group per iteration.
// W_q is loaded ONCE and reused across all M tokens in registers.
template <int MAX_M, bool EXACT_M>
__global__ void w8a16_gemv_g128_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const int8_t* __restrict__ Wq,           // [N, K]
    const float* __restrict__ Ws,            // [N, K / 128]
    const __nv_bfloat16* __restrict__ bias,  // [N] or nullptr
    __nv_bfloat16* __restrict__ Y,           // [M, N]
    int M,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int num_groups = K >> 7;  // K / 128
    const int32_t* wq_row = reinterpret_cast<const int32_t*>(Wq + (int64_t)n * K);
    const float* ws_row = Ws + (int64_t)n * num_groups;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int m_lim = EXACT_M ? MAX_M : M;

    for (int g = 0; g < num_groups; ++g) {
        // Coalesced 128B load across 32 lanes (4 int8 per lane)
        int32_t q4 = wq_row[g * 32 + lane];
        float sc = ws_row[g];

        float w0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFF)) * sc;
        float w1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFF)) * sc;
        float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFF)) * sc;
        float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFF)) * sc;

        int k_base = (g << 7) + (lane << 2);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            // Coalesced 8B load (4 bf16 = 2x bf162) from L1/L2
            uint2 xv = *reinterpret_cast<const uint2*>(X + (int64_t)m * K + k_base);
            __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&xv.x);
            __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&xv.y);
            float2 f01 = __bfloat1622float2(x01);
            float2 f23 = __bfloat1622float2(x23);

            acc[m] = fmaf(w0, f01.x, acc[m]);
            acc[m] = fmaf(w1, f01.y, acc[m]);
            acc[m] = fmaf(w2, f23.x, acc[m]);
            acc[m] = fmaf(w3, f23.y, acc[m]);
        }
    }

    float b = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (!EXACT_M && m >= m_lim) break;
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            Y[(int64_t)m * N + n] = __float2bfloat16(s + b);
        }
    }
}

// Fast vectorized INT8 group-128 -> BF16 dequantizer.
// Each thread converts 16 int8 values (int4 load) -> 16 bf16 values (2x uint4 store).
// Requires K % 128 == 0.
__global__ void dequant_int8_g128_bf16_kernel(
    const int8_t* __restrict__ Wq,     // [N, K]
    const float* __restrict__ Ws,      // [N, K / 128]
    __nv_bfloat16* __restrict__ Wout,  // [N, K]
    int64_t total_vec16,               // (N * K) / 16
    int K_vec16                        // K / 16 (multiple of 8)
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vec16) return;

    // Since K % 128 == 0, every 16-element vector sits cleanly inside one 128-element group!
    int64_t group_idx = idx >> 3;  // (N * K / 16) / 8 = global group index!
    float sc = Ws[group_idx];

    int4 q16 = reinterpret_cast<const int4*>(Wq)[idx];
    uint32_t words[4] = {
        (uint32_t)q16.x, (uint32_t)q16.y, (uint32_t)q16.z, (uint32_t)q16.w
    };

    __nv_bfloat162 out_pairs[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t q4 = words[i];
        float f0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFF)) * sc;
        float f1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFF)) * sc;
        float f2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFF)) * sc;
        float f3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFF)) * sc;
        out_pairs[2 * i]     = __floats2bfloat162_rn(f0, f1);
        out_pairs[2 * i + 1] = __floats2bfloat162_rn(f2, f3);
    }

    uint4* dst = reinterpret_cast<uint4*>(Wout) + idx * 2;
    dst[0] = *reinterpret_cast<const uint4*>(&out_pairs[0]);
    dst[1] = *reinterpret_cast<const uint4*>(&out_pairs[4]);
}

static PyObject* py_w8a16_gemv_g128(PyObject* self, PyObject* args) {
    unsigned long long x_ptr, wq_ptr, ws_ptr, bias_ptr, y_ptr, stream_ptr;
    int M, N, K;
    if (!PyArg_ParseTuple(args, "KKKKKiiiK",
                          &x_ptr, &wq_ptr, &ws_ptr, &bias_ptr, &y_ptr,
                          &M, &N, &K, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || M > 16 || (K & 127) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected 1 <= M <= 16 and K % 128 == 0");
        return nullptr;
    }

    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const int8_t* Wq = reinterpret_cast<const int8_t*>(wq_ptr);
    const float* Ws = reinterpret_cast<const float*>(ws_ptr);
    const __nv_bfloat16* bias = bias_ptr ? reinterpret_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
    __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(y_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int grid = (N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    if (M == 1) {
        w8a16_gemv_g128_kernel<1, true><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, 1, N, K);
    } else if (M == 2) {
        w8a16_gemv_g128_kernel<2, true><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, 2, N, K);
    } else if (M == 4) {
        w8a16_gemv_g128_kernel<4, true><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, 4, N, K);
    } else if (M == 8) {
        w8a16_gemv_g128_kernel<8, true><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, 8, N, K);
    } else if (M == 16) {
        w8a16_gemv_g128_kernel<16, true><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, 16, N, K);
    } else if (M < 4) {
        w8a16_gemv_g128_kernel<4, false><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, M, N, K);
    } else if (M < 8) {
        w8a16_gemv_g128_kernel<8, false><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, M, N, K);
    } else {
        w8a16_gemv_g128_kernel<16, false><<<grid, THREADS_PER_BLOCK, 0, stream>>>(X, Wq, Ws, bias, Y, M, N, K);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_dequant_int8_g128_bf16(PyObject* self, PyObject* args) {
    unsigned long long wq_ptr, ws_ptr, wout_ptr, stream_ptr;
    int N, K;
    if (!PyArg_ParseTuple(args, "KKKiiK",
                          &wq_ptr, &ws_ptr, &wout_ptr, &N, &K, &stream_ptr)) {
        return nullptr;
    }
    if ((K & 127) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected K % 128 == 0");
        return nullptr;
    }
    int64_t total_vec16 = ((int64_t)N * (int64_t)K) >> 4;
    int K_vec16 = K >> 4;
    int threads = 256;
    int blocks = (int)((total_vec16 + threads - 1) / threads);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    dequant_int8_g128_bf16_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int8_t*>(wq_ptr),
        reinterpret_cast<const float*>(ws_ptr),
        reinterpret_cast<__nv_bfloat16*>(wout_ptr),
        total_vec16,
        K_vec16
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"w8a16_gemv_g128", py_w8a16_gemv_g128, METH_VARARGS, "sm_86 W8A16 group-128 GEMV/small-M GEMM (M<=16)"},
    {"dequant_int8_g128_bf16", py_dequant_int8_g128_bf16, METH_VARARGS, "Fast vectorized INT8 g128 -> BF16 dequant"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "w8a16_sm86_cuda",
    "Custom sm_86 W8A16 group-128 linear kernels",
    -1,
    Methods
};

} // namespace

PyMODINIT_FUNC PyInit_w8a16_sm86_cuda(void) {
    return PyModule_Create(&moduledef);
}
