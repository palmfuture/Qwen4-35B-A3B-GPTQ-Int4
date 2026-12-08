#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

static constexpr int WARPS_PER_BLOCK = 8;
static constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * 32;
static constexpr int ROWS_PER_WARP = 8;
static constexpr int ROWS_PER_CTA = WARPS_PER_BLOCK * ROWS_PER_WARP;  // 64

struct ArgmaxConfState {
    float max_val;
    int32_t idx;
    float excl_se;
};

__device__ __forceinline__ ArgmaxConfState empty_state() {
    ArgmaxConfState st;
    st.max_val = -INFINITY;
    st.idx = 0;
    st.excl_se = 0.0f;
    return st;
}

__device__ __forceinline__ void update_state(
    ArgmaxConfState& st, float val, int32_t idx
) {
    if (val > st.max_val) {
        if (st.max_val > -1e30f) {
            st.excl_se = (st.excl_se + 1.0f) * __expf(st.max_val - val);
        } else {
            st.excl_se = 0.0f;
        }
        st.max_val = val;
        st.idx = idx;
    } else if (val > -1e30f) {
        st.excl_se += __expf(val - st.max_val);
    }
}

__device__ __forceinline__ ArgmaxConfState combine_state(
    ArgmaxConfState a, ArgmaxConfState b
) {
    if (b.max_val <= -1e30f) return a;
    if (a.max_val <= -1e30f) return b;
    if (a.max_val > b.max_val || (a.max_val == b.max_val && a.idx <= b.idx)) {
        float sc = __expf(b.max_val - a.max_val);
        a.excl_se += (b.excl_se + 1.0f) * sc;
        return a;
    } else {
        float sc = __expf(a.max_val - b.max_val);
        b.excl_se += (a.excl_se + 1.0f) * sc;
        return b;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ ArgmaxConfState warp_combine(ArgmaxConfState st) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ArgmaxConfState other;
        other.max_val = __shfl_down_sync(0xffffffffu, st.max_val, offset);
        other.idx     = __shfl_down_sync(0xffffffffu, st.idx, offset);
        other.excl_se = __shfl_down_sync(0xffffffffu, st.excl_se, offset);
        st = combine_state(st, other);
    }
    return st;
}

// ============================================================================
// Stage 1 (W8A16 g128): Fused lm_head GEMV + warp/block (argmax, max, excl_se)
// Zero logits written to VRAM. W_q is loaded ONCE per row and reused across M.
// ============================================================================
template <int MAX_M, bool EXACT_M>
__global__ void w8a16_lmhead_stage1_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const int8_t* __restrict__ Wq,           // [N, K]
    const float* __restrict__ Ws,            // [N, K / 128]
    const __nv_bfloat16* __restrict__ bias,  // [N] or nullptr
    float* __restrict__ part_max,            // [M, num_blocks]
    int32_t* __restrict__ part_idx,          // [M, num_blocks]
    float* __restrict__ part_se,             // [M, num_blocks]
    int M,
    int valid_n,
    int K,
    float scale,
    int num_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_lim = EXACT_M ? MAX_M : M;
    const int num_groups = K >> 7;
    const int base_n = blockIdx.x * ROWS_PER_CTA + warp_id * ROWS_PER_WARP;

    ArgmaxConfState st[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) st[m] = empty_state();

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int n = base_n + r;
        if (n >= valid_n) break;

        const int32_t* wq_row = reinterpret_cast<const int32_t*>(Wq + (int64_t)n * K);
        const float* ws_row = Ws + (int64_t)n * num_groups;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int g = 0; g < num_groups; ++g) {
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
                update_state(st[m], (s + b) * scale, n);
            }
        }
    }

    __shared__ float sm_max[WARPS_PER_BLOCK][MAX_M];
    __shared__ int32_t sm_idx[WARPS_PER_BLOCK][MAX_M];
    __shared__ float sm_se[WARPS_PER_BLOCK][MAX_M];

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            sm_max[warp_id][m] = st[m].max_val;
            sm_idx[warp_id][m] = st[m].idx;
            sm_se[warp_id][m] = st[m].excl_se;
        }
    }
    __syncthreads();

    if (threadIdx.x < m_lim) {
        const int m = threadIdx.x;
        ArgmaxConfState out = empty_state();
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            ArgmaxConfState ws;
            ws.max_val = sm_max[w][m];
            ws.idx = sm_idx[w][m];
            ws.excl_se = sm_se[w][m];
            out = combine_state(out, ws);
        }
        int64_t pos = (int64_t)m * num_blocks + blockIdx.x;
        part_max[pos] = out.max_val;
        part_idx[pos] = out.idx;
        part_se[pos] = out.excl_se;
    }
}

// ============================================================================
// Stage 1 (BF16): Fused BF16 lm_head GEMV + warp/block (argmax, max, excl_se)
// Requires K % 256 == 0 (8 bf16 = 16B vectorized load per lane).
// ============================================================================
template <int MAX_M, bool EXACT_M>
__global__ void bf16_lmhead_stage1_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, K]
    const __nv_bfloat16* __restrict__ W,     // [N, K]
    const __nv_bfloat16* __restrict__ bias,  // [N] or nullptr
    float* __restrict__ part_max,            // [M, num_blocks]
    int32_t* __restrict__ part_idx,          // [M, num_blocks]
    float* __restrict__ part_se,             // [M, num_blocks]
    int M,
    int valid_n,
    int K,
    float scale,
    int num_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_lim = EXACT_M ? MAX_M : M;
    const int num_chunks = K >> 8;  // K / 256
    const int base_n = blockIdx.x * ROWS_PER_CTA + warp_id * ROWS_PER_WARP;

    ArgmaxConfState st[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) st[m] = empty_state();

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int n = base_n + r;
        if (n >= valid_n) break;

        const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)n * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int c = 0; c < num_chunks; ++c) {
            uint4 wv = w_row[c * 32 + lane];
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 w45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 w67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));

            int k_vec = c * 32 + lane;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (!EXACT_M && m >= m_lim) break;
                const uint4* x_row = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xv = x_row[k_vec];
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));

                acc[m] = fmaf(w01.x, x01.x, acc[m]);
                acc[m] = fmaf(w01.y, x01.y, acc[m]);
                acc[m] = fmaf(w23.x, x23.x, acc[m]);
                acc[m] = fmaf(w23.y, x23.y, acc[m]);
                acc[m] = fmaf(w45.x, x45.x, acc[m]);
                acc[m] = fmaf(w45.y, x45.y, acc[m]);
                acc[m] = fmaf(w67.x, x67.x, acc[m]);
                acc[m] = fmaf(w67.y, x67.y, acc[m]);
            }
        }

        float b = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                update_state(st[m], (s + b) * scale, n);
            }
        }
    }

    __shared__ float sm_max[WARPS_PER_BLOCK][MAX_M];
    __shared__ int32_t sm_idx[WARPS_PER_BLOCK][MAX_M];
    __shared__ float sm_se[WARPS_PER_BLOCK][MAX_M];

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            sm_max[warp_id][m] = st[m].max_val;
            sm_idx[warp_id][m] = st[m].idx;
            sm_se[warp_id][m] = st[m].excl_se;
        }
    }
    __syncthreads();

    if (threadIdx.x < m_lim) {
        const int m = threadIdx.x;
        ArgmaxConfState out = empty_state();
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            ArgmaxConfState ws;
            ws.max_val = sm_max[w][m];
            ws.idx = sm_idx[w][m];
            ws.excl_se = sm_se[w][m];
            out = combine_state(out, ws);
        }
        int64_t pos = (int64_t)m * num_blocks + blockIdx.x;
        part_max[pos] = out.max_val;
        part_idx[pos] = out.idx;
        part_se[pos] = out.excl_se;
    }
}

// ============================================================================
// Stage 2: Final reduction across num_blocks partials per token -> [M, 3] fp32
// ============================================================================
__global__ void lmhead_stage2_reduce_kernel(
    const float* __restrict__ part_max,     // [M, num_blocks]
    const int32_t* __restrict__ part_idx,   // [M, num_blocks]
    const float* __restrict__ part_se,      // [M, num_blocks]
    float* __restrict__ out_stats,          // [M, 3] fp32: [max_val, (float)global_idx, excl_se]
    int num_blocks,
    int vocab_start
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = (int64_t)m * num_blocks;

    ArgmaxConfState st = empty_state();
    for (int b = tid; b < num_blocks; b += 256) {
        ArgmaxConfState cur;
        cur.max_val = part_max[row_off + b];
        cur.idx = part_idx[row_off + b];
        cur.excl_se = part_se[row_off + b];
        st = combine_state(st, cur);
    }

    st = warp_combine(st);

    __shared__ float sm_max[8];
    __shared__ int32_t sm_idx[8];
    __shared__ float sm_se[8];
    if (lane == 0) {
        sm_max[warp_id] = st.max_val;
        sm_idx[warp_id] = st.idx;
        sm_se[warp_id] = st.excl_se;
    }
    __syncthreads();

    if (tid == 0) {
        ArgmaxConfState out = empty_state();
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ArgmaxConfState ws;
            ws.max_val = sm_max[w];
            ws.idx = sm_idx[w];
            ws.excl_se = sm_se[w];
            out = combine_state(out, ws);
        }
        out_stats[m * 3 + 0] = out.max_val;
        out_stats[m * 3 + 1] = static_cast<float>(out.idx + vocab_start);
        out_stats[m * 3 + 2] = out.excl_se;
    }
}

// ============================================================================
// Stage 3: Reduce gathered [M, tp_size, 3] fp32 -> top_tokens [M] int64 & conf [M] fp32
// ============================================================================
__global__ void tp_reduce_argmax_conf_kernel(
    const float* __restrict__ gathered,  // [M, tp_size * 3]
    int64_t* __restrict__ top_tokens,    // [M]
    float* __restrict__ conf_probs,      // [M]
    int M,
    int tp_size
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;

    const float* row = gathered + (int64_t)m * (tp_size * 3);
    ArgmaxConfState out = empty_state();
    for (int r = 0; r < tp_size; ++r) {
        ArgmaxConfState cur;
        cur.max_val = row[r * 3 + 0];
        cur.idx = static_cast<int32_t>(llroundf(row[r * 3 + 1]));
        cur.excl_se = row[r * 3 + 2];
        out = combine_state(out, cur);
    }
    top_tokens[m] = static_cast<int64_t>(out.idx);
    conf_probs[m] = 1.0f / (1.0f + out.excl_se);
}

// ============================================================================
// Python C-API bindings
// ============================================================================
static PyObject* py_w8a16_lmhead_argmax_conf(PyObject* self, PyObject* args) {
    unsigned long long x_ptr, wq_ptr, ws_ptr, bias_ptr;
    unsigned long long pmax_ptr, pidx_ptr, pse_ptr, out_ptr, stream_ptr;
    int M, valid_n, K, vocab_start;
    float scale;
    if (!PyArg_ParseTuple(
            args, "KKKKKKKKiiiifK",
            &x_ptr, &wq_ptr, &ws_ptr, &bias_ptr,
            &pmax_ptr, &pidx_ptr, &pse_ptr, &out_ptr,
            &M, &valid_n, &K, &vocab_start, &scale, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || M > 16 || valid_n <= 0 || (K & 127) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected 1 <= M <= 16, valid_n > 0, K % 128 == 0");
        return nullptr;
    }

    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const int8_t* Wq = reinterpret_cast<const int8_t*>(wq_ptr);
    const float* Ws = reinterpret_cast<const float*>(ws_ptr);
    const __nv_bfloat16* bias = bias_ptr ? reinterpret_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
    float* pmax = reinterpret_cast<float*>(pmax_ptr);
    int32_t* pidx = reinterpret_cast<int32_t*>(pidx_ptr);
    float* pse = reinterpret_cast<float*>(pse_ptr);
    float* out_stats = reinterpret_cast<float*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int num_blocks = (valid_n + ROWS_PER_CTA - 1) / ROWS_PER_CTA;

    if (M == 1) {
        w8a16_lmhead_stage1_kernel<1, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, 1, valid_n, K, scale, num_blocks);
    } else if (M == 2) {
        w8a16_lmhead_stage1_kernel<2, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, 2, valid_n, K, scale, num_blocks);
    } else if (M == 4) {
        w8a16_lmhead_stage1_kernel<4, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, 4, valid_n, K, scale, num_blocks);
    } else if (M == 8) {
        w8a16_lmhead_stage1_kernel<8, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, 8, valid_n, K, scale, num_blocks);
    } else if (M == 16) {
        w8a16_lmhead_stage1_kernel<16, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, 16, valid_n, K, scale, num_blocks);
    } else if (M < 4) {
        w8a16_lmhead_stage1_kernel<4, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    } else if (M < 8) {
        w8a16_lmhead_stage1_kernel<8, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    } else {
        w8a16_lmhead_stage1_kernel<16, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    }

    lmhead_stage2_reduce_kernel<<<M, 256, 0, stream>>>(
        pmax, pidx, pse, out_stats, num_blocks, vocab_start);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_bf16_lmhead_argmax_conf(PyObject* self, PyObject* args) {
    unsigned long long x_ptr, w_ptr, bias_ptr;
    unsigned long long pmax_ptr, pidx_ptr, pse_ptr, out_ptr, stream_ptr;
    int M, valid_n, K, vocab_start;
    float scale;
    if (!PyArg_ParseTuple(
            args, "KKKKKKKiiiifK",
            &x_ptr, &w_ptr, &bias_ptr,
            &pmax_ptr, &pidx_ptr, &pse_ptr, &out_ptr,
            &M, &valid_n, &K, &vocab_start, &scale, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || M > 16 || valid_n <= 0 || (K & 255) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected 1 <= M <= 16, valid_n > 0, K % 256 == 0");
        return nullptr;
    }

    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    const __nv_bfloat16* bias = bias_ptr ? reinterpret_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
    float* pmax = reinterpret_cast<float*>(pmax_ptr);
    int32_t* pidx = reinterpret_cast<int32_t*>(pidx_ptr);
    float* pse = reinterpret_cast<float*>(pse_ptr);
    float* out_stats = reinterpret_cast<float*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int num_blocks = (valid_n + ROWS_PER_CTA - 1) / ROWS_PER_CTA;

    if (M == 1) {
        bf16_lmhead_stage1_kernel<1, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, 1, valid_n, K, scale, num_blocks);
    } else if (M == 2) {
        bf16_lmhead_stage1_kernel<2, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, 2, valid_n, K, scale, num_blocks);
    } else if (M == 4) {
        bf16_lmhead_stage1_kernel<4, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, 4, valid_n, K, scale, num_blocks);
    } else if (M == 8) {
        bf16_lmhead_stage1_kernel<8, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, 8, valid_n, K, scale, num_blocks);
    } else if (M == 16) {
        bf16_lmhead_stage1_kernel<16, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, 16, valid_n, K, scale, num_blocks);
    } else if (M < 4) {
        bf16_lmhead_stage1_kernel<4, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    } else if (M < 8) {
        bf16_lmhead_stage1_kernel<8, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    } else {
        bf16_lmhead_stage1_kernel<16, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, pse, M, valid_n, K, scale, num_blocks);
    }

    lmhead_stage2_reduce_kernel<<<M, 256, 0, stream>>>(
        pmax, pidx, pse, out_stats, num_blocks, vocab_start);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_tp_reduce_argmax_conf(PyObject* self, PyObject* args) {
    unsigned long long gathered_ptr, tokens_ptr, conf_ptr, stream_ptr;
    int M, tp_size;
    if (!PyArg_ParseTuple(
            args, "KKKiiK",
            &gathered_ptr, &tokens_ptr, &conf_ptr, &M, &tp_size, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || tp_size <= 0) {
        PyErr_SetString(PyExc_ValueError, "Expected M > 0 and tp_size > 0");
        return nullptr;
    }
    int threads = 32;
    int blocks = (M + threads - 1) / threads;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    tp_reduce_argmax_conf_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_ptr),
        reinterpret_cast<int64_t*>(tokens_ptr),
        reinterpret_cast<float*>(conf_ptr),
        M,
        tp_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}


// ============================================================================
// v2 Ultra-lean ArgmaxOnly kernels (ZERO __expf, [M, 2] fp32 = max_val, idx)
// Cuts TP=4 all_gather to 8 bytes/token (62,080x vs [M, 248320] BF16)
// ============================================================================
struct ArgmaxOnlyState {
    float max_val;
    int32_t idx;
};

__device__ __forceinline__ ArgmaxOnlyState empty_am() {
    ArgmaxOnlyState st;
    st.max_val = -INFINITY;
    st.idx = 0;
    return st;
}

__device__ __forceinline__ void update_am(ArgmaxOnlyState& st, float val, int32_t idx) {
    if (val > st.max_val) {
        st.max_val = val;
        st.idx = idx;
    }
}

__device__ __forceinline__ ArgmaxOnlyState combine_am(ArgmaxOnlyState a, ArgmaxOnlyState b) {
    if (b.max_val > a.max_val || (b.max_val == a.max_val && b.idx < a.idx)) {
        return b;
    }
    return a;
}

__device__ __forceinline__ ArgmaxOnlyState warp_combine_am(ArgmaxOnlyState st) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ArgmaxOnlyState other;
        other.max_val = __shfl_down_sync(0xffffffffu, st.max_val, offset);
        other.idx     = __shfl_down_sync(0xffffffffu, st.idx, offset);
        st = combine_am(st, other);
    }
    return st;
}

template <int MAX_M, bool EXACT_M>
__global__ void w8a16_lmhead_am_stage1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const int8_t* __restrict__ Wq,
    const float* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ part_max,
    int32_t* __restrict__ part_idx,
    int M,
    int valid_n,
    int K,
    float scale,
    int num_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_lim = EXACT_M ? MAX_M : M;
    const int num_groups = K >> 7;
    const int base_n = blockIdx.x * ROWS_PER_CTA + warp_id * ROWS_PER_WARP;

    ArgmaxOnlyState st[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) st[m] = empty_am();

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int n = base_n + r;
        if (n >= valid_n) break;

        const int32_t* wq_row = reinterpret_cast<const int32_t*>(Wq + (int64_t)n * K);
        const float* ws_row = Ws + (int64_t)n * num_groups;

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int g = 0; g < num_groups; ++g) {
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
                uint2 xv = *reinterpret_cast<const uint2*>(X + (int64_t)m * K + k_base);
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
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
                update_am(st[m], (s + b) * scale, n);
            }
        }
    }

    __shared__ float sm_max[WARPS_PER_BLOCK][MAX_M];
    __shared__ int32_t sm_idx[WARPS_PER_BLOCK][MAX_M];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            sm_max[warp_id][m] = st[m].max_val;
            sm_idx[warp_id][m] = st[m].idx;
        }
    }
    __syncthreads();

    if (threadIdx.x < m_lim) {
        const int m = threadIdx.x;
        ArgmaxOnlyState out = empty_am();
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            ArgmaxOnlyState ws;
            ws.max_val = sm_max[w][m];
            ws.idx = sm_idx[w][m];
            out = combine_am(out, ws);
        }
        int64_t pos = (int64_t)m * num_blocks + blockIdx.x;
        part_max[pos] = out.max_val;
        part_idx[pos] = out.idx;
    }
}

template <int MAX_M, bool EXACT_M>
__global__ void bf16_lmhead_am_stage1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    float* __restrict__ part_max,
    int32_t* __restrict__ part_idx,
    int M,
    int valid_n,
    int K,
    float scale,
    int num_blocks
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m_lim = EXACT_M ? MAX_M : M;
    const int num_chunks = K >> 8;
    const int base_n = blockIdx.x * ROWS_PER_CTA + warp_id * ROWS_PER_WARP;

    ArgmaxOnlyState st[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) st[m] = empty_am();

    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int n = base_n + r;
        if (n >= valid_n) break;
        const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)n * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int c = 0; c < num_chunks; ++c) {
            uint4 wv = w_row[c * 32 + lane];
            float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            float2 w45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            float2 w67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            int k_vec = c * 32 + lane;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (!EXACT_M && m >= m_lim) break;
                const uint4* x_row = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xv = x_row[k_vec];
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(w01.x, x01.x, acc[m]);
                acc[m] = fmaf(w01.y, x01.y, acc[m]);
                acc[m] = fmaf(w23.x, x23.x, acc[m]);
                acc[m] = fmaf(w23.y, x23.y, acc[m]);
                acc[m] = fmaf(w45.x, x45.x, acc[m]);
                acc[m] = fmaf(w45.y, x45.y, acc[m]);
                acc[m] = fmaf(w67.x, x67.x, acc[m]);
                acc[m] = fmaf(w67.y, x67.y, acc[m]);
            }
        }

        float b = (bias != nullptr) ? __bfloat162float(bias[n]) : 0.0f;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            float s = warp_sum(acc[m]);
            if (lane == 0) {
                update_am(st[m], (s + b) * scale, n);
            }
        }
    }

    __shared__ float sm_max[WARPS_PER_BLOCK][MAX_M];
    __shared__ int32_t sm_idx[WARPS_PER_BLOCK][MAX_M];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (!EXACT_M && m >= m_lim) break;
            sm_max[warp_id][m] = st[m].max_val;
            sm_idx[warp_id][m] = st[m].idx;
        }
    }
    __syncthreads();

    if (threadIdx.x < m_lim) {
        const int m = threadIdx.x;
        ArgmaxOnlyState out = empty_am();
        #pragma unroll
        for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
            ArgmaxOnlyState ws;
            ws.max_val = sm_max[w][m];
            ws.idx = sm_idx[w][m];
            out = combine_am(out, ws);
        }
        int64_t pos = (int64_t)m * num_blocks + blockIdx.x;
        part_max[pos] = out.max_val;
        part_idx[pos] = out.idx;
    }
}

__global__ void lmhead_am_stage2_reduce_kernel(
    const float* __restrict__ part_max,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ out_pair,  // [M, 2] fp32: [max_val, (float)global_idx]
    int num_blocks,
    int vocab_start
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row_off = (int64_t)m * num_blocks;

    ArgmaxOnlyState st = empty_am();
    for (int b = tid; b < num_blocks; b += 256) {
        ArgmaxOnlyState cur;
        cur.max_val = part_max[row_off + b];
        cur.idx = part_idx[row_off + b];
        st = combine_am(st, cur);
    }
    st = warp_combine_am(st);

    __shared__ float sm_max[8];
    __shared__ int32_t sm_idx[8];
    if (lane == 0) {
        sm_max[warp_id] = st.max_val;
        sm_idx[warp_id] = st.idx;
    }
    __syncthreads();

    if (tid == 0) {
        ArgmaxOnlyState out = empty_am();
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ArgmaxOnlyState ws;
            ws.max_val = sm_max[w];
            ws.idx = sm_idx[w];
            out = combine_am(out, ws);
        }
        out_pair[m * 2 + 0] = out.max_val;
        out_pair[m * 2 + 1] = static_cast<float>(out.idx + vocab_start);
    }
}

__global__ void tp_reduce_argmax_only_kernel(
    const float* __restrict__ gathered,  // [M, tp_size * 2]
    int64_t* __restrict__ top_tokens,    // [M]
    int M,
    int tp_size
) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const float* row = gathered + (int64_t)m * (tp_size * 2);
    ArgmaxOnlyState out = empty_am();
    for (int r = 0; r < tp_size; ++r) {
        ArgmaxOnlyState cur;
        cur.max_val = row[r * 2 + 0];
        cur.idx = static_cast<int32_t>(llroundf(row[r * 2 + 1]));
        out = combine_am(out, cur);
    }
    top_tokens[m] = static_cast<int64_t>(out.idx);
}

static PyObject* py_w8a16_lmhead_argmax_only(PyObject* self, PyObject* args) {
    unsigned long long x_ptr, wq_ptr, ws_ptr, bias_ptr;
    unsigned long long pmax_ptr, pidx_ptr, out_ptr, stream_ptr;
    int M, valid_n, K, vocab_start;
    float scale;
    if (!PyArg_ParseTuple(
            args, "KKKKKKKiiiifK",
            &x_ptr, &wq_ptr, &ws_ptr, &bias_ptr,
            &pmax_ptr, &pidx_ptr, &out_ptr,
            &M, &valid_n, &K, &vocab_start, &scale, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || M > 8 || valid_n <= 0 || (K & 127) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected 1 <= M <= 8, valid_n > 0, K % 128 == 0");
        return nullptr;
    }
    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const int8_t* Wq = reinterpret_cast<const int8_t*>(wq_ptr);
    const float* Ws = reinterpret_cast<const float*>(ws_ptr);
    const __nv_bfloat16* bias = bias_ptr ? reinterpret_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
    float* pmax = reinterpret_cast<float*>(pmax_ptr);
    int32_t* pidx = reinterpret_cast<int32_t*>(pidx_ptr);
    float* out_pair = reinterpret_cast<float*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int num_blocks = (valid_n + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    if (M == 1) {
        w8a16_lmhead_am_stage1_kernel<1, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, 1, valid_n, K, scale, num_blocks);
    } else if (M == 2) {
        w8a16_lmhead_am_stage1_kernel<2, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, 2, valid_n, K, scale, num_blocks);
    } else if (M == 4) {
        w8a16_lmhead_am_stage1_kernel<4, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, 4, valid_n, K, scale, num_blocks);
    } else if (M == 3) {
        w8a16_lmhead_am_stage1_kernel<4, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, 3, valid_n, K, scale, num_blocks);
    } else if (M == 8) {
        w8a16_lmhead_am_stage1_kernel<8, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, 8, valid_n, K, scale, num_blocks);
    } else {
        w8a16_lmhead_am_stage1_kernel<8, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, Wq, Ws, bias, pmax, pidx, M, valid_n, K, scale, num_blocks);
    }
    lmhead_am_stage2_reduce_kernel<<<M, 256, 0, stream>>>(
        pmax, pidx, out_pair, num_blocks, vocab_start);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_bf16_lmhead_argmax_only(PyObject* self, PyObject* args) {
    unsigned long long x_ptr, w_ptr, bias_ptr;
    unsigned long long pmax_ptr, pidx_ptr, out_ptr, stream_ptr;
    int M, valid_n, K, vocab_start;
    float scale;
    if (!PyArg_ParseTuple(
            args, "KKKKKKiiiifK",
            &x_ptr, &w_ptr, &bias_ptr,
            &pmax_ptr, &pidx_ptr, &out_ptr,
            &M, &valid_n, &K, &vocab_start, &scale, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || M > 8 || valid_n <= 0 || (K & 255) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected 1 <= M <= 8, valid_n > 0, K % 256 == 0");
        return nullptr;
    }
    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const __nv_bfloat16* W = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    const __nv_bfloat16* bias = bias_ptr ? reinterpret_cast<const __nv_bfloat16*>(bias_ptr) : nullptr;
    float* pmax = reinterpret_cast<float*>(pmax_ptr);
    int32_t* pidx = reinterpret_cast<int32_t*>(pidx_ptr);
    float* out_pair = reinterpret_cast<float*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    int num_blocks = (valid_n + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
    if (M == 1) {
        bf16_lmhead_am_stage1_kernel<1, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, 1, valid_n, K, scale, num_blocks);
    } else if (M == 2) {
        bf16_lmhead_am_stage1_kernel<2, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, 2, valid_n, K, scale, num_blocks);
    } else if (M == 4) {
        bf16_lmhead_am_stage1_kernel<4, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, 4, valid_n, K, scale, num_blocks);
    } else if (M == 3) {
        bf16_lmhead_am_stage1_kernel<4, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, 3, valid_n, K, scale, num_blocks);
    } else if (M == 8) {
        bf16_lmhead_am_stage1_kernel<8, true><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, 8, valid_n, K, scale, num_blocks);
    } else {
        bf16_lmhead_am_stage1_kernel<8, false><<<num_blocks, THREADS_PER_BLOCK, 0, stream>>>(
            X, W, bias, pmax, pidx, M, valid_n, K, scale, num_blocks);
    }
    lmhead_am_stage2_reduce_kernel<<<M, 256, 0, stream>>>(
        pmax, pidx, out_pair, num_blocks, vocab_start);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyObject* py_tp_reduce_argmax_only(PyObject* self, PyObject* args) {
    unsigned long long gathered_ptr, tokens_ptr, stream_ptr;
    int M, tp_size;
    if (!PyArg_ParseTuple(
            args, "KKiiK",
            &gathered_ptr, &tokens_ptr, &M, &tp_size, &stream_ptr)) {
        return nullptr;
    }
    if (M <= 0 || tp_size <= 0) {
        PyErr_SetString(PyExc_ValueError, "Expected M > 0 and tp_size > 0");
        return nullptr;
    }
    int threads = 32;
    int blocks = (M + threads - 1) / threads;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    tp_reduce_argmax_only_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(gathered_ptr),
        reinterpret_cast<int64_t*>(tokens_ptr),
        M,
        tp_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        PyErr_Format(PyExc_RuntimeError, "CUDA launch error: %s", cudaGetErrorString(err));
        return nullptr;
    }
    Py_RETURN_NONE;
}

static PyMethodDef Methods[] = {
    {"w8a16_lmhead_argmax_conf", py_w8a16_lmhead_argmax_conf, METH_VARARGS,
     "sm_86 fused W8A16 g128 lm_head + local argmax + excl_sumexp (M<=16)"},
    {"bf16_lmhead_argmax_conf", py_bf16_lmhead_argmax_conf, METH_VARARGS,
     "sm_86 fused BF16 lm_head + local argmax + excl_sumexp (M<=16)"},
    {"tp_reduce_argmax_conf", py_tp_reduce_argmax_conf, METH_VARARGS,
     "Reduce gathered [M, tp_size, 3] stats to (top_tokens, conf_probs)"},
    {"w8a16_lmhead_argmax_only", py_w8a16_lmhead_argmax_only, METH_VARARGS,
     "sm_86 fused W8A16 g128 lm_head + local argmax only (zero expf, M<=8)"},
    {"bf16_lmhead_argmax_only", py_bf16_lmhead_argmax_only, METH_VARARGS,
     "sm_86 fused BF16 lm_head + local argmax only (zero expf, M<=8)"},
    {"tp_reduce_argmax_only", py_tp_reduce_argmax_only, METH_VARARGS,
     "Reduce gathered [M, tp_size, 2] pairs to top_tokens [M] int64"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    "mtp_sm86_cuda",
    "Custom sm_86 fused MTP lm_head + local argmax + confidence kernels",
    -1,
    Methods
};

} // namespace

PyMODINIT_FUNC PyInit_mtp_sm86_cuda(void) {
    return PyModule_Create(&moduledef);
}
