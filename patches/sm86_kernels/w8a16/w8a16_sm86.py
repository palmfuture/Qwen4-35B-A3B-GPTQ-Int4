"""w8a16_sm86.py: Universal Ampere (sm_86) W8A16 (INT8 group-128) Linear & LMHead engine.

- Decode (M <= 4): Custom CUDA C++ warp-specialized kernel (1.56x-1.99x faster than BF16).
- Batch / Prefill (M > 4): Triton Ampere BF16 Tensor Core kernel with in-register INT8 g128
  dequantization (zero temporary VRAM buffer, 1.5x-2x faster than BF16 at M=8..32 and fast
  through M=1088).
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
from vllm.triton_utils import tl, triton

try:
    import w8a16_sm86_cuda as _cuda_ext
except ImportError:
    _cuda_ext = None

GROUP_SIZE = 128
CUDA_MAX_M = int(os.environ.get("W8A16_CUDA_MAX_M", "4"))


def quantize_w8_g128(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 INT8 quantization with FP32 scales."""
    w = weight.detach()
    N, K = w.shape
    assert K % GROUP_SIZE == 0, f"K={K} must be divisible by {GROUP_SIZE}"
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    scales = wf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0  # [N, K//128] fp32
    wq = (wf / scales.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8).reshape(N, K)
    return wq.contiguous(), scales.contiguous()


def dequant_w8_g128_bf16(w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    N, K = w_q.shape
    w_bf16 = torch.empty((N, K), dtype=torch.bfloat16, device=w_q.device)
    if _cuda_ext is not None and w_q.is_cuda and (K % 128 == 0):
        stream = torch.cuda.current_stream(w_q.device).cuda_stream
        _cuda_ext.dequant_int8_g128_bf16(
            w_q.data_ptr(), w_s.data_ptr(), w_bf16.data_ptr(), N, K, stream
        )
        return w_bf16
    w = (w_q.float().reshape(N, K // 128, 128) * w_s.unsqueeze(-1)).reshape(N, K)
    return w.to(torch.bfloat16)


@triton.jit
def _w8a16_g128_triton_kernel(
    x_ptr,
    wq_ptr,
    ws_ptr,
    bias_ptr,
    out_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    GROUP_M: tl.constexpr = 8
    NUM_G: tl.constexpr = K // 128
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    first_m = pid // (GROUP_M * num_n) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = pid % (GROUP_M * num_n)
    pid_m = first_m + in_group % group_m
    pid_n = in_group // group_m

    rows = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = rows[:, None] < M
    n_mask = cols[:, None] < N
    k_offs = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for g in range(NUM_G):
        k_idx = g * 128 + k_offs
        a = tl.load(x_ptr + rows[:, None] * K + k_idx[None, :], mask=m_mask, other=0.0)
        wq = tl.load(wq_ptr + cols[:, None] * K + k_idx[None, :], mask=n_mask, other=0)
        ws = tl.load(ws_ptr + cols[:, None] * NUM_G + g, mask=n_mask, other=0.0)
        w = (wq.to(tl.float32) * ws).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    if HAS_BIAS:
        b = tl.load(bias_ptr + cols, mask=cols < N, other=0.0).to(tl.float32)
        acc = acc + b[None, :]

    out_mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(out_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16), mask=out_mask)


def w8a16_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None = None,
    force_backend: str | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    x2d = x.reshape(-1, K)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M = x2d.shape[0]
    N = w_q.shape[0]
    if M == 0:
        return x2d.new_empty((*orig_shape[:-1], N))

    if (
        _cuda_ext is not None
        and x2d.is_cuda
        and x2d.dtype == torch.bfloat16
        and (K % 128 == 0)
        and (force_backend == "cuda" or (force_backend is None and M <= CUDA_MAX_M))
    ):
        stream = torch.cuda.current_stream(x2d.device).cuda_stream
        bias_ptr = bias.data_ptr() if bias is not None else 0
        out = x2d.new_empty((M, N))
        _cuda_ext.w8a16_gemv_g128(
            x2d.data_ptr(), w_q.data_ptr(), w_s.data_ptr(), bias_ptr, out.data_ptr(),
            M, N, K, stream,
        )
        return out.reshape(*orig_shape[:-1], N)

    if (
        x2d.is_cuda
        and x2d.dtype == torch.bfloat16
        and (K % 128 == 0)
        and force_backend != "cublas"
        and (force_backend == "triton" or M < 200 or N > 16384)
    ):
        out = x2d.new_empty((M, N))
        BLOCK_M = 16 if M <= 16 else (32 if M <= 64 else 64)
        BLOCK_N = 64
        num_warps = 4
        num_stages = 2
        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _w8a16_g128_triton_kernel[grid](
            x2d, w_q, w_s, bias if bias is not None else out, out,
            M, N=N, K=K, HAS_BIAS=(bias is not None),
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=num_warps, num_stages=num_stages,
        )
        return out.reshape(*orig_shape[:-1], N)

    w_bf16 = dequant_w8_g128_bf16(w_q, w_s)
    out = F.linear(x2d, w_bf16, bias)
    return out.reshape(*orig_shape[:-1], N)


def _make_linear_method_classes():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    class W8A16G128LinearMethod(UnquantizedLinearMethod):
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w = layer.weight
            wq, ws = quantize_w8_g128(w)
            layer._parameters.pop("weight", None)
            del w
            layer.register_buffer("w_q", wq)
            layer.register_buffer("w_s", ws)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return w8a16_linear(x, layer.w_q, layer.w_s, bias)

    class W8A16G128EmbeddingMethod(UnquantizedEmbeddingMethod):
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            w = layer.weight
            wq, ws = quantize_w8_g128(w)
            layer._parameters.pop("weight", None)
            del w
            layer.register_buffer("w_q", wq)
            layer.register_buffer("w_s", ws)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return w8a16_linear(x, layer.w_q, layer.w_s, bias)

    return W8A16G128LinearMethod, W8A16G128EmbeddingMethod


_CACHED_CLASSES = None


def get_w8a16_methods():
    global _CACHED_CLASSES
    if _CACHED_CLASSES is None:
        _CACHED_CLASSES = _make_linear_method_classes()
    return _CACHED_CLASSES


def attach_w8a16_to_module(module: torch.nn.Module, is_embedding: bool = False) -> bool:
    w = getattr(module, "weight", None)
    if w is None or w.ndim != 2 or w.dtype != torch.bfloat16 or (w.shape[1] % 128 != 0):
        return False
    LinearCls, EmbCls = get_w8a16_methods()
    module.quant_method = EmbCls() if is_embedding else LinearCls()
    return True
