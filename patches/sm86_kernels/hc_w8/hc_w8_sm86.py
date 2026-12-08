"""hc_w8_sm86.py: Custom Ampere (sm_86) W8A16 (INT8 group-128) fused HyperConnection kernels.

Combines:
  - Hand-written CUDA C++ warp-specialized kernels (hc_w8_sm86_cuda.so) for decode / small-M
    (128B/256B coalesced loads, zero split-K, zero intermediate gate tensor).
  - Triton Tensor Core kernels for prefill / large-M (BF16 mma.sync with on-the-fly INT8 g128
    dequantization, fused hc_silu and fused sigmoid+4-stream gate_mix).

Frees ~0.32 GiB/GPU of real VRAM (+~83K NVFP4 KV cache tokens on 4x RTX 3060) and cuts
HyperConnection weight bandwidth in half with ~1.03% relative weight L2 error (2.5x lower
than FP8 E4M3).
"""
from __future__ import annotations

import os
import torch
from vllm.triton_utils import tl, triton

try:
    import hc_w8_sm86_cuda as _cuda_ext
except ImportError:
    _cuda_ext = None

GROUP_SIZE = 128
CUDA_MAX_M_UP = int(os.environ.get("HC_W8_CUDA_MAX_M_UP", "8"))
DOWN_CUBLAS_MIN_M = int(os.environ.get("HC_W8_DOWN_CUBLAS_MIN_M", "200"))
CUDA_MAX_M_DOWN = int(os.environ.get("HC_W8_CUDA_MAX_M_DOWN", "16"))


def quantize_hc_weight_g128(
    weight: torch.Tensor,
    permute_up_hc: int | None = None,
    trim_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 INT8 quantization with FP32 scales.

    If permute_up_hc is set (e.g. 4 for input_mix_weight_up [4*H, rank]), permutes
    rows from [HC, H, rank] -> [H, HC, rank] contiguous so each output feature's
    4 streams sit in one contiguous 1024-byte block.
    """
    w = weight.detach()
    if trim_rows is not None and w.shape[0] > trim_rows:
        w = w[:trim_rows]
    N, K = w.shape
    assert K % GROUP_SIZE == 0, f"K={K} must be divisible by {GROUP_SIZE}"
    wf = w.float().reshape(N, K // GROUP_SIZE, GROUP_SIZE)
    scales = wf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0  # [N, K//128] fp32
    wq = (wf / scales.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8).reshape(N, K)
    if permute_up_hc is not None:
        assert N % permute_up_hc == 0
        H = N // permute_up_hc
        wq = wq.reshape(permute_up_hc, H, K).permute(1, 0, 2).contiguous()
        scales = scales.reshape(permute_up_hc, H, K // GROUP_SIZE).permute(1, 0, 2).contiguous()
    else:
        wq = wq.contiguous()
        scales = scales.contiguous()
    return wq, scales


@triton.jit
def _hc_up_gate_mix_w8_triton_kernel(
    low_ptr,
    wq_ptr,
    ws_ptr,
    xn_ptr,
    out_ptr,
    M,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # w_q is [H*4, 256] contiguous (row = h*4 + s), w_s is [H*4, 2] fp32.
    # Each CTA computes BLOCK_M rows x BLOCK_H features (= BLOCK_H*4 gate columns).
    GROUP_M: tl.constexpr = 8
    BLOCK_N: tl.constexpr = BLOCK_H * 4
    tile = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_h: tl.constexpr = H // BLOCK_H
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    m_mask = rows[:, None] < M
    row_w = (tile_h * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    k = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for blk in tl.static_range(2):
        k_off = blk * 128 + k
        a = tl.load(low_ptr + rows[:, None] * 256 + k_off[None, :], mask=m_mask, other=0.0)
        wq = tl.load(wq_ptr + row_w[:, None] * 256 + k_off[None, :])
        ws = tl.load(ws_ptr + row_w[:, None] * 2 + blk)
        w = (wq.to(tl.float32) * ws).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    gate = tl.sigmoid(acc)
    # acc cols are [h_local * 4 + s] -> reshape to (BLOCK_M, BLOCK_H, 2, 2)
    g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_H, 2, 2)))
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)

    h_abs = (tile_h * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    base_xn = rows[:, None] * (4 * H) + h_abs[None, :]
    x0 = tl.load(xn_ptr + base_xn, mask=m_mask, other=0.0).to(tl.float32)
    x1 = tl.load(xn_ptr + base_xn + H, mask=m_mask, other=0.0).to(tl.float32)
    x2 = tl.load(xn_ptr + base_xn + 2 * H, mask=m_mask, other=0.0).to(tl.float32)
    x3 = tl.load(xn_ptr + base_xn + 3 * H, mask=m_mask, other=0.0).to(tl.float32)

    mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) * 0.25
    tl.store(out_ptr + rows[:, None] * H + h_abs[None, :], mixed.to(tl.bfloat16), mask=m_mask)


@triton.jit
def _hc_down_silu_w8_triton_kernel(
    xn_ptr,
    wq_ptr,
    ws_ptr,
    low_ptr,
    inj_ptr,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    LOW_DIM: tl.constexpr,
    HAS_INJ: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    NUM_G: tl.constexpr = K // 128
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    m_mask = rows[:, None] < M
    n_mask = cols[:, None] < N
    k = tl.arange(0, 128)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for blk in range(NUM_G):
        k_off = blk * 128 + k
        a = tl.load(xn_ptr + rows[:, None] * K + k_off[None, :], mask=m_mask, other=0.0)
        wq = tl.load(wq_ptr + cols[:, None] * K + k_off[None, :], mask=n_mask, other=0)
        ws = tl.load(ws_ptr + cols[:, None] * NUM_G + blk, mask=n_mask, other=0.0)
        w = (wq.to(tl.float32) * ws).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)

    low_mask = m_mask & (cols[None, :] < LOW_DIM)
    x = acc * 0.25
    y = x * tl.sigmoid(x)
    tl.store(low_ptr + rows[:, None] * LOW_DIM + cols[None, :], y.to(tl.bfloat16), mask=low_mask)

    if HAS_INJ:
        inj_mask = m_mask & (cols[None, :] >= LOW_DIM) & (cols[None, :] < N)
        tl.store(
            inj_ptr + rows[:, None] * 4 + (cols[None, :] - LOW_DIM),
            acc.to(tl.bfloat16),
            mask=inj_mask,
        )


def hc_up_gate_mix_w8(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    hc_count: int = 4,
    force_backend: str | None = None,
) -> torch.Tensor:
    M = lowrank.shape[0]
    H = xn.shape[1] // hc_count
    out = lowrank.new_empty(M, H)
    if M == 0:
        return out
    use_cuda = (
        force_backend == "cuda"
        or (force_backend is None and _cuda_ext is not None and M <= CUDA_MAX_M_UP and lowrank.shape[1] == 256 and hc_count == 4)
    )
    if use_cuda:
        stream = torch.cuda.current_stream(lowrank.device).cuda_stream
        _cuda_ext.hc_up_gate_mix_w8_cuda(
            lowrank.data_ptr(), xn.data_ptr(), w_q.data_ptr(), w_s.data_ptr(), out.data_ptr(),
            M, H, stream,
        )
        return out

    BLOCK_M = 16 if M <= 16 else (32 if M <= 64 else 64)
    BLOCK_H = 32
    grid = (triton.cdiv(M, BLOCK_M) * (H // BLOCK_H),)
    _hc_up_gate_mix_w8_triton_kernel[grid](
        lowrank, w_q, w_s, xn, out, M,
        H=H, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H,
        num_warps=4, num_stages=2,
    )
    return out


def hc_down_silu_w8(
    xn: torch.Tensor,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    lowrank_dim: int = 256,
    hc_count: int = 4,
    use_combine: bool = True,
    force_backend: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    M, K = xn.shape
    N = w_q.shape[0]
    lowrank = xn.new_empty(M, lowrank_dim)
    injection = xn.new_empty(M, hc_count) if use_combine else None
    if M == 0:
        return lowrank, injection

    use_cuda = (
        force_backend == "cuda"
        or (force_backend is None and _cuda_ext is not None and M <= CUDA_MAX_M_DOWN and K % 512 == 0 and hc_count == 4)
    )
    if use_cuda:
        stream = torch.cuda.current_stream(xn.device).cuda_stream
        inj_ptr = injection.data_ptr() if injection is not None else 0
        _cuda_ext.hc_down_silu_w8_cuda(
            xn.data_ptr(), w_q.data_ptr(), w_s.data_ptr(), lowrank.data_ptr(), inj_ptr,
            M, N, K, lowrank_dim, stream,
        )
        return lowrank, injection

    if force_backend == "cublas" or (force_backend is None and M >= DOWN_CUBLAS_MIN_M):
        try:
            from w8a16_sm86 import dequant_w8_g128_bf16
            w_bf16 = dequant_w8_g128_bf16(w_q, w_s)
            out = torch.nn.functional.linear(xn, w_bf16)
            from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu as _hc_silu
            lowrank = _hc_silu(out[:, :lowrank_dim].contiguous(), hc_count)
            injection = out[:, lowrank_dim:lowrank_dim + hc_count].contiguous() if use_combine else None
            return lowrank, injection
        except ImportError:
            pass

    BLOCK_M = 16 if M <= 16 else (32 if M <= 64 else 64)
    BLOCK_N = 64
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _hc_down_silu_w8_triton_kernel[grid](
        xn, w_q, w_s, lowrank, injection if injection is not None else lowrank,
        M, N=N, K=K, LOW_DIM=lowrank_dim, HAS_INJ=use_combine,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        num_warps=4, num_stages=2,
    )
    return lowrank, injection
