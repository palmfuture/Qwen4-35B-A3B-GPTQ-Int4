"""mtp_sm86.py: Custom Ampere (sm_86) fused MTP lm_head + local argmax + confidence
and on-the-fly W8A16 quantization for Qwen4ExpMTP dense projections.

Eliminates:
1. Materializing [M, 62080] / [M, 248320] draft logits in VRAM.
2. PCIe TP=4 all_gather of [M, 248320] BF16 (496 KB/token -> 12 bytes/token, 41,386x less).
3. Separate greedy_argmax + confidence scan passes.
"""
from __future__ import annotations

import os
import torch

try:
    import mtp_sm86_cuda as _cuda_ext
except ImportError:
    _cuda_ext = None

ROWS_PER_CTA = 64
CUDA_MAX_M = 16


def _local_argmax_conf_fallback(
    logits: torch.Tensor,
    vocab_start: int,
    valid_n: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Reference/fallback local shard reduction -> [M, 3] fp32 (max, global_idx, excl_se)."""
    # logits: [M, N_shard]
    valid_logits = logits[:, :valid_n].float()
    if scale != 1.0:
        valid_logits = valid_logits * scale
    max_vals, local_idx = valid_logits.max(dim=-1)
    # Numerically stable complement sumexp: exclude one copy of the max
    shifted = valid_logits - max_vals.unsqueeze(-1)
    is_max = valid_logits == max_vals.unsqueeze(-1)
    excl_se = torch.where(is_max, torch.zeros_like(shifted), torch.exp(shifted)).sum(dim=-1)
    excl_se = excl_se + (is_max.float().sum(dim=-1) - 1.0)
    global_idx = (local_idx + vocab_start).float()
    return torch.stack([max_vals, global_idx, excl_se], dim=-1).contiguous()


def tp_reduce_argmax_conf_cpu_or_gpu(
    gathered: torch.Tensor,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce gathered [M, tp_size * 3] fp32 -> (top_tokens [M] int64, conf_probs [M] fp32)."""
    M = gathered.shape[0]
    if _cuda_ext is not None and gathered.is_cuda and gathered.dtype == torch.float32:
        g_contig = gathered.contiguous()
        top_tokens = torch.empty((M,), dtype=torch.int64, device=gathered.device)
        conf_probs = torch.empty((M,), dtype=torch.float32, device=gathered.device)
        stream = torch.cuda.current_stream(gathered.device).cuda_stream
        _cuda_ext.tp_reduce_argmax_conf(
            g_contig.data_ptr(),
            top_tokens.data_ptr(),
            conf_probs.data_ptr(),
            M,
            tp_size,
            stream,
        )
        return top_tokens, conf_probs

    # Exact PyTorch reference (also used for CPU tests)
    g = gathered.view(M, tp_size, 3)
    max_vals = g[:, :, 0]  # [M, tp]
    g_idxs = g[:, :, 1].round().to(torch.int64)  # [M, tp]
    excl_se = g[:, :, 2]  # [M, tp]

    # Deterministic tie-break: smallest global index wins on exact max tie
    global_max, _ = max_vals.max(dim=-1, keepdim=True)  # [M, 1]
    is_best = max_vals == global_max
    # Pick minimum global_idx among ranks tied for global_max
    large_idx = torch.full_like(g_idxs, 1 << 60)
    masked_idx = torch.where(is_best, g_idxs, large_idx)
    best_rank = masked_idx.argmin(dim=-1)  # [M]
    best_rank_unsq = best_rank.unsqueeze(-1)
    top_tokens = g_idxs.gather(dim=-1, index=best_rank_unsq).squeeze(-1)

    rank_ids = torch.arange(tp_size, device=gathered.device).unsqueeze(0)
    is_winner = rank_ids == best_rank_unsq
    scales = torch.exp(max_vals - global_max)
    total_excl_se = torch.where(
        is_winner,
        excl_se,
        (excl_se + 1.0) * scales,
    ).sum(dim=-1)
    conf_probs = 1.0 / (1.0 + total_excl_se)
    return top_tokens, conf_probs


def fused_lmhead_local_stats(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    org_vocab_size: int,
    embedding_bias: torch.Tensor | None = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute local TP shard [M, 3] fp32 = [max_val, (float)global_idx, excl_sumexp]
    without materializing [M, N_shard] logits when M <= 16.
    """
    orig_shape = hidden_states.shape
    K = orig_shape[-1]
    x2d = hidden_states.reshape(-1, K)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M = x2d.shape[0]

    shard_indices = lm_head.shard_indices
    vocab_start = int(shard_indices.org_vocab_start_index)
    # Determine local shard height and valid (unpadded) vocab rows
    has_w8 = hasattr(lm_head, "w_q") and hasattr(lm_head, "w_s")
    shard_n = int(lm_head.w_q.shape[0] if has_w8 else lm_head.weight.shape[0])
    valid_n = shard_n - int(getattr(shard_indices, "num_org_vocab_padding", 0))
    cutoff = int(org_vocab_size) - vocab_start
    valid_n = max(0, min(valid_n, cutoff))

    if M == 0:
        return x2d.new_empty((0, 3), dtype=torch.float32)

    if valid_n == 0:
        out = x2d.new_empty((M, 3), dtype=torch.float32)
        out[:, 0] = -float("inf")
        out[:, 1] = 0.0
        out[:, 2] = 0.0
        return out

    bias = embedding_bias
    if bias is None and getattr(lm_head, "bias", None) is not None:
        bias = lm_head.bias

    # Fast fused sm_86 CUDA path for decode batch sizes M <= 16
    if (
        _cuda_ext is not None
        and x2d.is_cuda
        and x2d.dtype == torch.bfloat16
        and M <= CUDA_MAX_M
        and (K % 128 == 0)
    ):
        num_blocks = (valid_n + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        pmax = torch.empty((M, num_blocks), dtype=torch.float32, device=x2d.device)
        pidx = torch.empty((M, num_blocks), dtype=torch.int32, device=x2d.device)
        pse = torch.empty((M, num_blocks), dtype=torch.float32, device=x2d.device)
        out_stats = torch.empty((M, 3), dtype=torch.float32, device=x2d.device)
        bias_ptr = bias.data_ptr() if bias is not None else 0
        stream = torch.cuda.current_stream(x2d.device).cuda_stream

        if has_w8:
            _cuda_ext.w8a16_lmhead_argmax_conf(
                x2d.data_ptr(),
                lm_head.w_q.data_ptr(),
                lm_head.w_s.data_ptr(),
                bias_ptr,
                pmax.data_ptr(),
                pidx.data_ptr(),
                pse.data_ptr(),
                out_stats.data_ptr(),
                M,
                valid_n,
                K,
                vocab_start,
                float(scale),
                stream,
            )
            return out_stats
        elif (K % 256 == 0) and lm_head.weight.dtype == torch.bfloat16:
            _cuda_ext.bf16_lmhead_argmax_conf(
                x2d.data_ptr(),
                lm_head.weight.data_ptr(),
                bias_ptr,
                pmax.data_ptr(),
                pidx.data_ptr(),
                pse.data_ptr(),
                out_stats.data_ptr(),
                M,
                valid_n,
                K,
                vocab_start,
                float(scale),
                stream,
            )
            return out_stats

    # Fallback path (M > 16 or CPU unit test): compute local shard logits only,
    # still avoiding full-vocab [M, 248320] TP all-gather.
    if has_w8:
        from w8a16_sm86 import w8a16_linear
        local_logits = w8a16_linear(x2d, lm_head.w_q, lm_head.w_s, bias)
    else:
        local_logits = lm_head.quant_method.apply(lm_head, x2d, bias=bias)
    return _local_argmax_conf_fallback(local_logits, vocab_start, valid_n, scale=scale)


def fused_get_top_tokens_and_conf(
    logits_processor,
    lm_head,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in fused replacement for LogitsProcessor.get_top_tokens returning
    (top_tokens [M] int64, conf_probs [M] fp32).
    """
    if getattr(logits_processor, "soft_cap", None) is not None:
        # Soft-cap not used by Qwen4; fall back to stock path if ever configured.
        top = logits_processor.get_top_tokens(lm_head, hidden_states, embedding_bias)
        conf = torch.ones((top.shape[0],), dtype=torch.float32, device=top.device)
        return top, conf

    scale = float(getattr(logits_processor, "scale", 1.0))
    org_vocab_size = int(logits_processor.org_vocab_size)
    tp_size = int(lm_head.tp_size)

    local_stats = fused_lmhead_local_stats(
        hidden_states,
        lm_head,
        org_vocab_size=org_vocab_size,
        embedding_bias=embedding_bias,
        scale=scale,
    )

    if tp_size == 1:
        top_tokens = local_stats[:, 1].round().to(torch.int64)
        conf_probs = 1.0 / (1.0 + local_stats[:, 2])
        return top_tokens, conf_probs

    from vllm.distributed import tensor_model_parallel_all_gather

    # Gather [M, 3] fp32 -> [M, 3 * tp_size] (12 bytes/token vs 496 KB/token!)
    gathered = tensor_model_parallel_all_gather(local_stats, dim=-1)
    return tp_reduce_argmax_conf_cpu_or_gpu(gathered, tp_size)


def attach_mtp_w8a16(mtp_model: torch.nn.Module) -> dict[str, int]:
    """Attach sm_86 W8A16 (INT8 group-128) to BF16 dense projections in Qwen4ExpMTP."""
    from w8a16_sm86 import attach_w8a16_to_module

    counts = {"fc": 0, "qsa": 0}
    inner = getattr(mtp_model, "model", mtp_model)
    for attr in ("fc_embedding", "fc_hidden"):
        mod = getattr(inner, attr, None)
        if mod is not None and attach_w8a16_to_module(mod):
            counts["fc"] += 1
    for layer in getattr(inner, "layers", ()):
        sa = getattr(layer, "self_attn", None)
        if sa is not None:
            for attr in ("qkv_proj", "o_proj"):
                mod = getattr(sa, attr, None)
                if mod is not None and attach_w8a16_to_module(mod):
                    counts["qsa"] += 1
    return counts


# ============================================================================
# v2 Fast Argmax-Only Path (zero __expf, 8 bytes/token TP=4 all_gather)
# Uses fused sm_86 CUDA kernel for M <= MTP_FUSED_MAX_M (default 2) and
# Triton Tensor Core w8a16_linear + local max for M > MTP_FUSED_MAX_M.
# ============================================================================
CUDA_MAX_M_AM = int(os.environ.get("MTP_FUSED_MAX_M", "2"))


def _local_argmax_only_fallback(
    logits: torch.Tensor,
    vocab_start: int,
    valid_n: int,
    scale: float = 1.0,
) -> torch.Tensor:
    valid_logits = logits[:, :valid_n].float()
    if scale != 1.0:
        valid_logits = valid_logits * scale
    max_vals, local_idx = valid_logits.max(dim=-1)
    global_idx = (local_idx + vocab_start).float()
    return torch.stack([max_vals, global_idx], dim=-1).contiguous()


def tp_reduce_argmax_only_cpu_or_gpu(
    gathered: torch.Tensor,
    tp_size: int,
) -> torch.Tensor:
    M = gathered.shape[0]
    if (
        _cuda_ext is not None
        and hasattr(_cuda_ext, "tp_reduce_argmax_only")
        and gathered.is_cuda
        and gathered.dtype == torch.float32
    ):
        g_contig = gathered.contiguous()
        top_tokens = torch.empty((M,), dtype=torch.int64, device=gathered.device)
        stream = torch.cuda.current_stream(gathered.device).cuda_stream
        _cuda_ext.tp_reduce_argmax_only(
            g_contig.data_ptr(),
            top_tokens.data_ptr(),
            M,
            tp_size,
            stream,
        )
        return top_tokens

    g = gathered.view(M, tp_size, 2)
    max_vals = g[:, :, 0]
    g_idxs = g[:, :, 1].round().to(torch.int64)
    global_max, _ = max_vals.max(dim=-1, keepdim=True)
    is_best = max_vals == global_max
    large_idx = torch.full_like(g_idxs, 1 << 60)
    best_rank = torch.where(is_best, g_idxs, large_idx).argmin(dim=-1)
    return g_idxs.gather(dim=-1, index=best_rank.unsqueeze(-1)).squeeze(-1)


def fused_lmhead_local_argmax_only(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    org_vocab_size: int,
    embedding_bias: torch.Tensor | None = None,
    scale: float = 1.0,
    max_m_cuda: int | None = None,
) -> torch.Tensor:
    orig_shape = hidden_states.shape
    K = orig_shape[-1]
    x2d = hidden_states.reshape(-1, K)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M = x2d.shape[0]

    shard_indices = lm_head.shard_indices
    vocab_start = int(shard_indices.org_vocab_start_index)
    has_w8 = hasattr(lm_head, "w_q") and hasattr(lm_head, "w_s")
    shard_n = int(lm_head.w_q.shape[0] if has_w8 else lm_head.weight.shape[0])
    valid_n = shard_n - int(getattr(shard_indices, "num_org_vocab_padding", 0))
    cutoff = int(org_vocab_size) - vocab_start
    valid_n = max(0, min(valid_n, cutoff))

    if M == 0:
        return x2d.new_empty((0, 2), dtype=torch.float32)

    if valid_n == 0:
        out = x2d.new_empty((M, 2), dtype=torch.float32)
        out[:, 0] = -float("inf")
        out[:, 1] = 0.0
        return out

    bias = embedding_bias
    if bias is None and getattr(lm_head, "bias", None) is not None:
        bias = lm_head.bias

    m_cap = CUDA_MAX_M_AM if max_m_cuda is None else max_m_cuda
    if (
        _cuda_ext is not None
        and hasattr(_cuda_ext, "w8a16_lmhead_argmax_only")
        and x2d.is_cuda
        and x2d.dtype == torch.bfloat16
        and 1 <= M <= min(m_cap, 8)
        and (K % 128 == 0)
        and (bias is None or bias.dtype == torch.bfloat16)
    ):
        num_blocks = (valid_n + ROWS_PER_CTA - 1) // ROWS_PER_CTA
        pmax = torch.empty((M, num_blocks), dtype=torch.float32, device=x2d.device)
        pidx = torch.empty((M, num_blocks), dtype=torch.int32, device=x2d.device)
        out_pair = torch.empty((M, 2), dtype=torch.float32, device=x2d.device)
        bias_ptr = bias.data_ptr() if bias is not None else 0
        stream = torch.cuda.current_stream(x2d.device).cuda_stream

        if has_w8:
            _cuda_ext.w8a16_lmhead_argmax_only(
                x2d.data_ptr(),
                lm_head.w_q.data_ptr(),
                lm_head.w_s.data_ptr(),
                bias_ptr,
                pmax.data_ptr(),
                pidx.data_ptr(),
                out_pair.data_ptr(),
                M,
                valid_n,
                K,
                vocab_start,
                float(scale),
                stream,
            )
            return out_pair
        elif (K % 256 == 0) and lm_head.weight.dtype == torch.bfloat16:
            _cuda_ext.bf16_lmhead_argmax_only(
                x2d.data_ptr(),
                lm_head.weight.data_ptr(),
                bias_ptr,
                pmax.data_ptr(),
                pidx.data_ptr(),
                out_pair.data_ptr(),
                M,
                valid_n,
                K,
                vocab_start,
                float(scale),
                stream,
            )
            return out_pair

    # Fast Tensor Core local shard GEMM + local max (avoids full-vocab TP all-gather)
    if has_w8:
        from w8a16_sm86 import w8a16_linear
        fb = "triton" if (x2d.is_cuda and 3 <= M <= 64) else None
        local_logits = w8a16_linear(x2d, lm_head.w_q, lm_head.w_s, bias, force_backend=fb)
    else:
        local_logits = lm_head.quant_method.apply(lm_head, x2d, bias=bias)
    return _local_argmax_only_fallback(local_logits, vocab_start, valid_n, scale=scale)


def fused_get_top_tokens(
    logits_processor,
    lm_head,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # v2 fast drop-in for LogitsProcessor.get_top_tokens (zero __expf, 8B/tok TP gather)
    if getattr(logits_processor, "soft_cap", None) is not None:
        return logits_processor.get_top_tokens(lm_head, hidden_states, embedding_bias)

    scale = float(getattr(logits_processor, "scale", 1.0))
    org_vocab_size = int(logits_processor.org_vocab_size)
    tp_size = int(lm_head.tp_size)

    local_pair = fused_lmhead_local_argmax_only(
        hidden_states,
        lm_head,
        org_vocab_size=org_vocab_size,
        embedding_bias=embedding_bias,
        scale=scale,
    )
    if tp_size == 1:
        return local_pair[:, 1].round().to(torch.int64)

    from vllm.distributed import tensor_model_parallel_all_gather

    gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
    return tp_reduce_argmax_only_cpu_or_gpu(gathered, tp_size)
