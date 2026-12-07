#!/usr/bin/env bash
# apply_nvfp4_patch.sh [image]: build the sm_86 NVFP4 KV-cache patch for vLLM's Qwen4 sparse attention (QSA).
#
# Copies four files of vllm/models/qwen4_exp/nvidia/ out of the image, applies vllm-qwen4-nvfp4-sm86.patch with
# --fuzz=0, checks the stock and patched files against the sha256 values they were tested with, and writes
# patches/build/nvfp4/{qsa.py,ops/qsa.py,ops/qsa_nvfp4.py,model.py}, which start.sh mounts read-only over the stock
# files when KV=nvfp4 (model.py only with EMB_HOST=1). The image itself is not changed.
#
# What the patch does (vLLM serves Qwen4's QAT NVFP4 KV cache on sm_89+ only):
#   - ops/qsa_nvfp4.py: below sm_89 the cache writer encodes each 16-value group's E4M3 scale in integer arithmetic
#     (round to nearest even; Triton has no fp8e4nv conversion there). Same bytes as on sm_89+.
#   - ops/qsa.py: a split-K sparse-attention kernel that reads NVFP4 rows without FP8/FP4 hardware. A byte holds
#     dims 2i and 2i+1, so Q, K, V and the output are handled as even and odd halves; each E2M1 nibble becomes an
#     exact fp16 by a shift and a bitcast, times its scale in fp16. Since 2026-12 it loads each scale byte once per
#     16 values (not once per 2) and runs prefill at 128 rows / 4 warps / 1 stage: +5-7% prefill on RTX 3060.
#   - qsa.py: lets sm_80/86 use that kernel, and accepts the Qwen4Exp architecture name this checkpoint's config uses.
#   - model.py: hands the token embedding to vLLM's weight offloader (which wraps only decoder layers and vision
#     towers), so `--cpu-offload-params embed_tokens` can keep it in pinned host memory. Without that flag the
#     embedding stays on the GPU as before.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${1:-vllm/vllm-openai:qwen4-x86_64-cu132}"
DIR=/usr/local/lib/python3.14/dist-packages/vllm/models/qwen4_exp/nvidia
FILES=(qsa.py ops/qsa.py ops/qsa_nvfp4.py model.py)
STOCK=(a62db57d12bd854d0d7057d3d6c14fbbab30cbeea53e5f466ed159a476f8b8a6
       2ea1f4311de602f63574ed0856e1b9e32caff062ac6b4a255e1331e8f13cc046
       5999edbd6c637f2d586710d2bd9c55284a6da62f5c56202efc825bacfbca275c
       7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb)
PATCHED=(282cb2a6f5fd34c42dca2e90f04df35a509cd696c22e546d07db5ee134cabf07
         a4e66a9227c332a020c78971aa7fef9b2d075c5ca1df3a11889e6d442902b822
         1bdd13bd712c9bc3c5dbf6031d6dbd0c647c27d31531e24e40b51fb49ab4e3bf
         1e35f20a0cd70b82404d0c88fec003a52b10d5d452770940b2d572989f008541)
work="$HERE/build/nvfp4-a"; rm -rf "$work"; mkdir -p "$work/vllm/models/qwen4_exp/nvidia/ops" "$HERE/build/nvfp4/ops"
for i in 0 1 2 3; do
  f=${FILES[$i]}
  docker run --rm --entrypoint cat "$IMAGE" "$DIR/$f" > "$work/vllm/models/qwen4_exp/nvidia/$f"
  got=$(sha256sum "$work/vllm/models/qwen4_exp/nvidia/$f" | cut -d' ' -f1)
  [[ "$got" == "${STOCK[$i]}" ]] || echo "warning: stock $f differs from the tested image ($got)"
done
(cd "$work" && patch -p1 --fuzz=0 --forward --quiet < "$HERE/vllm-qwen4-nvfp4-sm86.patch")
ok=1
for i in 0 1 2 3; do
  f=${FILES[$i]}
  cp "$work/vllm/models/qwen4_exp/nvidia/$f" "$HERE/build/nvfp4/$f"
  got=$(sha256sum "$HERE/build/nvfp4/$f" | cut -d' ' -f1)
  [[ "$got" == "${PATCHED[$i]}" ]] || { echo "warning: patched $f differs from the tested one ($got)"; ok=0; }
done
rm -rf "$work"
(( ok )) && echo "patched files OK: $HERE/build/nvfp4/"
