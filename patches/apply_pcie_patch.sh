#!/usr/bin/env bash
# apply_pcie_patch.sh [image]: build the patched FlashInfer PCIe IPC all-reduce wrapper for vLLM 0.34.0 (also used
# with the qwen4 image of KV=nvfp4, whose stock file is byte-identical).
#
# Copies vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py out of the image, applies
# vllm-0.34-pcie-ipc-allreduce.patch with --fuzz=0, checks both files against the sha256 values it was tested
# with, and writes patches/build/flashinfer_pcie_ipc_all_reduce.py, which start.sh mounts read-only over the
# stock file when AR=pcie. The image itself is not changed.
#
# What the patch adds (vLLM's wrapper as shipped sizes its one workspace by the CUDA graph sizes only):
#   - a second workspace for eager batches above 16 tokens (prefill), capped by VLLM_PCIE_IPC_AR_PREFILL_MAX
#     (start.sh sets 0: tuning a 1024-token workspace never finished on 4x RTX 3060);
#   - a peer-access check before setup and a fallback to the next all-reduce backend if setup fails.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IMAGE="${1:-vllm/vllm-openai:v0.34.0}"
# vllm/vllm-openai:v0.34.0 has Python 3.12, the qwen4 image (KV=nvfp4) 3.14; the file is the same in both.
FILE=$(docker run --rm --entrypoint sh "$IMAGE" -c 'ls /usr/local/lib/python3*/dist-packages/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py' | head -1)
STOCK_SHA=8b67b0fc356a565095f56b475cc89c513e3a5eff051ab1c52e5beb0c1a79e9f2
PATCHED_SHA=8e889ff8393fa089b43c4c353d5af864832ade0fff32188927362dda50841638
mkdir -p "$HERE/build/a/vllm/distributed/device_communicators"
docker run --rm --entrypoint cat "$IMAGE" "$FILE" > "$HERE/build/a/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py"
got=$(sha256sum "$HERE/build/a/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py" | cut -d' ' -f1)
[[ "$got" == "$STOCK_SHA" ]] || echo "warning: the stock file differs from the tested image ($got)"
(cd "$HERE/build/a" && patch -p1 --fuzz=0 --forward --quiet < "$HERE/vllm-0.34-pcie-ipc-allreduce.patch")
cp "$HERE/build/a/vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py" "$HERE/build/flashinfer_pcie_ipc_all_reduce.py"
got=$(sha256sum "$HERE/build/flashinfer_pcie_ipc_all_reduce.py" | cut -d' ' -f1)
[[ "$got" == "$PATCHED_SHA" ]] && echo "patched file OK: $HERE/build/flashinfer_pcie_ipc_all_reduce.py" \
  || echo "warning: patched file differs from the tested one ($got)"
rm -rf "$HERE/build/a"
