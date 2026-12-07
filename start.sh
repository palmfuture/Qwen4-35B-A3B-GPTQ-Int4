#!/usr/bin/env bash
# start.sh: serve palmfuture/Qwen4-35B-A3B-GPTQ-Int4 on four 12 GB GPUs (tested: 4x RTX 3060).
#
# Defaults are the configuration we serve in production: vLLM's Qwen4 image with the sm_86 NVFP4 KV-cache patch,
# TP4 + expert parallel, MTP with 1 draft token, prefill CUDA graphs, the token embedding in pinned host memory,
# 500,000-token context, 8 sequences, vision on, n-gram table read from disk. Every knob is an environment variable:
#
#   CKPT        which build (a branch of the Hugging Face repo)                                   (main)
#                 main    routed experts GPTQ int4, group 32; MTP experts int4. Closest to BF16 (KL 0.084).
#                 g32-th  main with a Thai-tuned lm_head that keeps Chinese, Vietnamese and other-script words out
#                         of Thai answers. Every other tensor is the same as main.
#                 g128    the first release (group 128, MTP BF16): KL 0.109, 0.7 GB smaller files.
#   MODEL_DIR   checkpoint folder              (~/models/Qwen4-35B-A3B-GPTQ-Int4-$CKPT; DOWNLOAD=1 fetches it if missing)
#   NAME        container name                 (qwen4)
#   PORT        host port                      (8000)
#   SERVED      served model name              (Qwen4-35B-A3B-GPTQ-Int4)
#   GPUS        cards, comma separated         (0,1,2,3)
#   MTP         MTP draft tokens, 0 = off      (1; 0 gives a larger KV pool and is slower)
#   MAX_LEN     --max-model-len                (500000)
#   MAX_SEQS    --max-num-seqs                 (8)
#   KV          nvfp4 | fp8 | auto (BF16)      (nvfp4)
#               nvfp4: the QAT NVFP4 KV cache Qwen4 was trained for, about 1.6x the FP8 pool. Runs vLLM's Qwen4 image
#               (vllm/vllm-openai:qwen4-x86_64-cu132, CUDA 13.2) plus patches/vllm-qwen4-nvfp4-sm86.patch, which
#               start.sh builds on first use (patches/apply_nvfp4_patch.sh). See README "NVFP4 KV cache".
#               fp8 / auto: stock vllm/vllm-openai:v0.34.0 (tested: g128; main loads and answers, MTP on).
#   CHUNK       --max-num-batched-tokens       (nvfp4: 1104, the 1088-token hybrid block + 16; else 1024)
#   UTIL        --gpu-memory-utilization       (nvfp4: 0.965; else 0.94)
#   PREFILL_GRAPHS  token counts to capture prefill CUDA graphs for, or none
#               (nvfp4: 1,2,4,...,1024,1088,1104: 36K prefill ~2,450 -> ~3,500 tok/s; else none)
#   EMB_HOST    1: token embedding (0.24 GiB a card) in pinned host memory, read in place over PCIe (UVA): a bigger
#               KV pool, same speed; needs ~1 GB more pinned host RAM. KV=nvfp4 only   (nvfp4: 1)
#   SAMPLING    sampling for requests that send none: JSON for --override-generation-config, or none for the
#               checkpoint's 1.0 / 0.95 / 20, where Thai answers mixed in other scripts more often
#               ({"temperature":0.7,"top_p":0.8,"top_k":20})
#   VISION      1 | 0                          (1)
#   P2P         1: NCCL over PCIe peer-to-peer (NCCL_P2P_LEVEL=SYS); 0: NCCL P2P off   (1)
#   P2P_LIBCUDA folder with a libcuda.so.1 to put first on the library path (GeForce cards need a P2P-enabled
#               driver library for peer access; empty = the host's own)
#   AR          nccl | pcie: FlashInfer's PCIe IPC all-reduce for decode-size batches (+9% at 1 request, +7% at 8;
#               needs P2P; builds patches/build/ on first use)                          (nccl)
#   RESTART     docker restart policy          (unless-stopped)
#   IMAGE       vLLM image                     (KV=nvfp4: vllm/vllm-openai:qwen4-x86_64-cu132; else vllm/vllm-openai:v0.34.0)
#   EXTRA       more vLLM arguments
#   FORCE=1     start even if a card is in use; DRY_RUN=1 print the command only; WAIT=0 do not wait for ready
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CKPT="${CKPT:-main}"
case "$CKPT" in
  main|g32-th) want_group=32 ;;
  g128)        want_group=128 ;;
  *) echo "CKPT must be main, g32-th or g128 (got '$CKPT')"; exit 1 ;;
esac
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-GPTQ-Int4-$CKPT}"
NAME="${NAME:-qwen4}"; PORT="${PORT:-8000}"; SERVED="${SERVED:-Qwen4-35B-A3B-GPTQ-Int4}"; GPUS="${GPUS:-0,1,2,3}"
MTP="${MTP:-1}"; MAX_LEN="${MAX_LEN:-500000}"; MAX_SEQS="${MAX_SEQS:-8}"
KV="${KV:-nvfp4}"; VISION="${VISION:-1}"; P2P="${P2P:-1}"; AR="${AR:-nccl}"; RESTART="${RESTART:-unless-stopped}"
SAMPLING="${SAMPLING:-{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20\}}"
if [[ "$KV" == nvfp4 ]]; then
  IMAGE="${IMAGE:-vllm/vllm-openai:qwen4-x86_64-cu132}"  # tested: vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
  CHUNK="${CHUNK:-1104}"; UTIL="${UTIL:-0.965}"; EMB_HOST="${EMB_HOST:-1}"
  # vLLM captures prefill graphs up to 32 tokens by default; each eager prefill step costs ~190 ms of CPU launch time.
  # The graphs take 0.34 GiB a card, which UTIL 0.965 (from 0.94) gives back. Sizes above CHUNK are not captured.
  PREFILL_GRAPHS="${PREFILL_GRAPHS:-1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024,1088,1104}"
else
  IMAGE="${IMAGE:-vllm/vllm-openai:v0.34.0}"   # tested: vllm/vllm-openai@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
  CHUNK="${CHUNK:-1024}"; UTIL="${UTIL:-0.94}"; PREFILL_GRAPHS="${PREFILL_GRAPHS:-none}"
  [[ "${EMB_HOST:-0}" == 1 ]] && { echo "EMB_HOST=1 needs KV=nvfp4 (its patch is for the Qwen4 image)"; exit 1; }
  EMB_HOST=0
fi
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/qwen4-vllm}"
TP=$(awk -F, '{print NF}' <<<"$GPUS")

if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  if [[ "${DOWNLOAD:-0}" == 1 ]]; then
    hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision "$CKPT" --local-dir "$MODEL_DIR"
  else
    echo "no checkpoint in $MODEL_DIR: set MODEL_DIR, or DOWNLOAD=1 to fetch palmfuture/Qwen4-35B-A3B-GPTQ-Int4 (branch $CKPT, about 65 GB)"; exit 1
  fi
fi
# The folder must hold the build CKPT names: a g128 download served as main (or the other way round) would run, but
# would not be the build you asked for. A download made before main moved to group 32 is the g128 build.
have_group=$(grep -o -E '"group_size": *[0-9]+' "$MODEL_DIR/quantize_config.json" | grep -o -E '[0-9]+$' || true)
if [[ "$have_group" != "$want_group" ]]; then
  echo "$MODEL_DIR holds a group-$have_group build, but CKPT=$CKPT is group $want_group."
  [[ "$have_group" == 128 ]] && echo "It is the g128 build: serve it with CKPT=g128 MODEL_DIR=$MODEL_DIR, or download $CKPT into a new folder."
  [[ "$have_group" == 32 ]] && echo "It is main or g32-th: serve it with CKPT=main (or g32-th) MODEL_DIR=$MODEL_DIR."
  exit 1
fi
if [[ "${FORCE:-0}" != 1 && "${DRY_RUN:-0}" != 1 ]]; then
  for g in ${GPUS//,/ }; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    (( used > 500 )) && { echo "GPU $g is in use (${used} MiB). Free it or set FORCE=1."; exit 1; }
  done
fi

args=(--model /model --served-model-name "$SERVED" --host 0.0.0.0 --port 8000
      --tensor-parallel-size "$TP" --enable-expert-parallel --disable-custom-all-reduce
      --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$CHUNK"
      --gpu-memory-utilization "$UTIL" --disable-extensible-kv-cache
      --engram-config '{"disk_offload":true}'
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
[[ "$KV" != auto ]] && args+=(--kv-cache-dtype "$KV")
[[ "$MTP" != 0 ]] && args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true}")
if [[ "$VISION" == 1 ]]; then args+=(--mm-processor-kwargs '{"max_pixels":1048576}')
else args+=(--limit-mm-per-prompt '{"image":0,"video":0}'); fi
[[ "$PREFILL_GRAPHS" != none ]] && args+=(--compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[$PREFILL_GRAPHS]}")
[[ "$EMB_HOST" == 1 ]] && args+=(--cpu-offload-gb 0.5 --cpu-offload-params embed_tokens)
[[ "$SAMPLING" != none ]] && args+=(--override-generation-config "$SAMPLING")

env=(-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${INDEXER_MB:-128}" -e HOME=/cache -e VLLM_CACHE_ROOT=/cache/vllm)
mounts=(-v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR:/cache")
PKG=/usr/local/lib/python3.12/dist-packages/vllm
p2plib="${P2P_LIBCUDA:-}"
if [[ "$KV" == nvfp4 ]]; then
  PKG=/usr/local/lib/python3.14/dist-packages/vllm
  # model.py is new in the 2026-12 patch: a build without it is the older one, so rebuild.
  [[ -f "$HERE/patches/build/nvfp4/model.py" ]] || "$HERE/patches/apply_nvfp4_patch.sh" "$IMAGE"
  files=(qsa.py ops/qsa.py ops/qsa_nvfp4.py); [[ "$EMB_HOST" == 1 ]] && files+=(model.py)
  for f in "${files[@]}"; do
    mounts+=(-v "$HERE/patches/build/nvfp4/$f:$PKG/models/qwen4_exp/nvidia/$f:ro")
  done
  # The image asks for a CUDA 13.2 driver; a 580 driver (CUDA 13.0) runs it under minor-version compatibility.
  env+=(-e NVIDIA_DISABLE_REQUIRE=1)
  if [[ "$P2P" == 1 && -n "$p2plib" ]]; then
    # The image's ld.so.cache lists its CUDA 13.2 compat folder: with a libcuda.so.1 of its own on the library path,
    # a worker gets the 13.2 PTX JIT compiler for the host's driver and crashes in cudaGetDeviceCount. Put the host's
    # own JIT, gpucomp and nvvm libraries next to the P2P libcuda (copied once into the cache folder).
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
    combined="$CACHE_DIR/p2plib-nvfp4-$drv"
    if [[ ! -e "$combined/libnvidia-ptxjitcompiler.so.1" ]]; then
      mkdir -p "$combined"; cp -a "$p2plib"/libcuda.so* "$combined"/
      for lib in libnvidia-ptxjitcompiler.so.1 libnvidia-gpucomp.so.$drv libnvidia-nvvm.so.4; do
        src=$(ldconfig -p | awk -v l="$lib" '$1 == l && !f {print $NF; f = 1}')   # no early exit: pipefail
        [[ -n "$src" ]] && cp -L "$src" "$combined/$lib"
      done
    fi
    p2plib="$combined"
  fi
fi
if [[ "$P2P" == 1 ]]; then
  env+=(-e NCCL_P2P_LEVEL=SYS -e NCCL_CUMEM_ENABLE=0)
  if [[ -n "$p2plib" ]]; then
    mounts+=(-v "$p2plib:/p2plib:ro")
    env+=(-e LD_LIBRARY_PATH=/p2plib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64)
  fi
else
  env+=(-e NCCL_P2P_DISABLE=1 -e NCCL_CUMEM_ENABLE=0)
fi
if [[ "$AR" == pcie ]]; then
  [[ "$P2P" == 1 ]] || { echo "AR=pcie needs P2P=1"; exit 1; }
  [[ -f "$HERE/patches/build/flashinfer_pcie_ipc_all_reduce.py" ]] || "$HERE/patches/apply_pcie_patch.sh" "$IMAGE"
  env+=(-e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 -e VLLM_PCIE_IPC_AR_PREFILL_MAX=0)
  mounts+=(-v "$HERE/patches/build/flashinfer_pcie_ipc_all_reduce.py:$PKG/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py:ro")
fi

cmd=(docker run -d --name "$NAME" --restart "$RESTART" --gpus "\"device=$GPUS\"" --ipc host -p "$PORT:8000"
     "${env[@]}" "${mounts[@]}" "$IMAGE" "${args[@]}")
# shellcheck disable=SC2206
[[ -n "${EXTRA:-}" ]] && cmd+=($EXTRA)
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
mkdir -p "$CACHE_DIR"
docker rm -f "$NAME" >/dev/null 2>&1 || true
"${cmd[@]}" >/dev/null
echo "starting $NAME on port $PORT (CKPT=$CKPT MTP=$MTP KV=$KV MAX_LEN=$MAX_LEN AR=$AR); logs: docker logs -f $NAME"
[[ "${WAIT:-1}" == 1 ]] || exit 0
t0=$(date +%s)
until curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; do
  docker ps -q -f "name=^${NAME}$" | grep -q . || { echo "container exited:"; docker logs "$NAME" 2>&1 | grep -a -E "Error" | tail -5; exit 1; }
  (( $(date +%s) - t0 > 900 )) && { echo "not ready after 900 s; docker logs $NAME"; exit 1; }
  sleep 5
done
pool=$(docker logs "$NAME" 2>&1 | grep -a -o -E "GPU KV cache size: [0-9,]+ tokens" | tail -1)
echo "ready after $(( $(date +%s) - t0 )) s: http://127.0.0.1:$PORT/v1, model $SERVED, ${pool:-KV pool not logged}"
