#!/usr/bin/env bash
# start.sh: serve palmfuture/Qwen4-35B-A3B-GPTQ-Int4 on four 12 GB GPUs (tested: 4x RTX 3060).
#
# Every branch is laid out as Qwen's own release (architecture Qwen4MoeForConditionalGeneration, Qwen's tiktoken
# tokenizer and chat encoder as remote code), so vLLM's Qwen4 image serves it with --trust-remote-code, tokenizer mode
# qwen4 and the qwen4 tool / reasoning parsers. Stock vLLM 0.34.0 does not load this layout.
#
# Defaults match our live production configuration (mtp_ak_v2): vLLM's Qwen4 image with sm_86 NVFP4 KV cache,
# on-the-fly sm_86 W8A16 dense kernels (HC, GDN, QSA, lm_head, MTP), multi-threaded C++ PLE reader, fused MTP lm_head
# argmax (8 B/tok TP4 gather), zero-sync Adaptive k=1..3 scheduler, 12 trimmed prefill CUDA graphs + long-prefill
# threshold 272, token embedding in pinned host memory, thinking loop guard, and ThaiGuardV2 (default on for g32-th).
# Every knob is an environment variable:
#
#   CKPT        which build (a branch of the Hugging Face repo)                                   (main)
#                 main    routed experts GPTQ int4, group 32; MTP experts int4. Closest to BF16 (KL 0.084).
#                 g32-th  main with the production h1 Thai-tuned lm_head (paired with ThaiGuardV2 by default).
#                 g128    the first release (group 128, MTP BF16): KL 0.109, 0.7 GB smaller files.
#   MODEL_DIR   checkpoint folder              (~/models/Qwen4-35B-A3B-GPTQ-Int4-$CKPT; DOWNLOAD=1 fetches it if missing)
#   NAME        container name                 (qwen4)
#   PORT        host port                      (8000)
#   SERVED      served model name              (Qwen4-35B-A3B-GPTQ-Int4)
#   GPUS        cards, comma separated         (0,1,2,3)
#   MTP         ak | 0 | 1 | 2 | 3             (ak: Adaptive k=1..3; code->k3, en->k2/k1, th/8-st->k1)
#   SM86_W8     1 | 0                          (1: on-the-fly sm_86 INT8 g128 dense kernels + PLE C++ reader + fused MTP;
#                                               builds patches/build/sm86_kernels/ on first use; no disk weights edited)
#   SM_ARCH     CUDA arch for kernel builds    (sm_86)
#   MAX_LEN     --max-model-len                (500000)
#   MAX_SEQS    --max-num-seqs                 (8)
#   KV          nvfp4 | fp8 | auto (BF16)      (nvfp4)
#   CHUNK       --max-num-batched-tokens       (nvfp4: 1104; else 1024)
#   UTIL        --gpu-memory-utilization       (SM86_W8=1: 0.875 with ESTIMATE_CUDAGRAPHS=0 -> ~895K KV, 224-332 MiB free
#                                               after 490K peak; SM86_W8=0 nvfp4: 0.965; else 0.94)
#   ESTIMATE_CUDAGRAPHS  0 | 1                 (0 when SM86_W8=1)
#   PREFILL_GRAPHS  token counts to capture prefill CUDA graphs for, or none
#               (nvfp4: 1,2,4,8,16,32,64,128,272,544,1088,1104; else none)
#   LP_THRESH   --long-prefill-token-threshold (nvfp4: 272; 0 disables)
#   EMB_HOST    1: token embedding (0.24 GiB/card) in pinned host memory (UVA)                    (1 when nvfp4 or SM86_W8=1)
#   LOOPGUARD   1 | 0: thinking sampling defaults (1.0/0.95/20) + repetition loop guard           (1)
#   THAI_GUARD  1 | 0: ThaiGuardV2 (v2.1) logits processor                                        (g32-th: 1; main/g128: 0)
#   SAMPLING    default sampling JSON for --override-generation-config, or none
#               ({"temperature":0.7,"top_p":0.8,"top_k":20})
#   VISION      1 | 0                          (1)
#   P2P         1: NCCL over PCIe peer-to-peer (NCCL_P2P_LEVEL=SYS); 0: NCCL P2P off              (1)
#   P2P_LIBCUDA folder with a libcuda.so.1 to put first on the library path (empty = host's own)
#   AR          nccl | pcie: FlashInfer PCIe IPC all-reduce for decode-size batches (needs P2P)   (nccl)
#   RESTART     docker restart policy          (unless-stopped)
#   IMAGE       vLLM image                     (vllm/vllm-openai:qwen4-x86_64-cu132)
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
MTP="${MTP:-ak}"; MAX_LEN="${MAX_LEN:-500000}"; MAX_SEQS="${MAX_SEQS:-8}"
KV="${KV:-nvfp4}"; SM86_W8="${SM86_W8:-1}"; LOOPGUARD="${LOOPGUARD:-1}"
VISION="${VISION:-1}"; P2P="${P2P:-1}"; AR="${AR:-nccl}"; RESTART="${RESTART:-unless-stopped}"
if [[ -z "${THAI_GUARD+x}" ]]; then
  [[ "$CKPT" == g32-th ]] && THAI_GUARD=1 || THAI_GUARD=0
fi
SAMPLING="${SAMPLING:-{\"temperature\":0.7,\"top_p\":0.8,\"top_k\":20\}}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4-x86_64-cu132}"  # tested: vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae

if [[ "$KV" == nvfp4 ]]; then
  CHUNK="${CHUNK:-1104}"
  EMB_HOST="${EMB_HOST:-1}"
  PREFILL_GRAPHS="${PREFILL_GRAPHS:-1,2,4,8,16,32,64,128,272,544,1088,1104}"
  LP_THRESH="${LP_THRESH:-272}"
  if [[ "$SM86_W8" == 1 ]]; then
    UTIL="${UTIL:-0.875}"
  else
    UTIL="${UTIL:-0.965}"
  fi
else
  CHUNK="${CHUNK:-1024}"
  PREFILL_GRAPHS="${PREFILL_GRAPHS:-none}"
  LP_THRESH="${LP_THRESH:-0}"
  if [[ "$SM86_W8" == 1 ]]; then
    UTIL="${UTIL:-0.875}"
    EMB_HOST="${EMB_HOST:-1}"
  else
    UTIL="${UTIL:-0.94}"
    [[ "${EMB_HOST:-0}" == 1 ]] && { echo "EMB_HOST=1 needs KV=nvfp4 or SM86_W8=1"; exit 1; }
    EMB_HOST=0
  fi
fi

CACHE_DIR="${CACHE_DIR:-$HOME/.cache/qwen4-vllm}"
TP=$(awk -F, '{print NF}' <<<"$GPUS")

if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
  if [[ "${DOWNLOAD:-0}" == 1 ]]; then
    hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision "$CKPT" --local-dir "$MODEL_DIR"
  else
    echo "no checkpoint in $MODEL_DIR: set MODEL_DIR, or DOWNLOAD=1 to fetch palmfuture/Qwen4-35B-A3B-GPTQ-Int4 (branch $CKPT, about 66 GB)"; exit 1
  fi
fi
have_group=$(grep -o -E '"group_size": *[0-9]+' "$MODEL_DIR/quantize_config.json" | grep -o -E '[0-9]+$' || true)
if [[ "$have_group" != "$want_group" ]]; then
  echo "$MODEL_DIR holds a group-$have_group build, but CKPT=$CKPT is group $want_group."
  [[ "$have_group" == 128 ]] && echo "It is the g128 build: serve it with CKPT=g128 MODEL_DIR=$MODEL_DIR, or download $CKPT into a new folder."
  [[ "$have_group" == 32 ]] && echo "It is main or g32-th: serve it with CKPT=main (or g32-th) MODEL_DIR=$MODEL_DIR."
  exit 1
fi
if grep -q '"model_type": *"qwen4_exp"' "$MODEL_DIR/config.json"; then
  echo "$MODEL_DIR has the old layout (model_type qwen4_exp). Update it in place:"
  echo "  hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision $CKPT --local-dir $MODEL_DIR --exclude '*.safetensors'"
  [[ "$CKPT" == g32-th ]] && echo "  hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision g32-th --local-dir $MODEL_DIR model-00004-of-00009.safetensors"
  echo "  rm -f $MODEL_DIR/{tokenizer.json,vocab.json,merges.txt,chat_template.jinja}"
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
      --trust-remote-code --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4)
[[ "$KV" != auto ]] && args+=(--kv-cache-dtype "$KV")
if [[ "$MTP" == ak ]]; then
  args+=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"use_local_argmax_reduction":true,"num_speculative_tokens_per_batch_size":[[1,2,3],[3,4,2],[5,8,1]]}')
elif [[ "$MTP" != 0 ]]; then
  args+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true,\"use_local_argmax_reduction\":true}")
fi
if [[ "$VISION" == 1 ]]; then args+=(--mm-processor-kwargs '{"max_pixels":1048576}')
else args+=(--limit-mm-per-prompt '{"image":0,"video":0}'); fi
[[ "$LP_THRESH" != 0 ]] && args+=(--long-prefill-token-threshold "$LP_THRESH")
[[ "$PREFILL_GRAPHS" != none ]] && args+=(--compilation-config "{\"prefill_cudagraph_capture_token_sizes\":[$PREFILL_GRAPHS]}")
[[ "$EMB_HOST" == 1 ]] && args+=(--cpu-offload-gb 0.5 --cpu-offload-params embed_tokens)
[[ "$SAMPLING" != none ]] && args+=(--override-generation-config "$SAMPLING")

env=(-e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${INDEXER_MB:-128}" -e HOME=/cache -e VLLM_CACHE_ROOT=/cache/vllm -e NVIDIA_DISABLE_REQUIRE=1)
mounts=(-v "$MODEL_DIR:/model:ro" -v "$CACHE_DIR:/cache")
PKG=/usr/local/lib/python3.14/dist-packages/vllm
QDIR="$PKG/models/qwen4_exp/nvidia"
SK="$HERE/patches/build/sm86_kernels"

if [[ "$KV" == nvfp4 ]]; then
  [[ -f "$HERE/patches/build/nvfp4/model.py" ]] || "$HERE/patches/apply_nvfp4_patch.sh" "$IMAGE"
  files=(qsa.py ops/qsa.py ops/qsa_nvfp4.py)
  [[ "$EMB_HOST" == 1 && "$SM86_W8" != 1 ]] && files+=(model.py)
  for f in "${files[@]}"; do
    mounts+=(-v "$HERE/patches/build/nvfp4/$f:$QDIR/$f:ro")
  done
fi

if [[ "$SM86_W8" == 1 ]]; then
  if ! ls "$SK/hc_w8/"*.so "$SK/w8a16/"*.so "$SK/ple_fast/"*.so "$SK/mtp_sm86/"*.so >/dev/null 2>&1; then
    SM_ARCH="${SM_ARCH:-sm_86}" "$HERE/patches/build_sm86_kernels.sh" "$IMAGE"
  fi
  env+=(-e PYTHONPATH=/hc_w8:/w8a16:/ple_fast:/mtp_sm86
        -e HC_W8=1 -e GDN_W8=1 -e QSA_W8=1 -e LMHEAD_W8=1
        -e PLE_FAST=1 -e PLE_FAST_THREADS="${PLE_FAST_THREADS:-4}"
        -e MTP_W8=1 -e MTP_FUSED_LMHEAD=1 -e MTP_FUSED_MAX_M="${MTP_FUSED_MAX_M:-2}"
        -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="${ESTIMATE_CUDAGRAPHS:-0}")
  mounts+=(-v "$SK/hc_w8:/hc_w8:ro" -v "$SK/w8a16:/w8a16:ro"
           -v "$SK/ple_fast:/ple_fast:ro" -v "$SK/mtp_sm86:/mtp_sm86:ro"
           -v "$SK/hc_w8/hyperconnection_w8.py:$QDIR/hyperconnection.py:ro"
           -v "$SK/w8a16/qwen4_model_w8.py:$QDIR/model.py:ro"
           -v "$SK/ple_fast/ngram_embedding_fast.py:$QDIR/ngram_embedding.py:ro"
           -v "$SK/mtp_sm86/mtp_w8.py:$QDIR/mtp.py:ro")
fi

if [[ "$MTP" == ak ]]; then
  [[ "$SM86_W8" != 1 ]] && env+=(-e PYTHONPATH=/mtp_sm86) && mounts+=(-v "$HERE/patches/sm86_kernels/mtp_sm86:/mtp_sm86:ro")
  env+=(-e MTP_ADAPTIVE_K=1 -e MTP_AK_LOG_EVERY="${MTP_AK_LOG_EVERY:-500}")
  mounts+=(-v "$HERE/patches/sm86_kernels/mtp_sm86/scheduler_adaptive_k.py:$PKG/v1/core/sched/scheduler.py:ro")
fi

if [[ "$LOOPGUARD" == 1 ]]; then
  mounts+=(-v "$HERE/patches/chat_protocol.py:$PKG/entrypoints/openai/chat_completion/protocol.py:ro")
  env+=(-e 'VLLM_THINKING_SAMPLING_DEFAULTS={"temperature":1.0,"top_p":0.95,"top_k":20}'
        -e 'VLLM_DEFAULT_REPETITION_DETECTION={"min_pattern_size":32,"max_pattern_size":320,"min_count":4}')
fi

if [[ "$THAI_GUARD" == 1 || "$THAI_GUARD" == 2 ]]; then
  mounts+=(-v "$HERE/patches/thai_guard_v2.py:/usr/local/lib/python3.14/dist-packages/thai_guard_v2.py:ro")
  args+=(--logits-processors thai_guard_v2:ThaiGuardV2)
fi

p2plib="${P2P_LIBCUDA:-}"
if [[ "$P2P" == 1 && -n "$p2plib" ]]; then
  drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
  combined="$CACHE_DIR/p2plib-nvfp4-$drv"
  if [[ ! -e "$combined/libnvidia-ptxjitcompiler.so.1" ]]; then
    mkdir -p "$combined"; cp -a "$p2plib"/libcuda.so* "$combined"/
    for lib in libnvidia-ptxjitcompiler.so.1 libnvidia-gpucomp.so.$drv libnvidia-nvvm.so.4; do
      src=$(ldconfig -p | awk -v l="$lib" '$1 == l && !f {print $NF; f = 1}')
      [[ -n "$src" ]] && cp -L "$src" "$combined/$lib"
    done
  fi
  p2plib="$combined"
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
echo "starting $NAME on port $PORT (CKPT=$CKPT MTP=$MTP SM86_W8=$SM86_W8 THAI_GUARD=$THAI_GUARD KV=$KV UTIL=$UTIL MAX_LEN=$MAX_LEN AR=$AR); logs: docker logs -f $NAME"
[[ "${WAIT:-1}" == 1 ]] || exit 0
t0=$(date +%s)
until curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null; do
  docker ps -q -f "name=^${NAME}$" | grep -q . || { echo "container exited:"; docker logs "$NAME" 2>&1 | grep -a -E "Error" | tail -5; exit 1; }
  (( $(date +%s) - t0 > 900 )) && { echo "not ready after 900 s; docker logs $NAME"; exit 1; }
  sleep 5
done
pool=$(docker logs "$NAME" 2>&1 | grep -a -o -E "GPU KV cache size: [0-9,]+ tokens" | tail -1)
echo "ready after $(( $(date +%s) - t0 )) s: http://127.0.0.1:$PORT/v1, model $SERVED, ${pool:-KV pool not logged}"
