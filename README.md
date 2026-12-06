# Qwen4-35B-A3B-GPTQ-Int4 on 4x RTX 3060 12 GB (vLLM 0.34.0)

Scripts, patches and test results for serving
**[palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4)**, a GPTQ INT4 build of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), with the stock `vllm/vllm-openai:v0.34.0` image on
four 12 GB Ampere cards: **500,000-token context, 8 requests at once, vision on, MTP speculative decoding**.
Optional: Qwen4's **NVFP4 KV cache** on these sm_86 cards (`KV=nvfp4`, vLLM's Qwen4 image plus a patch here),
about 1.6x the KV pool at the same speed.

| | |
|---|---|
| Model | [huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) (62 GB: 25 GB model tensors + 41 GB n-gram table; there is no `model-00002-of-00008.safetensors`, by design, see below) |
| This repo | [github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) |
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| Hardware tested | 4x RTX 3060 12 GB (sm_86, PCIe, no NVLink), i9-7900X, 32 GB RAM, NVMe, driver 580.173 |

Unofficial community work, not affiliated with Qwen / Alibaba or vLLM.

## Results at a glance

| | |
|---|---|
| Decode, 1 / 4 / 8 requests | **131-137 / 305-323 / 496-504 tok/s** (`AR=pcie`); 119-126 / 303-305 / 443-469 with plain NCCL |
| KV cache pool | **572,938 tokens** (FP8 KV, MTP=1); about 740K with `MTP=0`; **906,185 with `KV=nvfp4`** (same speed, 490K needle 3/3 in 236 s) |
| Longest prompt tested | 490,090 tokens: 3 of 3 needles found in 233 s while 8-request batches ran; peak 11,647 MiB a card |
| Quality vs BF16 (Thai) | NLL +0.007, 87.2% top-1 agreement (plain RTN INT4: +0.038, 84.9%) |
| Weights on the GPUs | 6.2 GiB a card; the 20B-parameter n-gram table stays on disk |

Details and raw files: [results/](results/README.md).

## Quick start

Requirements: 4 GPUs with 12 GB or more, Docker with the NVIDIA runtime, about 65 GB of NVMe for the checkpoint
(the n-gram table is read from it at run time; keep it on fast storage), the `hf` CLI for the download.

```bash
git clone https://github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4 && cd Qwen4-35B-A3B-GPTQ-Int4
DOWNLOAD=1 ./start.sh          # downloads to ~/models/Qwen4-35B-A3B-GPTQ-Int4 if missing, then starts on port 8000
./stop.sh                      # stop and remove the container
```

`start.sh` waits until the server answers (about 2.5 minutes after the first start) and prints the KV pool:

```
ready after 141 s: http://127.0.0.1:8000/v1, model Qwen4-35B-A3B-GPTQ-Int4, GPU KV cache size: 572,938 tokens
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B-GPTQ-Int4",
  "messages": [{"role": "user", "content": "Explain why the sky is blue in three sentences."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Thinking is on by default (Qwen4 default `reasoning_effort: high`). Turn it off per request with
`"chat_template_kwargs": {"enable_thinking": false}` or `"reasoning_effort": "off"` (`none` is refused by vLLM 0.34).

### Options

All are environment variables of `start.sh` (see its header):

| Variable | Default | Notes |
|---|---|---|
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-GPTQ-Int4` | `DOWNLOAD=1` fetches it if missing |
| `PORT`, `NAME`, `SERVED` | `8000`, `qwen4`, `Qwen4-35B-A3B-GPTQ-Int4` | |
| `GPUS` | `0,1,2,3` | tensor parallel size = number of cards |
| `MTP` | `1` | `0`: bigger KV pool (~740K), ~30% slower at 1 request; `3` was slower than `1` under load |
| `MAX_LEN`, `MAX_SEQS`, `CHUNK`, `UTIL` | `500000`, `8`, `1024`, `0.94` | tested together; see "Why these flags" |
| `KV` | `fp8` | `nvfp4`: Qwen4's NVFP4 KV cache, 1.6x the pool (see [NVFP4 KV cache](#nvfp4-kv-cache-kvnvfp4)); `auto` = BF16 KV, 1.75x smaller pool |
| `VISION` | `1` | `0` frees a little memory |
| `P2P` | `1` | NCCL over PCIe peer-to-peer. GeForce drivers block P2P; `P2P_LIBCUDA=<dir>` mounts a P2P-enabled `libcuda.so.1`. Without P2P set `P2P=0`. |
| `AR` | `nccl` | `pcie`: FlashInfer's PCIe IPC all-reduce for decode-size batches, +9% at 1 request (needs P2P; builds the patch on first use) |
| `RESTART` | `unless-stopped` | docker restart policy |

## Why these flags

Every one was measured on this box (see [results/](results/README.md)):

| Flag | Why |
|---|---|
| `--enable-expert-parallel` | **Required at TP4.** vLLM 0.34's 4-bit Marlin MoE gives wrong results when each expert is sliced four ways (128 of 512 rows a card, a single 128-group): per-token log-prob error 0.099 on a 4-layer test against 0.014-0.021 for TP1 or expert parallel; over 40 layers Thai answers fell apart. With expert parallel each card holds 64 whole experts. |
| `--engram-config '{"disk_offload":true}'` | The 41 GB n-gram (PLE) table is read from the checkpoint files each step: no GPU memory, no pinned RAM. |
| `--kv-cache-dtype fp8` | 1.75x the BF16 pool; quality within noise in our checks. |
| `--disable-extensible-kv-cache` | vLLM 0.34's default extensible cache held back 1.55 GiB a card for activations; the KV got 2.2 of 4.6 free GiB. Off: 357K → 663K tokens. |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` | The sparse-attention indexer allocates this (512 MiB by default) at every prefill step; with the default a 250K prompt ran out of memory. 128 is enough because it scores in chunks. |
| `--gpu-memory-utilization 0.94`, `--max-num-batched-tokens 1024` | Highest values that passed the 490K needle with 8 requests running. |
| MTP=1, `index_share_for_mtp_iteration` | 75% of drafts accepted; +45% at 1 request over no MTP. |
| `--mm-processor-kwargs '{"max_pixels":1048576}'` | Smaller image for vLLM's memory profiling, less memory held for vision. |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | vLLM 0.34 has no `qwen4` parsers; Qwen4 uses the same `<tool_call>` XML and `<think>` format. |

## NVFP4 KV cache (`KV=nvfp4`)

Qwen4 was trained with quantization-aware training for an NVFP4 KV cache: 144 bytes per head and token (E2M1 values
with one E4M3 scale per 16) against 256 for FP8. vLLM serves it in its Qwen4 image (`vllm/vllm-openai:qwen4-x86_64-cu132`,
from [#71659](https://github.com/vllm-project/vllm/pull/71659)) on sm_89 and newer only.
[`patches/vllm-qwen4-nvfp4-sm86.patch`](patches/vllm-qwen4-nvfp4-sm86.patch) adds a path for sm_80/86:

```bash
KV=nvfp4 AR=pcie P2P_LIBCUDA=/path/to/p2p-libcuda ./start.sh    # or KV=nvfp4 P2P=0 ./start.sh without a P2P driver
```

`start.sh` then uses the Qwen4 image, builds the patched files on first use (`patches/apply_nvfp4_patch.sh` copies
three files out of the image, patches them and checks their sha256) and mounts them read-only.

| 4x RTX 3060, 500K context, 8 requests, MTP=1 | KV pool | 1 / 4 / 8 requests, tok/s | 490K needle |
|---|---|---|---|
| FP8, v0.34.0, `AR=pcie` (default) | 572,938 | 131-137 / 305-323 / 496-504 | 3/3, 233 s |
| **NVFP4, Qwen4 image, `AR=pcie`** | **906,185** | 126-134 / 283-307 / 490-492 | 3/3, 236 s |

Quality against FP8 KV on the same weights: NLL +0.006, 91.2% top-1 agreement; no significant difference in a Thai
script-mixing test. Details: [results/](results/README.md#7-nvfp4-kv-cache-kvnvfp4).

What the patch changes (3 files of `vllm/models/qwen4_exp/nvidia/`):

- `ops/qsa_nvfp4.py`: below sm_89 the cache writer encodes each group's E4M3 scale in integer arithmetic (round to
  nearest even), because Triton has no fp8e4nv conversion there. Same bytes as on newer cards.
- `ops/qsa.py`: a split-K sparse-attention kernel for NVFP4 rows. A byte holds dims 2i and 2i+1, so Q, K, V and the
  output are handled as even and odd halves (QK^T is two dot products, PV two accumulators), and each E2M1 nibble
  becomes an exact fp16 with a shift and a bitcast, times its scale in fp16. Test: `bench/nvfp4_unit_test.py`;
  timing: `bench/nvfp4_kernel_bench.py`.
- `qsa.py`: lets sm_80/86 use that kernel, and accepts the `Qwen4Exp` architecture name this checkpoint's config
  uses (it was prepared for vLLM 0.34, which has no `Qwen4Moe` name).

Caveats:

- The Qwen4 image is built for CUDA 13.2; `start.sh` sets `NVIDIA_DISABLE_REQUIRE=1` so it starts on an older
  driver (tested: 580.173, CUDA 13.0, which runs it under CUDA minor-version compatibility).
- With `P2P_LIBCUDA`, the image's library cache would hand the workers its CUDA 13.2 PTX JIT compiler next to your
  driver's `libcuda`, and they crash in `cudaGetDeviceCount`. `start.sh` copies your driver's JIT, gpucomp and nvvm
  libraries next to the P2P `libcuda` (once, into `$CACHE_DIR/p2plib-nvfp4-<driver>`). After a driver update, rebuild
  your P2P `libcuda`.
- The patch is for that image (`sha256:5db74326...`); `apply_nvfp4_patch.sh` warns if the stock files differ.

## Known limits

- There is no `model-00002-of-00008.safetensors` in the model repo, and that's intentional: `model.safetensors.index.json`
  is the source of truth and lists all 124,266 tensors without it. GPTQModel's shard 00002 held only the n-gram
  table merged into one 41 GB tensor; vLLM reads the table as 128 shards, so that file was replaced by Qwen's original
  shards (`ple-*.safetensors`). The other shard names were kept so existing downloads stay valid.
- SGLang (not tested by us): leave `--moe-runner-backend` on `auto` (its GPTQ MoE runner asserts it and picks `gptq_marlin`). MTP (NEXTN) does
  not work on SGLang yet: the MTP layer is BF16 and excluded in `quantize_config.json` (`-:.*mtp.*`), but SGLang's
  GPTQ-Marlin config builds every fused-MoE layer for INT4 regardless of `dynamic` exclusions (SGLang main,
  2026-12-06). No config change works around it; run SGLang without speculative decoding.
- `/v1/systemone`, `/v1/decisions` (501) and `/generative_scoring` (404) are not available for this architecture in vLLM 0.34.
- `prompt_logprobs` on a long prompt can run a 12 GB card out of memory (full-vocab logits of a 1024-token chunk);
  start a scoring server with `CHUNK=256`.
- While one very long prompt prefills, other requests slow down a lot (8 streams got ~14 tok/s in total during a
  490K prefill).
- The PCIe IPC all-reduce (`AR=pcie`) spins without a timeout: a hang leaves the container "Up". Tuning a
  1024-token prefill workspace hung on our cards, so `start.sh` uses it for decode-size batches only.
- Tested only on RTX 3060 with `vllm/vllm-openai:v0.34.0`
  (`sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`) and, for `KV=nvfp4`,
  `vllm/vllm-openai:qwen4-x86_64-cu132` (`sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`).

## Related

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): the base model and Qwen's FP8 release.
- [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090): the same model on 2x RTX 3090 (TP2, NVLink), data-free INT4, FP8 n-gram table, a DFlash2 drafter patch. Our needle test comes from there.
- [vllm-project/vllm](https://github.com/vllm-project/vllm) (Qwen4 support and its NVFP4 KV cache: [#71659](https://github.com/vllm-project/vllm/pull/71659)).

## License

Scripts and patches in this repo: Apache-2.0 (the patches modify vLLM files, Apache-2.0, copyright the vLLM
contributors; `bench/needle.py` is MIT, from tonyd2wild/Qwen4-35B-A3B-RTX3090). The model weights are a derivative
of Qwen/Qwen4-35B-A3B under Apache-2.0.
