# Qwen4-35B-A3B-GPTQ-Int4 on 4x RTX 3060 12 GB

Scripts, patches and test results for serving
**[palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4)**, GPTQ INT4 builds of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), on four 12 GB Ampere cards: **500,000-token context,
8 requests at once, vision on, MTP speculative decoding**. `start.sh` runs exactly the configuration we serve in
production: Qwen4's **NVFP4 KV cache** on these sm_86 cards (vLLM's Qwen4 image plus a patch here), prefill CUDA
graphs and the token embedding in host memory.

| | |
|---|---|
| Model | [huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4), three builds as branches: `main`, `g32-th`, `g128` (below) |
| This repo | [github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) |
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) |
| Hardware tested | 4x RTX 3060 12 GB (sm_86, PCIe, no NVLink), i9-7900X, 32 GB RAM, NVMe, driver 580.173 |

Unofficial community work, not affiliated with Qwen / Alibaba or vLLM.

## Which checkpoint

Pick one with `CKPT=` (default `main`). Each is a branch of the Hugging Face repo and gets its own folder,
`~/models/Qwen4-35B-A3B-GPTQ-Int4-<CKPT>`.

| `CKPT` | What it is | Use it when | Size |
|---|---|---|---|
| **`main`** | Routed experts GPTQ INT4, **group 32**; the MTP layer's experts INT4 too. Closest to BF16: KL 0.084, top-1 93.2% | You want the best general model. The default. | 66.9 GB |
| **`g32-th`** | `main` with a **Thai-tuned `lm_head`** that keeps Chinese, Vietnamese and other-script words out of Thai answers (numbers below). Every other tensor is the same as `main` | Your users write Thai. What we serve in production. | 66.9 GB |
| `g128` | The first release (2026-12-04): group 128, MTP layer BF16. KL 0.109, top-1 92.0% | You already have it, or want 9% more KV pool (888,659 against 814,432 tokens with `start.sh`'s defaults) | 66.2 GB |

Quality against BF16 (80,189 answer tokens in English, Thai, code, math, tool calls and other languages, thinking
on and off; reference: the BF16 model on vLLM on a DGX Spark; ours on 4x RTX 3060 with the NVFP4 KV cache, so the
numbers include the KV format too):

| | `g128` | **`main`** |
|---|---|---|
| Mean KL(BF16 ‖ build) | 0.1086 | **0.0843** |
| Top-1 token agreement | 92.04% | **93.18%** |
| Median KL / tokens with KL < 0.01 | 0.0009 / 63.8% | 0.0006 / 66.1% |
| KL, English / Thai technical / multilingual | 0.162 / 0.084 / 0.145 | 0.131 / 0.062 / 0.103 |
| KL, code / math / tool calls | 0.032 / 0.020 / 0.025 | 0.024 / 0.015 / 0.018 |

Most of the KL comes from a few tokens where BF16 itself is unsure: where BF16 gives its first choice 95% or more
(68% of all tokens), `main` picks another token 0.3% of the time. KL was not measured for `g32-th`, whose head
changes Thai output on purpose.

Thai: 768 four-sentence stories ("เล่าเรื่องสั้นๆ 4 ประโยคเกี่ยวกับ…"), thinking off, at temperature 1.0 / 0.7:

| Stories containing | `g128` | **`g32-th`** |
|---|---|---|
| Chinese / Japanese / Korean / Cyrillic characters | 30 / 6 | **5 / 3** |
| Vietnamese letters | 95 / 54 | **2 / 0** |
| Other scripts (Greek, Arabic, Indic, Lao, …) | 29 / 13 | **0 / 0** |

`main` was not run through this test. `g32-th` still writes about one English word (often a function word such as
"the" or "and") per story at 0.7. Details and a check of `start.sh` with every build: [results/](results/README.md#8-group-32-builds-main-g32-th).

## Results at a glance

`g32-th` as we serve it, `start.sh`'s defaults plus `AR=pcie MAX_LEN=524288` (`main` has the same tensors except
`lm_head`):

| | |
|---|---|
| Decode, 1 / 4 / 8 requests | **133 / 322 / 503 tok/s** |
| Prefill, 36K-token prompt | **~3,490 tok/s** |
| KV cache pool | **816,937 tokens** (NVFP4 KV, MTP=1) |
| Longest prompt tested | 490K tokens: 3 of 3 needles found; 565 s to the first token while 8 other streams kept decoding |
| Checks | tool calls 30/30, JSON mode 18/18, image checks 24/24 |
| Weights on the GPUs | 6.5 GiB a card; the 20B-parameter n-gram table stays on disk, the token embedding in host RAM |

Older measurements (the `g128` build, FP8 KV cache, stock vLLM 0.34.0): [results/](results/README.md).

## Quick start

Requirements: 4 GPUs with 12 GB or more, Docker with the NVIDIA runtime, about 67 GB of NVMe for the checkpoint
(the n-gram table is read from it at run time; keep it on fast storage), the `hf` CLI for the download, about 1 GB of
free host RAM for the pinned embedding.

```bash
git clone https://github.com/palmfuture/Qwen4-35B-A3B-GPTQ-Int4 && cd Qwen4-35B-A3B-GPTQ-Int4
DOWNLOAD=1 ./start.sh                  # main: downloads to ~/models/Qwen4-35B-A3B-GPTQ-Int4-main if missing, port 8000
CKPT=g32-th DOWNLOAD=1 ./start.sh      # the Thai-tuned build instead
./stop.sh                              # stop and remove the container
```

The first start pulls `vllm/vllm-openai:qwen4-x86_64-cu132` and builds the patched files
(`patches/apply_nvfp4_patch.sh`) and compiles kernels, so it takes longer. `start.sh` waits until the server answers
and prints the KV pool:

```
ready after 161 s: http://127.0.0.1:8000/v1, model Qwen4-35B-A3B-GPTQ-Int4, GPU KV cache size: 814,432 tokens
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B-GPTQ-Int4",
  "messages": [{"role": "user", "content": "Explain why the sky is blue in three sentences."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Thinking is on by default (Qwen4 default `reasoning_effort: high`). Turn it off per request with
`"chat_template_kwargs": {"enable_thinking": false}` or `"reasoning_effort": "off"` (`none` is refused).

### Already downloaded `g128`, or switching builds

All three builds share the 41 GB n-gram table (`ple-*.safetensors`), and `g32-th` differs from `main` in one 4 GB
file. `hf download` keeps a file that is already in the folder with the right content, so link what you have
first (same disk; `cp` otherwise):

```bash
mkdir -p ~/models/Qwen4-35B-A3B-GPTQ-Int4-main
ln ~/models/Qwen4-35B-A3B-GPTQ-Int4/ple-*.safetensors ~/models/Qwen4-35B-A3B-GPTQ-Int4-main/   # an older g128 download
DOWNLOAD=1 ./start.sh                  # checks the linked files, fetches the other ~26 GB
```

A download made before `main` moved to group 32 (December 2026) is `g128`. Serve it where it is with
`CKPT=g128 MODEL_DIR=~/models/Qwen4-35B-A3B-GPTQ-Int4 ./start.sh`. `start.sh` reads the group size in the folder and
stops if it is not the build `CKPT` names.

### Options

All are environment variables of `start.sh` (see its header):

| Variable | Default | Notes |
|---|---|---|
| `CKPT` | `main` | `main`, `g32-th` or `g128` (see [Which checkpoint](#which-checkpoint)) |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-GPTQ-Int4-$CKPT` | `DOWNLOAD=1` fetches the `CKPT` branch if missing |
| `PORT`, `NAME`, `SERVED` | `8000`, `qwen4`, `Qwen4-35B-A3B-GPTQ-Int4` | |
| `GPUS` | `0,1,2,3` | tensor parallel size = number of cards |
| `MTP` | `1` | `0`: bigger KV pool, ~30% slower at 1 request; `3` was slower than `1` under load |
| `MAX_LEN`, `MAX_SEQS` | `500000`, `8` | |
| `KV` | `nvfp4` | Qwen4's NVFP4 KV cache (see [NVFP4 KV cache](#nvfp4-kv-cache)). `fp8` / `auto` (BF16) run stock `vllm/vllm-openai:v0.34.0`: fully tested with `g128`; `main` loads and answers there too (MTP on, pool 527,484) |
| `CHUNK`, `UTIL` | `1104`, `0.965` (`fp8`: `1024`, `0.94`) | tested together with the prefill graphs |
| `PREFILL_GRAPHS` | `1,2,4,…,1024,1088,1104` (`fp8`: `none`) | prefill CUDA graph sizes; `none` turns them off |
| `EMB_HOST` | `1` (`fp8`: `0`) | token embedding in pinned host memory |
| `SAMPLING` | `{"temperature":0.7,"top_p":0.8,"top_k":20}` | for requests that send none; `none` keeps the checkpoint's 1.0 / 0.95 / 20 |
| `VISION` | `1` | `0` frees a little memory |
| `P2P` | `1` | NCCL over PCIe peer-to-peer. GeForce drivers block P2P; `P2P_LIBCUDA=<dir>` mounts a P2P-enabled `libcuda.so.1`. Without P2P set `P2P=0`. |
| `AR` | `nccl` | `pcie`: FlashInfer's PCIe IPC all-reduce for decode-size batches, +9% at 1 request (needs P2P; builds the patch on first use). Production runs `pcie`. |
| `RESTART` | `unless-stopped` | docker restart policy |

Our production server is `CKPT=g32-th AR=pcie MAX_LEN=524288 P2P_LIBCUDA=<our P2P libcuda>` with everything else
at the defaults: `DRY_RUN=1 ./start.sh` prints the `docker run` command, and for that setting it has the same image,
flags, environment and patched files as the running container (which also passes `--dtype bfloat16`, the
checkpoint's own dtype).

## Why these flags

Every one was measured on this box (see [results/](results/README.md)):

| Flag | Why |
|---|---|
| `--enable-expert-parallel` | **Required at TP4.** vLLM's 4-bit Marlin MoE gives wrong results when each expert is sliced four ways (128 of 512 rows a card, a single 128-group): per-token log-prob error 0.099 on a 4-layer test against 0.014-0.021 for TP1 or expert parallel; over 40 layers Thai answers fell apart. With expert parallel each card holds 64 whole experts. |
| `--engram-config '{"disk_offload":true}'` | The 41 GB n-gram (PLE) table is read from the checkpoint files each step: no GPU memory, no pinned RAM. |
| `--kv-cache-dtype nvfp4` | The KV format Qwen4 was trained for: 1.6x the FP8 pool at the same speed (see below). |
| `--disable-extensible-kv-cache` | vLLM 0.34's default extensible cache held back 1.55 GiB a card for activations; the KV got 2.2 of 4.6 free GiB. Off: 357K → 663K tokens. |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` | The sparse-attention indexer allocates this (512 MiB by default) at every prefill step; with the default a 250K prompt ran out of memory. 128 is enough because it scores in chunks. |
| `--compilation-config '{"prefill_cudagraph_capture_token_sizes":[…,1104]}'` | vLLM captures prefill steps up to 32 tokens only. Each eager step spends ~190 ms of CPU launching kernels, so a 64-token step took 137 ms for ~30 ms of GPU work. With graphs up to 1104 tokens: 36K prefill 2,442-2,525 → 3,470-3,517 tok/s, a 490K prompt beside 8 streams 622 → 546 s. |
| `--max-num-batched-tokens 1104` | The 1,088-token block of the hybrid KV layout plus 16 decode tokens, so a prompt no longer goes in as 1024 + 64. |
| `--gpu-memory-utilization 0.965` | The prefill graphs use 0.34 GiB a card, but vLLM's estimate holds back 1.07 GiB; 0.965 (from 0.94) gives that back. Peak at a 490K prompt: 11,839 of 12,288 MiB a card. |
| `--cpu-offload-gb 0.5 --cpu-offload-params embed_tokens` | The token embedding (0.24 GiB a card) stays in pinned host memory and the GPU reads the rows it needs in place (UVA): +7% KV pool, decode, prefill and image times unchanged. Needs the `model.py` part of the patch. |
| MTP=1, `index_share_for_mtp_iteration` | +45% at 1 request over no MTP. In `main` / `g32-th` the MTP layer's experts are INT4 (0.28 GiB a card back to the KV cache, draft acceptance unchanged). |
| `--override-generation-config` 0.7 / 0.8 / 20 | The checkpoint's own default is 1.0 / 0.95 / 20, where 4.6% of Thai stories mixed in other scripts against 0.4% (`g128`). |
| `--mm-processor-kwargs '{"max_pixels":1048576}'` | Smaller image for vLLM's memory profiling, less memory held for vision. |
| `--tool-call-parser qwen3_coder --reasoning-parser qwen3` | vLLM has no `qwen4` parsers yet; Qwen4 uses the same `<tool_call>` XML and `<think>` format. |

## NVFP4 KV cache

Qwen4 was trained with quantization-aware training for an NVFP4 KV cache: 144 bytes per head and token (E2M1 values
with one E4M3 scale per 16) against 256 for FP8. vLLM serves it in its Qwen4 image (`vllm/vllm-openai:qwen4-x86_64-cu132`,
from [#71659](https://github.com/vllm-project/vllm/pull/71659)) on sm_89 and newer only.
[`patches/vllm-qwen4-nvfp4-sm86.patch`](patches/vllm-qwen4-nvfp4-sm86.patch) adds a path for sm_80/86. `start.sh`
uses it by default: it builds the patched files on first use (`patches/apply_nvfp4_patch.sh` copies four files out of
the image, patches them and checks their sha256) and mounts them read-only.

```bash
AR=pcie P2P_LIBCUDA=/path/to/p2p-libcuda ./start.sh    # or P2P=0 ./start.sh without a P2P driver
```

| 4x RTX 3060, MTP=1, `AR=pcie` | KV pool | 1 / 4 / 8 requests, tok/s | 490K needle |
|---|---|---|---|
| `g128`, FP8, v0.34.0, 1024 / 0.94 (2026-12-04) | 572,938 | 131-137 / 305-323 / 496-504 | 3/3, 233 s |
| `g128`, NVFP4, Qwen4 image, 1024 / 0.94 (2026-12-04) | 906,185 | 126-134 / 283-307 / 490-492 | 3/3, 236 s |
| `g128`, NVFP4, current defaults, 500K (2026-12-07) | 888,659 | 126 / 312 / 488 | |
| **`g32-th`, NVFP4, current defaults, 524K** | **816,937** | **133 / 322 / 503** | 3/3, 565 s |

Group 32 stores four times as many scales: at the same settings a `g128` build with INT4 MTP experts had a 15%
larger pool (963,779). The
needle times are not comparable: the last row kept 8 streams decoding through the whole 490K prefill.

Quality against FP8 KV on the same weights (`g128`): NLL +0.006, 91.2% top-1 agreement; no significant difference
in a Thai script-mixing test. Details: [results/](results/README.md#7-nvfp4-kv-cache-kvnvfp4).

What the patch changes (4 files of `vllm/models/qwen4_exp/nvidia/`):

- `ops/qsa_nvfp4.py`: below sm_89 the cache writer encodes each group's E4M3 scale in integer arithmetic (round to
  nearest even), because Triton has no fp8e4nv conversion there. Same bytes as on newer cards.
- `ops/qsa.py`: a split-K sparse-attention kernel for NVFP4 rows. A byte holds dims 2i and 2i+1, so Q, K, V and the
  output are handled as even and odd halves (QK^T is two dot products, PV two accumulators), and each E2M1 nibble
  becomes an exact fp16 with a shift and a bitcast, times its scale in fp16. Each scale byte is loaded once per 16
  values, and prefill runs at 128 rows / 4 warps / 1 stage on these cards (+5-7% prefill against the first
  version). Test: `bench/nvfp4_unit_test.py`; timing: `bench/nvfp4_kernel_bench.py`.
- `qsa.py`: lets sm_80/86 use that kernel, and accepts the `Qwen4Exp` architecture name this checkpoint's config
  uses (it was prepared for vLLM 0.34, which has no `Qwen4Moe` name).
- `model.py`: hands the token embedding to vLLM's weight offloader (which wraps only decoder layers and vision
  towers), so `--cpu-offload-params embed_tokens` can keep it in host memory. Without that flag nothing changes.

An older build of the patched files (without `patches/build/nvfp4/model.py`) is rebuilt on the next start.

Caveats:

- The Qwen4 image is built for CUDA 13.2; `start.sh` sets `NVIDIA_DISABLE_REQUIRE=1` so it starts on an older
  driver (tested: 580.173, CUDA 13.0, which runs it under CUDA minor-version compatibility).
- With `P2P_LIBCUDA`, the image's library cache would hand the workers its CUDA 13.2 PTX JIT compiler next to your
  driver's `libcuda`, and they crash in `cudaGetDeviceCount`. `start.sh` copies your driver's JIT, gpucomp and nvvm
  libraries next to the P2P `libcuda` (once, into `$CACHE_DIR/p2plib-nvfp4-<driver>`). After a driver update, rebuild
  your P2P `libcuda`.
- The patch is for that image (`sha256:5db74326...`); `apply_nvfp4_patch.sh` warns if the stock files differ.

## Known limits

- There is no `model-00002-of-0000N.safetensors` in any branch, and that's intentional: `model.safetensors.index.json`
  is the source of truth and lists every tensor without it. GPTQModel's shard 00002 held only the n-gram table merged
  into one 41 GB tensor; vLLM reads the table as 128 shards, so that file was replaced by Qwen's original shards
  (`ple-*.safetensors`).
- SGLang (not tested by us): leave `--moe-runner-backend` on `auto` (its GPTQ MoE runner asserts it and picks
  `gptq_marlin`). In `g128` the MTP layer is BF16, and SGLang's GPTQ-Marlin config builds every fused-MoE layer for
  INT4 regardless of `dynamic` exclusions (SGLang main, 2026-12-06), so MTP (NEXTN) cannot load there; run it without
  speculative decoding. In `main` / `g32-th` the MTP experts are INT4, which may remove that obstacle; untested.
- `/v1/systemone`, `/v1/decisions` (501) and `/generative_scoring` (404) are not available for this architecture.
- `prompt_logprobs` on a long prompt can run a 12 GB card out of memory (full-vocab logits of a whole prefill chunk);
  start a scoring server with `CHUNK=256 PREFILL_GRAPHS=none`.
- While one very long prompt prefills, other requests slow down a lot.
- The PCIe IPC all-reduce (`AR=pcie`) spins without a timeout: a hang leaves the container "Up". Tuning a
  1024-token prefill workspace hung on our cards, so `start.sh` uses it for decode-size batches only.
- Tested only on RTX 3060 with `vllm/vllm-openai:qwen4-x86_64-cu132`
  (`sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`) and, for `KV=fp8`,
  `vllm/vllm-openai:v0.34.0` (`sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`).

## Related

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): the base model and Qwen's FP8 release.
- [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090): the same model on 2x RTX 3090 (TP2, NVLink), data-free INT4, FP8 n-gram table, a DFlash2 drafter patch. Our needle test comes from there.
- [vllm-project/vllm](https://github.com/vllm-project/vllm) (Qwen4 support and its NVFP4 KV cache: [#71659](https://github.com/vllm-project/vllm/pull/71659)).

## License

Scripts and patches in this repo: Apache-2.0 (the patches modify vLLM files, Apache-2.0, copyright the vLLM
contributors; `bench/needle.py` is MIT, from tonyd2wild/Qwen4-35B-A3B-RTX3090). The model weights are a derivative
of Qwen/Qwen4-35B-A3B under Apache-2.0.
