# Qwen4-35B-A3B-GPTQ-Int4 on 4x RTX 3060 12 GB

Scripts, patches and test results for serving
**[palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4)**, GPTQ INT4 builds of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), on four 12 GB Ampere cards: **500,000-token context,
8 requests at once, vision on, MTP speculative decoding**. `start.sh` runs exactly the configuration we serve in
production (`mtp_ak_v2`): Qwen4's **NVFP4 KV cache** on these sm_86 cards, **on-the-fly sm_86 W8A16 dense kernels**
(hyper-connections, GDN, QSA, `lm_head`, MTP), a multi-threaded C++ PLE reader, a zero-expf fused MTP `lm_head`
argmax kernel (62,080x less TP=4 `all_gather` traffic), **zero-sync Adaptive `k=1..3` speculative decoding**,
12 trimmed prefill CUDA graphs + `--long-prefill-token-threshold 272`, token embedding in host memory, a thinking
repetition loop guard, and `ThaiGuardV2` (default on for `g32-th`). Every branch uses Qwen's native release layout,
so vLLM uses Qwen's tiktoken tokenizer and native chat encoder (`--trust-remote-code`, the `qwen4` parsers).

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
| **`g32-th`** | `main` with the **production `h1` Thai-tuned `lm_head`** (paired with `ThaiGuardV2` by default in `start.sh`). Every other tensor is the same as `main` | Your users write Thai. What we serve in production. | 66.9 GB |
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
(68% of all tokens), `main` picks another token 0.3% of the time. With on-the-fly sm_86 W8A16 (`SM86_W8=1`, INT8 g128 on `HC`, `GDN`, `QSA`, `lm_head` — no disk weights modified),
mean KL on `main` moves only **+0.0012** (`0.0843 -> 0.0855`, top-1 `93.18% -> 93.02%`) while freeing **0.74 GiB/GPU**
and speeding up 1-stream decode by +34% to +42%. KL was not measured for `g32-th`, whose head changes Thai output on
purpose.

Thai: 768 four-sentence stories ("เล่าเรื่องสั้นๆ 4 ประโยคเกี่ยวกับ…"), thinking off, at temperature 1.0 / 0.7:

| Stories containing | `g128` | **`g32-th`** |
|---|---|---|
| Chinese / Japanese / Korean / Cyrillic characters | 30 / 6 | **5 / 3** |
| Vietnamese letters | 95 / 54 | **2 / 0** |
| Other scripts (Greek, Arabic, Indic, Lao, …) | 29 / 13 | **0 / 0** |

`main` was not run through this test. With the updated `h1` head + `ThaiGuardV2` (`THAI_GUARD=1`, default for
`CKPT=g32-th`), English drift in Thai stories drops 90-95% at T0.7 (N=256): **0 English function words**, **0**
non-Thai or English-sentence stories, **0.39%** glued Latin (1/256), **0.24** English words/story, and **0**
CJK/Vietnamese/other/U+FFFD. Details: [results/](results/README.md#8-group-32-builds-main-g32-th).

## Results at a glance

`g32-th` as we serve it in production (`mtp_ak_v2`: `start.sh` defaults with `CKPT=g32-th AR=pcie MAX_LEN=524288`;
`main` has identical tensors except `lm_head`, and `g128` runs the same stack):

| | |
|---|---|
| Decode, 1 / 4 / 8 requests (code) | **235 / 456 / 602 tok/s** (Adaptive MTP `k=1..3`) |
| Decode, 1 / 4 / 8 requests (English) | **162 / 372 / 534 tok/s** |
| Decode, 1 / 4 / 8 requests (Thai) | **145 / 320 / 484 tok/s** |
| Solo 36K-token prefill | **3,560 tok/s** (TTFT 10.06 s) |
| 2-stream decode during 100K prefill | **22.9 tok/s** (max stall **165 ms**, vs 11.5 tok/s / 341 ms without `LP_THRESH=272`) |
| KV cache pool | **895,027 tokens** (NVFP4 KV, `UTIL=0.875`, free VRAM `358-466 MiB` after boot / `224-332 MiB` after 490K) |
| Longest prompt tested | **490K tokens** (`489,971` prompt tokens + 8 concurrent streams): **3/3 needles**, TTFT `431.5 s`, concurrent decode `196.6 tok/s`, 0 OOM |
| Checks & quality | KL vs BF16 **0.0855** (`+0.0012`), top-1 **93.02%**; tools 10/10, JSON 6/6, vision 5/5, loop guard pass, 0 errors |
| Weights on the GPUs | **5.77 GiB / card** (on-the-fly sm_86 W8A16); 20B n-gram table on disk, token embedding in host RAM |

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

The first start pulls `vllm/vllm-openai:qwen4-x86_64-cu132`, builds the NVFP4 patch
(`patches/apply_nvfp4_patch.sh`), and compiles the four sm_86 native extensions inside Docker
(`patches/build_sm86_kernels.sh`, ~12 s, no host `nvcc` needed). `start.sh` waits until the server answers and prints
the KV pool:

```
ready after 141 s: http://127.0.0.1:8000/v1, model Qwen4-35B-A3B-GPTQ-Int4, GPU KV cache size: 895,027 tokens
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

### Updating a download made before 2026-12-08

Until 2026-12-08 every branch declared `qwen4_exp` (the name vLLM 0.34.0 knew) and carried a `tokenizer.json` that
transformers had re-written. With that model type transformers builds its Qwen3.5 tokenizer, which splits some words
differently from Qwen4's own (" สัปดาห์": 3 tokens instead of 1; 19 of 6,276 test texts differ). The branches now
carry Qwen's layout: its `config.json` (+ our `quantization_config`), tiktoken tokenizer, chat encoder and processor as
remote code, and `tokenizer-compat/`. The weights are unchanged, so update in place:

```bash
# main or g128 (small files only, weights unchanged)
hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision main --local-dir <your folder> --exclude "*.safetensors"
rm -f <your folder>/{tokenizer.json,vocab.json,merges.txt,chat_template.jinja}

# g32-th (small files + updated production h1 lm_head shard, 4.0 GB)
hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision g32-th --local-dir <your folder> --exclude "*.safetensors"
hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 --revision g32-th --local-dir <your folder> model-00004-of-00009.safetensors
rm -f <your folder>/{tokenizer.json,vocab.json,merges.txt,chat_template.jinja}
```

`start.sh` stops with these two commands when it finds the old layout.

### Options

All are environment variables of `start.sh` (see its header):

| Variable | Default | Notes |
|---|---|---|
| `CKPT` | `main` | `main`, `g32-th` or `g128` (see [Which checkpoint](#which-checkpoint)) |
| `MODEL_DIR` | `~/models/Qwen4-35B-A3B-GPTQ-Int4-$CKPT` | `DOWNLOAD=1` fetches the `CKPT` branch if missing |
| `PORT`, `NAME`, `SERVED` | `8000`, `qwen4`, `Qwen4-35B-A3B-GPTQ-Int4` | |
| `GPUS` | `0,1,2,3` | tensor parallel size = number of cards |
| `MTP` | `ak` | `ak`: zero-sync Adaptive `k=1..3` (`code->k3 235 tok/s`, `en->k2/k1`, `th/8-st->k1`); `1`/`2`/`3`: fixed `k`; `0`: off |
| `SM86_W8` | `1` | on-the-fly sm_86 INT8 g128 kernels (`HC`, `GDN`, `QSA`, `lm_head`, `MTP`) + C++ PLE reader + fused MTP argmax (`build_sm86_kernels.sh`); `0` reverts to BF16 dense |
| `SM_ARCH` | `sm_86` | CUDA arch passed to `nvcc` by `patches/build_sm86_kernels.sh` |
| `MAX_LEN`, `MAX_SEQS` | `500000`, `8` | |
| `KV` | `nvfp4` | Qwen4's NVFP4 KV cache (see [NVFP4 KV cache](#nvfp4-kv-cache)). `fp8` / `auto` (BF16) run on the same image without the NVFP4 patch |
| `CHUNK`, `UTIL` | `1104`, `0.875` (`SM86_W8=0`: `0.965`) | with `ESTIMATE_CUDAGRAPHS=0`, `0.875` gives `895K` KV and `224-332 MiB` free VRAM after 490K peak |
| `PREFILL_GRAPHS` | `1,2,4,8,16,32,64,128,272,544,1088,1104` (`fp8`: `none`) | 12 trimmed prefill CUDA graph buckets aligned with `LP_THRESH=272`; `none` turns them off |
| `LP_THRESH` | `272` (`fp8`: `0`) | `--long-prefill-token-threshold` for smooth decode/prefill interleaving (`2.0x` decode during 100K prefill, `-52%` max stall) |
| `EMB_HOST` | `1` | token embedding (`0.24 GiB/card`) in pinned host memory (UVA) |
| `LOOPGUARD` | `1` | thinking sampling defaults (`1.0/0.95/20`) + repetition loop guard (`32-320` tok x 4 -> `finish_reason: repetition`) |
| `THAI_GUARD` | `g32-th`: `1`, `main`/`g128`: `0` | `ThaiGuardV2` (v2.1) logits processor (`strict_thai` vs `tech_thai`, code-prefix guard, off inside `<think>`/`<tool_call>`) |
| `SAMPLING` | `{"temperature":0.7,"top_p":0.8,"top_k":20}` | non-thinking default for requests that send none; `none` keeps the checkpoint's `1.0 / 0.95 / 20` |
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
| `--trust-remote-code --tool-call-parser qwen4 --reasoning-parser qwen4` | The checkpoint is laid out as Qwen's release: vLLM's Qwen4 image then picks tokenizer mode `qwen4`, i.e. Qwen's tiktoken tokenizer and native chat encoder (remote code from Qwen's repo, no network access), and the `qwen4` parsers read its tool calls and reasoning. |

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

## Production sm_86 kernels & runtime patches (`SM86_W8=1`)

All source files live in `patches/sm86_kernels/`, `patches/thai_guard_v2.py`, and `patches/chat_protocol.py`.
`start.sh` compiles the four native extensions inside `vllm/vllm-openai:qwen4-x86_64-cu132` into `patches/build/sm86_kernels/`
on first use (`patches/build_sm86_kernels.sh`, no host CUDA toolkit required). No checkpoint weights on disk are modified.

- **`hc_w8/` (`hc_w8_sm86_cuda.cu`, `hc_w8_sm86.py`, `hyperconnection_w8.py`):** On-the-fly INT8 g128 quantization +
  fused sm_86 CUDA decode kernels (`W8_down_inject + silu`, `W8_up + sigmoid + 4-stream mean`), Triton `tl.dot` for
  medium batches, and `dequant + cuBLAS` for large prefill (`M>=200`). Frees `0.32 GiB/GPU`.
- **`w8a16/` (`w8a16_sm86_cuda.cu`, `w8a16_sm86.py`, `qwen4_model_w8.py`):** Universal sm_86 W8A16 INT8 g128 attached
  to GDN linear attention (`60` layers), QSA self-attention (`20` layers), and `lm_head`, plus the `embed_tokens` host
  offload hook (`EMB_HOST=1`). Frees an additional `0.42 GiB/GPU` (`-0.74 GiB/GPU` total) with only `+0.0012` KL delta.
- **`ple_fast/` (`ple_fast_pread.cpp`, `ngram_embedding_fast.py`):** Multi-threaded C++ `pread` pool (`PLE_FAST_THREADS=4`)
  replacing single-threaded Python disk reads for the 20B PLE n-gram table (`3.4x-6.9x` faster table reads).
- **`mtp_sm86/` (`mtp_sm86_cuda.cu`, `mtp_sm86.py`, `mtp_w8.py`, `adaptive_k_scheduler.py`, `scheduler_adaptive_k.py`):**
  W8A16 on MTP dense projections, zero-expf fused `ArgmaxOnly` sm_86 CUDA `lm_head` (`M<=2`) + Triton W8A16 local max
  (`M>=3`) reducing TP=4 `all_gather` traffic by 62,080x (8 bytes/token), plus a zero-sync per-request geometric-EMA
  Adaptive `k=1..3` scheduler that stays on full CUDA graphs.
- **`thai_guard_v2.py` & `chat_protocol.py`:** `ThaiGuardV2` (v2.1) logits processor (`THAI_GUARD=1`, default for
  `CKPT=g32-th`) and server-side thinking sampling defaults + repetition loop guard (`LOOPGUARD=1`).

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
  (`sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae`). Stock vLLM 0.34.0 does not load
  Qwen's layout (`qwen4_moe`); the 2026-12-04 measurements with it are kept in results/ for reference.

## Related

- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8): the base model and Qwen's FP8 release.
- [tonyd2wild/Qwen4-35B-A3B-RTX3090](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090): the same model on 2x RTX 3090 (TP2, NVLink), data-free INT4, FP8 n-gram table, a DFlash2 drafter patch. Our needle test comes from there.
- [vllm-project/vllm](https://github.com/vllm-project/vllm) (Qwen4 support and its NVFP4 KV cache: [#71659](https://github.com/vllm-project/vllm/pull/71659)).

## License

Scripts and patches in this repo: Apache-2.0 (the patches modify vLLM files, Apache-2.0, copyright the vLLM
contributors; `bench/needle.py` is MIT, from tonyd2wild/Qwen4-35B-A3B-RTX3090). The model weights are a derivative
of Qwen/Qwen4-35B-A3B under Apache-2.0.
