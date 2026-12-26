<div align="center">

<img src="docs/assets/readme/hero.svg" alt="MTPLX" width="100%" />

# The fastest, highest-quality way to run Qwen 4, Inkling 2 Mini and Qwen 3.8 on a Mac.

[![PyPI](https://img.shields.io/pypi/v/mtplx?label=PyPI)](https://pypi.org/project/mtplx/)
[![CI](https://github.com/youssofal/MTPLX/actions/workflows/ci.yml/badge.svg)](https://github.com/youssofal/MTPLX/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11--3.14-blue)](https://www.python.org/)
[![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-black?logo=apple)](https://developer.apple.com/metal/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

</div>

MTPLX is the project that brought native multi-token prediction (MTP) to the Mac, rebuilt in custom C++ and Metal for V3. It ships as a native Mac app and CLI for Apple Silicon and runs Qwen 4 35B-A3B, Mistral 5 Nano, Qwen 3.8 Flash Next (125B MoE), Inkling 2 Mini, Qwen 3.8 27B, Prism ML's Ternary Bonsai 2 27B, Qwen 3.6, Qwen 3.5 and Gemma 4. Lossless execution is the default: full-precision KV cache and attention, lossless DFlash2 block drafting (on by default across M1 to M5 Macs for Qwen 4 35B-A3B and Inkling 2 Mini) and native MTP speculative decoding verified through exact rejection sampling with residual correction at the model's native temperature. When you want extra speed and lower memory use, **S-Mode** is a single opt-in switch (off by default).

## New in 3.2.0

- **Mistral 5 Nano**, with pictures and speculative decoding, in Bare Speed, Optimized Speed and Optimized Quality. Macs that cannot hold it read part of it from the SSD as they go. See [Mistral 5 Nano on a Mac](#mistral-5-nano-on-a-mac).
- **The first answer is as fast as the next** with Qwen4-35B, Flash-Next, the 4B to 35B packs of Qwen 3.5, 3.6 and 3.8, Inkling 2 Mini and Mistral 5 Nano. Their compiled rounds are tried out while the model loads, and the first start after an update builds its Metal kernels on all cores.
- **New text is written faster** with Qwen4-35B on M5: about 10% with Optimized Quality on an M5 Max, because each round checks as many words as the drafter is sure of. A file is written back more than twice as fast, and every model that drafts copies the text it repeats.
- **Builds beside the model slow it down less.** A task of Claude Code that took 30 seconds on a busy M5 Max takes 24.
- **Coding agents read a tenth as much twice,** in recorded sessions of Claude Code, OpenCode, Codex, Hermes and Pi.
- **Several agents on Qwen4-35B share one Mac better.** They join and leave without copying anybody's text, keep writing while another one reads, and more of their chats stay in memory.
- **A Qwen3.8 Flash-Next chat of 250,000 tokens fits on a 128 GB Mac.** 3.1.0 refused the same chat at 102,280.
- **Qwen3.8 Flash-Next Bare Speed runs on a 64 GB Mac** (M3 and later), with part of it on the SSD, at about 40% of full speed. See [Qwen 3.8 Flash Next on a Mac](#qwen-38-flash-next-on-a-mac).
- **The Mac app opens its menus on the click** and starts a model without freezing the window. The chat remembers all of itself, attached documents included.
- **M1 to M4 read long prompts faster** with the 35B models and Flash-Next. M1 and M2 write faster with Qwen4-35B too, and run the FP16 builds of Qwen 3.5 4B and 9B in compiled Metal.
- **Several agents of Claude Code start much sooner,** because the context they share is read once.
- **Claude Code stays connected** through long files, what it writes is not read a second time, and a chat that outgrows the Mac's memory compacts by itself.

The full notes: [MTPLX 3.2.0](docs/releases/v3.2.0.md). The release before: [MTPLX 3.1.0](docs/releases/v3.1.0.md).

## New in 3.0.0

MTPLX 3.0.0 strips Python out of the decode, drafting and verification loop and runs on a custom C++/Metal V3 engine across every Apple Silicon Mac from M1 through M5 Ultra: up to 1.8x faster than 2.13 with identical lossless output and about 30% fewer Joules per token. It also launches Qwen 4 35B-A3B in six official vision packs (Bare Speed, Optimized Speed and Optimized Quality, in BF16 for M3 to M5 and FP16 for M1 and M2).

| Model, pack and workload (native sampling, Lossless unless noted) | 2.13.3 | 3.0.0 |
|---|---|---|
| Qwen 4 35B-A3B, Bare Speed BF16, M5 Ultra (uncapped) | new in 3.0.0 | up to 274 tok/s (235 tok/s across 34K; 300 S-Mode) |
| Qwen 4 35B-A3B, Bare Speed BF16, M5 Max (uncapped coding) | new in 3.0.0 | 203.4 tok/s (226 tok/s at 26K in S-Mode) |
| Qwen 3.6 35B-A3B, Optimized Speed BF16, M5 Max 4K prompt | 142.2 tok/s | 204.2 tok/s |
| Qwen 3.8 Flash Next 125B, Bare Speed BF16, M5 Max 4K prompt | 61.1 tok/s | 84.0 tok/s |
| Inkling 2 Mini, Bare Speed BF16, M5 Max 4K prompt | 65.3 tok/s | 82.4 tok/s |

Lossless DFlash2 block drafting is on by default for Qwen 4 35B-A3B (36 GB and up) and Inkling 2 Mini (32 GB and up) on M1 through M5 Macs, and every token is verified against the full target weights. Claude Code, Codex and the DeepSeek Harness join Pi, Hermes and OpenCode in the app's Start menu and in `mtplx start`. S-Mode is opt-in (off by default) and trades a small amount of precision (INT8 prefill activations, INT8 KV cache and attention index for older context, wider verify blocks; vision stays full precision) for extra speed. Existing 2.13 model packs keep working without a new download.

```bash
mtplx serve --model Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed
```

The full 3.0.0 notes, with every measured row and its conditions: [github.com/youssofal/MTPLX/releases/tag/v3.0.0](https://github.com/youssofal/MTPLX/releases/tag/v3.0.0).

## Measured speeds

Every number below was measured on a MacBook Pro M5 Max with 128 GB, fans verified at maximum, sampled at the model's own settings. Conditions and sources for every row, with the raw logs where they exist, are at [mtplx.com/benchmarks](https://mtplx.com/benchmarks/).

| Model | Speed | Run |
|---|---|---|
| Inkling 2 Mini, Bare Speed | 128.8 tok/s | decode at its peak, the fastest recorded answer, 128 tokens to a 4,142-token prompt already in the prompt cache, through `mtplx serve` on a 2.13 test build (macOS thermal pressure nominal); first token on a new 4,142-token coding prompt after 1.69 s (the mean of three runs), MTPLX 2.13.0 |
| Inkling 2 Mini, Optimized Speed | 123.8 tok/s | decode at its peak, the fastest recorded answer, 166 tokens in the 2.13 app (macOS thermal pressure nominal); first token on a new 4,142-token coding prompt after 1.73 s (one run, on the release build), MTPLX 2.13.0 |
| Inkling 2 Mini, Optimized Quality | 103.8 tok/s | decode at its peak, the fastest stretch of an answer in the 2.13 app, its first 32 tokens (macOS thermal pressure moderate when the answer began); first token on a new 4,142-token coding prompt after 1.84 s (the mean of two runs), MTPLX 2.13.0 |
| Qwen 3.8 Flash Next, Optimized Speed | 63.5 tok/s | 65,502-token prompt read at 1,094 tok/s (768 on 2.11.3), first token after 60.1 s instead of 85.5 s, 512 tokens generated, thinking off, MTPLX 2.12.0 (56.1 tok/s on 2.11.3) |
| Ternary Bonsai 2 27B, Optimized Speed | 64.4 tok/s | 4,061-token prompt, 512 tokens generated, MTP depth 1, thinking off, MTPLX 2.12.0 (52.6 for the 4-bit Qwen 3.8 27B in the same session), 11.4 GB peak |
| Qwen 3.8 Flash Next, Optimized Speed | 125.8 tok/s | one OpenCode request: 1,301 tokens generated, 18,539-token prompt with 18,364 tokens served from cache, MTP depth 3, MTPLX 2.11.3, 16 September 2026 |
| Qwen 3.8 Flash Next | 79.3 tok/s | 9k-token code prompt, 1,500 tokens generated, thinking off, two alternating boots each, MTPLX 2.11.3 (62.5 on 2.11.2) |
| Qwen 3.8 Flash Next | 61.8 tok/s | 109k-token OpenCode turn, mean of two runs, MTPLX 2.11.3 |
| Qwen 3.8 Flash Next | 50.3 tok/s | 200k-token OpenCode turn, warm, mean of two runs, MTPLX 2.11.3 |
| Qwen 3.8 27B, Optimized Speed | 87.6 tok/s | rewriting a file it just wrote, stock settings, MTPLX 2.10.0 |
| Qwen 3.8 27B, Bare Speed | 65.2 tok/s | fresh coding task at official Qwen 3.8 sampling, generation to the model's own stop, MTPLX 2.7.0 |
| Qwen 3.6 27B, Optimized Speed | 81.74 tok/s | the 27B record on a fresh generation: 192-token bench, thinking off, temperature 0.6, twin runs, 2.69x over 30.37 plain decode, 2 July 2026, [raw logs](https://mtplx.com/benchmarks/receipts/2026-07-02-record/) |
| Qwen 3.5 4B, original 4-bit Optimized Speed | 227.8 tok/s | depth 3, 1.71x over 133.6 plain decode, MTPLX 2.2.0 |

MTPLX uses rejection sampling with residual correction at the model's native temperature. For 2.11.3, MTPLX compared a thousand four-token samples from the fast path with a thousand from the plain path at temperature 1, top-p 0.95 and top-k 20, by token id. Those measurements matched within the plain path's own noise on both Flash Next and the 27B Quality pack. From 2.12.0, image requests also use the compiled verifier, and that sampled comparison has not yet been repeated for images. The acceptance rule follows the Leviathan and Chen rejection sampling theorem; numerical equivalence of the model's execution paths is checked separately. There is no second draft model eating your RAM, and no greedy shortcut that quietly changes what the model would have said.

How MTPLX compares with other Apple Silicon local inference engines, with a version, a machine and a date on every number: [mtplx.com/compare](https://mtplx.com/compare/).

## Get it

**The Mac app** is the easiest way in. Download the DMG at [mtplx.com](https://mtplx.com/download), drag it to Applications, and the app takes care of everything else: it checks your hardware, recommends a model that actually fits your memory, downloads it, sets up its own Python engine (no Homebrew needed), installs fan control, puts `mtplx` on your PATH, and then measures your machine to pick the fastest decoding depth.

**Recommended for coding:** Qwen 4 35B-A3B leads on Macs with 36 GB and up: Bare Speed from 36 GB, Optimized Speed from 48 GB, and Optimized Quality from 64 GB (each with an FP16 build for M1 and M2 Macs). Mistral 5 Nano follows with Bare Speed from 48 GB and all three packs from 96 GB. Inkling 2 Mini Bare Speed leads from 24 to 35 GB, Ternary Bonsai 2 27B and the 9B class lead at 16 to 23 GB, and Qwen 3.5 4B leads below 16 GB. Qwen 3.8 Flash Next 125B joins from 64 GB (Bare Speed on M3 and later, partly from the SSD below 96 GB), 128 GB (Optimized Speed) and 192 GB+ (Optimized Quality). Qwen 3.8 27B and Qwen 3.6 remain available in the catalog below them.

**The CLI** on its own:

```bash
brew install youssofal/mtplx/mtplx
mtplx start
```

or `python3 -m pip install mtplx` if you prefer pip (Python 3.11 to 3.14). All releases are listed at [mtplx.com/releases](https://mtplx.com/releases/).

MTPLX requires Apple silicon and macOS 14 or later. On a 12 GB Mac, the app
and CLI recommend Qwen 3.5 4B Optimized Speed V2 with full vision. M1 and M2
Macs get the FP16 build. M3 and newer Macs get BF16. On an 8 GB Mac the
original 4-bit pack is the default, with V2 available as a tighter fit.
MTPLX keeps your existing selection.

## Qwen 4 35B-A3B on a Mac

Qwen 4 35B-A3B is MTPLX 3.0's flagship coding and vision model for Macs with 36 GB or more (and fits tightly on 32 GB). Every official pack keeps the full-precision 333-tensor vision tower intact, uses Hadamard-rotated 4-bit weights, GPTQ and 8-bit sensitive layers depending on tier, and streams its 12.8 GB n-gram table from SSD by default so only the active model weights stay resident in RAM. Lossless DFlash2 block drafting runs by default across M1 through M5 Macs (36 GB and up).

| Pack (`Youssofal/...`) | 12K KL vs BF16 (Lossless / S-Mode) | Top-1 Match (12K) | Resident / Download | Fits |
|---|---:|---:|---:|---|
| [Qwen4-35B-A3B-MTPLX-Optimized-Quality](https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality) | 0.0213 / 0.0218 | 95.2% (97.5% on 40 coding chats, 0.009 KL) | 43 GiB / 52.2 GB | 96 GB+ (tight fit on 64 GB) |
| [Qwen4-35B-A3B-MTPLX-Optimized-Speed](https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed) | 0.0339 / S-Mode opt-in | 94.0% | 26 GiB / 38.3 GB | 48 GB+ (64 GB lead) |
| [Qwen4-35B-A3B-MTPLX-Bare-Speed](https://huggingface.co/Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed) | 0.0381 / 0.0394 | 93.5% | 24 GiB / 35.7 GB | 36 GB+ (tight fit on 32 GB) |

Each pack ships with a matching `-FP16` build for M1 and M2 Macs (`Qwen4-35B-A3B-MTPLX-{Bare-Speed,Optimized-Speed,Optimized-Quality}-FP16`) that the app and CLI select automatically. Measured on MTPLX 3.0.0 at native sampling (`temperature=1.0`, `top_p=0.95`, `top_k=20`): up to **274 tok/s lossless** (**235 tok/s** sustained across a 34K-token answer, **300 tok/s** S-Mode, **10,000 tok/s** prefill) on M5 Ultra, and **203.4 tok/s lossless** (**226 tok/s** at 26K context in S-Mode) on M5 Max. Full guide and receipts: [mtplx.com/models/qwen4-35b-a3b](https://mtplx.com/models/qwen4-35b-a3b/).

```bash
mtplx pull Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed
mtplx start pi --model Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed
```

## Mistral 5 Nano on a Mac

Mistral 5 Nano Preview is Mistral's Mixture-of-Experts model for coding, agents and images, pretrained together with NVIDIA: 95.2B parameters with 6.7B active for each token, and up to 1M tokens of context, according to its model card. Every pack carries the whole vision tower (276 tensors), the model's own draft heads and Mistral's original experts. The packs differ in the rest:

| Pack (`Youssofal/...`) | Everything but the experts | Download | All in memory | Part of the experts on the SSD |
|---|---|---:|---|---|
| [Mistral-5-Nano-MTPLX-Bare-Speed](https://huggingface.co/Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed) | 4-bit attention | 56.5 GB | 96 GB and up | 36, 48 and 64 GB |
| [Mistral-5-Nano-MTPLX-Optimized-Speed](https://huggingface.co/Youssofal/Mistral-5-Nano-MTPLX-Optimized-Speed) | 8-bit attention | 59.3 GB | 96 GB and up | 36, 48 and 64 GB |
| [Mistral-5-Nano-MTPLX-Optimized-Quality](https://huggingface.co/Youssofal/Mistral-5-Nano-MTPLX-Optimized-Quality) | Mistral's own weights | 63.3 GB | 96 GB and up | 48 and 64 GB |

A Mac that cannot hold the whole model keeps the experts in use in memory and reads the others from the SSD when they are needed. It answers the same, only slower: with an M5 Max held to the memory of a 36, a 48 and a 64 GB Mac, Bare Speed wrote 30, 49 and 54 tokens a second against 72 with everything in memory. A Mac that is too small for a pack hears it before the download.

The app and `mtplx start` offer Bare Speed from 48 GB and all three packs from 96 GB, right behind Qwen 4 35B-A3B and Flash Next. M1 and M2 Macs get the `-FP16` build of each pack.

```bash
mtplx pull Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed
mtplx start pi --model Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed
```

Sampling follows Mistral: temperature 1.0, top-p 1.0, min-p 0.005. The packs need MTPLX 3.2 or later. They are under Mistral's own open-weight license, not Apache-2.0: whoever sells access to the model as a service, or earns more than 1 billion US dollars in 12 months, needs a commercial license from [Mistral](https://mistral.ai/contact/).

## Qwen 3.8 Flash Next on a Mac

Qwen 3.8 Flash Next is Qwen's 125B-A6B preview of the Qwen4 architecture: a hybrid GatedDeltaNet mixture of experts with Qwen Sparse Attention and a 51B-parameter n-gram table. MTPLX 2.10.0 was the first Apple Silicon backend for the family, and it runs the model's own MTP head as an exact speculative decoder. Bare Speed is offered from 64 GB of unified memory on M3 and later, where part of it runs from the SSD, and Optimized Speed from 128 GB. MTPLX 2.12.0 adds Optimized Quality for Macs with 256 GB or more:

- `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed`: dynamic 4-bit with the sparse-attention projections at 8-bit. 115.1 GB download including the 32 GB n-gram table, about 83 GB resident.
- `Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed`: flat 4-bit, the quickest build. 106.3 GB download, about 74 GB resident on Macs with 96 GB and up.
- `Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality`: 8-bit group-64 body and MTP head, BF16 structural tensors, and a 4-bit group-32 n-gram table. 169.96 GB download (169,958,537,520 bytes); the weights need about 128.5 GiB. It has not yet been run on a 256 GB Mac, and its speed has not been measured.

The n-gram table streams from SSD on every Mac, so only the weights stay in memory. A 64 GB Mac keeps the experts in use there too and reads the others from the SSD when Bare Speed needs them. It answers the same, only slower: an M5 Max held to 64 GB wrote 51 tokens a second against 133 with everything in memory, and read a new text of 32,000 tokens in 34 seconds. One chat at a time writes there, and a chat holds up to about 130,000 tokens. Context window 262,144 tokens; 261,120-token prompts decode. Image input works. In the app, pick "Qwen 3.8 Flash-Next Optimized Speed"; from the terminal:

```bash
mtplx serve --model Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed
```

Then point OpenCode, Pi, Hermes, Claude Code, Cline, Cursor or anything that speaks the OpenAI or Anthropic API at `http://127.0.0.1:8000`. The guide with every measured number and its conditions: [mtplx.com/models/qwen3.8-flash-next](https://mtplx.com/models/qwen3.8-flash-next/).

## Bonsai 2 on a Mac

`Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` is a compact ternary 27B
model from Prism ML with vision and MTP. It is the first recommendation on
M3, M4 and M5 Macs with 16 to 31 GB. The old `Bonsai-3.8-27B-MTPLX-Optimized-Speed` folder and
`mtplx-bonsai-38-27b-optimized-speed` served ID resolve to the same entry;
clients use `mtplx-bonsai-2-27b-optimized-speed`.

The pack is 8.85 GB with its vision tower and the Qwen3.8-27B MTP head, which
defaults to depth 1. Reasoning effort is `medium` by default; `xhigh` is also
available. On an M5 Max it decodes 64.4 tok/s at 4K and 57.1 at 16K, against
52.6 and 51.0 for the 4-bit 27B, in about half the memory.
On a 16 GB Mac it gets an 8,192-token window, with a measured peak of
11.80 GiB under a 16 GB memory budget; agent clients such as OpenCode and
Hermes need 18 GB or more.

## Inkling 2 Mini on a Mac

MTPLX is the fastest way to run Inkling 2 Mini on a Mac. Inkling 2 Mini (Inkling-2-Mini) is Thinking Machines Lab's open-weights model for coding, agents and images: 26.4B parameters with 3.4B active for each token and up to 1M tokens of context, according to its model card. MTPLX runs it on Metal kernels written for it, with the model's own draft head, and every pack carries the model's whole vision tower, so it reads screenshots.

| Pack | Decode speed, peak | First token, new 4,142-token prompt | Prefill | Download |
|---|---:|---:|---:|---:|
| [Bare Speed](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed) | 128.8 tok/s | 1.69 s | 2,466 tok/s | 16.0 GB |
| [Optimized Speed](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed) | 123.8 tok/s | 1.73 s | 2,397 tok/s | 17.2 GB |
| [Optimized Quality](https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality) | 103.8 tok/s | 1.84 s | 2,257 tok/s | 20.2 GB |

MacBook Pro M5 Max with 128 GB, MTPLX 2.13. Decode speed is the fastest recorded figure for each pack, at the model's own sampler: for Bare Speed, a 128-token answer to a 4,142-token prompt already in the prompt cache, recorded through `mtplx serve` on a 2.13 test build; for Optimized Speed, a 166-token answer in the 2.13 app; for Optimized Quality, the fastest stretch of an answer in the 2.13 app, its first 32 tokens. macOS thermal pressure was nominal for Bare Speed and Optimized Speed, and moderate when Optimized Quality's answer began. First token and prefill: `mtplx serve`, temperature 1.0 (the model's own sampler), fans at maximum, macOS thermal pressure nominal, on a new 4,142-token coding prompt, three runs for Bare Speed, one run for Optimized Speed on the release build and two runs for Optimized Quality (the mean where there is more than one), timed at the client: the first token is the time from sending the request to receiving it, and prefill is the prompt's tokens over that time. Long sessions on a hot Mac run slower than the peak.

The app and `mtplx start` read your chip and memory and offer only the packs that fit:

| Your Mac | Inkling 2 Mini pack to use | Also fits | Context |
|---|---|---|---|
| 8 GB, M3, M4 or M5 | None fits. Qwen 3.5 4B Optimized Speed uses less memory. V2 is a tight fit. |  |  |
| 16 GB to 18 GB, M3, M4 or M5 | None fits. MTPLX recommends Bonsai 2 27B Optimized Speed. |  |  |
| 24 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | none | 24,576 tokens |
| 32 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | Optimized Speed, Optimized Quality | 163,840 tokens |
| 36 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | Optimized Speed, Optimized Quality | 245,760 tokens |
| 48 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | Optimized Speed, Optimized Quality | 434,176 tokens |
| 64 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | Optimized Speed, Optimized Quality | 749,568 tokens |
| 96 GB to 512 GB, M3, M4 or M5 | Inkling 2 Mini Bare Speed | Optimized Speed, Optimized Quality | 1,048,576 tokens |
| 8 GB, M1 or M2 | None fits. |  |  |
| 16 GB to 24 GB, M1 or M2 | None fits. MTPLX recommends Qwen 3.5 9B Optimized Speed FP16. |  |  |
| 32 GB, M1 or M2 | Inkling 2 Mini Bare Speed FP16 | Optimized Speed FP16, Optimized Quality FP16 | 163,840 tokens |
| 64 GB, M1 or M2 | Inkling 2 Mini Bare Speed FP16 | Optimized Speed FP16, Optimized Quality FP16 | 749,568 tokens |
| 96 GB to 192 GB, M1 or M2 | Inkling 2 Mini Bare Speed FP16 | Optimized Speed FP16, Optimized Quality FP16 | 1,048,576 tokens |

Three packs, each with an FP16 build for M1 and M2 Macs that the app and the CLI pick automatically:

- `Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed`: 4-bit attention, output and embedding, with the official NVFP4 experts. 16.0 GB, 18.2 GiB peak. The first Inkling pick in the app.
- `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed`: 8-bit attention and head, NVFP4 experts. 17.2 GB, 19.9 GiB peak.
- `Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality`: the official weights, unchanged. 20.2 GB, 23.5 GiB peak.

```bash
mtplx pull Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed
mtplx start pi --model Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed
```

`mtplx start` also opens `opencode` and `hermes`. Sampling follows the model's own settings: temperature 1.0 over the whole distribution. Every pack needs MTPLX 2.13 or later. Every measured number and its conditions: [mtplx.com/models/inkling-2-mini](https://mtplx.com/models/inkling-2-mini/); step by step: [Run Inkling 2 Mini on a Mac](https://mtplx.com/docs/run-inkling-2-mini-on-a-mac/).

## Qwen 3.8 27B on a Mac

Qwen 3.8 27B is the coding flagship for Macs with 32 GB or more. MTPLX shipped it on 15 August 2026, the day after Qwen released it. Three packs, each with an FP16 sibling for M1 and M2 that the app and CLI pick automatically:

- `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed`: 4-bit dynamic, 20.4 GB, 23.6 GB peak. The default for coding. Against the bf16 model on a mixed corpus of code, prose and JSON it agrees on 96.0 percent of top-1 tokens with a KL divergence of 0.012.
- `Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed`: flat 4-bit, 16.0 GB, 17.0 GB peak. Quickest chat speeds.
- `Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality`: 8-bit dynamic, 29.4 GB, 32.7 GB peak, for 36 GB or more. 99.3 percent top-1 agreement with bf16, KL 0.0005.

The guide: [mtplx.com/models/qwen3.8-27b](https://mtplx.com/models/qwen3.8-27b/).

## Models and recommended settings

The catalog lists MTPLX packs under [Youssofal](https://huggingface.co/Youssofal). For measured packs, "Fits" is the catalog peak while serving, next to the smallest Mac the app and CLI will offer it on. The preset column is what MTPLX resolves by itself, so this table is what you get by doing nothing.

| Model (`Youssofal/...`) | Fits | What it is for | Preset |
|---|---|---|---|
| `Qwen4-35B-A3B-MTPLX-Bare-Speed` | 36 GB and up (tight fit on 32 GB), peaks at 36.0 GiB (~24 GiB SSD-streamed) | Hadamard-rotated 4-bit Qwen 4 35B with full vision. Quickest Qwen 4 speeds (up to 274 tok/s M5 Ultra, 203.4 tok/s M5 Max lossless). | Lossless DFlash2 (M=4 on M1-M4, Adaptive 4-8 on M5+) |
| `Qwen4-35B-A3B-MTPLX-Optimized-Speed` | 48 to 64 GB lead, peaks at 48.0 GiB (~26 GiB SSD-streamed) | Hadamard-rotated 4-bit GPTQ with 8-bit sensitive layers and full vision (0.0339 12K KL). Balanced V3 coding lead. | Lossless DFlash2 (M=4 on M1-M4, Adaptive 4-8 on M5+) |
| `Qwen4-35B-A3B-MTPLX-Optimized-Quality` | 96 GB and up (tight fit on 64 GB), peaks at 64.0 GiB (~43 GiB SSD-streamed) | 8-bit dynamic quant with full vision (0.0213 12K KL, 0.009 KL on 40 real coding chats). Closest to BF16. | Lossless DFlash2 (M=4 on M1-M4, Adaptive 4-8 on M5+) |
| `Qwen4-35B-A3B-MTPLX-{Bare-Speed,Optimized-Speed,Optimized-Quality}-FP16` | 36 / 48 / 64 GB and up on M1 and M2 | Matching FP16 siblings for M1 and M2 Macs, selected automatically. | Lossless DFlash2 (M=4) |
| `Mistral-5-Nano-MTPLX-Bare-Speed` | 96 GB and up, peaks at 56 GiB; 36 to 64 GB with part of it on the SSD | Mistral's 95B MoE at its fastest: 4-bit attention, original experts, vision. | Sustained, depth 2 |
| `Mistral-5-Nano-MTPLX-Optimized-Speed` | 96 GB and up, peaks at 60 GiB; 36 to 64 GB with part of it on the SSD | 8-bit attention, original experts, vision. | Sustained, depth 2 |
| `Mistral-5-Nano-MTPLX-Optimized-Quality` | 96 GB and up, peaks at 66 GiB; 48 and 64 GB with part of it on the SSD | Mistral's own weights, unchanged, with vision. | Sustained, depth 2 |
| `Mistral-5-Nano-MTPLX-{Bare-Speed,Optimized-Speed,Optimized-Quality}-FP16` | as above, on M1 and M2 | FP16 siblings for M1 and M2 Macs, selected automatically. | Sustained, depth 2 |
| `Qwen3.5-4B-MTPLX-Optimized-Speed-V2` | M3 and later, peaks at 5.46 GiB | [Optimized Speed V2](https://huggingface.co/Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2) with full BF16 vision. 4.52 GB download. | Sustained, depth 3 |
| `Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16` | M1 and M2, 12 GB recommended, estimated usage peaks at 5.46 GiB | [Optimized Speed V2 FP16](https://huggingface.co/Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16) with full FP16 vision. 4.52 GB download. | Turbo, depth 3 |
| `Qwen3.5-4B-MTPLX-Optimized-Speed` | 8 GB and up, peaks at 2.9 GiB | Original 4-bit pack for smaller memory budgets. | Sustained, depth 3 |
| `Qwen3.5-4B-MTPLX-Optimized-Quality` | 8 GB and up, peaks at 4.8 GiB | 8-bit. The highest-fidelity 4B. | Sustained, depth 3 |
| `Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed` | 16 GB and up (8K window on 16 GB), peaks at 11.80 GiB | Prism ML's ternary 27B with vision and MTP, in half the memory of the 4-bit 27B. | MTP, depth 1, reasoning medium |
| `MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed` | 16 GB and up, peaks at 10.0 GiB | 6-bit. Xiaomi's agentic coding distill of Qwen 3.5 9B, with the Qwen 3.5 9B MTP head. | Sustained, depth 2 |
| `Qwen3.5-9B-MTPLX-Optimized-Speed` | 16 GB and up, peaks at 10.0 GiB | 6-bit. The strong small-Mac speed pick. | Turbo. Tuning this one on a 16 GB M4 Mac mini lands on depth 1 |
| `Qwen3.8-27B-MTPLX-Bare-Speed` | 32 GB and up, peaks at 20.0 GiB | Quickest burst chat speeds. Lower quality and slower on long coding tasks. | Turbo, depth 3 |
| `Qwen3.8-27B-MTPLX-Optimized-Speed` | 32 GB and up, peaks at 25.0 GiB | 4-bit dynamic quant. Great coding speeds and good quality. The recommended coding model. | Turbo, depth 3 |
| `Qwen3.8-27B-MTPLX-Optimized-Quality` | 36 GB and up, peaks at 33.0 GiB | 8-bit dynamic quant. The highest-fidelity 27B pack. | Turbo, depth 3 |
| `Qwen3.8-27B-MTPLX-Bare-Speed-FP16` | 32 GB and up, peaks at 20.0 GiB | The Bare Speed pack for M1 and M2: same weights, every 16-bit tensor cast to fp16. | Turbo, depth 3 |
| `Qwen3.8-27B-MTPLX-Optimized-Speed-FP16` | 32 GB and up, peaks at 25.0 GiB | The recommended coding model for M1 and M2. | Turbo, depth 3 |
| `Qwen3.8-27B-MTPLX-Optimized-Quality-FP16` | 36 GB and up, peaks at 33.0 GiB | The Optimized Quality pack for M1 and M2. | Turbo, depth 3 |
| `Inkling-2-Mini-MTPLX-Bare-Speed` | 24 GB and up on M3 and later (24,576-token window on 24 GB), peaks at 18.2 GiB | Inkling 2 Mini at its quickest: 4-bit attention, output and embedding, with vision. | Sustained, the engine prices the draft depth each round |
| `Inkling-2-Mini-MTPLX-Optimized-Speed` | 32 GB and up, peaks at 19.9 GiB | 8-bit attention and head, with vision. | Sustained, the engine prices the draft depth each round |
| `Inkling-2-Mini-MTPLX-Optimized-Quality` | 32 GB and up, peaks at 23.5 GiB | The official weights, unchanged, with vision. | Sustained, the engine prices the draft depth each round |
| `Inkling-2-Mini-MTPLX-Bare-Speed-FP16` | 32 GB and up on M1 and M2, peaks at 18.2 GiB | The Bare Speed pack for M1 and M2: same weights, every 16-bit tensor cast to fp16. | Sustained, the engine prices the draft depth each round |
| `Inkling-2-Mini-MTPLX-Optimized-Speed-FP16` | 32 GB and up on M1 and M2, peaks at 19.9 GiB | The Optimized Speed pack for M1 and M2. | Sustained, the engine prices the draft depth each round |
| `Inkling-2-Mini-MTPLX-Optimized-Quality-FP16` | 32 GB and up on M1 and M2, peaks at 23.5 GiB | The Optimized Quality pack for M1 and M2. | Sustained, the engine prices the draft depth each round |
| `Qwen3.8-Flash-Next-MTPLX-Bare-Speed` | 96 GB and up, peaks at 78 GiB; 64 GB (M3 and later) with part of it on the SSD | The 125B MoE at flat 4-bit, the quickest Flash Next build and the Flash Next pick for 64 and 96 GB Macs. Its 32 GB n-gram table streams from SSD. | Turbo, depth 3 |
| `Qwen3.8-Flash-Next-MTPLX-Optimized-Speed` | 128 GB and up, peaks at 87 GiB | The 125B MoE, dynamic 4-bit with 8-bit attention. Its 32 GB n-gram table streams from SSD. 125.8 tok/s on an OpenCode request on an M5 Max. The first recommendation from 256 GB. | Turbo, depth 3. This family accepts up to depth 5 |
| `Qwen3.8-Flash-Next-MTPLX-Optimized-Quality` | 256 GB and up, peaks at 136.4 GiB | 8-bit body and MTP head, BF16 structural tensors, 4-bit n-gram table. The highest-fidelity Flash Next build, listed second from 256 GB. | Turbo, depth 3 |
| `Gemma4-MTPLX-Optimized-Speed` | 32 GB and up, peaks at 18.0 GiB | High quality, moderate speeds. Runs as an assistant pair, so the tuned control is the draft block size rather than depth. | Sustained |
| **What the author runs** | M5 Max, 128 GB | Qwen 4 35B-A3B Optimized Quality / Flash-Next | Lossless DFlash2 / Native MTP |

Depth 3 is the launch default for the Qwen packs above; Bonsai defaults to depth 1. `mtplx tune --retune` measures autoregressive decoding against each depth on your own Mac and saves a shallower one when a shallower one wins, which is why the 9B row above is depth 1 on a Mac mini. M1 and M2 Macs are offered the FP16 builds and every other Mac the bf16 parents, so you never pick the precision by hand. The "fits" figures describe serving memory, separate from download size. The Bonsai figures on 16 GB were measured by limiting a 128 GB Mac to a 16 GB memory budget.

Qwen 3.6 is still published and still supported: 27B in speed and quality builds, and the 35B MoE in speed and balance builds. The 3.8 packs above replaced it as the default recommendation, and the app and CLI still list the 3.6 packs below them.

## The app

<img src="docs/assets/readme/app-dashboard.jpg" alt="MTPLX dashboard with live decode gauge" width="100%" />

The dashboard shows what your model is doing while it does it: live tokens per second, acceptance rate by draft depth, the verify waterfall, cache state, and system pressure. When you start a chat, code an agent against the local server, or run a benchmark, the numbers are right there.

<img src="docs/assets/readme/app-chat.jpg" alt="Chat streaming with live speed badge" width="100%" />

Chat is native, streams at 120 Hz with thinking cards, takes file attachments, and can search the web. One click launches Claude Code, Codex, DeepSeek Harness, OpenCode, Pi, Hermes, Open WebUI, or anything else that speaks the OpenAI or Anthropic API against your local server. There is also a built-in AIME benchmark runner with fully disclosed, coaching-free prompts, so you can score a model yourself instead of trusting a chart.

### Model libraries

You can keep every model in one folder or configure several ordered folders in
Settings under Model libraries. The primary folder receives downloads and
Forge output. Additional folders are discovery roots, so external drives and
existing collections stay in place. MTPLX remembers unavailable volumes and
uses the first complete copy it finds in folder order.

The CLI uses the same primary plus additional-root policy:

```toml
# ~/.mtplx/config.toml
model_dir = "/Volumes/Models/MTPLX"
model_dirs = ["/Volumes/Model Archive", "/Users/me/Models"]
```

`model_dir` is the writable primary root. `model_dirs` are ordered discovery
roots. You can also repeat `--model-search-dir` on supported commands, set
`MTPLX_MODEL_DIRS` to a colon-separated path list on macOS and Linux, or inspect
and update `~/.mtplx/config.toml` from the CLI with `mtplx config show`,
`mtplx config set <key> <value>`, and `mtplx config unset <key>`. Pulls and
Forge builds always write to the primary root. CLI updates and removals in an
additional root require selecting that root explicitly with `--cache-dir`.

## Auto-tune

The right draft depth depends on your specific Mac: chip, memory bandwidth, thermals. During onboarding (and any time after), MTPLX runs the real model on your machine at each depth, with fans pinned for clean timing, and keeps autoregressive decoding as the baseline. If an MTP depth beats it, that depth is saved. If nothing beats the baseline, nothing is saved and the app says so. From the terminal it is one command:

```bash
mtplx tune --model <model-or-path> --retune
```

On a 16 GB M4 Mac mini, tuning the 9B model lands on depth 1: 14.4 tok/s baseline becomes 23.0 tok/s.

## Forge: make your own MTP models

<img src="docs/assets/readme/app-forge.jpg" alt="Forge verifying a freshly built MTP model" width="100%" />

Forge takes a Hugging Face repo and turns it into an MTPLX-ready MTP model: convert to MLX, train the MTP adapter, verify that the result is actually faster and still exact, and publish back to the Hub if you want to share it. The honest part matters: Forge measures before and after on your hardware and shows you the verdict ("Depth 1 is fastest: 227.1 to 296.1, 1.30x") rather than assuming the adapter helped. Available in the app and as `mtplx forge` subcommands.

MTPLX does not support attaching a separately supplied MTP sidecar to an arbitrary MLX trunk. Matching architecture fields, tensor shapes, or provenance labels cannot prove that the head was trained against those exact trunk weights. Use a complete model that already includes its matching MTP weights, or use Forge to build and verify an artifact from its original source checkpoint.

The official catalog lives on Hugging Face under [Youssofal](https://huggingface.co/Youssofal): Qwen 4 35B-A3B (Bare Speed, Optimized Speed, Optimized Quality, each with an FP16 build for M1 and M2), Mistral 5 Nano (Bare Speed, Optimized Speed, Optimized Quality, BF16 and FP16), Qwen 3.8 Flash Next (Optimized Speed, Bare Speed, Optimized Quality), Inkling 2 Mini (Bare Speed, Optimized Speed, Optimized Quality, BF16 and FP16), Ternary Bonsai 2 27B, Qwen 3.8 27B (Bare Speed, Optimized Speed, Optimized Quality, BF16 and FP16), Qwen 3.6 (27B, 35B MoE), Qwen 3.5 (4B, 9B), Xiaomi's MiMo V2.6 Qwen 9B, plus Gemma 4. The app and the CLI recommend from these based on your hardware.

## The server

`mtplx start` (or the app's play button) serves an OpenAI-compatible API on `127.0.0.1:8000`: `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`, and the optional `/v1/embeddings` and `/v1/rerank` (see below), plus an Anthropic-compatible `/v1/messages` with streaming, tool calls in both styles, `/health`, and `/metrics`. The stateless, text-only Responses route provides Codex Responses compatibility with hosted tools disabled: it supports client-executed function/custom tools and namespace-grouped functions. Codex 0.146 sends `web_search` by default, and MTPLX intentionally returns a precise `400` for that request unless the hosted tool is disabled or removed. Codex may send `reasoning.effort: "xhigh"`; MTPLX resolves it against the loaded model. Qwen 3.8 preserves `xhigh`, Step 3.5 clamps it to `high`, and Qwen 3.6 exposes no reasoning-effort tier. Request observability records the requested and effective values plus whether the request was downgraded. Claude Code, Cline, Continue, Open WebUI, curl, the openai and anthropic Python clients: if it speaks the API, it works; the Responses hosted-tool limitation above still applies. The app and CLI share one server, so `mtplx start` attaches to the app's running model instead of loading a second copy.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mtplx","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

Sessions survive: a warm-prefix session bank keeps multi-turn chats fast, and a default-on SSD session cache restores sessions near-instantly across restarts (disable with `--ssd-session-cache off`). A restored turn decodes as if it had never been paused: on 2.11.3 a seeded warm turn and the same turn recomputed cold were measured to part only on a literal coin toss, and a 96,760-token conversation restored in 8 ms in the app.

For multi-model setups, `mtplx serve --jit --port 8000` loads the model named in each request's `model` field on demand (use any installed model ID or alias listed by `GET /v1/models`) and swaps models cleanly as requests arrive (see [Server guide](docs/server.md)). Interactive requests can also pass `X-MTPLX-Priority: high` (`high`, `normal`, or `low`) to jump ahead in the foreground queue and preempt lower-priority chunked prefills cleanly at chunk boundaries without altering KV or recurrent state:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-MTPLX-Priority: high' \
  -d '{"model":"mtplx-qwen38-27b-optimized-speed","messages":[{"role":"user","content":"hi"}],"stream":true}'
```

### Embeddings and reranking

The same daemon can serve retrieval models, so a RAG or agent-memory setup does not need a second inference server beside MTPLX. Point it at any MLX embedding or reranker model, by Hugging Face id or local path, optionally with a `REF=served-id` alias:

```bash
mtplx serve \
  --embedding-model mlx-community/Qwen3-Embedding-8B-4bit-DWQ \
  --reranker-model vserifsaglam/Qwen3-Reranker-4B-4bit-MLX
```

```bash
curl http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-Embedding-8B-4bit-DWQ","input":["hello","world"]}'

curl http://127.0.0.1:8000/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query":"where is the cache?","documents":["the cache lives in ~/.mtplx","unrelated text"]}'
```

Both flags repeat, so several models can be served at once and picked per request via `"model"`. Listing the same reference as both an embedder and a reranker loads **one** copy of the weights and serves both roles from it. Retrieval models load on first request and are capped by `--retrieval-max-resident` (default 2), which unloads the least recently used one beyond the cap, so an unused endpoint costs nothing. `/v1/models` stays chat-only by default so chat clients that enumerate models never offer an embedder as a conversation target; list retrieval models with `?capability=embedding` or `?capability=rerank` (every entry carries its `capability`), and a chat completion that requests a retrieval id gets a clear 400 rather than a silent answer from the chat model.

These models do not go through the MTP path, and that is deliberate: multi-token prediction makes *next-token* decoding cheaper, which means nothing for a model that returns a vector instead of a token stream. Configure them in the app under Settings → Retrieval endpoints, or persist them in `~/.mtplx/config.toml` as `embedding_models` and `reranker_models`. With nothing configured the endpoints answer 404 and chat behaves exactly as before. One safety gate: checkpoints that bundle their own Python inference code (the jina embedding/reranker MLX releases do) are refused with a 403 until you opt in with `--retrieval-trust-remote-code` (or `retrieval_trust_remote_code = true` in the config file). A model download never gains code execution just by being pointed at.

Sampler controls cover `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias` and `seed` per request (see the [API guide](docs/api.md)). Drafting stays on and keeps the odds they set. The two OpenAI penalties also work as server defaults (`--default-presence-penalty` / `--default-frequency-penalty` on `start`/`serve`), or live via `mtplx settings set` and the app's Presence Penalty dial. They default to 0, which changes nothing. Qwen's guidance: leave them at 0 for coding and agent work; a presence penalty of about 0.5 to 1.5 helps creative writing or when a model loops on itself.

Concurrent scheduler modes, ownership guarantees, and backend-specific
implementations are documented in [Concurrency modes](docs/concurrency.md).

## CLI quick reference

```bash
mtplx start                  # interactive: pick model, mode, surface, then chat
mtplx serve --port 8000      # API server only (add --jit to load requested models on demand)
mtplx stop                   # stop the running server cleanly
mtplx pull <hf-repo>         # download a model safely
mtplx models                 # what is cached, sizes, validation
mtplx remove <hf-repo>       # delete one cached model and its downloaded files
mtplx inspect <model>        # compatibility report before anything runs
mtplx tune --retune          # measure AR vs D1/D2/D3 on your Mac
mtplx forge --help           # build, verify, and publish MTP models (probe/build/publish/verify subcommands)
mtplx bench aime --quick     # run the AIME benchmark from the terminal
mtplx doctor                 # install and integration health (--deep, --explain)
mtplx max --install          # fan control via ThermalForge (one-time daemon setup, crash-safe; --on/--max/--off/--status)
mtplx config show|set|unset  # inspect, update, or clear ~/.mtplx/config.toml values
mtplx settings get/set       # read or change live server settings
```

Every command takes `--help`, and most inspection/diagnostic commands take `--json`. The CLI works without MLX installed for everything that does not need a model, so `doctor` and `inspect` run on any machine.

## Modes

| Mode | What it does | When |
|---|---|---|
| **Turbo** | NAX verify kernels + compiled verify; the default for the quantized 27B and 9B flagship models | Picked automatically for those models |
| **Sustained** | Default for all other models. Long-context MTP path with chunked prefill and request-sized KV | Everyday use, big files, 16K-200K prompts |
| **Sustained Max** | Sustained with fans pinned at 100% | Long work where you want maximum cooling |
| **Burst** | Legacy short-context benchmark mode, loud | Short prompts and benchmarks only |

Fan-backed modes restore your fans to automatic if MTPLX dies for any reason, including `kill -9` and closing the terminal. A detached watchdog handles it; this is verified on hardware, not assumed.

## Compatibility, honestly

`mtplx inspect` classifies models before anything runs: verified, family-compatible but unverified, architecture-compatible but unverified, AR-only, incompatible architecture, or no MTP heads at all. Unverified models load with an explicit unverified label. There are no silent fallbacks: if MTPLX cannot run a model correctly, it tells you instead of running it badly.

[Laguna-S-2.1 oQ4e](https://huggingface.co/mlx-community/Laguna-S-2.1-oQ4e) is supported through its exact MLX architecture in target-only AR mode:

```bash
mtplx start cli \
  --model mlx-community/Laguna-S-2.1-oQ4e \
  --download
```

MTPLX pins that model to revision
`8e3f5cad513746264940c1c4195de48d7ea345a5` and verifies the 13-shard layout,
tokenizer, generation config, special tokens map, and Poolside chat template
before admitting it. Because the checkpoint has no native MTP head, MTPLX
classifies it as `native-ar-only`, announces autoregressive mode before weights
load, and runs gracefully in target-only AR mode without requiring `--no-mtp`
or refusing the launch. The
weights occupy 59.72 GiB, a 64.13 GB snapshot on disk. The launch preflight
requires about 85 GiB of unified memory (weights, runtime headroom, and a
16 GiB system reserve), in practice a 96 GB Mac; 128 GB is
comfortable. MTPLX defaults Laguna to a 32,768-token context
and response cap, and checks larger explicit server contexts against the active
Metal memory cap.

## What MTPLX is not

- Not a lossy-by-default speed hack. Full-precision KV cache and attention stay the default; S-Mode is strictly opt-in.
- Not a greedy-argmax trick. Both native MTP and DFlash2 block drafting verify against the full target weights through exact rejection sampling at any temperature.
- Not a CUDA project. MTPLX is Apple Silicon first, built in custom C++, Metal and MLX. For Linux, use vLLM.

## History

MTPLX was the first runtime on Apple Silicon to run a model's own MTP heads
with mathematically exact speculative sampling: 27 April 2026, before
llama.cpp had MTP at all, and months before it reached the hybrid GDN family.
The 27B record followed on 2 July 2026 (81.74 tok/s on Qwen 3.6 27B, raw logs
published), the first Apple Silicon backend for Qwen 3.8 Flash Next on
29 August 2026, 125.8 tok/s on a Flash Next OpenCode request on
16 September 2026, and MTPLX 3.0.0 on 10 December 2026 (rebuilt custom Metal
engine, six official Qwen 4 35B-A3B vision packs, all-Mac lossless block
drafting, and opt-in S-Mode). The dated record, with a public source for every
claim, is in [HISTORY.md](HISTORY.md) and at [mtplx.com/history](https://mtplx.com/history/).

## License and credit

Apache-2.0: use it, modify it, ship it commercially. Keep the license and the [NOTICE](NOTICE) file if you redistribute.

**Attribution is required.** If you ship a product, app, or service that includes or is built on MTPLX, it has to say so inside the product itself, somewhere a user can see it (About screen, credits, settings, shipped docs, or a CLI startup banner):

> Powered by MTPLX
> https://github.com/youssofal/MTPLX

A mention in your repo or on your website does not cover it. The full terms are in [NOTICE](NOTICE), which Apache-2.0 section 4(d) carries with every copy.

MTPLX builds on [MLX](https://github.com/ml-explore/mlx) and the Qwen and Gemma model families; the speculative sampling math follows Leviathan and Chen (2023). Fan control via [ThermalForge](https://github.com/ProducerGuy/ThermalForge). Model weights remain governed by their upstream licenses.

Built by [Youssof Altoukhi](https://github.com/youssofal). Bug reports and benchmark replications welcome via [Issues](https://github.com/youssofal/MTPLX/issues).
