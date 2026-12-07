# Serving Qwen4-35B-A3B Optimized Speed FP16

How to serve `Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16` with `mtplx serve` on an M1 or M2 Mac, and which settings are measured.

Status on 2026-12-06: the numbers below come from one Mac (M1 Ultra, 64 GB). Settings marked "not measured" are read from the code only.

**Exactness.** With MTP on, greedy output is not always token-equal to output with MTP off. See "Known issues" for what is measured about the cause.

## Before you start

- **Code.** MTPLX 2.13.3 does not load `qwen4_moe`. The numbers in this guide were measured on commits `b75bdda0` (speed) and `c98ce25a` (exactness and quality) of the community fork gastonmorixe/MTPLX. Their `mtplx/` code is the code that added this support, apart from the version string and one start-banner line.

  ```sh
  git clone https://github.com/youssofal/MTPLX.git
  cd MTPLX
  uv sync
  ```

- **Pack.** `gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16` on Hugging Face, 37.44 GB (34.87 GiB), 28 files. A local folder also works as `--model`. With the pack already in `~/.mtplx/models`, the short command below with the repo id and `--download` started from the local copy, downloaded nothing, and served at profile `sustained`, depth 2, sampler 1.0 / 0.95 / 20. A first download from Hugging Face by this command was not tested.
- **Mac.** FP16 is the build that MTPLX makes for M1 and M2. It was tested only on an M1 Ultra with 64 GB. On M3 or newer this FP16 pack is expected to load, but we did not test it there. MTPLX publishes a BF16 pack (`Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed`) for its coming MTPLX v3. This support was not tested with it.
- **Memory.** On the 64 GB Mac the server planned a 48.0 GB engine budget, 22.9 GB of weights, and an 823,296-token context window. The 11.9 GB n-gram table streams from SSD. The catalog offers the pack from 36 GB. That floor is an estimate: only 64 GB was tested.

## Recommended command

```sh
uv run mtplx serve \
  --model gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 \
  --download \
  --profile sustained \
  --depth 2 \
  --temperature 1.0 --top-p 0.95 --top-k 20 \
  --host 127.0.0.1 --port 8000 \
  --no-stats-footer
```

Measured with this command on an M1 Ultra (64 GB), 3 short coding prompts, 256 tokens, 3 rounds (9 requests per row):

| Request | Decode tok/s | Range |
|---|---:|---|
| Temperature 1.0, thinking on | median 65.7 | 61.3 to 71.4 |
| Temperature 1.0, thinking off | median 71.8 | 62.6 to 75.9 |

Greedy (temperature 0, thinking off) on 4 other coding prompts, same profile and depth: mean 78.5 tok/s, range 71.3 to 82.0. See [Measured speed](#measured-speed).

With thinking on, all 9 requests spent 254 to 256 of their 256 tokens on reasoning, so that row is reasoning-text speed and no answer text arrived. With thinking on and a 4,096-token limit, one request (one prompt, one run) used 679 tokens for reasoning (about 67 tok/s), then gave a complete 641-token answer (about 72 tok/s) and stopped by itself at 1,320 tokens. The first streamed token came 0.33 s after the request (41-token prompt), and the first answer text after about 10 s. So use a client limit of 2,000 tokens or more for short coding tasks, or turn thinking off. The thinking-off row produced answer text from the first token. There is no `--no-mtp` row at temperature 1.0, so this guide gives no speedup ratio at that temperature.

Context copy is on by default. Leave it on. With copy off (`MTPLX_CONTEXT_COPY=0`), the thinking-on row gave a median of 65.0, in the same range.

| Flag | Value | Why |
|---|---|---|
| `--download` | on | Downloads the pack the first time if it is not in the cache. Not needed for a local folder. |
| `--profile` | `sustained` | Every measurement in this guide ran on `sustained`. No `turbo` run of this pack exists. |
| `--depth` | `2` | The pack's maximum is 3. At temperature 1.0 with thinking on, depth 2 was about 13% faster in the median on the tested code: 65.7 tok/s (61.3 to 71.4) against 58.0 (50.3 to 68.3), same 3 prompts. Depth 2 was faster in each of the 9 requests paired by prompt and round (two server processes, sampled output). In the greedy test depth 2 was 8% faster. |
| `--temperature`, `--top-p`, `--top-k` | `1.0`, `0.95`, `20` | The Qwen4 thinking sampler from the model card. The pack's metadata has the same values. |
| `--no-stats-footer` | on | Stops the visible speed footer in the answer text. Coding clients need clean text. |

**Shorter command.** The published `mtplx_runtime.json` of the pack sets `recommended_profile: "sustained"`, `mtp_depth_default: 2` and the sampler above. So this command gives the same settings:

```sh
uv run mtplx serve --model gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 --download --no-stats-footer
```

In a test start with no profile, depth or sampler flags, `/health` showed `profile.name: sustained`, `depth: 2` and sampler 1.0 / 0.95 / 20, and one request ran at depth 2.

## Measured speed

M1 Ultra 64 GB, profile `sustained`, temperature 1.0, top-p 0.95, top-k 20, context copy off (`MTPLX_CONTEXT_COPY=0`). The raw logs are kept by the author of this guide (@gastonmorixe). The first table below is from 2026-12-04, on a build before the tested commit. It is the only measurement of the adaptive policy. Its depth-2 number (66.05) is inside the range of the same row measured on commit `b75bdda0` (61.3 to 71.4).

**Through `mtplx serve`**, 3 coding prompts of 256 tokens each:

| Mode | Decode tok/s | Per prompt | Verify ms | Draft ms |
|---|---:|---|---:|---:|
| `--depth 2` | **66.1** | 67.5, 66.3, 64.3 | 28.9 | 4.7 |
| `--depth 3 --adaptive-policy cost` (min and start depth 2) | 61.4 | 64.9, 58.6, 60.8 | 32.4 | 6.0 |
| `--depth 3` | 57.5 | 58.5, 54.9, 59.1 | 32.4 | 6.0 |

All verify calls were compiled, with 0 fallbacks. No plain-decode run exists on these three prompts, so this table gives no speedup ratio. A plain-decode run through the server on a different prompt gave 42.7 tok/s.

**Through the sweep tool** (`mtp-depth-sweep`), 4 coding prompts, with its own plain-decode baseline:

| Mode | Decode tok/s | Against plain decode |
|---|---:|---:|
| Plain decode | 39.0 | 1.00x |
| Depth 1 | 45.3 | 1.16x |
| Depth 2 | 49.6 | 1.27x |
| Depth 3 | 42.3 | 1.08x |

The sweep tool is slower than the server because it runs one more forward pass after each rejected round. The server does not. That pass took 29% to 35% of decode time at depth 2 and 43% to 45% at depth 3.

Both harnesses agree that depth 2 is faster than depth 3 on short coding answers. Three and four prompts are small samples.

**Through `mtplx serve`, greedy** (temperature 0, thinking off, default settings with context copy on, 4 coding prompts of 256 tokens, same prompts for each mode, on the tested code in a fresh clone):

| Mode | Decode tok/s | Per prompt | Against plain decode |
|---|---:|---|---:|
| `--no-mtp` | 43.1 | 43.1, 43.1, 43.3, 43.0 | 1.00x |
| `--depth 2` | 78.5 | 80.1, 80.4, 82.0, 71.3 | 1.82x |
| `--depth 3` | 72.7 | 76.5, 75.1, 74.7, 64.6 | 1.69x |

This is the only table with plain decode and MTP on the same prompts through the server. Greedy drafts are accepted more frequently than sampled drafts, so do not expect this ratio at temperature 1.0. Prompts 1 and 3 had 3 and 4 context-copy rounds. Prompts 2 and 4 had none.

Why depth 2 wins: the third draft token is kept in only 10% to 19% of rounds, and a third draft costs about 5 ms more per round.

Context copy was off for these numbers. In normal use it is on, and it is faster when the answer repeats text from the prompt (code edits, file rewrites).

## Reasoning settings

The model thinks by default. The pack's chat template knows three effort levels: `xhigh`, `high` and `low`.

| `--reasoning-effort` | What the model gets |
|---|---|
| not set (`auto`) | `high` |
| `low` | `low` |
| `medium` | `high` |
| `high` | `high` |
| `xhigh` | `xhigh` |

`medium` is not a level of this model, so the server sends `high`. `low` is the fastest thinking setting. To turn thinking off, use `--reasoning off` and do not set an effort. Measured: with `--reasoning off` the server returned no reasoning tokens and an answer from the first token, at 72.7 tok/s on one request (the request-field row: median 71.8).

The mapping was checked against the pack's chat template. No speed was measured for any effort level.

## Other presets

## Which settings for which job

| Job | Settings | Status |
|---|---|---|
| Coding agent, default | The recommended command above, with a client token limit of 2,000 or more | Measured: about 67 tok/s while reasoning, about 72 tok/s for the answer. One prompt reasoned for 679 tokens first (about 10 s) |
| Greedy decoding | `--temperature 0`. Add `--no-mtp` if the output must equal plain decode | Measured with thinking off: 78.5 tok/s with MTP, 43.1 tok/s with `--no-mtp`. See Known issues |
| Faster thinking | `--reasoning-effort low` | Mapping checked, speed not measured |
| No thinking | `--reasoning off`, or the preset below | Thinking off with the default sampler: median 71.8 tok/s, answer from the first token. The preset's own sampler is not measured |

**No thinking, fast chat.** The model card's non-thinking sampler. Read from the code and the template, not measured for speed.

```sh
uv run mtplx serve \
  --model gastonmorixe/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16 \
  --profile sustained --depth 2 --reasoning off \
  --temperature 0.7 --top-p 0.80 --top-k 20 --default-presence-penalty 1.5 \
  --no-stats-footer
```

**Depth chosen each round (to try on long sessions, not measured there).** Replace `--depth 2` with:

```sh
--depth 3 --adaptive-policy cost --adaptive-min-depth 2 --adaptive-start-depth 2
```

It was 7% slower than fixed depth 2 on short coding answers. It may do better on long mixed sessions. That is not measured.

**Other devices on your network.** A key is required for any bind that is not localhost.

```sh
--host 0.0.0.0 --api-key-file ~/.mtplx/api-key
```

A missing key file is created and the key is printed once.

**Cooler long runs.** Add `--fan-mode max` to hold the fans at maximum while the server runs.

## Connect a client

- OpenAI base URL: `http://127.0.0.1:8000/v1`
- Model id: `mtplx-qwen4-35b-a3b-optimized-speed-fp16`
- Chat page: `http://127.0.0.1:8000/`

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mtplx-qwen4-35b-a3b-optimized-speed-fp16",
       "messages":[{"role":"user","content":"Write a Python LRU cache class."}],
       "max_tokens":256,"temperature":1.0,"top_p":0.95,"top_k":20}' \
  | python3 -c 'import json,sys; s=json.load(sys.stdin)["mtplx_stats"]; print(s["decode_tok_s"], s["accepted_by_depth"], s["drafted_by_depth"])'
```

Image input and tool calls both passed a live check on this pack.

## Check that the fast path is on

```sh
curl -s http://127.0.0.1:8000/health | python3 -m json.tool | less
```

Look for these values:

- `profile.name` is `sustained` and `depth` is `2`.
- `qwen4_install_reports.fixed_verify.installed` is `true` with `rows: [3, 4]`.
- `qwen4_install_reports.m4_stage3.installed` is `true` with `max_abs_diff: 0.0`.
- `qwen4_install_reports.verify_glue.items.qsa_rope.installed` is `true`.

In each response, `mtplx_stats.graphbank.compiled_verify.fallback_calls` should be `0`. A number above 0 means some rounds ran on the slow path.

## What the server turns on for you

You do not need to set any of these. `mtplx serve` sets them for this model family unless you export a value yourself. The list is from the server log and `/health` of the measured runs on the M1 Ultra, except where it says so.

- Compiled verify at widths 3 and 4, which is why depth 2 and depth 3 both run compiled.
- Fused MoE kernels for the verify step, sized for this model.
- Fused GatedDeltaNet input projections on 30 layers.
- A fused hyper-connection read for plain one-token steps. It uses 8-bit copies of 16-bit weights. Its switch is on in `/health`, and the log has no line that turns it off. No counter confirms that it ran. See "Known issues".
- The small 65,536-row draft output head and the one-sync draft chain.
- Commit of a rejected round without a second forward pass.
- Context copy from the prompt, and the SSD session cache.

Off in the measured runs, by the server log:

- The fused hyper-connection read for multi-row verify steps. It is off on M1 and M2, and the stock path serves it.
- The pre-scatter draft read. The server declines it for this configuration.

## Switches

| Variable | Default | Use |
|---|---|---|
| `MTPLX_CONTEXT_COPY=0` | on | Turn prompt copy off. For clean benchmarks only. |
| `MTPLX_QWEN4_MTP_INDEX_SHARE=1` | off | Reuse the sparse-attention selection across draft steps on prompts above about 2,050 tokens. It has unit tests (`tests/test_qwen4_mtp_index_share.py`). No live speed test yet. |
| `MTPLX_RAMP_ENABLED=1` | off | Longer copy blocks for edit-heavy agent work. It was measured on Qwen 3.8 27B, not on this pack. |

## Native extensions

- A fresh clone builds `mtplx/_engine` only (root `setup.py`). It does not build `native_extensions/qsa_kernels` or `native_extensions/verify_mlp`.
- The release script builds `qsa_kernels` as a separate wheel. It does not build `verify_mlp` (`scripts/release_macos_v1.sh`).
- In the measured serve runs, this pack did not use them. The native MLP lane reported no calls (variant `stock`). The QSA prefill-direct lane is for the Flash-Next geometry: `mtplx/kernels/qsa_prefill_direct.py` sets 24 query heads over 2 KV heads (`_GQA = 12`). This pack has 16 query heads over 2 KV heads (8). This conclusion comes from the geometry, not from a health field.
- Without them, MTPLX falls back to other code paths with no error.
- To build them for Flash-Next packs, see [native_extensions/qsa_kernels/README.md](../native_extensions/qsa_kernels/README.md).

## Known issues

- **Greedy output with MTP on is not equal to greedy output with MTP off.** Measured through `mtplx serve` with its default settings (profile `sustained`, temperature 0, thinking off, 4 coding prompts, 256 tokens): depth 2 gave the same text as `--no-mtp` on 1 of 4 prompts, and depth 3 on 1 of 4. The other three answers are valid code but take a different path after the first changed token. Cause, as far as it is measured: a forward over one token and a forward over several tokens do not give bit-equal results at float16. In the plain model the first difference is in layer 0, in the dense float16 hyper-connection matmuls, at about one rounding step. It grows to as much as 0.85 at the logits. This is also true with all MTPLX kernel switches off: the sweep tool gave 7 of 12 equal runs with the switches on and 7 of 12 with them off. With the serve kernels the one-token path differs more. In three examined cases on the sweep tool's route with the kernel switches off (one at depth 1, two at depth 2), a replay of the exact forward calls of the speculative loop gave bit-equal state and logits at each call. At depth 2 the cache after each examined rollback was also equal to a copy taken before the rejected round, and a replay that holds no rejected rows gave the same logits. So the loop added no error there: the difference to plain decode comes from forwards of different widths. At the two depth-2 divergence points a float32-activation reference (described next) has the two candidate tokens 0.08 and 0.34 apart. It agrees with the MTP token in one case and with plain decode in the other. The serve route, depth 3 and the draft head's own cache are not examined in this way. Against a float32-activation reference, on 3 coding prompts a plain forward of the pack had a mean KL of 0.0026 without the load-time fusions and 0.0021 with them, and the difference comes from one prompt. On 24 prompts the plain value is 0.0058 (the fusions were not measured there). The one-token path and the several-token path were not each compared with that reference. If you need output that is equal to plain decode, use `--no-mtp`. Plain decode gave the same output in repeated runs with the same settings. Its output depends on the kernel settings: across the sweep settings, 3 of 4 prompts had more than one plain output.
- **FP16 and BF16 packs do not give the same logits.** The MTPLX FP16 quality gate failed on one of its two rules: argmax agreement 93.75% (rule 90%), top-20 overlap 86.56% (rule 90%). That gate uses the BF16 pack as its reference. Against a float32-activation reference, on text that the FP16 pack generated, this FP16 pack is closer than the BF16 pack on 22 of 24 prompts (mean KL 0.0058 against 0.0104). The mean difference is 0.0046 with a standard error of 0.0009 over the 24 prompts. The 24 prompts are 18 coding and 6 other, up to 160 tokens each (3 answers ended earlier, at 64, 76 and 157 tokens). Each prompt has equal weight in the mean, and the 24 include the 3 prompts of the first measurement. The reference for the 24 prompts was built from the FP16 pack. On the 3 prompts where references were built from both packs, they agree with each other (KL below 2e-7), after one fix in the measurement script: its first version left the n-gram table in the pack's float type. The gap between the packs is not attributed to one operation. The two packs hold the same weights (the conversion changed 0.0055% of the float values, by at most 3e-8). Each layer runs in the pack's float type: bfloat16 keeps 8 significand bits and float16 keeps 11. Scope: one run for each number, plain forward with the kernel switches off, not the serve route.

## Not measured yet

- Profile `turbo` on this pack.
- Any Mac other than the M1 Ultra 64 GB, including every M2 and every Mac below 64 GB.
- Speed on prose.
- Prompts longer than a few hundred tokens. Decode speed drops as context grows on this model family.
- More than one request at a time.

## If something is wrong

- **Slower than 60 tok/s on short coding answers.** Check `depth` and `profile.name` in `/health`, then `fallback_calls`. Check that no other large model is loaded: 64 GB does not hold two.
- **Template error about reasoning effort.** Your checkout is older than the effort fix. Update it, or send `low`, `high` or `xhigh`.
- **A non-localhost `--host` does not start.** It needs `--api-key` or `--api-key-file`.
