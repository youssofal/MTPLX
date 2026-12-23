# Troubleshooting

Start with:

```bash
mtplx doctor --json
```

## `mlx` Missing

`doctor` should report missing MLX as an actionable runtime dependency issue, not as a traceback. Help, inspect, and init should still work.

## Downloads Fail: huggingface.co Unreachable

Model downloads go through `huggingface_hub`, which honors `HF_ENDPOINT`. On
networks where huggingface.co is blocked, point it at a mirror:

```bash
HF_ENDPOINT=https://hf-mirror.com mtplx pull Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed
```

The same variable applies to `mtplx start` / `mtplx serve` when they pull on
first use. In the app, set Settings → Advanced → HF download mirror; the app
passes it to the daemon and to every pull, and your Hugging Face token is
never sent to a mirror. `mtplx pull` names this knob in its hint whenever a
download fails for a network reason and no endpoint is configured.

## Model Refuses To Run

Run:

```bash
mtplx inspect model --model /path/or/repo --json
```

The model must be `verified` tier for the default path (`mtplx inspect` prints the tier). Architecture-compatible unverified models load with an explicit unverified label and cannot be used for release claims.

## Slow Long Responses

This is a known caveat. Use the benchmark output and profile name when filing an issue. Do not compare `--max` diagnostic runs against no-fan product claims.

## Model Repeats Itself / Loops

If an agent or chat session degenerates into repeating the same phrase or tool call, raise the presence penalty. It is available per request (`presence_penalty` in the OpenAI payload), as a server default (`--default-presence-penalty 1.0` on `start`/`serve`), live via `mtplx settings set`, or with the Presence Penalty dial in the app and dashboard. Values around 0.5–1.5 break repetition; 0 (the default) is an exact no-op. Qwen recommends keeping penalties at 0 for coding and tool-calling work, so prefer fixing the prompt or context before reaching for the dial in agent flows.

## Server Binding

Binding to `0.0.0.0` should require an API key. Prefer localhost for local clients:

```bash
mtplx serve --host 127.0.0.1 --port 8000
```

For a non-localhost bind:

```bash
mtplx serve --host 0.0.0.0 --port 8000 --api-key "$MTPLX_AUTH"
```

Clients should send `Authorization: Bearer <key>` or `X-API-Key: <key>`.

## `--max` Does Not Change Fans

Run:

```bash
mtplx max --status --json
```

If no supported thermal tool is detected, install ThermalForge or TG Pro and ensure the CLI is on `PATH`. MTPLX will not enable hidden spin-loop or clock-anchor fallbacks.

## Fans Stay On Briefly After a Response (Smart Mode)

That is intentional, not a leak. Smart keeps the speed for 20 seconds after the last answer, and until macOS reports that the Mac has cooled, at most three minutes. The gaps of an agent session then drain the heat, and your next turn starts at full speed. Then Apple's automatic curve takes over again.

While a model works, Smart stays silent for the first 8 seconds, so a short answer makes no noise. After that the fans rise with the chip's temperature and never slow down before the work ends. If macOS already reports heat, they go to full at once. If you set a speed in a fan tool, before or during an answer, Smart leaves it alone. Choose Default if you never want MTPLX to touch the fans.

`GET /health` shows what the fan controller last did: `smart_fan_target_verified`, `smart_fan_actual_ramp_verified`, `smart_fan_ramp_latency_s` and `smart_fan_last_error`. If the error mentions sudo, run `mtplx max --grant-sudo` once.
