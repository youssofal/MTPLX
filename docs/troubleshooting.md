# Troubleshooting

Start with:

```bash
mtplx doctor --summary
mtplx doctor --deep --json
mtplx doctor --bundle
```

Expected production failures should be actionable, not tracebacks:

| Symptom | Repair |
|---|---|
| MLX missing | `python3 -m pip install -U mtplx` from native arm64 Python 3.11 to 3.14 |
| Rosetta Python | switch to native arm64 Python and rerun `mtplx doctor` |
| default model missing | `mtplx pull Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed` |
| Open WebUI cannot connect | use `http://127.0.0.1:8000/v1` on the host, or `http://host.docker.internal:8000/v1` inside Docker |
| Docker daemon stopped | start Docker Desktop |
| low disk/RAM | change `MTPLX_MODEL_DIR`, free storage, lower context/profile, or use a smaller model |
| huggingface.co unreachable / blocked | CLI: `HF_ENDPOINT=https://hf-mirror.com mtplx pull <repo>` (same variable for `start`/`serve`); app: Settings → Advanced → HF download mirror. Your HF token is never sent to a mirror. |
| an empty answer with `finish_reason: "length"` | the model was still thinking when `max_tokens` ran out: raise it, or send [`thinking_budget`](api.md#a-limit-for-the-thinking) |
| temperature 0 gives other words with drafting than without | expected. Temperature 0 takes the word with the highest score, and plain decoding, the model's own heads (`mtp`) and the block drafter compute that score in steps of different size, so the last digits can differ. Where two words score almost the same, the answers part. Every draft is checked by the full model in each mode. To compare runs word for word, keep the mode the same (`--speculation off`, `mtp` or `block-drafter`), send one request at a time, and have the prompt read fresh with the request header `X-MTPLX-Cache-Mode: bypass`: a prompt that comes back from the cache is computed in other steps too |

See [TROUBLESHOOTING.md](../TROUBLESHOOTING.md) for the wider table.
