# Opt-in MongrelKV v1/v2 (`.mkkv`, `MHSP`, `CHSP`) Integration for MTPLX

## Summary

Adds opt-in support for loading and hydrating pre-encoded **MongrelKV** binary memory pages into MTPLX across Apple Silicon models (Gemma 4 / Bolt sparse global-only `.mkkv`, Qwen4 hybrid GDN+QSA `MHSP`, and Cascade 3 / Nemotron-H hybrid Mamba-2+NoPE `CHSP`), with **zero duplicated wire codec code** and **zero overhead when disabled**.

All binary parsing, CRC32/SHA-256/HMAC-SHA256 verification, closed-schema manifest checks, FP64 RoPE rebasing, and MLX cache hydration delegate directly to the canonical `mongrelkv` artifacts:

- **Native C++20 (`native/engine/mongrelkv.{h,cpp}` + `native/CMakeLists.txt`):** Consumes canonical `<mongrelkv.h>` (auto-discovered via `-DMONGRELKV_INCLUDE_DIR`, `third_party/mongrelkv/c`, or `../mongrelkv/c`, with a clean fail-closed `-DMTPLX_HAS_MONGRELKV=0` stub when absent). Provides confined POSIX loading, two-phase atomic staging/commit for `MKKV`/`MHSP`/`CHSP`, checked FP64 RoPE rebasing, normative cache-salt derivation/escaping, and `MtpPrefixBoundaryGuard` for speculative/MTP rollback boundary protection.
- **Python / MLX Runtime & Server (`mtplx/mongrelkv.py`, `mtplx/generation.py`, `mtplx/backends/gemma4_assistant.py`, `mtplx/server/openai.py`, `mtplx/server/responses.py`, `mtplx/cli.py`, `mtplx/commands/public.py`, `pyproject.toml`):** Consumes canonical `mongrelkv` + `mongrelkv-mlx` (`pip install 'mtplx[mongrelkv]'`).

## Security & Runtime Invariants

- **Disabled by default:** Activated only when `--enable-mongrel-kv-dir <DIR>` is passed to `mtplx serve` / `mtplx start` / `mtplx.server.openai` (canonicalized via `os.path.realpath` for symlinked roots such as `/tmp` -> `/private/tmp`). Optional `--mongrel-kv-hmac-key` or `--mongrel-kv-hmac-key-file` (owner-only `0600`, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, regular file `<= 4096 B`) enforces signed manifests and mandatory `.raw` sidecar binding.
- **Confined descriptor-pinned I/O:** Rejects path traversal (`..`), absolute paths, symlinks on page/manifest/`.raw`, POSIX FIFOs (`mkfifo`, non-blocking), closed-schema unknown/duplicate JSON manifest keys, `system_prompt_sha256` mismatches (unconditionally blocking `system_prompt_sha256`-bound pages on `/v1/completions`, including `sha256("")`), and `<model_path>/mindfall_base_fingerprint.json` mismatches.
- **Zero MLX / Metal ops on the FastAPI asyncio event loop:** All security, manifest, geometry, `layer_types` symmetry / full global coverage, RoPE, thinking/reasoning, multimodal, and `pos_offset` / context-window checks execute purely in Python/NumPy on the event loop before streaming begins (returning pre-stream HTTP 400 before SSE headers open). All MLX array allocation and cache hydration execute strictly on the generation worker thread.
- **Strict solo AR & cache isolation:** MongrelKV requests force `generation_mode="ar"`, bypass MTP/speculative/block-draft/V3/AR-batch/stream-hub lanes, never read from or write to `SessionBank` or the SSD session cache, reject active `paged_kv_quantization != "off"` and S-Mode (`compute_mode != "lossless"`), clamp `response_max` against effective prompt length (`len(prompt_ids) + injected_tokens`), escape spoofed `mongrelkv:` `prompt_cache_key` values on `/v1/responses`, and enforce `enable_thinking == false` across all thinking/reasoning/budget/`output_config`/`chat_template_kwargs` surfaces.
- **RoPE & sparse SWA correctness:** Single-pass FP64 RoPE rebasing with `delta_pos = pos_offset - captured_token_origin` (`P_orig`), supporting flat and nested `rope_scaling`/`rope_parameters` (including linear `factor`), clearing expired pre-window SWA `RotatingKVCache` entries when `pos_offset > 0` and `page.n_tokens >= max_size`, rejecting `pos_offset > 0` on local-layer `MKKV` scopes (even when `pos_offset == P_orig`), and rejecting non-zero `pos_offset` / `captured_token_origin` on hybrid `MHSP`/`CHSP` pages.

## CLI & API Usage

```bash
# Opt-in server startup with HMAC key file (chmod 0600)
mtplx serve <model> \
  --enable-mongrel-kv-dir /path/to/pages \
  --mongrel-kv-hmac-key-file /path/to/hmac.key
```

```json
POST /v1/chat/completions
{
  "model": "served-model",
  "messages": [
    {"role": "system", "content": "Strict system prompt."},
    {"role": "user", "content": "Answer using the hydrated memory."}
  ],
  "mongrel_kv": {
    "page": "memory.mkkv",
    "pos_offset": 0
  }
}
```

`/v1/messages` (Anthropic) and `/v1/completions` (for pages without `system_prompt_sha256`) also accept `mongrel_kv` or `mongrel_kv_page` / `mongrel_kv_pos_offset`. `/v1/responses` fails closed with HTTP 400 on MongrelKV fields.

## Verification

### Verified on Linux x86_64 host

1. **C++20 Native Module (`tests/test_mongrelkv.cpp`, compiled with BOTH GCC and Clang under `-std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all`):**
   - Full mode (`-DMTPLX_HAS_MONGRELKV=1`): `11/11` official positive fixtures (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2), `34/34` official negative fixtures (incl. `mkkv_corrupt_crc32`), `3/3` official FP64 RoPE golden vectors (`<= 1e-6`, bit-identical unrotated dims), official signed `bound_page` bundle + adversarial manifests (`duplicate_key`, `unknown_field`, `unbound_hmac`), POSIX traversal/symlink/`mkfifo` confinement, two-phase atomic sentinel preservation, and `MtpPrefixBoundaryGuard` rollback clamping + SWA check — **PASS on both GCC and Clang (0 warnings, 0 ASan/UBSan findings)**.
   - Stub mode (`-DMTPLX_HAS_MONGRELKV=0`): **PASS on both GCC and Clang**.
2. **Python + Real `mlx-cpu` Suite (`pytest tests/test_mongrelkv.py`):**
   - Official `mongrelkv.cli --conformance` suite (`59/59`), HMAC key file `0600`/`O_NOFOLLOW`/FIFO/symlink policy, real `mlx-cpu` `MKKV` v1/v2 (`bf16`/`int8_g32`/`int4_g32`/`mixed_v2`) + `P_orig` + flat linear `rope_scaling` + expired SWA cleanup + incomplete global rejection, real `mlx-cpu` Qwen4 `MHSP` v1/v2 + looped-Qwen4 rejection, real `mlx-cpu` Cascade 3 `CHSP` v1/v2, live `generate_ar` & `generate_gemma4_ar` bit-identical token parity + `SpySessionBank` zero-leak isolation, `_run_generation_dispatched` solo AR isolation, zero-MLX-ops FastAPI event-loop trap (`mx.array`/`mx.eval` forbidden), live FastAPI `TestClient` across `/v1/chat/completions`, `/v1/messages`, `/v1/completions`, and `/v1/responses` (all thinking/reasoning/budget/`output_config`/multimodal/confinement/S-Mode/KV-quant HTTP 400 checks), and CLI parser tests — **13/13 PASS**.
3. **Hygiene:** `ruff check mtplx/mongrelkv.py tests/test_mongrelkv.py`, `py_compile` across all modified Python files, `git diff --check`, and zero hardcoded local paths or AI attribution markers.

### macOS Apple Silicon Scope (Not Executed on Linux Host)

- Building the macOS-only Objective-C++/Metal/nanobind `mtplx._engine` wheel (`native/CMakeLists.txt` with `-framework Metal`) and running live Metal GPU benchmarks on Apple Silicon hardware were not executed on this x86_64 Linux host. All portable C++20 native engine code (`native/engine/mongrelkv.{h,cpp}`) and Python/MLX hydration, server, and generation paths were verified end-to-end on Linux x86_64 (`mlx-cpu` + GCC/Clang ASan+UBSan).
