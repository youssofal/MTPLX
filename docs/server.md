# Server

The server target is OpenAI-compatible local serving, with Anthropic
Messages compatibility available for coding harness smoke tests.

```bash
mtplx serve --host 127.0.0.1 --port 8000 --no-stats-footer
```

See [Concurrency modes](concurrency.md) for scheduler selection, ownership
rules, and model/backend-specific implementations.

The app and CLI use your Mac's chip and memory to suggest a model.
On M3, M4 and M5 Macs below 16 GB, the 4B recommendation is
[Qwen 3.5 4B Optimized Speed V2](https://huggingface.co/Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2)
when it fits comfortably. V2 includes vision. On 8 GB Macs, the original
4-bit pack remains the first choice.
An explicit model selection always wins. See the [model guide](../README.md)
for larger Macs.

Ternary Bonsai 2 27B and Flash-Next Optimized Quality need MTPLX 2.12.0 or
later. The app shows the Recommended badge when the Mac has at least 1.5
times a model's peak memory. Before a download, the app and `mtplx pull` ask
for the bytes still to download plus 5 GiB of free disk. Neither rule changes
engine memory limits, context windows or admission checks.

The catalog's memory figure for Flash-Next Optimized Quality is the memory
planner's estimate at a 128K context. Serving derives memory use from the
actual weights and context, and the catalog neither caps the context nor
changes the planner.

Endpoints:

- `GET /health`
- `GET /metrics`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/responses` (Codex Responses compatibility with hosted tools
  disabled; stateless text + client-executed function/custom/namespace tools)
- `POST /v1/completions`
- `POST /v1/messages`
- `GET /admin/sessions`
- `POST /admin/cache/clear`

## Loading models on demand (`--jit`)

One MTPLX server process holds one model, so an agent that wants to switch
models used to need a restart with new flags. `--jit` puts a small router on
the public port instead. It reads the `model` field of each request, starts
an ordinary `mtplx serve` for that model, and replaces it when a request names
another one:

```bash
mtplx pull Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed
mtplx pull Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance
mtplx serve --jit --port 8000
```

Nothing loads at startup. The first request for a model loads it, and a
request for a different model reserves the swap, waits for requests in flight
to drain, stops the loaded model, loads the new one, and then runs. Only one
model is resident at a time, so a request for a model that exceeds the Mac's
usable engine memory budget or available headroom is refused with a 503 before
the loaded model is stopped.

- `GET /v1/models` lists every installed model, with `loaded: true` on the
  one in memory. Models that are not on disk are not listed and are not
  downloaded by a request; run `mtplx pull` first. Queries with
  `?capability=embedding` or `?capability=rerank` work before any chat model
  loads and return the configured retrieval models (or an empty list when none
  are configured) instead of `503 no_model_loaded`.
- `model` accepts the Hugging Face id, the catalog id, an alias, the id the
  plain server reports (`mtplx-qwen38-27b-optimized-speed`), or the folder
  name (including non-catalog local model folders and cached HF repos). An id
  that matches no installed model gets a 404 listing what is installed,
  instead of the plain server's answer from whatever is loaded. A request
  with no `model` uses the loaded model, or is a 400 if none is.
- Streaming requests to an already-loaded warm model proxy the upstream
  status, headers, and SSE stream directly. When a cold load or model swap is
  actually in progress, the router opens the SSE stream and sends
  `: loading model` comments every 5 seconds while loading so client timeouts
  do not fire; a load that fails mid-stream ends with a protocol-appropriate
  error event (including `event: error` and `event: response.failed` on
  `/v1/responses`, and `event: error` on `/v1/messages`).
- `--jit-models A,B` limits the switchable models to that list.
- A loaded model stays loaded until another model is requested or the router
  stops. `--jit-idle-unload SECONDS` also stops it after that long with no
  request in flight, which frees its memory; the next request reloads it.
  (Configured retrieval models use `--retrieval-idle-timeout SECONDS`.)
- Other `mtplx serve` flags (`--depth`, `--profile`, `--memory-limit`,
  `--allow-swap`, `--cache-dir`, `--model-search-dir`, ...) are forwarded to
  each model's server, and `--memory-limit` is also enforced by the router's
  fit check. `--model`, if given, is only the model that model-less requests
  load. Under `--jit`, `--open-browser` prints a notice instead of launching a
  browser tab at startup because no model is loaded until the first request.
- `--api-key`, `--api-key-file`, and `MTPLX_API_KEY` are checked by the
  router using constant-time comparison; internal loopback model servers run
  with `--no-auth`, auth env vars scrubbed, and client auth headers stripped.
- `/health` reports the loaded server's fields with a `jit` block;
  `/metrics` and `/admin/*` hold a request lease while proxying to the loaded
  model and return 503 until one is loaded.

A swap takes as long as loading the model (tens of seconds for a 20 GB pack),
and alternating models on every request reloads each time, so switch between
sessions rather than between turns.

## Request priority (`X-MTPLX-Priority`)

Foreground requests on `/v1/chat/completions`, `/v1/responses`, `/v1/messages`,
and `/v1/completions` accept a priority hint via the case-insensitive
`X-MTPLX-Priority` HTTP header (or `metadata.priority` in the request body;
the explicit header takes precedence):

| Value | Behavior |
|---|---|
| `high` (or `1`) | Runs ahead of queued `normal`/`low` requests and cleanly preempts an in-flight lower-priority chunked prefill at chunk boundaries. |
| `normal` (or `0`) | Default priority; requests within the same priority rank run FIFO. |
| `low` (or `-1`) | Runs behind `high` and `normal` foreground traffic (ideal for background or batch turns). |

Unrecognized or out-of-range priority values (numeric values outside `[-1, 1]`) log a warning, emit a pure-ASCII `X-MTPLX-Priority-Warning` response header, and safely fall back to `normal`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-MTPLX-Priority: high" \
  -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

### Hermes

Point Hermes at the router and change `model.default` in
`~/.hermes/config.yaml` to switch:

```yaml
model:
  default: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
  # or: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance"
  provider: custom
  base_url: "http://127.0.0.1:8000/v1"
  api_key: "mtplx-local"
  api_mode: chat_completions
  default_headers:
    x-mtplx-client: hermes
```

## n-gram table pre-read (`--ngram-prewarm`, on by default)

Models with a streamed n-gram sidecar (the Qwen 3.8 Flash-Next family) keep a
29.8 GiB PLE table on SSD and gather rows from it through a memmap. Those rows
are hash-scattered, so a cold table means demand faults during decode -
serial, and flat at ~1.4 GiB/s however many threads touch them - while reading
the file sequentially runs at ~12 GiB/s. Cold sidecar rows measured 56 tok/s
against 68.8 tok/s warm, and the first prefill chunk stops being bimodal
(1.9 s vs 4.4 s on the same build, tracking nothing but table residency).

So the server pre-reads the table at model load, and logs what it decided:

```
[mtplx] n-gram table pre-read plan: mode=auto source=default table=29.8 GiB free=44.0 GiB reserved=8.0 GiB margin=6.0 GiB budget=29.8 GiB order=prefix
[mtplx] n-gram table pre-read 29.8 GiB in 2.5 s (12.1 GiB/s)
```

### How much

`--ngram-prewarm auto|all|off|<GiB>` (env `MTPLX_NGRAM_PREWARM`; the flag wins).

| value | meaning |
| --- | --- |
| `auto` (default) | `min(table, free − KV reservation − 6 GiB margin)` |
| `all` | the whole table, whatever the machine has left |
| `<GiB>` | a fixed budget, e.g. `--ngram-prewarm 12` or `12GiB` |
| `off` (or `--no-ngram-prewarm`) | serve at the as-found page-cache rate |

`auto` exists because the whole table usually does *not* fit. On a 128 GB Mac
MTPLX wires ~85 GB of weights; a 32 GB table plus the KV cache does not go in
what is left. (A 4-bit pack that wires ~68 GB can afford the full read, which
is why other servers get away with an unconditional pre-read.)

- **free** is `vm_stat` free + inactive + purgeable, read at the moment of the
  pre-read - i.e. after the weights are mapped, so it is real headroom rather
  than a boot-time guess. Darwin counts purgeable pages inside active/inactive
  too, so the number is slightly optimistic, and `speculative` is deliberately
  excluded because it is largely the page cache the pre-read competes with.
- **KV reservation** is the same arithmetic the server's `MemoryPlan` uses -
  `(dense KV bytes/token × quant factor + QSA aux bytes/token) × context
  window`, straight out of `config.json`. The plan itself is built after the
  model load and the pre-read happens inside it, so the number is computed
  from the same inputs and published before the load. Unknown inputs publish
  zero and say so in `/health`.
- **margin** is a flat 6 GiB: roughly what macOS keeps for the window server
  and the compositor plus one MLX allocator cache round. Being wrong here is a
  swap storm rather than a slow first token, so it is a constant, not a ratio.

If the headroom goes negative the pre-read is skipped with
`skipped_reason: "no_headroom"` - it never evicts the weights it just loaded.

### Which rows

A budget smaller than the table has to choose. `--ngram-prewarm-order PATH`
(default `<model>/ngram-hotness.npy` when present) supplies a 1-D `.npy`
array of `int64` row ids in descending gather frequency; the pre-read warms
those rows, coalesced into page-aligned runs, instead of the first N bytes of
the file.

At a given budget both orders warm the *same number of pages* - a 16 KiB page
holds ~163 of the 100-byte rows and the rows are hash-scattered, so a hot row
costs a whole page either way. What changes is which pages. On HumanEval,
50,000 hot rows - 0.016% of the table's 320,001,536 rows, ~0.8 GiB of pages -
cover 76% of that corpus's gathers. The cost is random reads: measured
~4.6 GiB/s against ~12 GiB/s sequential, so hotness ordering pays when the
budget is a fraction of the table and loses when it is not (a budget that
covers the table always takes the sequential path).

### The other pool

The pre-read competes with MLX's own reclaimable buffer cache, which is
controlled by `MTPLX_MLX_CACHE_LIMIT` (`off`/`none`/`unlimited` to disable;
`--mlx-cache-limit` is also accepted when invoking `mtplx.server.openai`
directly). It defaults to a RAM tier - 8 GiB at 100 GB and above - and is
bounded down automatically when `--memory-limit` (`MTPLX_MEMORY_LIMIT_BYTES`)
or `MTPLX_MEMORY_BUDGET` is set. `/health` reports it as `mlx_cache_limit`
with the applied `limit_bytes`. That pool is reclaimable, so it is not lost
memory, but it is 8 GiB the page cache does not get; lowering it is the first
lever if `auto` keeps sizing the budget too small. The engine returns the pool
to macOS in the gap between two turns, when the answer is delivered and the chat
kept, so between requests it holds nothing
(`MTPLX_CLEAR_CACHE_AFTER_REQUEST=off` keeps it, `always` returns it before the
answer's end; the scheduler stats count the later idle returns under `owner_idle`). While work runs the pool keeps its full
limit: a prefill reuses its buffers inside every chunk, and a 2 GiB limit
cost 6 to 10% of the 16K and 64K prefill rate on a 128 GB Mac.

### What `/health` reports

```json
"ngram_prewarm": {
  "enabled": true, "mode": "auto", "order": "prefix",
  "table_bytes": 32000154008, "budget_bytes": 32000154008,
  "warmed_bytes": 32000154008, "seconds": 2.5, "gib_per_s": 12.1,
  "free_bytes": 47244640256, "reserved_bytes": 8589934592,
  "margin_bytes": 6442450944, "source": "default", "skipped_reason": null
}
```

**Caveat.** This warms the page cache; it does not pin it. Under memory
pressure macOS can evict those pages again, and the pre-read has no way to
notice - `/health` will still report the load-time numbers. The hot-row LRU
(`MTPLX_NGRAM_HOT_MB`, default 1024) holds the popular rows in RAM and is
unaffected. A periodic re-warm, or growing that LRU to cover the hot set the
hotness file already identifies, is the follow-up - deliberately not part of
this change.

## Warm session cache (RAM bank) limits

Every conversation's KV state is kept warm in RAM after a turn so the next
message in that conversation restores instead of re-reading the prompt. Nothing
in the daemon drops warm state on a short clock: the only idle timer is one
hour, and the ten-minute number that appears in the code decides which
session is evicted *first* when the cache is over budget, not whether anything
is evicted at all. `/health` reports the live values under `session_bank`
(`idle_ttl_s`, shown as `null` when the sweep is off, `active_pin_ttl_s`,
the byte budgets and, after a miss, `last_miss_reason`).

These environment variables are read by the daemon at start (`mtplx start`,
`mtplx serve`, and the app's daemon, which inherits the login environment):

| Variable | Default | Meaning |
|---|---|---|
| `MTPLX_SESSION_BANK_IDLE_TTL_S` | `3600` | Seconds a warm entry and its session may sit untouched before the idle sweep drops them. `0` disables the sweep: entries live until the byte budgets, real memory pressure or a restart take them (the SSD tier keeps its copy either way). |
| `MTPLX_SESSION_BANK_ACTIVE_PIN_TTL_S` | `600` | Sessions that touched the cache within this many seconds are evicted last when the cache is over budget. `0` turns the preference off. |
| `MTPLX_SESSION_BANK_MAX_BYTES` | `auto` | Total warm-cache budget. `auto` is what the memory plan leaves beside the model, at least 1 GiB and at most 48 GiB; it gives room back while chats need it. Sizes such as `24G` are accepted. |
| `MTPLX_SESSION_BANK_PER_SESSION_BYTES` | `auto` | Budget for one conversation's warm state: two thirds of the total budget, held under what the machine can restore (half of the engine budget left after the weights and 3 GiB of transients, since a restore holds the snapshot next to its banked copy). 64 GB Mac with the 27B: 13.2 GiB; 128 GB with the 27B: 32 GiB; 128 GB with Flash-Next: 10.5 GiB. Sizes such as `12G` are accepted. |
| `MTPLX_SESSION_BANK_MAX_ENTRIES` | `64`, or three for each answer that may run at once if that is more | Maximum number of warm entries across all conversations. |

A long conversation that starts over after a pause is a cache *miss*, not an
expiry: open `/health` right after the slow turn and read
`session_bank.last_miss_reason` and `last_prefix_diagnostic`.

**A conversation over its per-session budget.** Its snapshot is not copied.
The cache keeps a reference to the live KV instead, so the next turn can
continue without a prefill. That reference holds real memory, and `/health`
reports it: `session_bank.lease_entries` and `lease_nbytes`, and
`held_nbytes` on each entry (`nbytes` stays the snapshot size, which is 0
for a reference). It counts against `MTPLX_SESSION_BANK_MAX_BYTES`, a
conversation keeps one at most, and memory pressure can release it; the
conversation then restores from the SSD tier or prefills. Setting
`MTPLX_SESSION_BANK_PER_SESSION_BYTES` *lower* to save memory does not save
any: it only moves more conversations onto this path, where every turn after
the limit depends on that single reference.

**What the memory guards compare.** The guards that run before a long prompt
and in the background compare MLX's own account (`active + cache`) with the
Metal memory limit. They also read the process's real footprint from macOS
(`phys_footprint`, the number the system's own memory-pressure logic uses)
and add the part of it that MLX's account does not explain, beyond what a
daemon normally holds outside Metal. `/health` and `/v1/mtplx/snapshot` show
both under `mem`: `phys_footprint_bytes` and `host_overhang_bytes`.

| Variable | Default | Meaning |
|---|---|---|
| `--memory-limit SIZE\|max` (`MTPLX_MEMORY_LIMIT_BYTES`) | 75% of RAM; from 128 GB up at most RAM minus 38 GiB (90 GiB on a 128 GB Mac); 192 GiB at most | The engine's Metal memory limit: weights, KV, the session cache and transients are planned inside it. The 128 GB default leaves a desktop's other apps room: with 16 GB of other apps open, a 96 GiB limit made the guard refuse a compaction-size prompt to keep the Mac alive, where 90 GiB served it. A model whose resident floor is above that keeps the 75% rule (96 GiB on 128 GB), and one above the 75% rule gets everything outside macOS's reserve. `max` uses everything outside macOS's own reserve (112 GiB on a 128 GB Mac), for a headless server with nothing else running; it is never under the default, so on Macs of 32 GB and under it is the default. The guard's whole-Mac checks (free pages, compressor growth) apply at every limit. Sizes such as `96G` are accepted; the app's Memory setting writes the same variable. |
| `--allow-swap` (`MTPLX_ALLOW_SWAP=1`) | off | Serve past this machine's memory fit: restores the model's full default context window and admits prompts past the fit instead of refusing with HTTP 507. Expect swap and slower decode when active. |
| `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` | `auto` | Process memory outside MLX's account that the guards treat as normal. `auto` is RAM/16, at most 8 GiB, and at most a twelfth of an explicit memory limit. `0` makes every byte above MLX's account count, which is stricter than the memory plan and reads a full session on a 48 GB Mac as critical. Sizes such as `12G` are accepted. |

## SSD session cache (cold tier) limits

Committed sessions are also written to `~/.mtplx/session-bank/` (or
`--ssd-session-cache-dir`) so they restore after a restart. The store is
content-addressed: `entries/` holds one `payload.json` per snapshot naming
the `blobs/` files that make it up, and `manifest.sqlite` names the entries
a restore may use. A blob shared by several snapshots of one conversation is
stored once.

| Setting | Default | Meaning |
|---|---|---|
| `--ssd-session-cache {on,write-only,off}` | `on` | Whether sessions are written to and restored from SSD. |
| `--ssd-session-cache-max-size` | `100GB` (`32GB` on 64 GB Macs unless the disk has 150 GiB free, `24GB` on 32 GB, `16GB` on 16 GB) | Cap on the **whole** store directory as it sits on disk, orphaned files included. The effective cap is `min(this, free_disk / 4)`, and writes stop below 10 GiB free. When a write would take the store over the cap, garbage is reclaimed first and only then are the least recently used entries evicted. |
| `MTPLX_SSD_WRITE_BUDGET_PER_HOUR` | `128G` | Rolling one-hour byte budget for SSD writes (SSD wear); writes beyond it are skipped for the hour. |
| `MTPLX_SSD_WRITER_BACKLOG_BYTES` | `4G` | Bytes of encoded snapshots the writer may hold in RAM while waiting to write; larger single entries stream to disk instead. |
| `MTPLX_LAST_WAY_OUT_SSD_MAX_S` | `90` | Maximum seconds per write during prefill admission (including idle chats) and Qwen4 batch growth, including last-resort eviction. The deadline is one second plus the bytes held divided by 85,000,000, capped at this value. The Mac app's **SSD write timeout** sets 1–90 seconds at the next server start. |
| `MTPLX_SSD_READ_THREADS` | `8` | Threads that read a restore's blobs in parallel (1 to 64); each tensor's blocks land in one reused buffer. |
| `MTPLX_SSD_NOCACHE` | `write` | macOS: which SSD cache blob I/O uses `F_NOCACHE`, so it does not also fill the file cache that shares memory with the model: `write` (default), `read`, `all` (`1`) or `off` (`0`). Reads stay cached by default: they are faster with the cache's read-ahead. |

An OpenCode `compaction` or `generate` request that runs on a separate slot
protects its parent chat from memory reclamation and automatic SSD eviction
in the same server process. If both cannot fit,
the side request may receive HTTP 507. The original chat can still take its
own live cache. Explicit cache clears and invalid-state removal still apply.

If a write fails, the daemon logs `release_write_out` with its outcome, size,
elapsed time and budget. A failed write can still leave the next turn with
no saved prefix. The hourly write budget and free space limits still apply.

**Orphaned files.** A crash between a blob write and its manifest row, an
interrupted write, or a blob whose last entry was evicted while a sibling
still shared it can leave files the manifest no longer reaches. The daemon
reconciles the store against its manifest every time it opens the cache:
a background pass that yields to requests, deletes what nothing names, and
prints one `mtplx_ssd_session_cache_reconcile` line to the daemon log with
what it reclaimed and what the store holds. The same pass runs whenever a
write finds the store over its cap. `/health` reports the store under
`ssd_session_cache` (`entries`, `managed_disk_bytes`, `orphan_disk_bytes`,
`orphan_cleanup_runs`, `startup_reconcile`).

To inspect or clean a store by hand, with or without a daemon running:

```bash
mtplx gc            # report: live entries, bytes on disk, what is orphaned
mtplx gc --apply    # delete the orphaned files (refuses while a daemon runs)
mtplx gc --apply --force   # ...even beside a running daemon
mtplx gc --dir /path/to/session-bank --json
```

`mtplx gc` needs no MLX and no model: it reads `manifest.sqlite` and the
directory tree. `--apply` refuses to run while a daemon answers on the
default ports, because an out-of-process pass cannot see that daemon's
writes in flight; `--force` overrides that when you know the daemon is idle.
`--dir` defaults to the `ssd_session_cache_dir` in your saved config, then
`~/.mtplx/session-bank`.

## Sharing on your network (other devices, Parallels/VM guests)

The default bind is `127.0.0.1`: only this Mac can connect. To reach MTPLX
from other devices — or from a Windows VM in Parallels/VMware/UTM on the same
Mac, which arrives over the virtual network rather than loopback — bind all
interfaces. Non-localhost binds require an API key; if the key file doesn't
exist yet it is created with a fresh key and printed once:

```bash
mtplx serve --host 0.0.0.0 --port 8000 --api-key-file ~/.mtplx/api-key
```

Startup prints a `Network OpenAI API Base URL` (your Mac's LAN address, e.g.
`http://192.168.1.20:8000/v1`). On the other machine, point any
OpenAI-compatible client at that base URL with the printed key as the API
key (sent as a Bearer token). Parallels shared networking reaches the Mac's
LAN address directly; macOS may ask once to allow incoming connections —
click Allow. To pass the key inline instead of a file:

```bash
mtplx serve --host 0.0.0.0 --port 8000 --api-key "$MTPLX_API_KEY"
```

On a network you trust, you can serve without a key. It takes two flags, so
it never happens by accident: `--no-auth` switches the key off and
`--trust-network` confirms that a non-localhost bind may run without one.
Anyone who can reach the port can then use the model, and the startup banner
says so.

```bash
mtplx serve --host 0.0.0.0 --port 8000 --no-auth --trust-network
```

An SSH tunnel (`ssh -N -L 8000:localhost:8000 you@your-mac`) keeps the
server on localhost and needs no key either.

For Open WebUI, set the OpenAI-compatible base URL to:

```text
http://127.0.0.1:8000/v1
```

For Dockerized Open WebUI, the container must use the host gateway URL, not the host's loopback URL:

```bash
mtplx openwebui docker-command
```

That helper disables Open WebUI's Ollama probe and background task generations
so MTPLX only serves visible chat turns by default.

Leave Open WebUI's Controls (temperature, top P, top K and the rest) on
Default. A value left on Default is not sent, so MTPLX applies the sampler and
reasoning settings it uses for the loaded model, the ones the dashboard shows.
A value changed in Open WebUI is sent with every request; see
[Who controls connected-app settings](api.md#who-controls-connected-app-settings)
for when MTPLX follows it.

For Anthropic Messages-compatible clients, point the client base URL at the
bare server root — no `/v1` suffix:

```text
http://127.0.0.1:8000
```

The Anthropic SDK appends `/v1/messages` itself; a `/v1` base would request
`/v1/v1/messages`, which is not a registered route.

## Android Studio

Android Studio's external model provider should use the OpenAI-compatible URL
schema and the MTPLX `/v1` base URL:

```text
URL: http://127.0.0.1:8008/v1
URL schema: OpenAI-compatible
API key: leave blank for localhost unless MTPLX was started with --api-key
```

Refresh the model list after the server starts. MTPLX supports the OpenAI chat,
streaming, and tool-call request shape used by local coding clients; Gemini-only
proprietary behavior is outside that compatibility contract. To verify a local
setup, run:

```bash
mtplx doctor android-studio --port 8008
```

Since 2.5.3 the stats footer only appears on MTPLX-owned surfaces (the app
and the built-in browser chat); API clients such as Open WebUI, Claude Code,
and OpenCode never receive it, so no flag is needed for them.
`--no-stats-footer` still turns it off everywhere, and
`MTPLX_STATS_FOOTER_SCOPE=all` restores the pre-2.5.3 behavior. Metrics
remain available at `/metrics`.

## Constrained decoding (`response_format`)

Requests with `response_format` (`json_schema` or `json_object`) use
`llguidance` grammar masking, including native thinking preludes on Qwen and
Inkling models. MTPLX raises `llguidance`'s lazy lexer-state limit to
`2,000,000` by default so long reasoning preludes before structured JSON do
not hit the upstream `250,000` cap. Override it with a positive integer via
`MTPLX_MAX_LEXER_STATES` if a very large schema or extra-long prelude requires
more states:

```bash
MTPLX_MAX_LEXER_STATES=4000000 mtplx serve
```
