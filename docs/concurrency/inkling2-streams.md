# Inkling 2 Mini: many requests at once

This is how MTPLX serves several requests at the same time on Inkling 2 Mini. It is one backend's implementation
of the generic [concurrency contract](../concurrency.md). It is on by default: there is no flag to set.

## What a user gets

- **Every request starts answering at once.** A request that arrives while others are decoding does not wait for
  their answers to end. Its prompt is read while the others keep decoding between the pieces of that read, and its
  first token comes as soon as its own prompt is read.
- **One request alone is served exactly as before.** It runs the same rounds as before, so a greedy request gives
  exactly the tokens it gave before. The only difference is that a second request can now join them.
- **Every request keeps its own answer.** Each one has its own prompt, sampler, seed, stop strings, token budget,
  cancellation, tool calls, reasoning and output stream. For a given seed, its tokens are the tokens it gets when it
  runs alone on the same server. (A seeded sampled request can give different tokens on different server starts,
  as it could before; a greedy one gives the same tokens on every start.)
- **Sub-agents that share a long system prompt read it once.** Prompt reads run one at a time, in arrival order, so
  the second request's prompt is matched against the session bank after the first one has saved it. The followers
  restore the shared part, up to the last saved boundary inside it, while the first one is still answering, and read
  only the rest; each follower's tokens are the tokens it gets when the requests are sent one after another.

## How it works

Every Inkling generation in `mtplx serve` is a *stream*. The request's whole server-side body (admission, memory
guards, the session bank's commits, the request record) runs on the model's owner thread as a resumable step function,
each request in a context of its own. A hub (`mtplx/server/inkling_streams.py`) drives the open streams:

1. **Rounds.** Every stream that is decoding yields once per round. The hub advances all of them with one call to
   the engine (`mtplx.models.inkling.streams.run_round`), then lets each stream emit its tokens and check its own
   stop conditions. Streams join and leave between rounds.
2. **Joining while others decode.** One prompt is read at a time, first come first served. Between two chunks of
   that read, the streams that are already decoding take a round, so they never freeze for a whole prompt read.
   The reader's chunks are exactly the chunks it would read alone, so its tokens do not change. How often they take
   one is bounded both ways. While requests are starting (one prompt read, or several waiting requests read one
   after another), the decoders' rounds take at most half the time those reads take, each round counted at the cost
   the last rounds of its width had: the newcomers start at most about 1.5 times later than they would with nothing
   decoding, and the decoders get at most a third of the time meanwhile. And no decoder waits more than about a
   second (plus one chunk, or one short read) for a round. Cheap rounds (a few streams, or the shared round) run at
   every chunk boundary; expensive ones (many streams taking turns) every few, and a queue of waiting requests is
   read first between them. `/health` `scheduler.streams` reports the boundaries, the ones without a round, the
   rounds put off so that a waiting request's read went first (`rounds_deferred_for_reads`), and the decoders'
   longest wait for a round while another request read its prompt or finished (`decoder_wait_ms_max`).
3. **Finishing.** A stream that reaches its end (a stop token, `max_tokens`, a stop string, a cancellation) is
   finalized at the hub's top level: its final state is banked and its record written, then its slot frees.
4. **Other work on the owner thread.** Between two rounds the hub hands the owner thread back whenever other work is
   queued (an image encode for another request, a bank snapshot), so that work never waits behind the open answers.

## Memory

- **How many streams can be open at once** is computed when the model loads, from the memory plan: the engine's
  budget less the weights and what the plan keeps for itself, divided by the least a stream needs (its sliding
  windows, its bank rounding, its restore checkpoints and 16,384 tokens of context). The result is clamped to between
  1 and 16 and printed on the startup line and in `/health` with the arithmetic. A 24 GB Mac with Bare Speed holds
  one stream; larger Macs hold more.
- **Every request is admitted before its stream opens**, on its own prompt and its whole answer, with every open
  stream's remaining growth reserved (the rows its answer can still add, in whole bank steps). A request that does
  not fit beside the open streams waits in line until one of them leaves. It is refused only when it would not fit
  with nothing else running, which is the same 507 a single request gets, before any prompt read. A stream is never
  stopped in the middle because another one arrived.
- **What a request reserves is what it may write.** A request with `max_tokens` reserves that many tokens of growth; a
  request without one may write to the end of the context window, so it reserves the rest of the window. On a Mac
  whose window is large beside its memory, two such requests may not fit together: the second waits until the
  first finishes (it is never stopped part-way instead). Clients that send a `max_tokens` run more streams at once
  (the Pi configuration `mtplx start pi` writes sends 32,768).
- When a stream finishes while others are open, the allocator's buffer pool is kept for their rounds. It is handed
  back to macOS once the owner thread has nothing to run.

## Turning it off, and when it is off

| Case | What happens | Why |
|---|---|---|
| `--max-active-requests N` | at most N streams open at once | a lower cap than the memory plan's; it never raises it |
| `--max-active-requests 1` | one request at a time, the others wait in line | the same as 2.13.0 |
| `--scheduler-mode hyper` | off | that mode admits one request at a time by definition |
| AR generation (`--generation-mode ar`, or a client allowed to ask for AR) | that request runs alone, and the open streams wait for it | the stream route serves the drafted rounds; AR is a diagnostic lane |
| a background request (a client's side request marked background) | refused with 503 and `Retry-After: 1` while any answer is open, served alone when none is | the same rule as 2.13.0 while one answer ran: side work never waits in line with answers |
| `MTPLX_INKLING_STREAMS=0` | off | a diagnostic rollback, not a setting |

`mtplx serve`, `mtplx start` and the app pass `serial` for every client except "other". The "other" target, and the
app's Settings presets "agent" and "throughput", pass `ar_batch` with `--max-active-requests 4` (agent, other) or `8`
(throughput); that lane has no Inkling route, so these requests ride the stream route too, with at most 4 or 8 streams
open at once. The same client gets the same route and cap from all three surfaces, and the startup line says which cap
applies and why.

## Confirm it

```bash
curl -s http://127.0.0.1:8000/health | jq '.scheduler | {scheduler_policy, active_lane, streams}'
```

`streams.cap` and `streams.cap_receipt` say how many streams this Mac holds and why. `streams.streams` lists the open
streams right now (request id; reading, decoding or finishing; rounds so far) and `streams.waiting_request_ids` the
requests waiting for a slot. After requests have run, `streams.streams_per_round` is a histogram of how many streams
shared each round, `streams.round_ms_by_streams` is the mean round time for each width, and `streams.engine_counts`
are the engine's own counters by route. A width above 1 proves that requests really shared rounds.

Every request's record (the request log and the stats of the response) carries `inkling_streams`: the rounds it ran
(`rounds`), how many of them it shared with at least one other stream (`shared_rounds`), the engine's name for each
round it took (`routes`: `solo`, `sequential` or `shared`), the mean and largest number of streams per round, how long
it waited for a slot (`queue_wait_s`), and whether it waited for memory (`admission_waits`). Its `scheduler_lane` is
`inkling_streams`.
