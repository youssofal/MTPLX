// Web port of the app's chat data layer: the conversation store that lives
// in the browser instead of Core Data (Stores/ChatViewModel.swift), the title
// derivation (Stores/ChatConversationTitle.swift), and the streaming client
// (Services/MTPLXChatClient.swift) that speaks the daemon's
// `POST /v1/chat/completions` SSE contract.

import { localeVariants } from "./language";

// MARK: - Stored conversations

export type ChatWireRole = "system" | "user" | "assistant";

export type ChatTurnStats = {
  rawDecodeTokS: number | null;
  displayDecodeTokS: number | null;
  ttftS: number | null;
  promptTokens: number | null;
  completionTokens: number | null;
  totalTokens: number | null;
  verifyCalls: number | null;
};

export type StoredChatMessage = {
  role: "user" | "assistant";
  content: string;
  /** The turn's reasoning, kept for the settled "Thought" well. */
  reasoning: string;
  /** Daemon finish_reason, or "cancelled" after a user stop, "error" on a
   *  daemon failure frame / transport failure. */
  finishReason: string | null;
  /** The daemon's own failure message when the turn ended on its error
   *  frame; null for completed turns and user stops. */
  failureMessage: string | null;
  stats: ChatTurnStats | null;
  createdAt: number;
};

export type StoredChatConversation = {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: StoredChatMessage[];
};

const CHATS_KEY = "mtplx.dashboard.chats";

export function loadChats(): StoredChatConversation[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(CHATS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (c): c is StoredChatConversation =>
        !!c && typeof c === "object" && typeof (c as StoredChatConversation).id === "string"
        && Array.isArray((c as StoredChatConversation).messages),
    );
  } catch {
    return [];
  }
}

export function saveChats(conversations: StoredChatConversation[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(CHATS_KEY, JSON.stringify(conversations));
  } catch {
    // A full or unavailable store must never break the chat surface.
  }
}

export function newConversation(placeholderTitle: string): StoredChatConversation {
  const now = Date.now();
  return {
    id: crypto.randomUUID(),
    title: placeholderTitle,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

// MARK: - Titles (ChatConversationTitle.swift)

/** Every string that means "no title yet", read from the shipped tables so a
 *  row created in one language is still recognised after switching. */
export const PLACEHOLDER_TITLES: Set<string> = new Set(localeVariants("New Chat"));

export function isPlaceholderTitle(title: string): boolean {
  return PLACEHOLDER_TITLES.has(title.trim());
}

/** The title a conversation takes from its first message: the first five
 *  words, leading heading/list/quote marks dropped, trailing punctuation
 *  trimmed, or the placeholder when the text has no words. */
export function deriveTitle(text: string, placeholder: string): string {
  const words = text.trim().split(/\s+/).filter(Boolean);
  let start = 0;
  while (start < words.length && /^[#>*-`]+$/.test(words[start])) start++;
  let joined = words.slice(start, start + 5).join(" ");
  while (joined.length > 0 && /[\s,;:\u2013\u2014\u060C\u061B\u3001\uFF0C\uFF1B\uFF1A]$/.test(joined)) {
    joined = joined.slice(0, -1);
  }
  return joined.length > 0 ? joined : placeholder;
}

// MARK: - Streaming client (MTPLXChatClient.swift)

export type ChatWireMessage = { role: ChatWireRole; content: string };

export type ChatProgress = {
  decodeTokS: number | null;
  displayDecodeTokS: number | null;
  phase: string | null;
};

export type ChatTurnResult = {
  finishReason: string | null;
  stats: ChatTurnStats | null;
  /** The daemon's failure-frame message, when the turn ended on
   *  `finish_reason: "error"`. */
  serverError: string | null;
};

export type ChatStreamHandlers = {
  onRequestId?: (id: string) => void;
  onReasoningDelta?: (text: string) => void;
  onContentDelta?: (text: string) => void;
  onProgress?: (progress: ChatProgress) => void;
};

/** The daemon failed the request: an HTTP error status or a
 *  `finish_reason: "error"` frame. `message` is the server's own sentence. */
export class ChatStreamError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ChatStreamError";
  }
}

const num = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

/** One SSE `data:` payload folded into stream state, mirroring the app's
 *  `events(from:)`. Exported for tests. */
export function applyChunk(
  payload: string,
  state: {
    emittedRequestId: boolean;
    finishReason: string | null;
    serverError: string | null;
    stats: ChatTurnStats | null;
  },
  handlers: ChatStreamHandlers,
): "ok" | "done" {
  if (payload === "[DONE]") return "done";
  let chunk: Record<string, unknown>;
  try {
    chunk = JSON.parse(payload) as Record<string, unknown>;
  } catch {
    return "ok";
  }
  if (!state.emittedRequestId && typeof chunk.id === "string" && chunk.id.length > 0) {
    state.emittedRequestId = true;
    handlers.onRequestId?.(chunk.id);
  }
  const choices = Array.isArray(chunk.choices) ? chunk.choices : [];
  const choice = (choices[0] ?? {}) as Record<string, unknown>;
  const delta = (choice.delta ?? {}) as Record<string, unknown>;
  if (typeof delta.reasoning_content === "string" && delta.reasoning_content.length > 0) {
    handlers.onReasoningDelta?.(delta.reasoning_content);
  }
  if (typeof delta.content === "string" && delta.content.length > 0) {
    handlers.onContentDelta?.(delta.content);
  }
  const progress = chunk.mtplx_progress;
  if (progress && typeof progress === "object") {
    const p = progress as Record<string, unknown>;
    handlers.onProgress?.({
      decodeTokS: num(p.decode_tok_s),
      displayDecodeTokS: num(p.display_decode_tok_s),
      phase: typeof p.phase === "string" ? p.phase : null,
    });
  }
  const finish = choice.finish_reason;
  if (typeof finish === "string" && finish.length > 0) {
    if (finish === "error") {
      const error = (chunk.error ?? null) as Record<string, unknown> | null;
      const message = error && typeof error.message === "string" ? error.message.trim() : "";
      state.serverError = message.length > 0 ? message : "The model server reported an error.";
      state.finishReason = "error";
    } else {
      state.finishReason = finish;
      const usage = (chunk.usage ?? null) as Record<string, unknown> | null;
      const rawStats = (chunk.mtplx_stats ?? null) as Record<string, unknown> | null;
      const stats: ChatTurnStats = {
        rawDecodeTokS: rawStats ? num(rawStats.raw_decode_tok_s) ?? num(rawStats.decode_tok_s) : null,
        displayDecodeTokS: rawStats ? num(rawStats.display_decode_tok_s) : null,
        ttftS: rawStats ? num(rawStats.ttft_s) : null,
        promptTokens: usage ? num(usage.prompt_tokens) : null,
        completionTokens: usage ? num(usage.completion_tokens) : null,
        totalTokens: usage ? num(usage.total_tokens) : null,
        verifyCalls: rawStats ? num(rawStats.verify_calls) : null,
      };
      state.stats = stats;
    }
  }
  return "ok";
}

/** Split a growing SSE buffer into whole `data:` payloads. `\r\n` and
 *  comment lines are handled like the app's accumulator. */
export function drainSseBuffer(buffer: string): { payloads: string[]; rest: string } {
  const payloads: string[] = [];
  let rest = buffer;
  for (;;) {
    const lf = rest.indexOf("\n\n");
    const crlf = rest.indexOf("\r\n\r\n");
    let cut = -1;
    let delimiterLength = 0;
    if (lf >= 0 && (crlf < 0 || lf <= crlf)) {
      cut = lf;
      delimiterLength = 2;
    } else if (crlf >= 0) {
      cut = crlf;
      delimiterLength = 4;
    }
    if (cut < 0) break;
    const block = rest.slice(0, cut);
    rest = rest.slice(cut + delimiterLength);
    const pieces: string[] = [];
    for (const rawLine of block.split("\n")) {
      const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
      if (line.length === 0 || line.startsWith(":")) continue;
      if (line.startsWith("data:")) {
        let body = line.slice("data:".length);
        if (body.startsWith(" ")) body = body.slice(1);
        pieces.push(body);
      }
    }
    if (pieces.length > 0) payloads.push(pieces.join("\n"));
  }
  return { payloads, rest };
}

/** Streams one chat turn from the daemon, exactly like the app's client:
 *  same headers (`X-MTPLX-Client: mtplx_browser`, `X-MTPLX-Session-Id`),
 *  same chunk contract. Resolves with the terminal frame's outcome; throws
 *  `ChatStreamError` for an HTTP failure or a daemon error frame without a
 *  partial-result caller, and propagates `AbortError` on a user stop. */
export async function streamChatTurn(options: {
  model: string | null;
  messages: ChatWireMessage[];
  sessionId: string;
  signal: AbortSignal;
  handlers: ChatStreamHandlers;
}): Promise<ChatTurnResult> {
  const body: Record<string, unknown> = {
    model: options.model ?? undefined,
    messages: options.messages,
    stream: true,
  };
  const response = await fetch("/v1/chat/completions", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
      "X-MTPLX-Client": "mtplx_browser",
      "X-MTPLX-Session-Id": options.sessionId,
    },
    body: JSON.stringify(body),
    signal: options.signal,
  });
  if (!response.ok || !response.body) {
    // Drain a bounded window for the server's sentence, like the app.
    let text = "";
    try {
      text = (await response.text()).slice(0, 65_536);
    } catch {
      text = "";
    }
    let message = `${response.status} ${response.statusText}`;
    try {
      const parsed = JSON.parse(text) as { error?: { message?: string } };
      if (parsed?.error?.message) message = parsed.error.message;
    } catch {
      // keep the status line
    }
    throw new ChatStreamError(message);
  }
  const state = {
    emittedRequestId: false,
    finishReason: null as string | null,
    serverError: null as string | null,
    stats: null as ChatTurnStats | null,
  };
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const { payloads, rest } = drainSseBuffer(buffer);
    buffer = rest;
    for (const payload of payloads) {
      if (applyChunk(payload, state, options.handlers) === "done") {
        await reader.cancel().catch(() => undefined);
        return {
          finishReason: state.finishReason,
          stats: state.stats,
          serverError: state.serverError,
        };
      }
    }
  }
  // Server closed without a trailing blank line: flush the last block.
  buffer += decoder.decode();
  const { payloads } = drainSseBuffer(buffer.endsWith("\n") ? buffer : buffer + "\n\n");
  for (const payload of payloads) {
    applyChunk(payload, state, options.handlers);
  }
  return {
    finishReason: state.finishReason,
    stats: state.stats,
    serverError: state.serverError,
  };
}