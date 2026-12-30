import { describe, expect, test } from "bun:test";
import {
  applyChunk,
  drainSseBuffer,
  deriveTitle,
  isPlaceholderTitle,
  streamChatTurn,
  type ChatStreamHandlers,
} from "../src/lib/chat";

describe("deriveTitle (ChatConversationTitle.swift)", () => {
  test("keeps the first five words", () => {
    expect(deriveTitle("hello world this is a very long message", "New Chat")).toBe(
      "hello world this is a",
    );
  });

  test("drops leading heading, list and quote marks", () => {
    expect(deriveTitle("### heading text here now", "New Chat")).toBe("heading text here now");
    expect(deriveTitle("- item one two three", "New Chat")).toBe("item one two three");
  });

  test("trims trailing whitespace and punctuation", () => {
    expect(deriveTitle("five six seven eight nine,", "New Chat")).toBe(
      "five six seven eight nine",
    );
    expect(deriveTitle("word ,", "New Chat")).toBe("word");
  });

  test("falls back to the placeholder only when no words survive", () => {
    // The app's drop-while removes whole words made of "#>*-`"; a word
    // like "!!!" is a word and stays, exactly as the app renders it.
    expect(deriveTitle("!!!", "New Chat")).toBe("!!!");
    expect(deriveTitle("   ", "New Chat")).toBe("New Chat");
    expect(deriveTitle("", "New Chat")).toBe("New Chat");
  });

  test("placeholder detection covers every shipped table", () => {
    expect(isPlaceholderTitle("New Chat")).toBe(true);
    expect(isPlaceholderTitle(" New Chat ")).toBe(true);
    expect(isPlaceholderTitle("hello world")).toBe(false);
  });
});

describe("drainSseBuffer", () => {
  test("splits whole blocks and keeps the remainder", () => {
    const { payloads, rest } = drainSseBuffer(
      'data: {"a":1}\n\ndata: {"b":\ndata: 2}\n\n{"c":',
    );
    expect(payloads).toEqual(['{"a":1}', '{"b":\n2}']);
    expect(rest).toBe('{"c":');
  });

  test("skips comments and honours CRLF terminators", () => {
    const { payloads, rest } = drainSseBuffer(": heartbeat\r\n\r\ndata: [DONE]\r\n\r\nleft");
    expect(payloads).toEqual(["[DONE]"]);
    expect(rest).toBe("left");
  });

  test("a half block stays in the buffer", () => {
    const { payloads, rest } = drainSseBuffer("data: on");
    expect(payloads).toEqual([]);
    expect(rest).toBe("data: on");
  });
});

describe("applyChunk", () => {
  test("folds one chunk into ids, deltas, progress and the terminal frame", () => {
    const state = {
      emittedRequestId: false,
      finishReason: null as string | null,
      serverError: null as string | null,
      stats: null as object | null,
    };
    const seen: string[] = [];
    const handlers: ChatStreamHandlers = {
      onRequestId: (id) => seen.push(`id:${id}`),
      onReasoningDelta: (text) => seen.push(`reasoning:${text}`),
      onContentDelta: (text) => seen.push(`content:${text}`),
      onProgress: (p) => seen.push(`progress:${p.displayDecodeTokS ?? p.decodeTokS}`),
    };
    applyChunk(
      JSON.stringify({
        id: "chatcmpl-1",
        choices: [{ delta: { reasoning_content: "think", content: "answer" } }],
        mtplx_progress: { decode_tok_s: 12.5, display_decode_tok_s: 40.2 },
      }),
      state,
      handlers,
    );
    expect(seen).toEqual(["id:chatcmpl-1", "reasoning:think", "content:answer", "progress:40.2"]);
    expect(state.emittedRequestId).toBe(true);
    applyChunk(
      JSON.stringify({
        choices: [{ finish_reason: "stop" }],
        usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
        mtplx_stats: { raw_decode_tok_s: 30.5, ttft_s: 0.4, verify_calls: 2 },
      }),
      state,
      handlers,
    );
    expect(state.finishReason).toBe("stop");
    expect(state.stats).toEqual({
      rawDecodeTokS: 30.5,
      displayDecodeTokS: null,
      ttftS: 0.4,
      promptTokens: 8,
      completionTokens: 4,
      totalTokens: 12,
      verifyCalls: 2,
    });
  });

  test("an error frame carries the server sentence, never a finish", () => {
    const state = {
      emittedRequestId: false,
      finishReason: null as string | null,
      serverError: null as string | null,
      stats: null as object | null,
    };
    applyChunk(
      JSON.stringify({
        choices: [{ finish_reason: "error" }],
        error: { message: "context_length_exceeded: too long" },
      }),
      state,
      {},
    );
    expect(state.finishReason).toBe("error");
    expect(state.serverError).toBe("context_length_exceeded: too long");
  });

  test("[DONE] ends the stream", () => {
    const state = {
      emittedRequestId: false,
      finishReason: null as string | null,
      serverError: null as string | null,
      stats: null as object | null,
    };
    expect(applyChunk("[DONE]", state, {})).toBe("done");
  });
});

describe("streamChatTurn", () => {
  function sseResponse(chunks: string[], status = 200, bodyText = "") {
    const encoder = new TextEncoder();
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
        controller.close();
      },
    });
    return new Response(status === 200 ? stream : bodyText, { status });
  }

  test("streams the daemon contract into handlers with the app's headers", async () => {
    const originalFetch = globalThis.fetch;
    let requestUrl = "";
    let requestHeaders: Record<string, string> = {};
    let requestBody = "";
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      requestUrl = String(input);
      requestHeaders = Object.fromEntries(
        Object.entries((init?.headers ?? {}) as Record<string, string>),
      );
      requestBody = String(init?.body ?? "");
      // Split mid-token so the parser's buffering is exercised.
      return sseResponse([
        'data: {"id":"chatcmpl-9","choices":[{"delta":{"reasoning_content":"re',
        'ason"}}]}\n\ndata: {"choices":[{"delta":{"content":"hello "}}]}\n\ndata: {"choices":[{"delta":{"content":"wor',
        'ld"}}]}\n\ndata: {"choices":[{"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5},"mtplx_stats":{"decode_tok_s":18.75,"ttft_s":0.25}}\n\ndata: [DONE]\n\n',
      ]);
    }) as unknown as typeof fetch;
    try {
      const seen: string[] = [];
      const result = await streamChatTurn({
        model: "test-model",
        messages: [{ role: "user", content: "hi" }],
        sessionId: "session-1",
        signal: new AbortController().signal,
        handlers: {
          onRequestId: (id) => seen.push(`id:${id}`),
          onReasoningDelta: (text) => seen.push(`reasoning:${text}`),
          onContentDelta: (text) => seen.push(`content:${text}`),
        },
      });
      expect(requestUrl).toBe("/v1/chat/completions");
      expect(requestHeaders["X-MTPLX-Client"]).toBe("mtplx_browser");
      expect(requestHeaders["X-MTPLX-Session-Id"]).toBe("session-1");
      expect(JSON.parse(requestBody)).toEqual({
        model: "test-model",
        messages: [{ role: "user", content: "hi" }],
        stream: true,
      });
      expect(seen).toEqual([
        "id:chatcmpl-9",
        "reasoning:reason",
        "content:hello ",
        "content:world",
      ]);
      expect(result.finishReason).toBe("stop");
      expect(result.stats?.rawDecodeTokS).toBe(18.75);
      expect(result.stats?.promptTokens).toBe(3);
      expect(result.serverError).toBeNull();
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("an HTTP failure throws the server's sentence", async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      sseResponse([], 400, JSON.stringify({ error: { message: "memory guard tripped" } }))) as unknown as typeof fetch;
    try {
      let thrown: Error | null = null;
      await streamChatTurn({
        model: null,
        messages: [],
        sessionId: "s",
        signal: new AbortController().signal,
        handlers: {},
      }).catch((error: unknown) => {
        thrown = error as Error;
      });
      expect(thrown?.message).toBe("memory guard tripped");
    } finally {
      globalThis.fetch = originalFetch;
    }
  });

  test("a daemon error frame resolves with serverError, not a finish", async () => {
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
      sseResponse([
        'data: {"choices":[{"delta":{"content":"partial"}}]}\n\ndata: {"choices":[{"finish_reason":"error"}],"error":{"message":"boom"}}\n\ndata: [DONE]\n\n',
      ])) as unknown as typeof fetch;
    try {
      const result = await streamChatTurn({
        model: null,
        messages: [],
        sessionId: "s",
        signal: new AbortController().signal,
        handlers: {},
      });
      expect(result.finishReason).toBe("error");
      expect(result.serverError).toBe("boom");
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});