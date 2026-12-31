// Web port of the app's chat surface, 1:1 against Views/Chat/*:
// ChatOverlay.swift (close bar + drawer geometry), ChatSidebarView.swift
// (rail with search + delete), ChatHeaderView.swift (title + live TPS chip),
// ChatConversationView.swift (transcript, error card, empty state),
// ChatComposerView.swift (pill composer), Bubbles/* (user/assistant
// bubbles, streaming turn, TurnActivityStrip chips + thought wells).
//
// Honest downscale, recorded in MEMORY.md: conversations live in the
// browser's localStorage instead of Core Data; attachments (paperclip) and
// the web-search globe are not ported because the app runs those tools on
// the Mac and the browser cannot; answers render as plain text instead of
// MarkdownUI.

import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  ArrowUp,
  Brain,
  ChevronDown,
  ChevronRight,
  Copy,
  PanelLeft,
  PanelLeftClose,
  Plus,
  RotateCw,
  Search,
  Square,
  Trash2,
  TriangleAlert,
} from "lucide-react";
import wordmark from "../../../apps/MTPLXApp/Sources/MTPLXAppHost/Resources/Wordmark/Wordmark.png";
import { useText, useLanguage } from "../lib/language";
import { fill, fmt } from "../lib/format";
import { getJson } from "../lib/api";
import { useDashboardStore } from "../state/store";
import {
  deriveTitle,
  isPlaceholderTitle,
  loadChats,
  newConversation,
  saveChats,
  streamChatTurn,
  type ChatTurnStats,
  type StoredChatConversation,
  type StoredChatMessage,
} from "../lib/chat";
import { usePanel } from "./Management";

// MARK: - Live turn state

type TurnPhase = "thinking" | "generating" | "answering";

type LiveTurn = {
  phase: TurnPhase;
  reasoning: string;
  content: string;
  requestId: string | null;
  liveTokS: number | null;
  abort: AbortController;
};

// ConversationAutoScrollPolicy.swift: detach past 120pt, reattach under 28pt.
const SCROLL_DETACH_PT = 120;
const SCROLL_REATTACH_PT = 28;

function formatCount(value: number): string {
  return value >= 1000 ? `${(value / 1000).toFixed(1)}k` : `${value}`;
}

function formatSeconds(value: number): string {
  return value < 1 ? `${Math.round(value * 1000)}ms` : `${value.toFixed(1)}s`;
}

// MARK: - Relative dates (RelativeDateTimeFormatter, named style)

function bcp47(code: string): string {
  return code.replace("_", "-");
}

function relativeDate(timestampMs: number, lang: string): string {
  const diffS = Math.round((timestampMs - Date.now()) / 1000);
  let formatter: Intl.RelativeTimeFormat;
  try {
    formatter = new Intl.RelativeTimeFormat(bcp47(lang), { numeric: "auto" });
  } catch {
    formatter = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
  }
  const abs = Math.abs(diffS);
  if (abs < 60) return formatter.format(diffS, "second");
  if (abs < 3600) return formatter.format(Math.round(diffS / 60), "minute");
  if (abs < 86400) return formatter.format(Math.round(diffS / 3600), "hour");
  return formatter.format(Math.round(diffS / 86400), "day");
}

// MARK: - ChatDrawer

export function ChatDrawer({ onClose }: { onClose: () => void }) {
  const t = useText();
  const lang = useLanguage((s) => s.code);
  const modelId = useDashboardStore((s) => s.modelId);
  const enableThinking = useDashboardStore((s) => s.settings?.enable_thinking);
  const { status } = usePanel();
  const running = status?.state === "running";

  const [conversations, setConversations] = useState<StoredChatConversation[]>(() => loadChats());
  const [currentId, setCurrentId] = useState<string | null>(() => {
    const loaded = loadChats();
    return loaded.length > 0 ? loaded[0].id : null;
  });
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [text, setText] = useState("");
  const [liveByConvo, setLiveByConvo] = useState<Record<string, LiveTurn>>({});
  const [heldTokSByConvo, setHeldTokSByConvo] = useState<Record<string, number | null>>({});
  const [errorByConvo, setErrorByConvo] = useState<Record<string, string | null>>({});
  const [systemPrompt, setSystemPrompt] = useState<string | null>(null);

  const conversationsRef = useRef(conversations);
  conversationsRef.current = conversations;
  const liveRef = useRef(liveByConvo);
  liveRef.current = liveByConvo;
  const currentIdRef = useRef(currentId);
  currentIdRef.current = currentId;
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  // The system prompt the app prepends from its configuration
  // (systemPromptProvider -> configuration.chatSystemPrompt): the panel's
  // settings endpoint carries the same settings.json key.
  useEffect(() => {
    let cancelled = false;
    getJson<{ raw: Record<string, unknown> }>("/admin/web/app-settings")
      .then((payload) => {
        if (cancelled) return;
        const value = payload.raw?.chat_system_prompt;
        setSystemPrompt(typeof value === "string" && value.trim().length > 0 ? value : null);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  // A brand-new chat exists from the moment the surface opens, so the user
  // can type immediately without clicking "+" (ChatView.onAppear).
  useEffect(() => {
    if (currentIdRef.current === null && conversationsRef.current.length === 0) {
      const convo = newConversation(t("New Chat"));
      setConversations([convo]);
      saveChats([convo]);
      setCurrentId(convo.id);
    }
  }, [t]);

  const current = useMemo(
    () => conversations.find((c) => c.id === currentId) ?? null,
    [conversations, currentId],
  );
  const live = currentId ? liveByConvo[currentId] ?? null : null;
  const heldTokS = currentId ? heldTokSByConvo[currentId] ?? null : null;
  const conversationError = currentId ? errorByConvo[currentId] ?? null : null;

  const commit = (next: StoredChatConversation[]) => {
    // The ref leads the render: startStream() reads the committed list the
    // same tick send() wrote it, before React has re-rendered.
    conversationsRef.current = next;
    setConversations(next);
    saveChats(next);
  };

  const patchConversation = (
    id: string,
    patch: (convo: StoredChatConversation) => StoredChatConversation,
  ) => {
    commit(conversationsRef.current.map((c) => (c.id === id ? patch(c) : c)));
  };

  // MARK: - Sending

  const startStream = (convoId: string) => {
    const convo = conversationsRef.current.find((c) => c.id === convoId);
    if (!convo) return;
    // The last question is the one being answered: everything after it
    // (a persisted partial turn from a stop or failure) stays out.
    let lastUser = -1;
    convo.messages.forEach((m, index) => {
      if (m.role === "user") lastUser = index;
    });
    if (lastUser < 0) return;
    const history = convo.messages
      .slice(0, lastUser + 1)
      .map((m) => ({ role: m.role, content: m.content }));
    const messages = systemPrompt
      ? [{ role: "system" as const, content: systemPrompt }, ...history]
      : history;
    const abort = new AbortController();
    setLiveByConvo((prev) => ({
      ...prev,
      [convoId]: {
        phase: enableThinking === false ? "generating" : "thinking",
        reasoning: "",
        content: "",
        requestId: null,
        liveTokS: null,
        abort,
      },
    }));
    setHeldTokSByConvo((prev) => ({ ...prev, [convoId]: null }));
    setErrorByConvo((prev) => ({ ...prev, [convoId]: null }));

    const appendToLive = (field: "reasoning" | "content", delta: string) => {
      setLiveByConvo((prev) => {
        const turn = prev[convoId];
        if (!turn) return prev;
        return {
          ...prev,
          [convoId]: {
            ...turn,
            [field]: turn[field] + delta,
            phase: field === "content" ? "answering" : turn.phase,
          },
        };
      });
    };

    streamChatTurn({
      model: modelId,
      messages,
      sessionId: convoId,
      signal: abort.signal,
      handlers: {
        onRequestId: (id) =>
          setLiveByConvo((prev) => {
            const turn = prev[convoId];
            return turn ? { ...prev, [convoId]: { ...turn, requestId: id } } : prev;
          }),
        onReasoningDelta: (delta) => appendToLive("reasoning", delta),
        onContentDelta: (delta) => appendToLive("content", delta),
        onProgress: (progress) => {
          const value = progress.displayDecodeTokS ?? progress.decodeTokS;
          if (typeof value === "number" && value > 0) {
            setLiveByConvo((prev) => {
              const turn = prev[convoId];
              return turn ? { ...prev, [convoId]: { ...turn, liveTokS: value } } : prev;
            });
          }
        },
      },
    })
      .then((result) => finalizeTurn(convoId, result.finishReason, result.stats, result.serverError))
      .catch((error: unknown) => {
        if ((error as Error)?.name === "AbortError") {
          finalizeTurn(convoId, "cancelled", null, null);
          return;
        }
        finalizeTurn(
          convoId,
          "error",
          null,
          error instanceof Error && error.message.trim().length > 0
            ? error.message.trim()
            : t("Something went wrong."),
        );
      });
  };

  const finalizeTurn = (
    convoId: string,
    finishReason: string | null,
    stats: ChatTurnStats | null,
    failureMessage: string | null,
  ) => {
    const turn = liveRef.current[convoId];
    const message: StoredChatMessage = {
      role: "assistant",
      content: turn?.content ?? "",
      reasoning: turn?.reasoning ?? "",
      finishReason,
      failureMessage,
      stats,
      createdAt: Date.now(),
    };
    patchConversation(convoId, (convo) => ({
      ...convo,
      updatedAt: Date.now(),
      messages: [...convo.messages, message],
    }));
    setLiveByConvo((prev) => {
      const next = { ...prev };
      delete next[convoId];
      return next;
    });
    const held =
      turn?.liveTokS ?? stats?.displayDecodeTokS ?? stats?.rawDecodeTokS ?? null;
    setHeldTokSByConvo((prev) => ({ ...prev, [convoId]: held }));
    setErrorByConvo((prev) => ({ ...prev, [convoId]: failureMessage }));
  };

  const send = (raw: string) => {
    const trimmed = raw.trim();
    if (trimmed.length === 0 || !running) return;
    if (currentId && liveByConvo[currentId]) return;
    let convoId = currentId;
    let next = conversationsRef.current;
    if (!convoId || !next.some((c) => c.id === convoId)) {
      const convo = newConversation(t("New Chat"));
      next = [...next, convo];
      convoId = convo.id;
      setCurrentId(convo.id);
    }
    const userMessage: StoredChatMessage = {
      role: "user",
      content: trimmed,
      reasoning: "",
      finishReason: null,
      failureMessage: null,
      stats: null,
      createdAt: Date.now(),
    };
    next = next.map((c) =>
      c.id === convoId
        ? {
            ...c,
            title: isPlaceholderTitle(c.title) ? deriveTitle(trimmed, t("New Chat")) : c.title,
            updatedAt: userMessage.createdAt,
            messages: [...c.messages, userMessage],
          }
        : c,
    );
    commit(next);
    setText("");
    if (textareaRef.current) textareaRef.current.style.height = "";
    stickToBottom.current = true;
    startStream(convoId);
  };

  const stop = (convoId: string) => {
    const turn = liveRef.current[convoId];
    if (!turn) return;
    turn.abort.abort();
    if (turn.requestId) {
      getJson(`/v1/mtplx/cancel/${encodeURIComponent(turn.requestId)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }).catch(() => undefined);
    }
  };

  // MARK: - Conversations

  const createNew = () => {
    const convo = newConversation(t("New Chat"));
    commit([...conversationsRef.current, convo]);
    setCurrentId(convo.id);
    setText("");
    stickToBottom.current = true;
  };

  const select = (id: string) => {
    setCurrentId(id);
    stickToBottom.current = true;
  };

  const remove = (id: string) => {
    const convo = conversationsRef.current.find((c) => c.id === id);
    if (!convo) return;
    if (!window.confirm(`${t("Delete this chat?")}\n${convo.title}`)) return;
    liveRef.current[id]?.abort.abort();
    setLiveByConvo((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
    const remaining = conversationsRef.current.filter((c) => c.id !== id);
    commit(remaining);
    if (currentIdRef.current === id) {
      const fallback = remaining[0] ?? null;
      setCurrentId(fallback?.id ?? null);
      if (!fallback) {
        const fresh = newConversation(t("New Chat"));
        commit([fresh]);
        setCurrentId(fresh.id);
      }
    }
    // Make the engine forget the deleted chat's session, like the app.
    getJson(`/admin/sessions/${encodeURIComponent(id)}/clear`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    }).catch(() => undefined);
  };

  // MARK: - Keyboard (ChatEscapeShortcut + the New chat command)

  useEffect(() => {
    function onKey(event: globalThis.KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        const id = currentIdRef.current;
        if (id && liveRef.current[id]) stop(id);
        else onClose();
        return;
      }
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "n") {
        event.preventDefault();
        createNew();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onClose]);

  // MARK: - Auto-scroll

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distance > SCROLL_DETACH_PT) stickToBottom.current = false;
    else if (distance < SCROLL_REATTACH_PT) stickToBottom.current = true;
  };

  const transcriptKey = `${currentId}:${current?.messages.length ?? 0}:${live?.content.length ?? 0}:${live?.reasoning.length ?? 0}`;
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [transcriptKey]);

  // The composer grows between 48 and 144 points like the app's text view.
  useLayoutEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(144, Math.max(48, el.scrollHeight))}px`;
  }, [text]);

  // Focus the composer when the drawer opens.
  useEffect(() => {
    textareaRef.current?.focus();
  }, []);

  const onComposerKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      send(text);
    }
  };

  const canSend = running && text.trim().length > 0 && !live;

  const filtered = useMemo(() => {
    const trimmed = searchQuery.trim().toLowerCase();
    const sorted = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt);
    if (!trimmed) return sorted;
    return sorted.filter((c) => c.title.toLowerCase().includes(trimmed));
  }, [conversations, searchQuery]);

  return (
    <div className="chat-drawer" role="dialog" aria-label={t("Chat")}>
      <div className="chat-closebar">
        <button className="chat-close" title={t("Close chat (Esc)")} onClick={onClose}>
          <ChevronDown size={10} strokeWidth={3} />
          {t("Close chat")}
        </button>
      </div>
      <div className="chat-body">
        {!sidebarCollapsed && (
          <aside className="chat-sidebar">
            <div className="chat-sidebar-head">
              <b>{t("Chats")}</b>
              <button
                className="chat-new"
                title={t("New chat (⌘N)")}
                aria-label={t("New chat")}
                onClick={createNew}
              >
                <Plus size={12} strokeWidth={2.4} />
              </button>
            </div>
            <div className="chat-search">
              <Search size={11} style={{ color: "var(--mtplx-type-tertiary)" }} />
              <input
                value={searchQuery}
                placeholder={t("Search")}
                aria-label={t("Search")}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <div className="chat-list">
              {filtered.map((convo) => {
                const selected = convo.id === currentId;
                const writing = !!liveByConvo[convo.id];
                return (
                  <div key={convo.id} className={`chat-row${selected ? " selected" : ""}`}>
                    <button onClick={() => select(convo.id)}>
                      <span className="t">{convo.title}</span>
                      <span className={`s${writing ? " writing" : ""}`}>
                        {writing ? t("Generating") : relativeDate(convo.updatedAt, lang)}
                      </span>
                    </button>
                    <button
                      className="chat-del"
                      title={t("Delete")}
                      aria-label={t("Delete")}
                      onClick={() => remove(convo.id)}
                    >
                      <Trash2 size={11} strokeWidth={2} />
                    </button>
                  </div>
                );
              })}
            </div>
          </aside>
        )}
        <div className="chat-main">
          <div className="chat-header">
            <button
              className="chat-side-toggle"
              title={sidebarCollapsed ? t("Show sidebar") : t("Hide sidebar")}
              aria-label={t("Toggle sidebar")}
              onClick={() => setSidebarCollapsed((v) => !v)}
            >
              {sidebarCollapsed ? <PanelLeft size={13} strokeWidth={2} /> : <PanelLeftClose size={13} strokeWidth={2} />}
            </button>
            <span className="title">{current?.title ?? t("Chat")}</span>
            <TpsChip live={live?.liveTokS ?? null} held={heldTokS} t={t} />
          </div>
          <div className="chat-conversation" ref={scrollRef} onScroll={onScroll}>
            {current && current.messages.length === 0 && !live ? (
              <div className="chat-empty">
                <img src={wordmark} alt="MTPLX" />
                <p>{t("Ask anything to get started.")}</p>
              </div>
            ) : (
              <div className="chat-transcript">
                {current?.messages.map((message, index) =>
                  message.role === "user" ? (
                    <UserBubble key={`${current.id}-${index}`} text={message.content} />
                  ) : (
                    <AssistantTurn
                      key={`${current.id}-${index}`}
                      message={message}
                      t={t}
                    />
                  ),
                )}
                {live && <StreamingTurn turn={live} t={t} />}
                {conversationError && (
                  <div className="chat-error-card" role="alert">
                    <TriangleAlert size={13} strokeWidth={2} style={{ color: "var(--mtplx-warning)", flex: "0 0 13px" }} />
                    <span className="msg">{conversationError}</span>
                    {running && !live && (
                      <button
                        className="chat-retry"
                        title={t("Retry the last message")}
                        onClick={() => currentId && startStream(currentId)}
                      >
                        <RotateCw size={11} strokeWidth={2.4} />
                        {t("Retry")}
                      </button>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
          <div className="chat-composer-wrap">
            <div className="chat-composer">
              {!running && status && <span className="status">{t("Start MTPLX to send.")}</span>}
              <textarea
                ref={textareaRef}
                value={text}
                rows={1}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={onComposerKeyDown}
                aria-label={t("Send message")}
              />
              <div className="chat-composer-bar">
                <button
                  className={`chat-send${canSend || live ? "" : " dim"}`}
                  disabled={!live && !canSend}
                  title={live ? t("Stop generating") : t("Send")}
                  aria-label={live ? t("Stop generating") : t("Send message")}
                  onClick={() => {
                    if (live && currentId) stop(currentId);
                    else send(text);
                  }}
                >
                  {live ? <Square size={13} fill="currentColor" /> : <ArrowUp size={13} strokeWidth={2.6} />}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

// MARK: - TPS chip (ChatHeaderView.swift)

function TpsChip({
  live,
  held,
  t,
}: {
  live: number | null;
  held: number | null;
  t: (text: string) => string;
}) {
  if (live !== null && live > 0) {
    return (
      <span className="chat-tps">
        <i style={{ background: "var(--mtplx-accent-chrome)" }} />
        {fill(t("%@ tok/s"), [fmt.tps(live)])}
      </span>
    );
  }
  if (held !== null && held > 0) {
    return (
      <span className="chat-tps">
        <i style={{ background: "var(--mtplx-type-secondary)" }} />
        {fill(t("%@ tok/s · last"), [fmt.tps(held)])}
      </span>
    );
  }
  return null;
}

// MARK: - Bubbles

function UserBubble({ text }: { text: string }) {
  return (
    <div className="chat-user-row">
      <div className="chat-user">{text}</div>
    </div>
  );
}

// MARK: - Turn activity strip (TurnActivityStrip.swift)

type Chip = {
  kind: "thought";
  label: string;
  caption: string | null;
  isLive: boolean;
};

function ActivityChips({
  chips,
  open,
  onToggle,
  t,
}: {
  chips: Chip[];
  open: "thought" | "none";
  onToggle: (kind: Chip["kind"]) => void;
  t: (text: string) => string;
}) {
  if (chips.length === 0) return null;
  return (
    <div className="chat-chips">
      {chips.map((chip) => {
        const isOpen = open === chip.kind;
        return (
          <button
            key={chip.kind}
            className={`chat-chip${chip.isLive || isOpen ? " live open-well" : ""}${isOpen ? " open" : ""}`}
            aria-label={isOpen ? fill(t("Collapse %@"), [chip.label]) : fill(t("Expand %@"), [chip.label])}
            onClick={() => onToggle(chip.kind)}
          >
            <Brain size={11} strokeWidth={2} />
            <span>{chip.label}</span>
            {chip.caption && <span className="cap">{chip.caption}</span>}
            {chip.isLive && (
              <span className="chat-dots" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
            )}
            <ChevronRight size={9} strokeWidth={2.6} className="chev" />
          </button>
        );
      })}
    </div>
  );
}

function ThoughtWell({ text, live }: { text: string; live: boolean }) {
  return (
    <div className={`chat-well ${live ? "live" : "settled"}`}>
      <pre>{text.length > 0 ? text : "…"}</pre>
    </div>
  );
}

// MARK: - Settled assistant turn (AssistantBubbleView.swift)

function AssistantTurn({
  message,
  t,
}: {
  message: StoredChatMessage;
  t: (text: string) => string;
}) {
  const [expanded, setExpanded] = useState(false);
  const [hovered, setHovered] = useState(false);
  const hasReasoning = message.reasoning.trim().length > 0;
  const hasAnswer = message.content.trim().length > 0;
  const failed = message.finishReason === "error";
  const interrupted =
    failed || message.finishReason === "cancelled" || (message.finishReason === null && !hasAnswer);

  const chips: Chip[] = hasReasoning
    ? [
        {
          kind: "thought",
          label: t("Thought"),
          caption: null,
          isLive: false,
        },
      ]
    : [];

  const stats = message.stats;
  const metricItems: Array<[string, string]> = [];
  const tps = stats?.rawDecodeTokS ?? stats?.displayDecodeTokS;
  if (typeof tps === "number" && tps > 0) metricItems.push([t("tok/s"), tps.toFixed(1)]);
  if (stats?.completionTokens && stats.completionTokens > 0) {
    metricItems.push([t("out"), formatCount(stats.completionTokens)]);
  }
  if (stats?.promptTokens && stats.promptTokens > 0) {
    metricItems.push([t("in"), formatCount(stats.promptTokens)]);
  }
  if (stats?.ttftS && stats.ttftS > 0) metricItems.push([t("TTFT"), formatSeconds(stats.ttftS)]);
  if (stats?.verifyCalls && stats.verifyCalls > 0) {
    metricItems.push([t("verify"), String(stats.verifyCalls)]);
  }

  return (
    <div
      className="chat-turn"
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      {chips.length > 0 && (
        <>
          <ActivityChips
            chips={chips}
            open={expanded ? "thought" : "none"}
            onToggle={(kind) => setExpanded((v) => (kind === "thought" ? !v : v))}
            t={t}
          />
          {expanded && <ThoughtWell text={message.reasoning} live={false} />}
        </>
      )}
      {hasAnswer ? (
        <div className="chat-answer-row">
          <div className="chat-answer">{message.content}</div>
        </div>
      ) : failed ? (
        <div className="chat-answer-row">
          <div className="chat-answer chat-notice">{message.failureMessage ?? t("No visible answer generated.")}</div>
        </div>
      ) : !hasReasoning && !interrupted ? (
        <div className="chat-answer-row">
          <div className="chat-answer chat-notice">{t("No visible answer generated.")}</div>
        </div>
      ) : null}
      {interrupted && (hasAnswer || !failed) && (
        <div className="chat-interrupted">
          {failed ? (
            <TriangleAlert size={10} strokeWidth={2.4} style={{ color: "var(--mtplx-warning)" }} />
          ) : (
            <Square size={10} fill="currentColor" />
          )}
          <span>
            {message.failureMessage
              ? fill(t("Failed: %@"), [message.failureMessage])
              : failed
                ? t("Error")
                : t("Stopped")}
          </span>
        </div>
      )}
      {(metricItems.length > 0 || hasAnswer) && (
        <div className="chat-turn-metrics" style={{ opacity: hovered ? 1 : 0 }}>
          {metricItems.map(([label, value], index) => (
            <span key={label} className="chat-metric">
              {index > 0 && <span className="sep">·</span>}
              <span className="v">{value}</span>
              <span className="l">{label}</span>
            </span>
          ))}
          {hasAnswer && (
            <button
              className="chat-copy"
              title={t("Copy reply to clipboard")}
              onClick={() => navigator.clipboard?.writeText(message.content).catch(() => undefined)}
            >
              {metricItems.length > 0 && <span className="sep">·</span>}
              <Copy size={9} strokeWidth={2.4} />
              {t("copy")}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

// MARK: - Streaming turn (StreamingAssistantView.swift)

function StreamingTurn({ turn, t }: { turn: LiveTurn; t: (text: string) => string }) {
  const [wellOpen, setWellOpen] = useState(true);
  const reasoningStarted = turn.reasoning.trim().length > 0;
  const contentStarted = turn.content.trim().length > 0;
  // The well follows the phase: thinking keeps it open, the first answer
  // token closes it so the reply gets the stage.
  useEffect(() => {
    setWellOpen(turn.phase !== "answering");
  }, [turn.phase]);

  const thoughtIsLive = turn.phase === "thinking" || turn.phase === "generating";
  const chips: Chip[] = reasoningStarted || thoughtIsLive
    ? [
        {
          kind: "thought",
          label: thoughtIsLive
            ? turn.phase === "generating" && !reasoningStarted
              ? t("Generating")
              : t("Thinking")
            : t("Thought"),
          caption: null,
          isLive: thoughtIsLive,
        },
      ]
    : [];

  return (
    <div className="chat-turn">
      {(chips.length > 0 || contentStarted) && (
        <>
          {chips.length > 0 && (
            <ActivityChips
              chips={chips}
              open={wellOpen ? "thought" : "none"}
              onToggle={(kind) => setWellOpen((v) => (kind === "thought" ? !v : v))}
              t={t}
            />
          )}
          {wellOpen && chips.length > 0 && <ThoughtWell text={turn.reasoning} live />}
          {contentStarted && (
            <div className="chat-answer-row">
              <div className="chat-answer">{turn.content}</div>
            </div>
          )}
        </>
      )}
    </div>
  );
}