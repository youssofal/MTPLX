// HermesOverlay.swift as the web panel's Hermes surface — the honest
// downscale of the app's second expandable surface. The app's own panel
// already shows a handoff today (HermesIntegration.nativeDashboardSupported
// is false): the agent chats in a Terminal window or Hermes Desktop, which
// a browser cannot start or watch. What the panel mirrors 1:1 is the
// overlay's chrome and its one real control: the YOLO/ASK FIRST toggle
// writes `hermes_auto_approve` to the same settings.json the app reads, so
// the pick applies the next time Hermes starts — from either surface.
import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AppWindowMac, ChevronDown, Hand, Square, Terminal as TerminalIcon, Zap } from "lucide-react";
import { getJson, postJson } from "../lib/api";
import { useText } from "../lib/language";

export function HermesDrawer({ onClose }: { onClose: () => void }) {
  const t = useText();
  const queryClient = useQueryClient();

  // The two Hermes keys live in the app's settings.json: the approval pick
  // this surface writes, and the opening choice that names the window Hermes
  // really uses (the app also checks the Desktop app is installed; a browser
  // cannot, so the saved choice is its best signal).
  const settings = useQuery({
    queryKey: ["app-settings"],
    queryFn: () => getJson<{ raw?: Record<string, unknown> }>("/admin/web/app-settings"),
    refetchInterval: 10_000,
    retry: false,
  });
  const raw = settings.data?.raw;
  const autoApprove = typeof raw?.hermes_auto_approve === "boolean" ? raw.hermes_auto_approve : false;
  const opensIn = typeof raw?.hermes_opens_in === "string" ? raw.hermes_opens_in : "app";
  const showsDesktopCopy = opensIn !== "terminal";

  const setApproval = (next: boolean) => {
    // The app saves its whole configuration on the toggle; the panel writes
    // the one key it owns through the same endpoint.
    postJson("/admin/web/app-settings", { updates: { hermes_auto_approve: next } })
      .then(() => queryClient.invalidateQueries({ queryKey: ["app-settings"] }))
      .catch(() => undefined);
  };

  // Esc closes, like every overlay of the app (ChatOverlay's escape rule;
  // Hermes has no stream to stop).
  useEffect(() => {
    function handler(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  return (
    <div className="chat-drawer" role="dialog" aria-label="Hermes">
      <div className="chat-closebar">
        <button className="chat-close" title={t("Close chat (Esc)")} onClick={onClose}>
          <ChevronDown size={10} strokeWidth={3} />
          {t("Close chat")}
        </button>
        <button
          className={"hermes-approval" + (autoApprove ? " on" : "")}
          title={autoApprove
            ? t("Auto-approve is on: Hermes runs tools without asking. Click to make it ask first. Applies next time Hermes starts.")
            : t("Hermes will ask before running tools. Click to auto-approve (YOLO). Applies next time Hermes starts.")}
          onClick={() => setApproval(!autoApprove)}
        >
          {autoApprove
            ? <Zap size={10} strokeWidth={2.6} fill="currentColor" />
            : <Hand size={10} strokeWidth={2.6} />}
          <span>{autoApprove ? t("YOLO") : t("ASK FIRST")}</span>
        </button>
      </div>
      <div className="chat-body">
        <aside className="hermes-sidebar">
          <div className="hermes-sidebar-title">
            <b>Hermes</b>
            <span>{t("Ready")}</span>
          </div>
          <div className="hermes-handoff-card">
            <div className="hermes-section-label">{t("Agent")}</div>
            <div className="hermes-capability-row">
              <b>{t("Status")}</b>
              <span>{t("Ready to start")}</span>
            </div>
            <div className="hermes-capability-row">
              <b>{t("Where")}</b>
              <span>{showsDesktopCopy
                ? t("Hermes chats in the Hermes Desktop app. This panel shows its tools, messaging, and status.")
                : t("Hermes chats in a Terminal window. This panel shows its tools, messaging, and status.")}</span>
            </div>
            <div className="hermes-capability-row">
              <b>{t("Messaging")}</b>
              <span>{t("To text Hermes from Telegram, set it up once with Hermes, then check the status above.")}</span>
            </div>
          </div>
        </aside>
        <div className="hermes-main">
          <div className="hermes-header">
            <div className="hermes-header-title">
              <b>{t("Hermes Agent")}</b>
              <span>{t("No profile")}</span>
            </div>
            <button className="hermes-stop" disabled title={t("Stop Hermes")}>
              <Square size={11} fill="currentColor" />
            </button>
          </div>
          <div className="hermes-transcript">
            <div className="hermes-empty">
              <div className="hermes-empty-icon">
                {showsDesktopCopy
                  ? <AppWindowMac size={26} strokeWidth={2.2} />
                  : <TerminalIcon size={26} strokeWidth={2.2} />}
              </div>
              <b>{t("Start Hermes")}</b>
              <span>{showsDesktopCopy
                ? t("Hermes opens in the Hermes Desktop app with file, web, browser, and messaging tools. Open it to start chatting.")
                : t("Hermes runs in a Terminal window with file, web, browser, and messaging tools. Open it to start chatting.")}</span>
            </div>
          </div>
          <div className="hermes-composer">
            {showsDesktopCopy
              ? <AppWindowMac size={12} strokeWidth={2.2} />
              : <TerminalIcon size={12} strokeWidth={2.2} />}
            <span>{showsDesktopCopy
              ? t("Hermes chats in the Hermes Desktop app. This panel shows its tools, messaging, and status.")
              : t("Hermes is chatting in your Terminal window. This panel shows its status and setup.")}</span>
          </div>
        </div>
      </div>
    </div>
  );
}