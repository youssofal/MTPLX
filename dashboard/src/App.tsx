import { ForgeTab } from "./components/ForgeTab";
import { BenchmarkOverlay } from "./components/BenchmarkOverlay";
import { OnboardingOverlay } from "./components/OnboardingOverlay";
import { useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActivityTab } from "./components/ActivityTab";
import { BottomStatsBar } from "./components/BottomStatsBar";
import { CacheTab } from "./components/CacheTab";
import { KeyboardShortcutsOverlay } from "./components/KeyboardShortcutsOverlay";
import { NewMaxTPSToast } from "./components/NewMaxTPSToast";
import { OverviewTab } from "./components/OverviewTab";
import { SettingsTab } from "./components/SettingsTab";
import { Shell, type TabId } from "./components/Shell";
import { SignInGate } from "./components/SignInGate";
import { SpeculativeTab } from "./components/SpeculativeTab";
import { SystemTab } from "./components/SystemTab";
import { ThermalTab } from "./components/ThermalTab";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { fetchAppPreferences } from "./lib/appPreferences";
import { syncLanguageFromServer } from "./lib/language";
import { getJson, UnauthorizedError } from "./lib/api";
import { useDashboardStore } from "./state/store";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 1000,
      // One retry for transient failures; a 401 will not change on retry,
      // the sign-in gate handles it.
      retry: (failureCount, error) => !(error instanceof UnauthorizedError) && failureCount < 1,
    },
  },
});

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DashboardRoot />
      <NewMaxTPSToast />
      <BenchmarkOverlay />
      <KeyboardShortcutsOverlay />
      <SignInGate />
    </QueryClientProvider>
  );
}

function DashboardRoot() {
  const [active, setActive] = useState<TabId>("overview");
  useKeyboardShortcuts(setActive);
  const pauseStream = useDashboardStore((s) => s.pauseStream);
  const onboardingOpen = useDashboardStore((s) => s.onboardingOpen);
  const syncOnboardingGate = useDashboardStore((s) => s.syncOnboardingGate);

  // The app's onboarding gate reads settings.json alone. The panel does
  // the same: fetch the app settings once, and a missing
  // `onboarding_completed_at` reopens the wizard even when the local
  // cache claims completion.
  useEffect(() => {
    let cancelled = false;
    getJson<{ raw?: Record<string, unknown> }>("/admin/web/app-settings")
      .then((payload) => {
        if (!cancelled) {
          syncOnboardingGate(payload.raw?.onboarding_completed_at != null);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [syncOnboardingGate]);

  // The app's settings.json is the source of truth for the three synced
  // preferences (theme, sound, language): poll it — a cheap loopback GET —
  // so a change made in the app or another browser lands here, and refresh
  // on focus for the gap between polls. The gate above stays one-shot: a
  // session-dismissed wizard must not come back on a later poll.
  useEffect(() => {
    let cancelled = false;
    const sync = () => {
      fetchAppPreferences().then((prefs) => {
        if (cancelled) return;
        useDashboardStore.getState().applyServerPreferences(prefs);
        syncLanguageFromServer(prefs.language);
      });
    };
    sync();
    const timer = window.setInterval(sync, 5000);
    window.addEventListener("focus", sync);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
      window.removeEventListener("focus", sync);
    };
  }, []);

  useEffect(() => {
    document.body.dataset.activeTab = active;
  }, [active]);

  useEffect(() => {
    document.body.dataset.streamPaused = String(pauseStream);
  }, [pauseStream]);

  return (
    <>
      <Shell active={active} onSelect={setActive} bottomBar={<BottomStatsBar />}>
        {active === "overview" ? (
          <OverviewTab />
        ) : active === "speculative" ? (
          <SpeculativeTab />
        ) : active === "cache" ? (
          <CacheTab />
        ) : active === "memory" ? (
          <SystemTab onOpenSettings={() => setActive("settings")} />
        ) : active === "thermal" ? (
          <ThermalTab />
        ) : active === "requests" ? (
          <ActivityTab />
        ) : active === "forge" ? (
          <ForgeTab onUseModel={() => setActive("overview")} />
        ) : active === "settings" ? (
          <SettingsTab />
        ) : null}
      </Shell>
      {onboardingOpen && (
        <OnboardingOverlay onDone={() => setActive("overview")} />
      )}
    </>
  );
}
