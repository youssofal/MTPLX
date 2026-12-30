import { ForgeTab } from "./components/ForgeTab";
import { Benchmark } from "./components/Management";
import { useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActivityTab } from "./components/ActivityTab";
import { BottomStatsBar } from "./components/BottomStatsBar";
import { CacheTab } from "./components/CacheTab";
import { ControlsSidebar } from "./components/ControlsSidebar";
import { KeyboardShortcutsOverlay } from "./components/KeyboardShortcutsOverlay";
import { NewMaxTPSToast } from "./components/NewMaxTPSToast";
import { OverviewTab } from "./components/OverviewTab";
import { Shell, type TabId } from "./components/Shell";
import { SignInGate } from "./components/SignInGate";
import { SpeculativeTab } from "./components/SpeculativeTab";
import { SystemTab } from "./components/SystemTab";
import { ThermalTab } from "./components/ThermalTab";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { UnauthorizedError } from "./lib/api";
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
      <KeyboardShortcutsOverlay />
      <SignInGate />
    </QueryClientProvider>
  );
}

function DashboardRoot() {
  const [active, setActive] = useState<TabId>("overview");
  useKeyboardShortcuts(setActive);
  const pauseStream = useDashboardStore((s) => s.pauseStream);

  useEffect(() => {
    document.body.dataset.activeTab = active;
  }, [active]);

  useEffect(() => {
    document.body.dataset.streamPaused = String(pauseStream);
  }, [pauseStream]);

  return (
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
      ) : active === "benchmark" ? (
        <Benchmark />
      ) : active === "settings" ? (
        <ControlsSidebar />
      ) : null}
    </Shell>
  );
}
