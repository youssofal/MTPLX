// The app's two expandable surfaces (ChatOverlay and HermesOverlay) never
// overlap: each is the overlay's one visible panel. The panel mirrors that
// rule, so a single Esc always targets the one visible drawer.
import { describe, expect, test } from "bun:test";
import { useDashboardStore } from "../src/state/store";

describe("expandable surfaces are mutually exclusive", () => {
  test("opening chat closes Hermes", () => {
    useDashboardStore.getState().setHermesOpen(true);
    expect(useDashboardStore.getState().hermesOpen).toBe(true);
    useDashboardStore.getState().setChatOpen(true);
    expect(useDashboardStore.getState().chatOpen).toBe(true);
    expect(useDashboardStore.getState().hermesOpen).toBe(false);
  });

  test("opening Hermes closes chat", () => {
    useDashboardStore.getState().setChatOpen(true);
    expect(useDashboardStore.getState().chatOpen).toBe(true);
    useDashboardStore.getState().setHermesOpen(true);
    expect(useDashboardStore.getState().hermesOpen).toBe(true);
    expect(useDashboardStore.getState().chatOpen).toBe(false);
  });

  test("closing one leaves both closed", () => {
    useDashboardStore.getState().setChatOpen(true);
    useDashboardStore.getState().setChatOpen(false);
    expect(useDashboardStore.getState().chatOpen).toBe(false);
    expect(useDashboardStore.getState().hermesOpen).toBe(false);
  });
});