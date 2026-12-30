import SwiftUI
import MTPLXAppCore

// MARK: - AppAppearance

/// The user's appearance preference. `dark` is the brand's first-run
/// look (Jet Chrome), `light` is the cream counterpart, and `system`
/// follows the macOS Appearance setting. Persisted by `ThemeStore`.
public enum AppAppearance: String, CaseIterable, Identifiable, Sendable {
    case system
    case dark
    case light

    public var id: String { rawValue }

    /// The scheme handed to `preferredColorScheme`. `nil` lets the
    /// window follow macOS.
    public var colorScheme: ColorScheme? {
        switch self {
        case .system: return nil
        case .dark: return .dark
        case .light: return .light
        }
    }

    /// Segmented-control label. The English text is also the
    /// localization key, so display sites wrap it in `tr(_:)`; keep
    /// these in step with the shipped string tables.
    public var title: String {
        switch self {
        case .system: return "System"
        case .dark: return "Dark"
        case .light: return "Light"
        }
    }
}

// MARK: - ThemeStore
//
// MTPLX V1 is one curated brand identity (piano black + chrome silver)
// with a cream counterpart. The old multi-theme picker
// (system/hippo/river/mono) is gone; what the store holds are the
// preferences that genuinely belong to the user: which of the two looks
// to render (or whether to follow macOS), whether they want subtle sound
// cues, and whether they want motion reduced for accessibility.
//
// Appearance and sound are ALSO mirrored into the app's `settings.json`
// (`app_appearance`, `sound_enabled`), the file the web panel edits:
// settings.json wins at launch, every write keeps both stores in step,
// and `refreshFromSettings` (driven by the settings-file watcher) applies
// a preference picked in the browser to the running app without a
// relaunch. The two surfaces stay in sync 1:1. Reduce Motion and the menu
// bar item stay UserDefaults-only: the panel exposes neither.

@MainActor
public final class ThemeStore: ObservableObject {
    /// UserDefaults key of the appearance preference.
    nonisolated public static let appearanceKey = "mtplx.app.appearance"
    /// UserDefaults key of the sound preference.
    nonisolated public static let soundKey = "mtplx.app.soundEnabled"
    /// The `settings.json` keys appearance and sound mirror into — the
    /// fields the web panel writes (AppConfiguration's `app_appearance`
    /// and `sound_enabled`).
    nonisolated public static let appearanceSettingsKey = "app_appearance"
    nonisolated public static let soundSettingsKey = "sound_enabled"

    @AppStorage("mtplx.app.reduceMotion") public var reduceMotionPreference: Bool = false
    /// MTPLX in the menu bar (#692): its M, how much of a prompt is read,
    /// the live decode speed, and the speed panel one click away
    /// (MenuBarController). Its default is `menuBarItemDefault`.
    @AppStorage("mtplx.app.menuBarItem") public var showMenuBarItem: Bool = ThemeStore.menuBarItemDefault

    /// On for a new user: the AppKit item shows no measurable cost during a
    /// decode. Five interleaved pairs, item on against off, main window
    /// minimized, a decode swinging 30 to 95 tok/s (17 November): on minus off
    /// was -4.0 ms/s of window-server CPU and -5.4 ms/s of the app's, within
    /// the pairs' spread of 10.7 and 13.7; the SwiftUI item it replaces cost
    /// the window server about 43 ms/s (16 November, `2f9d7cce`).
    public static let menuBarItemDefault = true

    /// Appearance preference. Defaults to `dark` so a first launch renders
    /// exactly the Jet Chrome identity it always has. The settings file
    /// wins over UserDefaults at launch; every change writes both.
    @Published public var appearance: AppAppearance {
        didSet {
            guard appearance != oldValue else { return }
            defaults.set(appearance.rawValue, forKey: Self.appearanceKey)
            SettingsPreferences.write(Self.appearanceSettingsKey, appearance.rawValue, to: settingsFile)
        }
    }

    /// Whether the app plays its subtle sound cues. Same 1:1 rule as
    /// `appearance`: settings file wins at launch, both stores on change.
    @Published public var soundEnabled: Bool {
        didSet {
            guard soundEnabled != oldValue else { return }
            defaults.set(soundEnabled, forKey: Self.soundKey)
            SettingsPreferences.write(Self.soundSettingsKey, soundEnabled, to: settingsFile)
        }
    }

    private let defaults: UserDefaults
    /// The settings file this store reads and writes. Defaults to the
    /// app's real one; tests inject a scratch file so nothing ever
    /// depends on global mutable state.
    private let settingsFile: URL
    private var observerToken: UUID?

    public init(settingsURL: URL? = nil) {
        self.defaults = .standard
        self.settingsFile = settingsURL ?? SettingsPreferences.settingsURL
        let fileAppearance = SettingsPreferences.readCode(Self.appearanceSettingsKey, from: settingsFile)
        let storedAppearance = defaults.string(forKey: Self.appearanceKey)
        appearance = AppAppearance(rawValue: fileAppearance ?? "")
            ?? AppAppearance(rawValue: storedAppearance ?? "")
            ?? .dark
        let fileSound = SettingsPreferences.readFlag(Self.soundSettingsKey, from: settingsFile)
        soundEnabled = fileSound ?? defaults.bool(forKey: Self.soundKey)
        // A store on a scratch file (tests) does not watch: it reads the
        // file directly in refreshFromSettings. The production store
        // watches the real file the panel writes.
        if settingsURL == nil {
            observerToken = SettingsPreferences.observe { [weak self] in
                self?.refreshFromSettings()
            }
        }
    }

    /// Re-read the two synced preferences from the settings file and apply
    /// what changed — the web panel just wrote it. A file without the keys
    /// (or an unknown value) leaves the current choice alone: an unset key
    /// is not a command to change anything.
    public func refreshFromSettings() {
        if let code = SettingsPreferences.readCode(Self.appearanceSettingsKey, from: settingsFile),
           let next = AppAppearance(rawValue: code),
           next != appearance
        {
            appearance = next
        }
        if let flag = SettingsPreferences.readFlag(Self.soundSettingsKey, from: settingsFile),
           flag != soundEnabled
        {
            soundEnabled = flag
        }
    }

    deinit {
        if let observerToken {
            SettingsPreferences.removeObserver(observerToken)
        }
    }
}

// MARK: - Modifiers

/// Applies the store's appearance preference to the enclosing window
/// via `preferredColorScheme`. Sheets and the menu bar popover are
/// separate windows on macOS, so each root applies this itself.
public struct AppliesAppearance: ViewModifier {
    @EnvironmentObject private var themeStore: ThemeStore

    public init() {}

    public func body(content: Content) -> some View {
        content.preferredColorScheme(themeStore.appearance.colorScheme)
    }
}

/// Pins the window to the MTPLX brand identity:
/// - `preferredColorScheme` from the store, so the tokens resolve to the
///   look the user chose regardless of the macOS Appearance setting.
/// - `.tint` so all standard controls pick up the brand tone: off-white
///   on jet, ink on cream, in every compute mode.
/// - `.background(Brand.bgOuter)` as the floor color (the piano radial
///   sits on top of this in `ContentView`).
public struct AppliesBrand: ViewModifier {
    public init() {}

    public func body(content: Content) -> some View {
        content
            .modifier(AppliesAppearance())
            .tint(Brand.accent)
            .background(Brand.bgOuter)
    }
}

public extension View {
    /// Apply at the root of the view hierarchy to lock the MTPLX brand.
    func appliesBrand() -> some View {
        modifier(AppliesBrand())
    }

    /// Apply at the root of every separately-windowed surface (sheets,
    /// the menu bar popover) so it follows the appearance preference.
    func appliesAppearance() -> some View {
        modifier(AppliesAppearance())
    }

    /// Keeps the S-Mode outlines in step with the compute mode: drawn
    /// while `active`, retracted otherwise. Attach to a view that is always
    /// mounted and knows the active mode.
    func syncsSModeAccent(active: Bool) -> some View {
        onChange(of: active, initial: true) { _, next in
            Brand.setSModeActive(next)
        }
    }
}

// MARK: - Semantic color helpers
//
// Kept as `mtplx*` to preserve call-site stability across the codebase.
// They now resolve to `Brand` tokens so any future tweak ripples
// everywhere.

extension Color {
    /// Subtle separator on card boundaries and tab-bar hairlines.
    static var mtplxSeparator: Color { Brand.separator }

    /// Warning amber used by the cooling and memory banners.
    static var mtplxWarning: Color { Brand.warning }

    /// Danger red used by ConnectionIssueBanner + degraded states.
    static var mtplxDanger: Color { Brand.danger }

    /// Calm success tint used by fan-verified / cache-hit indicators.
    static var mtplxSuccess: Color { Brand.success }

    /// Default accent, polished chrome. Use this anywhere the old code
    /// reached for `Color.accentColor`. Resolves to the desaturated
    /// steel solid (the crimson in S-Mode) so toolbar tints, focus
    /// rings, and system controls all pick up the brand identity.
    static var mtplxAccent: Color { Brand.accentChrome }
}

// MARK: - Motion

/// Wraps `withAnimation` so Performance Lock and the user's Reduce Motion
/// preference can short-circuit animation without touching every call site.
@inlinable public func animateValue<V>(
    _ animation: Animation,
    motionEnabled: Bool,
    _ body: () -> V
) -> V {
    if motionEnabled {
        return withAnimation(animation, body)
    }
    return body()
}
