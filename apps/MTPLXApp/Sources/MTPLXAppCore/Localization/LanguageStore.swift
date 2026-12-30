import Foundation
import Combine

// MARK: - LanguageStore
//
// The user's language choice. Persisted in `UserDefaults` under
// `mtplx.app.language` (the same key an `@AppStorage` reader would use)
// as the BCP 47 code, next to the other `mtplx.app.*` preferences.
//
// The choice is ALSO mirrored into the app's `settings.json` under
// `app_language`, the file the web panel edits: settings.json wins at
// launch, every write keeps both stores in step, and `refreshFromSettings`
// (driven by the settings-file watcher) applies a language picked in the
// browser to the running app without a relaunch. The two surfaces stay in
// sync 1:1.
//
// First launch resolves the default from the user's macOS preferred
// languages (best match, else English). Every write activates the
// language in `L10n` before publishing, so by the time views re-render
// every `tr` call already answers in the new language.

@MainActor
public final class LanguageStore: ObservableObject {
    public static let defaultsKey = "mtplx.app.language"
    /// The `settings.json` key this choice mirrors into (AppConfiguration's
    /// `app_language`), the field the web panel writes.
    public static let settingsKey = "app_language"

    @Published public var language: AppLanguage {
        didSet {
            guard language != oldValue else { return }
            L10n.activate(language)
            defaults.set(language.code, forKey: Self.defaultsKey)
            SettingsPreferences.write(Self.settingsKey, language.code, to: settingsFile)
        }
    }

    private let defaults: UserDefaults
    /// The settings file this store reads and writes. Defaults to the
    /// app's real one; tests inject a scratch file so nothing ever
    /// depends on global mutable state.
    private let settingsFile: URL

    public init(
        defaults: UserDefaults = .standard,
        preferredLanguages: [String] = Locale.preferredLanguages,
        settingsURL: URL? = nil
    ) {
        self.defaults = defaults
        self.settingsFile = settingsURL ?? SettingsPreferences.settingsURL
        let stored = defaults.string(forKey: Self.defaultsKey).flatMap(AppLanguage.init(code:))
        let resolved = SettingsPreferences
            .readCode(Self.settingsKey, from: settingsFile)
            .flatMap(AppLanguage.init(code:))
            ?? stored
            ?? AppLanguage.bestMatch(preferredLanguages: preferredLanguages)
        language = resolved
        L10n.activate(resolved)
        // A store on a scratch file (tests) does not watch: it reads the
        // file directly in refreshFromSettings. The production store
        // watches the real file the panel writes.
        if settingsURL == nil {
            SettingsPreferences.observe { [weak self] in
                self?.refreshFromSettings()
            }
        }
    }

    /// Re-read `app_language` from the settings file and apply it when it
    /// differs from the active language — the web panel just wrote it.
    /// A file without the key (or an unknown code) leaves the current
    /// language alone: an unset key is not a command to change anything.
    public func refreshFromSettings() {
        guard let code = SettingsPreferences.readCode(Self.settingsKey, from: settingsFile),
              let next = AppLanguage(code: code),
              next != language
        else { return }
        language = next
    }

    /// True once the user (or a previous launch) has chosen explicitly;
    /// false while the language is still the preferred-languages default.
    public var isPersisted: Bool {
        defaults.string(forKey: Self.defaultsKey) != nil
            || SettingsPreferences.readCode(Self.settingsKey, from: settingsFile) != nil
    }
}
