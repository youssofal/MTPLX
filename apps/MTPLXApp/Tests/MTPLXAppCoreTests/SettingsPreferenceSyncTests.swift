import XCTest
import Foundation
@testable import MTPLXAppCore

/// The 1:1 preference sync between the app and the web panel: the three
/// `settings.json` keys (`app_language`, `app_appearance`,
/// `sound_enabled`), the stores that own them, and the rule that a save
/// from the app never overwrites what the file states — the panel writes
/// those keys directly, so the file is always the newest copy.
///
/// Every store and helper call is handed a scratch settings file, so the
/// developer's real one is never read from or written to.
final class SettingsPreferenceSyncTests: XCTestCase {
    private var folder: URL!
    private var settingsFile: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-prefs-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        settingsFile = folder.appendingPathComponent("settings.json")
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: folder)
        super.tearDown()
    }

    private func writeRawFile(_ json: String) throws {
        try json.write(to: settingsFile, atomically: true, encoding: .utf8)
    }

    private func readFileObject() throws -> [String: Any] {
        let data = try Data(contentsOf: settingsFile)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    // MARK: - The preference file helper

    func testWriteAndReadRoundTrip() {
        SettingsPreferences.write("app_language", "ru", to: settingsFile)
        SettingsPreferences.write("sound_enabled", true, to: settingsFile)
        XCTAssertEqual(SettingsPreferences.readCode("app_language", from: settingsFile), "ru")
        XCTAssertEqual(SettingsPreferences.readFlag("sound_enabled", from: settingsFile), true)
    }

    func testWriteKeepsTheOtherKeysTheFileCarries() throws {
        try writeRawFile(#"{"model": "some/model", "fan_mode": "max"}"#)
        SettingsPreferences.write("app_appearance", "light", to: settingsFile)
        let object = try readFileObject()
        XCTAssertEqual(object["model"] as? String, "some/model")
        XCTAssertEqual(object["fan_mode"] as? String, "max")
        XCTAssertEqual(object["app_appearance"] as? String, "light")
    }

    func testWriteNilRemovesTheKey() {
        SettingsPreferences.write("app_language", "ru", to: settingsFile)
        SettingsPreferences.write("app_language", nil as String?, to: settingsFile)
        XCTAssertNil(SettingsPreferences.readCode("app_language", from: settingsFile))
    }

    func testAnUnreadableFileIsLeftAlone() throws {
        try Data("not json at all".utf8).write(to: settingsFile)
        SettingsPreferences.write("app_language", "ru", to: settingsFile)
        let bytes = try Data(contentsOf: settingsFile)
        XCTAssertEqual(String(decoding: bytes, as: UTF8.self), "not json at all")
    }

    // MARK: - The configuration keys

    func testTheThreeKeysDecodeFromAFile() throws {
        let json = #"{"app_language": "ru", "app_appearance": "light", "sound_enabled": true}"#
        let config = try JSONDecoder().decode(
            MTPLXAppConfiguration.self, from: Data(json.utf8)
        )
        XCTAssertEqual(config.appLanguage, "ru")
        XCTAssertEqual(config.appAppearance, "light")
        XCTAssertEqual(config.soundEnabled, true)
    }

    func testTheThreeKeysRoundTripThroughTheCodec() throws {
        var config = MTPLXAppConfiguration()
        config.appLanguage = "pt-BR"
        config.appAppearance = "system"
        config.soundEnabled = false
        let data = try JSONEncoder().encode(config)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(object["app_language"] as? String, "pt-BR")
        XCTAssertEqual(object["app_appearance"] as? String, "system")
        XCTAssertEqual(object["sound_enabled"] as? Bool, false)
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(decoded.appLanguage, "pt-BR")
        XCTAssertEqual(decoded.appAppearance, "system")
        XCTAssertEqual(decoded.soundEnabled, false)
    }

    func testWrongTypedPreferenceValuesDegradeToNil() throws {
        let json = #"{"app_language": 42, "app_appearance": true, "sound_enabled": "yes"}"#
        let config = try JSONDecoder().decode(
            MTPLXAppConfiguration.self, from: Data(json.utf8)
        )
        XCTAssertNil(config.appLanguage)
        XCTAssertNil(config.appAppearance)
        XCTAssertNil(config.soundEnabled)
    }

    func testAnAbsentFileDecodesTheKeysAsNil() throws {
        let config = try JSONDecoder().decode(
            MTPLXAppConfiguration.self, from: Data("{}".utf8)
        )
        XCTAssertNil(config.appLanguage)
        XCTAssertNil(config.appAppearance)
        XCTAssertNil(config.soundEnabled)
    }

    // MARK: - LanguageStore

    @MainActor
    private func makeLanguageStore() -> (LanguageStore, UserDefaults) {
        let suite = "mtplx-prefs-tests-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return (
            LanguageStore(
                defaults: defaults, preferredLanguages: ["en"], settingsURL: settingsFile
            ),
            defaults
        )
    }

    @MainActor
    func testTheSettingsFileWinsOverUserDefaultsAtLaunch() throws {
        let (first, defaults) = makeLanguageStore()
        XCTAssertEqual(first.language, .english, "no file, no mirror: preferred default")
        defaults.set("fr", forKey: LanguageStore.defaultsKey)
        try writeRawFile(#"{"app_language": "ru"}"#)
        let relaunched = LanguageStore(
            defaults: defaults, preferredLanguages: ["en"], settingsURL: settingsFile
        )
        XCTAssertEqual(relaunched.language, .russian, "the file beats the mirror")
    }

    @MainActor
    func testUserDefaultsWinsWhenTheFileIsSilent() {
        let (_, defaults) = makeLanguageStore()
        defaults.set("fr", forKey: LanguageStore.defaultsKey)
        let relaunched = LanguageStore(
            defaults: defaults, preferredLanguages: ["en"], settingsURL: settingsFile
        )
        XCTAssertEqual(relaunched.language, .french)
    }

    @MainActor
    func testChangingTheLanguageWritesBothStores() {
        let (store, defaults) = makeLanguageStore()
        store.language = .japanese
        XCTAssertEqual(defaults.string(forKey: LanguageStore.defaultsKey), "ja")
        XCTAssertEqual(SettingsPreferences.readCode(LanguageStore.settingsKey, from: settingsFile), "ja")
    }

    @MainActor
    func testRefreshAppliesAFileWrittenLanguage() throws {
        let (store, _) = makeLanguageStore()
        XCTAssertEqual(store.language, .english, "preferred-languages default")
        try writeRawFile(#"{"app_language": "de"}"#)
        store.refreshFromSettings()
        XCTAssertEqual(store.language, .german, "the panel's pick applies live")
    }

    @MainActor
    func testAnUnknownCodeLeavesTheActiveLanguageAlone() throws {
        let (store, _) = makeLanguageStore()
        try writeRawFile(#"{"app_language": "klingon"}"#)
        store.refreshFromSettings()
        XCTAssertEqual(store.language, .english)
    }

    @MainActor
    func testASilentFileLeavesTheActiveLanguageAlone() {
        let (store, _) = makeLanguageStore()
        store.refreshFromSettings()
        XCTAssertEqual(store.language, .english)
    }

    // MARK: - externalPreferences and the save merge

    func testExternalPreferencesReadsTheFile() throws {
        try writeRawFile(#"{"app_language": "ru", "sound_enabled": true}"#)
        let store = MTPLXSettingsStore(settingsURL: settingsFile)
        let prefs = try XCTUnwrap(store.externalPreferences())
        XCTAssertEqual(prefs.language, "ru")
        XCTAssertEqual(prefs.sound, true)
        XCTAssertNil(prefs.appearance)
    }

    func testExternalPreferencesDistinguishesMissingFromUnreadable() throws {
        let missing = MTPLXSettingsStore(
            settingsURL: folder.appendingPathComponent("nope.json")
        )
        XCTAssertNotNil(missing.externalPreferences(), "an absent file states empty")
        try Data("garbage".utf8).write(to: settingsFile)
        let unreadable = MTPLXSettingsStore(settingsURL: settingsFile)
        XCTAssertNil(unreadable.externalPreferences(), "an unreadable file states nothing")
    }

    @MainActor
    func testASaveNeverOverwritesWhatTheFileStates() throws {
        // The panel wrote the file after the app loaded: the in-memory
        // copy is stale, the file is the newest.
        try writeRawFile(#"{"model": "some/model", "app_language": "ru"}"#)
        let stale = MTPLXAppConfiguration(model: "some/model")
        XCTAssertNil(stale.appLanguage)
        let backend = MTPLXBackendStore(
            configuration: stale,
            settingsStore: MTPLXSettingsStore(settingsURL: settingsFile)
        )
        var next = stale
        next.fanMode = "max"
        try backend.saveSettings(next)
        let object = try readFileObject()
        XCTAssertEqual(object["app_language"] as? String, "ru", "the file wins the save")
        XCTAssertEqual(object["fan_mode"] as? String, "max", "the save still lands")
    }
}