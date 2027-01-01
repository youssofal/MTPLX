import XCTest
import Darwin
import AppKit
import CoreGraphics
import CoreText
@testable import MTPLXAppCore

private actor FanFallbackProbe {
    private(set) var calls = 0

    func restore() -> Bool {
        calls += 1
        return true
    }

    func count() -> Int {
        calls
    }
}

private final class StatusCapture: @unchecked Sendable {
    private let lock = NSLock()
    private var messages: [String] = []

    func append(_ message: String) {
        lock.lock()
        messages.append(message)
        lock.unlock()
    }

    func snapshot() -> [String] {
        lock.lock()
        let copy = messages
        lock.unlock()
        return copy
    }
}

final class MTPLXAppCoreTests: XCTestCase {
    func testContextIncludesOnlyItsOwnGeneratedTokens() throws {
        var request = InFlightRequest(requestId: "current", startedS: 0, ageS: 1,
            sessionId: "session", model: "model", promptPreview: "", promptTokens: 16000,
            lastProgress: DynamicObject(values: ["completion_tokens": .number(23000)]),
            prefillState: nil, cancelled: false)
        XCTAssertEqual(request.generatedTokens, 23000)
        XCTAssertEqual(request.contextTokens, 39000)
        request.lastProgress = DynamicObject()
        XCTAssertNil(request.generatedTokens)
        XCTAssertEqual(request.contextTokens, 16000)
        request.promptTokens = nil
        XCTAssertNil(request.contextTokens)
    }

    func testReleaseManifestParsesStableUpdateMetadata() throws {
        let data = """
        {
          "app_version": "1.0.0",
          "app_build": "10000",
          "minimum_cli_version": "1.0.0",
          "recommended_cli_version": "1.0.0",
          "dmg_url": "https://github.com/youssofal/mtplx/releases/download/v1.0.0/MTPLX-1.0.0.dmg",
          "dmg_sha256": "abc123",
          "pypi_version": "1.0.0",
          "homebrew_formula_version": "1.0.0",
          "release_notes_url": "https://mtplx.com/releases/notes/v1.0.0.html",
          "published_at": "2026-06-08T12:00:00Z"
        }
        """.data(using: .utf8)!

        let manifest = try MTPLXReleaseManifest.decode(data)

        XCTAssertEqual(manifest.appVersion, "1.0.0")
        XCTAssertEqual(manifest.appBuild, "10000")
        XCTAssertEqual(manifest.minimumCLIVersion, "1.0.0")
        XCTAssertEqual(manifest.recommendedCLIVersion, "1.0.0")
        XCTAssertEqual(manifest.dmgSHA256, "abc123")
        XCTAssertEqual(manifest.releaseNotesURL.absoluteString, "https://mtplx.com/releases/notes/v1.0.0.html")
    }

    func testSemanticVersionComparisonUsesNumericOrdering() throws {
        let old = try XCTUnwrap(MTPLXSemanticVersion("mtplx 0.3.8 (0.3.8)"))
        let release = try XCTUnwrap(MTPLXSemanticVersion("v1.0.0"))
        let patch = try XCTUnwrap(MTPLXSemanticVersion("1.0.1"))

        XCTAssertLessThan(old, release)
        XCTAssertLessThan(release, patch)
        XCTAssertEqual(MTPLXSemanticVersion("1.0"), MTPLXSemanticVersion("1.0.0"))
    }

    func testSessionBankEffectiveCacheHitUsesPrefixDiagnostic() throws {
        let data = """
        {
          "last_restore_source": "ram",
          "last_prefix_diagnostic": {
            "prompt_len": 8304,
            "stored_prefix_len": 5767,
            "common_prefix_tokens": 2334,
            "nearest_boundary_tokens": 2304,
            "new_prefill_tokens": 6000,
            "miss_reason": null,
            "restore_kind": "block_prefix_clone",
            "cache_source": "ram"
          },
          "cold_tier": {
            "restore_hits": 4,
            "restore_misses": 1,
            "restore_failures": 0,
            "written_bytes_since_start": 1200000000
          }
        }
        """.data(using: .utf8)!

        let bank = try JSONDecoder().decode(SessionBank.self, from: data)

        XCTAssertEqual(bank.lastEffectiveCachedTokens, 2304)
        XCTAssertEqual(bank.restoreHitCount, 4)
        XCTAssertEqual(bank.coldTier?.writtenBytesSinceStart, 1_200_000_000)
        XCTAssertEqual(bank.lastEffectiveCacheSource, "ram")
        XCTAssertTrue(bank.hasEffectiveCacheHit)
    }

    func testSessionBankEffectiveCacheHitIgnoresMissDiagnostic() throws {
        let data = """
        {
          "last_restore_source": "none",
          "last_prefix_diagnostic": {
            "common_prefix_tokens": 2334,
            "nearest_boundary_tokens": 2304,
            "miss_reason": "new_session",
            "cache_source": "none"
          },
          "cold_tier": {
            "restore_hits": 0,
            "restore_misses": 2,
            "restore_failures": 0
          }
        }
        """.data(using: .utf8)!

        let bank = try JSONDecoder().decode(SessionBank.self, from: data)

        XCTAssertNil(bank.lastEffectiveCachedTokens)
        XCTAssertNil(bank.lastEffectiveCacheSource)
        XCTAssertFalse(bank.hasEffectiveCacheHit)
    }

    func testRuntimePolicyUpdatesOldHomebrewBelowMinimum() throws {
        let manifest = releaseManifest(minimumCLI: "1.0.0", recommendedCLI: "1.0.0")
        let action = MTPLXRuntimeUpdateService.action(
            version: "0.3.8",
            installKind: .homebrew,
            manifest: manifest,
            hasHomebrew: true
        )

        XCTAssertEqual(action, .updateHomebrewRequired)
    }

    func testRuntimePolicyDoesNotOverwriteOldSourceCheckout() throws {
        let manifest = releaseManifest(minimumCLI: "1.0.0", recommendedCLI: "1.0.0")
        let action = MTPLXRuntimeUpdateService.action(
            version: "0.3.8",
            installKind: .sourceCheckout,
            manifest: manifest,
            hasHomebrew: true
        )

        XCTAssertEqual(action, .manualUpdateRequired(command: "brew install youssofal/mtplx/mtplx"))
    }

    func testRuntimePolicyReinstallsAppOwnedRuntimeBelowMinimum() throws {
        let manifest = releaseManifest(minimumCLI: "1.0.0", recommendedCLI: "1.0.0")
        let action = MTPLXRuntimeUpdateService.action(
            version: "0.3.8",
            installKind: .appOwned,
            manifest: manifest,
            hasHomebrew: false
        )

        XCTAssertEqual(action, .updateBundledRequired)
    }

    func testInstallKindRecognizesAppOwnedRuntimeVenv() throws {
        let home = temporaryDirectory()
        let environment = ["HOME": home.path]
        let appBin = URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeBinDirectory(environment: environment))
        try FileManager.default.createDirectory(at: appBin, withIntermediateDirectories: true)
        let appRuntime = appBin.appendingPathComponent("mtplx")
        try "#!/bin/sh\necho 'mtplx 1.0.0 (1.0.0)'\n".data(using: .utf8)!.write(to: appRuntime)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: appRuntime.path)

        XCTAssertEqual(
            MTPLXRuntimeUpdateService.installKind(for: appRuntime, environment: environment),
            .appOwned
        )
    }

    func testDetectGlobalCLIIgnoresAppOwnedRuntime() throws {
        let home = temporaryDirectory()
        let environment = ["HOME": home.path]
        let appBin = URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeBinDirectory(environment: environment))
        try FileManager.default.createDirectory(at: appBin, withIntermediateDirectories: true)
        let appRuntime = appBin.appendingPathComponent("mtplx")
        try "#!/bin/sh\necho 'mtplx 1.0.0 (1.0.0)'\n".data(using: .utf8)!.write(to: appRuntime)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: appRuntime.path)
        let emptyPathDir = home.appendingPathComponent("empty-bin", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyPathDir, withIntermediateDirectories: true)

        XCTAssertNil(
            MTPLXCommandBuilder.detectGlobalCLIExecutable(environment: [
                "HOME": home.path,
                "PATH": emptyPathDir.path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ]),
            "The app-owned venv must never be reported as the user's global CLI"
        )

        let globalCLI = try makeExecutable(
            named: "mtplx",
            body: "#!/bin/sh\necho 'mtplx 0.3.7 (0.3.7)'\n"
        )
        let detected = MTPLXCommandBuilder.detectGlobalCLIExecutable(environment: [
            "HOME": home.path,
            "PATH": globalCLI.deletingLastPathComponent().path,
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ])
        XCTAssertEqual(detected?.path, globalCLI.path)
    }

    func testDetectShellWinningCLIUsesLoginShellPathOrder() throws {
        // The app's own PATH is the wrong oracle for what a user's terminal
        // runs (Finder launches never see the shell rc's /opt/homebrew/bin
        // ordering - 2026-08-28 false-green receipt). The probe must trust
        // the login shell's answer and still refuse the app-owned runtime.
        let home = temporaryDirectory()
        let winner = try makeExecutable(
            named: "mtplx",
            body: "#!/bin/sh\necho 'mtplx 2.9.2 (2.9.2)'\n"
        )
        let shell = try makeExecutable(
            named: "fake-shell",
            body: "#!/bin/sh\necho '\(winner.path)'\n"
        )
        let detected = MTPLXCommandBuilder.detectShellWinningCLIExecutable(environment: [
            "HOME": home.path,
            "SHELL": shell.path,
        ])
        XCTAssertEqual(detected?.path, winner.path)

        // A shell whose winner is the app-owned launcher is the healthy
        // state - the probe reports no foreign CLI to grade.
        let appBin = URL(
            fileURLWithPath: MTPLXCommandBuilder.appRuntimeBinDirectory(
                environment: ["HOME": home.path]
            )
        )
        try FileManager.default.createDirectory(at: appBin, withIntermediateDirectories: true)
        let owned = appBin.appendingPathComponent("mtplx")
        try "#!/bin/sh\necho 'mtplx 9.9.9 (9.9.9)'\n".data(using: .utf8)!.write(to: owned)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: owned.path)
        let ownedShell = try makeExecutable(
            named: "fake-shell-owned",
            body: "#!/bin/sh\necho '\(owned.path)'\n"
        )
        XCTAssertNil(
            MTPLXCommandBuilder.detectShellWinningCLIExecutable(environment: [
                "HOME": home.path,
                "SHELL": ownedShell.path,
            ])
        )
    }

    /// Manifest-live + a stale pip-like CLI on PATH must install the
    /// bundled wheel instead of throwing "manual update required" -
    /// the pre-existing global CLI must never block the app.
    func testPrepareRuntimeForLaunchInstallsBundledWheelInsteadOfManualUpdate() async throws {
        let home = temporaryDirectory()
        let staleDir = home.appendingPathComponent("stale-bin", isDirectory: true)
        try FileManager.default.createDirectory(at: staleDir, withIntermediateDirectories: true)
        let stale = staleDir.appendingPathComponent("mtplx")
        try "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'mtplx 0.3.7 (0.3.7)'; exit 0; fi\nexit 1\n"
            .data(using: .utf8)!.write(to: stale)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stale.path)

        let environment = try bundledWheelEnvironment(
            home: home,
            extraPath: staleDir.path,
            fakeInstallKind: "pipLike"
        )
        let manifestURL = try writeManifestFile(in: home, minimumCLI: "1.0.0", recommendedCLI: "1.0.0")

        let service = MTPLXRuntimeUpdateService(manifestURL: manifestURL, environment: environment)
        let executable = try await service.prepareRuntimeForLaunch()

        XCTAssertTrue(
            executable.path.hasSuffix("/Library/Application Support/MTPLX/runtime-venv/bin/mtplx"),
            executable.path
        )
        XCTAssertEqual(
            MTPLXRuntimeUpdateService.runtimeVersion(executableURL: executable, environment: environment),
            "1.0.0"
        )
    }

    /// The Mac Mini tune-failure shape: a stale user CLI on PATH that
    /// REPORTS a satisfying version (an old dev pip install claiming
    /// 1.0.0) must never become the engine while the bundle ships a
    /// wheel - adopting it would skip creating the app venv entirely
    /// and every model load would run in an environment the app never
    /// installed.
    func testPrepareRuntimeForLaunchIgnoresVersionSatisfyingPATHCLIWhenWheelBundled() async throws {
        let home = temporaryDirectory()
        let staleDir = home.appendingPathComponent("stale-bin", isDirectory: true)
        try FileManager.default.createDirectory(at: staleDir, withIntermediateDirectories: true)
        let stale = staleDir.appendingPathComponent("mtplx")
        try "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'mtplx 1.0.0 (1.0.0)'; exit 0; fi\nexit 1\n"
            .data(using: .utf8)!.write(to: stale)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stale.path)

        let environment = try bundledWheelEnvironment(
            home: home,
            extraPath: staleDir.path,
            fakeInstallKind: "pipLike"
        )
        let manifestURL = try writeManifestFile(in: home, minimumCLI: "1.0.0", recommendedCLI: "1.0.0")

        let service = MTPLXRuntimeUpdateService(manifestURL: manifestURL, environment: environment)
        let executable = try await service.prepareRuntimeForLaunch()

        XCTAssertTrue(
            executable.path.hasSuffix("/Library/Application Support/MTPLX/runtime-venv/bin/mtplx"),
            "engine must be the app venv, got \(executable.path)"
        )
    }

    /// Transformers-style errors put the real explanation on the lines
    /// below "ImportError:" - the tune failure card must carry those
    /// lines, not a bare exception name (what the Mac Mini showed).
    func testTuneDiagnosticCapturesMultilineExceptionMessage() throws {
        let log = temporaryDirectory().appendingPathComponent("candidate.log")
        try FileManager.default.createDirectory(
            at: log.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try """
        Loading model shards...
        Traceback (most recent call last):
          File "loader.py", line 12, in load
        ImportError:
        GemmaTokenizer requires the SentencePiece library but it was not found in your environment.
        Install it with `pip install sentencepiece`.

        unrelated trailing output
        """.data(using: .utf8)!.write(to: log)

        let diagnostic = AutoTuner.diagnosticLine(fromLogAt: log.path)

        XCTAssertEqual(
            diagnostic,
            """
            ImportError:
            GemmaTokenizer requires the SentencePiece library but it was not found in your environment.
            Install it with `pip install sentencepiece`.
            """
        )
    }

    /// Manifest-live + no runtime + no Homebrew must still install the
    /// bundled wheel (previously threw "Homebrew required" without
    /// trying the wheel sitting in the app bundle).
    func testPrepareRuntimeForLaunchInstallsBundledWheelWhenNoRuntimeAndNoHomebrew() async throws {
        let home = temporaryDirectory()
        let emptyDir = home.appendingPathComponent("empty-bin", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)

        var environment = try bundledWheelEnvironment(home: home, extraPath: emptyDir.path)
        environment["MTPLX_APP_HOMEBREW_PATH"] = ""
        let manifestURL = try writeManifestFile(in: home, minimumCLI: "1.0.0", recommendedCLI: "1.0.0")

        let service = MTPLXRuntimeUpdateService(manifestURL: manifestURL, environment: environment)
        let executable = try await service.prepareRuntimeForLaunch()

        XCTAssertTrue(
            executable.path.hasSuffix("/Library/Application Support/MTPLX/runtime-venv/bin/mtplx"),
            executable.path
        )
    }

    /// A stale app-owned venv (e.g. right after a Sparkle app update
    /// shipped a newer bundled wheel) refreshes from the wheel even
    /// when the published manifest floor would have accepted it.
    func testPrepareRuntimeForLaunchRefreshesStaleAppOwnedRuntime() async throws {
        let home = temporaryDirectory()
        let environment = try bundledWheelEnvironment(home: home, extraPath: nil)
        let appBin = URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeBinDirectory(environment: environment))
        try FileManager.default.createDirectory(at: appBin, withIntermediateDirectories: true)
        let staleVenvCLI = appBin.appendingPathComponent("mtplx")
        try "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'mtplx 0.9.0 (0.9.0)'; exit 0; fi\nexit 1\n"
            .data(using: .utf8)!.write(to: staleVenvCLI)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: staleVenvCLI.path)
        // Manifest floor would accept 0.9.0 - the app-version floor must win.
        let manifestURL = try writeManifestFile(in: home, minimumCLI: "0.9.0", recommendedCLI: "0.9.0")

        let service = MTPLXRuntimeUpdateService(manifestURL: manifestURL, environment: environment)
        let executable = try await service.prepareRuntimeForLaunch()

        XCTAssertEqual(
            MTPLXRuntimeUpdateService.runtimeVersion(executableURL: executable, environment: environment),
            "1.0.0",
            "The stale app-owned venv must be reinstalled from the bundled wheel"
        )
    }

    /// Shared fixture: bundled wheel + fake python that "installs" a
    /// 1.0.0 mtplx into the venv it creates (same shape as
    /// `testRuntimeBootstrapperRepairsStaleRuntimeFromBundledWheel`).
    private func bundledWheelEnvironment(
        home: URL,
        extraPath: String?,
        fakeInstallKind: String? = nil
    ) throws -> [String: String] {
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        let wheel = home.appendingPathComponent("mtplx-1.0.0-py3-none-any.whl")
        try Data("fake wheel".utf8).write(to: wheel)
        let log = home.appendingPathComponent("runtime-install.log")
        let fakePython = home.appendingPathComponent("fake-python")
        try """
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
          venv="$3"
          if [ "$venv" = "--clear" ]; then
            venv="$4"
            rm -rf "$venv"
          fi
          mkdir -p "$venv/bin"
          cat > "$venv/bin/python" <<'PYTHON'
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
          case "$*" in
            *mtplx-1.0.0-py3-none-any.whl*)
              cat > "$(dirname "$0")/mtplx" <<'MTPLX'
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 1.0.0 (1.0.0)"
          exit 0
        fi
        echo ok
        MTPLX
              chmod +x "$(dirname "$0")/mtplx"
              ;;
          esac
          exit 0
        fi
        exit 0
        PYTHON
          chmod +x "$venv/bin/python"
          exit 0
        fi
        exit 1
        """.data(using: .utf8)!.write(to: fakePython)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakePython.path)

        var environment: [String: String] = [
            "HOME": home.path,
            "PATH": (extraPath.map { "\($0):" } ?? "") + "/usr/bin:/bin",
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            "MTPLX_APP_REQUIRED_RUNTIME_VERSION": "1.0.0",
            "MTPLX_BUNDLED_RUNTIME_WHEEL": wheel.path,
            "MTPLX_APP_PYTHON_PATH": fakePython.path,
            "MTPLX_FAKE_LOG": log.path,
        ]
        if let fakeInstallKind {
            environment["MTPLX_APP_FAKE_INSTALL_KIND"] = fakeInstallKind
        }
        return environment
    }

    private func writeManifestFile(
        in directory: URL,
        minimumCLI: String,
        recommendedCLI: String
    ) throws -> URL {
        let manifest = """
        {
          "app_version": "1.0.0",
          "app_build": "10000",
          "minimum_cli_version": "\(minimumCLI)",
          "recommended_cli_version": "\(recommendedCLI)",
          "dmg_url": "https://github.com/youssofal/mtplx/releases/download/v1.0.0/MTPLX-1.0.0.dmg",
          "dmg_sha256": "abc123",
          "pypi_version": "1.0.0",
          "homebrew_formula_version": "1.0.0",
          "release_notes_url": "https://mtplx.com/releases/notes/v1.0.0.html"
        }
        """
        let url = directory.appendingPathComponent("latest.json")
        try manifest.data(using: .utf8)!.write(to: url)
        return url
    }

    func testRuntimePolicyAllowsCompatibleCLIWhenManifestIsUnavailable() throws {
        let fake = try makeExecutable(
            named: "mtplx",
            body: "#!/bin/sh\necho 'mtplx 1.0.0 (1.0.0)'\n"
        )
        let snapshot = MTPLXRuntimeUpdateService.snapshot(
            manifest: nil,
            environment: [
                "PATH": fake.deletingLastPathComponent().path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ]
        )

        XCTAssertEqual(snapshot.action, .useExisting)
        XCTAssertEqual(snapshot.cliVersion, "1.0.0")
        XCTAssertEqual(snapshot.title, "Runtime ready")
    }

    func testRuntimePolicyOffersInstallWhenRuntimeIsMissingAndHomebrewExists() throws {
        let root = temporaryDirectory()
        let fakeBin = root.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: fakeBin, withIntermediateDirectories: true)
        let fakeBrew = try makeExecutable(named: "brew")

        let snapshot = MTPLXRuntimeUpdateService.snapshot(
            manifest: releaseManifest(minimumCLI: "1.0.0", recommendedCLI: "1.0.0"),
            environment: [
                "PATH": fakeBin.path,
                // Isolate from the developer machine's real app-owned
                // runtime venv under ~/Library/Application Support/MTPLX.
                "HOME": root.path,
                "MTPLX_APP_HOMEBREW_PATH": fakeBrew.path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ]
        )

        XCTAssertEqual(snapshot.action, .installHomebrew)
        XCTAssertEqual(snapshot.cliInstallKind, .missing)
        XCTAssertTrue(snapshot.canUpdateRuntime)
    }

    func testCommandBuilderPrefersAppOwnedRuntimeBeforeHomebrewPath() throws {
        let home = temporaryDirectory()
        let environment = ["HOME": home.path]
        let appBin = URL(fileURLWithPath: MTPLXCommandBuilder.appRuntimeBinDirectory(environment: environment))
        try FileManager.default.createDirectory(at: appBin, withIntermediateDirectories: true)
        let appRuntime = appBin.appendingPathComponent("mtplx")
        try "#!/bin/sh\necho app runtime\n".data(using: .utf8)!.write(to: appRuntime)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: appRuntime.path)
        let staleHomebrew = try makeExecutable(
            named: "mtplx",
            body: "#!/bin/sh\necho 'mtplx 0.3.7 (0.3.7)'\n"
        )

        let resolved = try MTPLXCommandBuilder.resolveInstalledExecutable(environment: [
            "HOME": home.path,
            "PATH": staleHomebrew.deletingLastPathComponent().path,
        ])

        XCTAssertEqual(resolved.path, appRuntime.path)
    }

    func testRuntimeBootstrapperRepairsStaleRuntimeFromBundledWheel() throws {
        let home = temporaryDirectory()
        let fakeBin = home.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: fakeBin, withIntermediateDirectories: true)
        let staleRuntime = fakeBin.appendingPathComponent("mtplx")
        try """
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 0.3.7 (0.3.7)"
          exit 0
        fi
        exit 1
        """.data(using: .utf8)!.write(to: staleRuntime)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: staleRuntime.path)

        let wheel = home.appendingPathComponent("mtplx-1.0.0-py3-none-any.whl")
        try Data("fake wheel".utf8).write(to: wheel)
        let log = home.appendingPathComponent("runtime-install.log")
        let fakePython = home.appendingPathComponent("fake-python")
        try """
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
          venv="$3"
          if [ "$venv" = "--clear" ]; then
            venv="$4"
            rm -rf "$venv"
          fi
          mkdir -p "$venv/bin"
          cat > "$venv/bin/python" <<'PYTHON'
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
          case "$*" in
            *mtplx-1.0.0-py3-none-any.whl*)
              cat > "$(dirname "$0")/mtplx" <<'MTPLX'
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 1.0.0 (1.0.0)"
          exit 0
        fi
        echo ok
        MTPLX
              chmod +x "$(dirname "$0")/mtplx"
              ;;
          esac
          exit 0
        fi
        exit 0
        PYTHON
          chmod +x "$venv/bin/python"
          exit 0
        fi
        exit 1
        """.data(using: .utf8)!.write(to: fakePython)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakePython.path)

        let statuses = StatusCapture()
        let executable = try MTPLXRuntimeBootstrapper(environment: [
            "HOME": home.path,
            "PATH": "\(fakeBin.path):/usr/bin:/bin",
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            "MTPLX_APP_REQUIRED_RUNTIME_VERSION": "1.0.0",
            "MTPLX_BUNDLED_RUNTIME_WHEEL": wheel.path,
            "MTPLX_APP_PYTHON_PATH": fakePython.path,
            "MTPLX_FAKE_LOG": log.path,
        ]).installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot(), ["Checking MTPLX runtime", "Installing MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("/Library/Application Support/MTPLX/runtime-venv/bin/mtplx"))
        XCTAssertEqual(MTPLXRuntimeUpdateService.runtimeVersion(executableURL: executable), "1.0.0")
        let installLog = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(installLog.contains("-m venv"), installLog)
        XCTAssertTrue(installLog.contains("mtplx-1.0.0-py3-none-any.whl[server]"), installLog)
    }

    // Issue #139: after an app update, the runtime venv's bin/python3
    // symlink chain can dangle (it pointed into the replaced bundle),
    // and a plain `python -m venv` over the corpse exits 1 with
    // "[Errno 2] No such file or directory: …/bin/python3". The venv
    // lives in Application Support, so DMG reinstalls never fix it -
    // the bootstrapper must rebuild with --clear itself.
    private func makeVenvFakePython(
        home: URL,
        log: URL,
        failPlainVenv: Bool = false
    ) throws -> URL {
        try FileManager.default.createDirectory(
            at: home, withIntermediateDirectories: true
        )
        let fakePython = home.appendingPathComponent("fake-python")
        let plainVenvExit = failPlainVenv ? 1 : 0
        try """
        #!/bin/sh
        echo "$*" >> "\(log.path)"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
          if [ "$3" = "--clear" ]; then
            exit 0
          fi
          exit \(plainVenvExit)
        fi
        exit 0
        """.data(using: .utf8)!.write(to: fakePython)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: fakePython.path
        )
        return fakePython
    }

    func testRuntimeBootstrapperRebuildsBrokenVenvWithClear() throws {
        let home = temporaryDirectory()
        let log = home.appendingPathComponent("venv.log")
        let fakePython = try makeVenvFakePython(home: home, log: log)
        let runtimeDir = home.appendingPathComponent("runtime-venv")
        let bin = runtimeDir.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        // Dangling symlink: the interpreter the venv was built from is gone.
        try FileManager.default.createSymbolicLink(
            at: bin.appendingPathComponent("python3"),
            withDestinationURL: home.appendingPathComponent("gone/python3.14")
        )

        let bootstrapper = MTPLXRuntimeBootstrapper(environment: ["HOME": home.path])
        try bootstrapper.createRuntimeVenv(python: fakePython, runtimeDir: runtimeDir)

        let calls = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(calls.contains("-m venv --clear \(runtimeDir.path)"), calls)
    }

    func testRuntimeBootstrapperRetriesVenvCreationWithClearOnFailure() throws {
        let home = temporaryDirectory()
        let log = home.appendingPathComponent("venv.log")
        let fakePython = try makeVenvFakePython(home: home, log: log, failPlainVenv: true)
        let runtimeDir = home.appendingPathComponent("runtime-venv")

        let bootstrapper = MTPLXRuntimeBootstrapper(environment: ["HOME": home.path])
        try bootstrapper.createRuntimeVenv(python: fakePython, runtimeDir: runtimeDir)

        let calls = try String(contentsOf: log, encoding: .utf8)
            .split(separator: "\n").map(String.init)
        XCTAssertEqual(calls, [
            "-m venv \(runtimeDir.path)",
            "-m venv --clear \(runtimeDir.path)",
        ])
    }

    func testRuntimeBootstrapperKeepsPlainVenvPathWhenHealthy() throws {
        let home = temporaryDirectory()
        let log = home.appendingPathComponent("venv.log")
        let fakePython = try makeVenvFakePython(home: home, log: log)
        let runtimeDir = home.appendingPathComponent("runtime-venv")
        let bin = runtimeDir.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let venvPython = bin.appendingPathComponent("python")
        try "#!/bin/sh\nexit 0\n".data(using: .utf8)!.write(to: venvPython)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: venvPython.path
        )

        let bootstrapper = MTPLXRuntimeBootstrapper(environment: ["HOME": home.path])
        try bootstrapper.createRuntimeVenv(python: fakePython, runtimeDir: runtimeDir)

        let calls = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(calls.contains("-m venv \(runtimeDir.path)"), calls)
        XCTAssertFalse(calls.contains("--clear"), calls)
    }

    func testCommandBuilderPrefersInstalledRuntimeOverSourceWrapper() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": temporaryDirectory().path,
            "MTPLX_APP_ALLOW_SOURCE_WRAPPER": "0",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                model: "/models/qwen",
                profile: "sustained"
            )
        )

        XCTAssertEqual(command.executableURL.path, fake.path)
    }

    /// 25 Dec: the engine in the real app printed "Kernels are built one by
    /// one on this start: No such file or directory: 'sysctl'" three times.
    /// Its search path is the one the serve command carries, which the app
    /// builds from its own list.
    func testTheEngineFindsTheSystemToolsOfEveryMac() throws {
        let fake = try makeExecutable(named: "mtplx")
        let home = temporaryDirectory().path
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": home,
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(model: "/models/qwen", profile: "sustained")
        )
        // What the supervisor hands the engine, opened from the Dock.
        let engine = MTPLXCommandBuilder.appSubprocessEnvironment(
            environment: command.childEnvironment(inheriting: [
                "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                "HOME": home,
            ])
        )
        let searchPath = try XCTUnwrap(engine["PATH"]).split(separator: ":").map(String.init)
        for folder in ["/usr/bin", "/bin", "/usr/sbin", "/sbin"] {
            XCTAssertTrue(searchPath.contains(folder), "\(folder) is missing from \(searchPath)")
        }
    }

    func testAppSubprocessEnvironmentStripsDeveloperPythonAndMLXOverrides() throws {
        let fake = try makeExecutable(named: "mtplx")

        let env = MTPLXCommandBuilder.appSubprocessEnvironment(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": "/Users/example",
            "PYTHONPATH": "/dev/mlx/python",
            "PYTHONHOME": "/dev/python",
            "VIRTUAL_ENV": "/dev/venv",
            "DYLD_LIBRARY_PATH": "/dev/lib",
            "PYTHONPYCACHEPREFIX": "/Applications/MTPLX.app/Contents/Resources/PythonRuntime/cache",
            "MTPLX_FAST_MLX_SOURCE_PATH_ACTIVE": "/dev/mlx/python",
            "MTPLX_APP_SOURCE_WRAPPER_PATH": "/dev/repo/bin/mtplx",
            "MTPLX_SESSION_BANK_MAX_ENTRIES": "16",
        ])

        XCTAssertNil(env["PYTHONPATH"])
        XCTAssertNil(env["PYTHONHOME"])
        XCTAssertNil(env["VIRTUAL_ENV"])
        XCTAssertNil(env["DYLD_LIBRARY_PATH"])
        XCTAssertNil(env["MTPLX_FAST_MLX_SOURCE_PATH_ACTIVE"])
        XCTAssertNil(env["MTPLX_APP_SOURCE_WRAPPER_PATH"])
        XCTAssertEqual(env["MTPLX_DISABLE_FAST_MLX_AUTODISCOVERY"], "1")
        XCTAssertEqual(
            env["PYTHONPYCACHEPREFIX"],
            "/Users/example/Library/Caches/MTPLX/PythonBytecode"
        )
        XCTAssertEqual(env["MTPLX_SESSION_BANK_MAX_ENTRIES"], "16")
        XCTAssertTrue(env["PATH"]?.contains(fake.deletingLastPathComponent().path) ?? false)
    }

    func testPythonBytecodeSafeEnvironmentPreservesCallerVariables() {
        let env = MTPLXCommandBuilder.pythonBytecodeSafeEnvironment(environment: [
            "HOME": "/Users/example",
            "PYTHONPATH": "/forge/python",
            "HF_TOKEN": "fixture-token",
            "PYTHONPYCACHEPREFIX": "/Applications/MTPLX.app/Contents/Resources/cache",
        ])

        XCTAssertEqual(env["PYTHONPATH"], "/forge/python")
        XCTAssertEqual(env["HF_TOKEN"], "fixture-token")
        XCTAssertEqual(
            env["PYTHONPYCACHEPREFIX"],
            "/Users/example/Library/Caches/MTPLX/PythonBytecode"
        )
    }

    func testHardwareInspectorRoutesPythonBytecodeOutsideSignedBundle() async throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let cacheLog = root.appendingPathComponent("pycache-prefix.log")
        let script = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            printf '%s' "$PYTHONPYCACHEPREFIX" > "$MTPLX_FAKE_LOG"
            printf '%s\n' '{"chip":"Apple M5 Max","apple_silicon_generation":"m5","model_identifier":"Mac16,1","unified_memory_bytes":137438953472,"gpu_cores":40,"cpu_cores":18}'
            """
        )
        let inspector = HardwareInspector(processEnvironment: [
            "HOME": root.path,
            "PATH": script.deletingLastPathComponent().path,
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            "MTPLX_FAKE_LOG": cacheLog.path,
        ])

        let hardware = await inspector.detect()

        XCTAssertEqual(hardware.chipName, "Apple M5 Max")
        XCTAssertEqual(
            try String(contentsOf: cacheLog, encoding: .utf8),
            root.appendingPathComponent("Library/Caches/MTPLX/PythonBytecode").path
        )
    }

    // MARK: - Launch-critical config sanitization (degraded-on-start class)

    private func decodeConfiguration(json: String) throws -> MTPLXAppConfiguration {
        try JSONDecoder().decode(MTPLXAppConfiguration.self, from: Data(json.utf8))
    }

    func testPersistedLegacyProfileStringsDecodeLaunchable() throws {
        // "auto" is a first-class persisted value since the 2026-07-03
        // turbo release (resolved per-model before argv).
        let auto = try decodeConfiguration(json: #"{"profile": "auto"}"#)
        XCTAssertEqual(auto.profile, "auto")

        // Junk normalizes straight to auto - never to a concrete profile
        // the user did not pick. The launch then omits --profile and the
        // engine resolves the per-model default.
        let unknown = try decodeConfiguration(
            json: #"{"profile": "banana", "generation_mode": "auto"}"#
        )
        XCTAssertEqual(unknown.profile, "auto")
        XCTAssertEqual(unknown.generationMode, "mtp")

        // Junk after the legacy migration must also land on auto, not on
        // a silent sustained (the pre-F20 behavior).
        let unknownMigrated = try decodeConfiguration(
            json: #"{"profile": "banana", "profile_legacy_default_migrated": true}"#
        )
        XCTAssertEqual(unknownMigrated.profile, "auto")

        // A post-migration explicit sustained is preserved verbatim.
        let chosen = try decodeConfiguration(
            json: #"{"profile": "sustained", "profile_legacy_default_migrated": true}"#
        )
        XCTAssertEqual(chosen.profile, "sustained")
    }

    func testPersistedSustainedMaxMigratesToSustainedPlusMaxFans() throws {
        let config = try decodeConfiguration(json: #"{"profile": "sustained-max"}"#)

        // sustained-max meant "fastest + pinned fans"; the profile half
        // now lands on auto (recommended per model - turbo for the
        // 27Bs), and the fan intent survives as before.
        XCTAssertEqual(config.profile, "auto")
        XCTAssertEqual(config.fanMode, MTPLXFanMode.max.rawValue)
        XCTAssertTrue(config.pinFansAtMaxOnStart)
    }

    func testServeCommandNeverEmitsUnlaunchableProfileOrMode() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": temporaryDirectory().path,
        ])
        var configuration = MTPLXAppConfiguration(
            model: "/models/qwen",
            profile: "sustained"
        )
        // In-memory state as an older build could hold it, before any
        // decode-time sanitization has a chance to run.
        configuration.profile = "auto"
        configuration.generationMode = "auto"

        let command = try builder.buildServeCommand(configuration: configuration)

        let arguments = command.arguments
        // "auto" (and anything not engine-launchable) emits NO --profile:
        // the engine owns default-profile resolution. The old behavior -
        // coercing to an explicit "--profile sustained" - blocked the
        // engine's per-artifact turbo promotion (F20).
        XCTAssertFalse(arguments.contains("--profile"), arguments.joined(separator: " "))
        XCTAssertFalse(arguments.contains("sustained"), arguments.joined(separator: " "))
        XCTAssertFalse(
            arguments.contains("--generation-mode"),
            arguments.joined(separator: " ")
        )
    }

    // MARK: - HF download mirror (issue #96)

    func testHFMirrorEnvironmentSetsEndpointAndWithholdsTokens() throws {
        let env = try XCTUnwrap(
            MTPLXAppConfiguration.hfMirrorEnvironment("https://hf-mirror.com")
        )

        XCTAssertEqual(env["HF_ENDPOINT"], "https://hf-mirror.com")
        XCTAssertEqual(env["HF_TOKEN"], "")
        XCTAssertEqual(env["HUGGING_FACE_HUB_TOKEN"], "")
    }

    func testHFMirrorEnvironmentRejectsInvalidAndOfficialEndpoints() {
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment(nil))
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment(""))
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment("   "))
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment("not a url"))
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment("ftp://hf-mirror.com"))
        // The official host is not a mirror; tokens must keep working.
        XCTAssertNil(MTPLXAppConfiguration.hfMirrorEnvironment("https://huggingface.co"))
    }

    func testServeCommandCarriesMirrorEnvironmentWhenConfigured() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": temporaryDirectory().path,
        ])
        var configuration = MTPLXAppConfiguration(
            model: "/models/qwen",
            profile: "sustained"
        )
        configuration.hfEndpoint = "https://hf-mirror.com"

        let command = try builder.buildServeCommand(configuration: configuration)

        XCTAssertEqual(command.environment["HF_ENDPOINT"], "https://hf-mirror.com")
        XCTAssertEqual(command.environment["HF_TOKEN"], "")

        configuration.hfEndpoint = nil
        let plain = try builder.buildServeCommand(configuration: configuration)
        XCTAssertNil(plain.environment["HF_ENDPOINT"])
        XCTAssertNil(plain.environment["HF_TOKEN"])
    }

    func testOnboardingDownloadFailureCopySuggestsMirrorOnlyForNetworkFailures() {
        let blocked = OnboardingOrchestrator.downloadFailureMessage(
            stderrTail: "ConnectionError: HTTPSConnectionPool(host='huggingface.co', port=443): Max retries exceeded",
            mirrorActive: false
        )
        XCTAssertTrue(blocked.contains("download mirror"), blocked)

        let alreadyMirrored = OnboardingOrchestrator.downloadFailureMessage(
            stderrTail: "ConnectionError: Max retries exceeded",
            mirrorActive: true
        )
        XCTAssertFalse(alreadyMirrored.contains("download mirror"), alreadyMirrored)

        let disk = OnboardingOrchestrator.downloadFailureMessage(
            stderrTail: "OSError: No space left on device",
            mirrorActive: false
        )
        XCTAssertFalse(disk.contains("download mirror"), disk)
    }

    func testFailureIndicatesPortConflictMatchesBothDetectionLayers() {
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesPortConflict(
                DaemonSupervisorError.portOccupied(pid: 123, launchID: "abc")
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesPortConflict(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: error: port 8000 is already in use"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesPortConflict(
                DaemonSupervisorError.launchFailed("[Errno 48] Address already in use")
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesPortConflict(
                DaemonSupervisorError.launchFailed("ImportError: missing module")
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesPortConflict(
                DaemonSupervisorError.healthTimeout
            )
        )
    }

    func testAppSubprocessEnvironmentStripsInheritedPipOverrides() throws {
        let fake = try makeExecutable(named: "mtplx")

        let env = MTPLXCommandBuilder.appSubprocessEnvironment(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": "/Users/example",
            "PIP_USER": "1",
            "PIP_INDEX_URL": "https://mirror.example/simple",
            "PIP_CONFIG_FILE": "/Users/example/.config/pip/pip.conf",
        ])

        XCTAssertNil(env["PIP_USER"])
        XCTAssertNil(env["PIP_INDEX_URL"])
        XCTAssertNil(env["PIP_CONFIG_FILE"])
    }

    /// The Mac Mini first-run failure: a user-level pip.conf with
    /// `user = true` makes every venv install abort with "Can not
    /// perform a '--user' install." The bootstrapper env must keep
    /// pip away from user configuration entirely.
    func testBootstrapperHermeticEnvironmentNeutralizesPipUserInstalls() {
        let env = MTPLXRuntimeBootstrapper.hermeticSubprocessEnvironment(from: [
            "PATH": "/usr/bin",
            "HOME": "/Users/example",
            "PIP_USER": "1",
        ])

        XCTAssertEqual(env["PIP_CONFIG_FILE"], "/dev/null")
        XCTAssertEqual(env["PIP_USER"], "0")
        XCTAssertEqual(env["PYTHONNOUSERSITE"], "1")
        XCTAssertEqual(env["PIP_DISABLE_PIP_VERSION_CHECK"], "1")
    }

    func testAutoTunerPrefersInstalledRuntimeOverSourceWrapper() throws {
        let fake = try makeExecutable(named: "mtplx")
        let resolved = try AutoTuner.resolveMtplxExecutable(
            env: [
                "PATH": fake.deletingLastPathComponent().path,
                "HOME": temporaryDirectory().path,
                "MTPLX_APP_ALLOW_SOURCE_WRAPPER": "0",
            ]
        )

        XCTAssertEqual(resolved.path, fake.path)
    }

    func testCommandBuilderSkipsSourceWrapperSymlinkByDefault() throws {
        let fake = try makeExecutable(named: "mtplx")
        let sourceWrapper = try XCTUnwrap(sourceTreeWrapper())
        let symlinkDirectory = temporaryDirectory()
        try FileManager.default.createDirectory(at: symlinkDirectory, withIntermediateDirectories: true)
        let symlink = symlinkDirectory.appendingPathComponent("mtplx")
        try FileManager.default.createSymbolicLink(at: symlink, withDestinationURL: sourceWrapper)
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": "\(symlinkDirectory.path):\(fake.deletingLastPathComponent().path)",
            "HOME": temporaryDirectory().path,
            "MTPLX_APP_ALLOW_SOURCE_WRAPPER": "0",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                model: "/models/qwen",
                profile: "sustained"
            )
        )

        XCTAssertEqual(command.executableURL.path, fake.path)
    }

    func testCommandBuilderSkipsExplicitSourceWrapperByDefault() throws {
        let fake = try makeExecutable(named: "mtplx")
        let sourceWrapper = try XCTUnwrap(sourceTreeWrapper())
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": temporaryDirectory().path,
            "MTPLX_APP_ALLOW_SOURCE_WRAPPER": "0",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: sourceWrapper.path,
                model: "/models/qwen",
                profile: "sustained"
            )
        )

        XCTAssertEqual(command.executableURL.path, fake.path)
    }

    func testCommandBuilderEmitsServeArgsWithoutBrowserFlags() throws {
        let fake = try makeExecutable(named: "mtplx")
        let home = temporaryDirectory()
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "HOME": home.path,
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                host: "127.0.0.1",
                port: 8123,
                modelControlsMode: "advanced",
                apiKey: "secret",
                enableThermalPolling: true
            )
        )

        XCTAssertEqual(command.executableURL.path, fake.path)
        XCTAssertEqual(
            command.arguments,
            [
                "serve",
                "--host", "127.0.0.1",
                "--port", "8123",
                "--model", "/models/qwen",
                "--profile", "sustained",
                "--scheduler-mode", "serial",
                "--batching-preset", "latency",
                "--ssd-session-cache", "on",
                "--ssd-session-cache-max-size", "auto",
                "--ssd-session-cache-min-prefix-tokens", "512",
                // Advanced mode states the KV cache width, Off included.
                "--kv-quant", "off",
                "--api-key-file",
                home.appendingPathComponent("Library/Application Support/MTPLX/daemon-api-key").path,
                "--enable-thermal-poll",
                "--fan-mode", "smart",
                "--unsafe-force-unverified",
                "--yes",
                "--reasoning", "auto",
                "--no-stats-footer",
            ]
        )
        XCTAssertFalse(command.arguments.contains("--open-browser"))
        XCTAssertFalse(command.arguments.contains("--open-dashboard"))
    }

    func testCommandBuilderEmitsRestartRequiredRuntimeSettings() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                generationMode: "ar",
                loadMTP: false,
                contextWindow: 8192
            )
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--generation-mode", "ar"]))
        XCTAssertTrue(command.arguments.contains("--no-load-mtp"))
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--context-window", "8192"]))
    }

    func testCommandBuilderUsesMeasuredQwen35BOptimizedSpeedDefaults() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe",
                profile: "sustained"
            )
        )

        XCTAssertFalse(command.arguments.containsInOrder(["--depth", "1"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--verify-strategy", "target_prefix"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "20"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen27BOptimizedSpeed() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
                profile: "auto"
            )
        )

        // Auto emits no --profile: the engine owns the per-model default
        // and promotes this flagship to turbo itself (it sits in
        // _TURBO_DEFAULT_PUBLIC_MODEL_IDS; chat lane 44.7 -> 58-60 tok/s,
        // 2026-07-02). An app-side "--profile" here would read as an
        // explicit user pick and block that promotion.
        XCTAssertFalse(command.arguments.contains("--profile"))
        // Qwen3.6 thinking-mode spec sampler (0.6/0.95/20), same as the
        // 35B and Step presets - the 27B fell through to 1.0 until the
        // launch family existed (founder-confirmed 2026-07-02).
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen27BSpeedFP16Sibling() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed-FP16",
                profile: "auto"
            )
        )

        // No --profile on auto: the engine's turbo-default set carries the
        // FP16 sibling (promoted 2026-07-07 after its first e2e
        // measurement: 1.98-2.08x over true AR under turbo vs 1.34x on
        // sustained) and resolves it per-artifact even for renamed dirs.
        XCTAssertFalse(command.arguments.contains("--profile"))
        // It still gets the Qwen3.6 thinking-mode sampler preset.
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen27BOptimizedQuality() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality",
                profile: "auto"
            )
        )

        // No --profile on auto: 8-bit Quality is in the engine's
        // turbo-default set (q8 verify_kernels ULP-exact, +22-40% on the
        // chat lane, 2026-07-03) - the engine applies it without an
        // app-side pin.
        XCTAssertFalse(command.arguments.contains("--profile"))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen38Family() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            "/Users/example/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality",
            // FP16 precision siblings (M1/M2 routing targets) share the family.
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16",
            "/Users/example/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed-FP16",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16",
        ] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    profile: "auto"
                )
            )
            // Qwen3.8 27B launches with no --profile: the whole family
            // (all six artifacts, FP16 siblings included) sits in the
            // engine's turbo-default set, and the engine resolves it
            // per-artifact. The app still pins the model card's official
            // thinking sampler - 1.0/0.95/20, NOT the 3.6-era 0.6 coding
            // triple. The draft sampler is left to the artifact's
            // `recommended_draft_sampler` stamp (the CLI's zero-flag
            // path), so app and CLI serve the same draft sampler per artifact.
            XCTAssertFalse(command.arguments.contains("--profile"), model)
            XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]), model)
            XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]), model)
            XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]), model)
            XCTAssertFalse(command.arguments.contains("--draft-temperature"), model)
            XCTAssertFalse(command.arguments.contains("--draft-top-p"), model)
            XCTAssertFalse(command.arguments.contains("--draft-top-k"), model)
            // reasoning_effort / preserve_thinking stay unpinned: the
            // server's qwen3_8 family policy owns them (measured coding
            // default medium, preserve).
            XCTAssertFalse(command.arguments.contains("--reasoning-effort"), model)
        }
    }

    func testQwen38FamilyDetectionAndTuneSupport() {
        for ref in [
            "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed",
            "/Users/example/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
            "mtplx-qwen38-27b-bare-speed",
            "Qwen/Qwen3.8-27B",
        ] {
            XCTAssertEqual(MTPLXModelOption.modelFamily(for: ref), "qwen3_8", ref)
        }
        XCTAssertTrue(MTPLXModelOption.supportsTune(family: "qwen3_8"))
        XCTAssertTrue(MTPLXModelOption.supportsOnboardingTune(family: "qwen3_8"))
        XCTAssertEqual(TuneCandidate.candidates(forFamily: "qwen3_8"), [.ar, .d1, .d2, .d3])
        // The 3.6 flagship must NOT be swallowed by the 3.8 branch.
        XCTAssertEqual(
            MTPLXModelOption.modelFamily(for: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2"),
            "qwen3_6"
        )
        XCTAssertNotEqual(
            MTPLXModelOption.modelFamily(for: "Qwen/Qwen3-8B"),
            "qwen3_8",
            "the 8B parameter count must not masquerade as the Qwen 3.8 version"
        )
        XCTAssertEqual(
            MTPLXCommandBuilder.recommendedProfile(
                for: "/Users/example/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed"
            ),
            "turbo"
        )
    }

    func testQwen38ExplicitXHighReasoningEffortReachesServeCommand() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed",
                profile: "auto",
                reasoningEffort: "xhigh"
            )
        )
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-effort", "xhigh"]))
    }

    func testBonsaiLaunchLeavesProfileAndSamplerToTheEngine() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
            "/Users/example/.mtplx/models/Bonsai-3.8-27B-MTPLX-Optimized-Speed",
            "mtplx-bonsai-2-27b-optimized-speed",
        ] {
            let command = try builder.buildServeCommand(configuration: MTPLXAppConfiguration(
                executablePath: fake.path, model: model, profile: "auto"
            ))
            XCTAssertFalse(command.arguments.contains("--profile"), model)
            XCTAssertFalse(command.arguments.contains("--temperature"), model)
        }
    }

    func testCommandBuilderFlashNextPinsQwen3ParserAndXHighEffort() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
            "/Users/example/.mtplx/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
        ] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    profile: "auto"
                )
            )
            // Flash-Next launches on the qwen4_exp family codec: qwen3
            // think tags with the xhigh family default, NOT the dense-27B
            // contract its "Qwen3.8-Flash-Next" name also matches. Profile
            // and sampler stay unpinned - the engine's qwen4_exp contract
            // owns them, so app and CLI launch identically.
            XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "qwen3"]), model)
            XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-effort", "xhigh"]), model)
            XCTAssertFalse(command.arguments.contains("--profile"), model)
            XCTAssertFalse(command.arguments.contains("--temperature"), model)
        }

        // The other collision direction: the dense 27B keeps its own
        // contract - reasoning parser/effort stay server-owned (family
        // default medium), never the Flash-Next xhigh pin.
        let qwen38 = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed",
                profile: "auto"
            )
        )
        XCTAssertFalse(qwen38.arguments.contains("--reasoning-parser"))
        XCTAssertFalse(qwen38.arguments.contains("--reasoning-effort"))
    }

    func testCommandBuilderFlashNextClearsCodingTargetSamplerPins() throws {
        // The openCode/hermes target presets pre-fill the 3.6-era coding
        // sampler (0.6). Flash-Next must clear those slots so the daemon's
        // zero-flag boot injects the pack stamp (1.0/0.95/20) - an inherited
        // --temperature 0.6 is an explicit flag to `mtplx serve` and served
        // OpenCode Flash-Next at 0.6 against the family's 1.0 with the
        // draft at 1.0 (request-log receipt 2026-08-28).
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for target in [LaunchTarget.openCode, .hermes, .pi] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: "/Users/example/.mtplx/models/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                    profile: "auto"
                ),
                target: target,
                launchID: "flash-next-\(target.rawValue)"
            )
            XCTAssertFalse(command.arguments.contains("--temperature"), target.rawValue)
            XCTAssertFalse(command.arguments.contains("--top-p"), target.rawValue)
            XCTAssertFalse(command.arguments.contains("--top-k"), target.rawValue)
            XCTAssertFalse(command.arguments.contains("--draft-temperature"), target.rawValue)
            XCTAssertFalse(command.arguments.contains("--draft-top-p"), target.rawValue)
            XCTAssertFalse(command.arguments.contains("--draft-top-k"), target.rawValue)
            XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-effort", "xhigh"]), target.rawValue)
        }

        // Other families keep the measured target-preset pin (the 3.6-era
        // lane relies on it): the clear is family-scoped, not target-wide.
        let generic = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .openCode,
            launchID: "generic-opencode"
        )
        XCTAssertTrue(generic.arguments.containsInOrder(["--temperature", "0.6"]))
    }

    func testOnboardingTuneUsesTurboForQwen27BOptimizedModels() {
        for model in [
            "/Users/example/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
            "/Users/example/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality",
        ] {
            XCTAssertEqual(
                MTPLXCommandBuilder.recommendedProfile(for: model),
                "turbo",
                model
            )
        }
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen27BQualityFP16Sibling() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality-FP16",
                profile: "auto"
            )
        )

        // No --profile on auto: the Quality-FP16 sibling (M1/M2 quality
        // pick, built 2026-07-07; 2.5x over true AR under turbo on its
        // own artifact) is in the engine's turbo-default set.
        XCTAssertFalse(command.arguments.contains("--profile"))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForQwen359BOptimizedSpeed() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            "/Users/tester/.mtplx/models/Youssofal--Qwen3.5-9B-MTPLX-Optimized-Speed",
            "/Users/tester/.mtplx/models/Youssofal--Qwen3.5-9B-MTPLX-Optimized-Speed-FP16",
        ] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    profile: "auto"
                )
            )
            // No --profile on auto: both 9B artifacts are in the engine's
            // turbo-default set (earned 2026-07-07 with the 6-bit hexpack
            // split-K kernels: live ABBA MTP D3 110/102 tok/s under turbo
            // vs 90/69 sustained).
            XCTAssertFalse(command.arguments.contains("--profile"), model)
            XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]), model)
        }
    }

    func testCommandBuilderAutoProfileEmitsNoFlagForUnrecognizedModelDirs() throws {
        // F20 regression: models the path-substring family table cannot
        // classify - the legacy gdn8 hybrid and renamed/symlinked dirs of
        // flagships - used to launch with an explicit "--profile
        // sustained", which the engine had to obey. With no flag the
        // engine resolves identity from the artifact (#268) and applies
        // its own per-model default.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            // Legacy 27B Optimized (gdn8 hybrid) - no -Speed/-Quality
            // suffix, so ModelLaunchFamily.detect has no case for it even
            // though the engine's turbo set carries it.
            "Youssofal/Qwen3.6-27B-MTPLX-Optimized",
            // A renamed local dir of a flagship artifact.
            "/Users/tester/models/my-favorite-model",
        ] {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    profile: "auto"
                )
            )
            XCTAssertFalse(command.arguments.contains("--profile"), model)
            XCTAssertFalse(command.arguments.contains("sustained"), model)
        }
    }

    func testCommandBuilderHonorsExplicitProfileOverPreset() throws {
        // The Settings picker must never lie: an explicit user choice
        // beats the per-model preset (2026-07-03 turbo release).
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
                profile: "sustained",
                modelControlsMode: "advanced",
                profileLegacyDefaultMigrated: true
            )
        )
        XCTAssertTrue(command.arguments.containsInOrder(["--profile", "sustained"]))
    }

    func testSanitizeMigratesLegacyProfileToAutoOnce() throws {
        var legacy = MTPLXAppConfiguration()
        legacy.profile = "sustained"
        legacy.profileLegacyDefaultMigrated = false
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.profile, "auto")
        XCTAssertTrue(legacy.profileLegacyDefaultMigrated)

        // A deliberate post-migration Sustained pick sticks.
        legacy.profile = "sustained"
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.profile, "sustained")

        // "auto" itself survives sanitize (persistable, not launchable).
        var auto = MTPLXAppConfiguration()
        auto.sanitizeLaunchCriticalFields()
        XCTAssertEqual(auto.profile, "auto")
    }

    func testSanitizeMigratesStreamCadenceOnce() throws {
        var legacy = MTPLXAppConfiguration()
        legacy.streamSnapshotIntervalMs = 250
        legacy.streamCadenceMigrated = false
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.streamSnapshotIntervalMs, 100)
        XCTAssertTrue(legacy.streamCadenceMigrated)

        // A deliberate post-migration 250 sticks.
        legacy.streamSnapshotIntervalMs = 250
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.streamSnapshotIntervalMs, 250)

        // A pre-migration non-default cadence is a choice and survives.
        var chosen = MTPLXAppConfiguration()
        chosen.streamSnapshotIntervalMs = 500
        chosen.streamCadenceMigrated = false
        chosen.sanitizeLaunchCriticalFields()
        XCTAssertEqual(chosen.streamSnapshotIntervalMs, 500)
    }

    func testSanitizeMigratesLegacyDefaultSamplerTripleOnce() throws {
        // The exact legacy triple (1.0/0.95/20) is the fingerprint of the
        // persisted override that clobbered the engine's 0.6 default. It
        // yields to preset authority exactly ONCE per config.
        var legacy = MTPLXAppConfiguration()
        legacy.temperature = 1.0
        legacy.topP = 0.95
        legacy.topK = 20
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertNil(legacy.temperature)
        XCTAssertNil(legacy.topP)
        XCTAssertNil(legacy.topK)
        XCTAssertTrue(legacy.samplerLegacyTripleMigrated)

        // After migration the user can deliberately choose exactly 1.0
        // (founder requirement 2026-07-02): it must stick.
        legacy.temperature = 1.0
        legacy.topP = 0.95
        legacy.topK = 20
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.temperature, 1.0)
        XCTAssertEqual(legacy.topP, 0.95)
        XCTAssertEqual(legacy.topK, 20)

        // Any other combination is a deliberate choice and survives even
        // the first pass (and still flips the one-shot flag).
        var chosen = MTPLXAppConfiguration()
        chosen.temperature = 0.8
        chosen.topP = 0.95
        chosen.topK = 20
        chosen.sanitizeLaunchCriticalFields()
        XCTAssertEqual(chosen.temperature, 0.8)
        XCTAssertTrue(chosen.samplerLegacyTripleMigrated)

        var partial = MTPLXAppConfiguration()
        partial.temperature = 1.0
        partial.topP = 0.9
        partial.topK = 20
        partial.sanitizeLaunchCriticalFields()
        XCTAssertEqual(partial.temperature, 1.0)
        XCTAssertEqual(partial.topP, 0.9)
    }

    func testSanitizeMigratesPrefillChunkFallbackOnce() throws {
        // A saved 2048 is the fingerprint of the inference panel's fallback,
        // which older builds wrote on any live-settings push. It yields back
        // to the engine's own chunk exactly ONCE per config.
        var legacy = MTPLXAppConfiguration()
        legacy.prefillChunkTokens = 2048
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertNil(legacy.prefillChunkTokens)
        XCTAssertTrue(legacy.prefillChunkFallbackMigrated)

        // A 2048 chosen after the migration sticks.
        legacy.prefillChunkTokens = 2048
        legacy.sanitizeLaunchCriticalFields()
        XCTAssertEqual(legacy.prefillChunkTokens, 2048)

        // Any other saved value was a deliberate choice and survives the
        // first pass (which still consumes the one-shot flag).
        var chosen = MTPLXAppConfiguration()
        chosen.prefillChunkTokens = 8192
        chosen.sanitizeLaunchCriticalFields()
        XCTAssertEqual(chosen.prefillChunkTokens, 8192)
        XCTAssertTrue(chosen.prefillChunkFallbackMigrated)
    }

    func testLegacySavedPrefillFallbackNoLongerPinsTheLaunchChunk() throws {
        // The founder's settings.json shape: 2048 saved by an older build and
        // no migration flag. After decode the launch carries no chunk flag, so
        // the engine keeps the family's memory-gated width.
        let json = Data(#"{"model": "/models/qwen", "prefill_chunk_tokens": 2048}"#.utf8)
        let loaded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: json)
        XCTAssertNil(loaded.prefillChunkTokens)
        let fake = try makeExecutable(named: "mtplx")
        var configuration = loaded
        configuration.executablePath = fake.path
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(configuration: configuration)
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
    }

    func testCommandBuilderEmitsLaunchOwnershipAndStrictFanArgs() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                fanMode: "max"
            ),
            launchID: "launch-123"
        )

        XCTAssertFalse(command.arguments.contains("--max"))
        XCTAssertTrue(command.arguments.containsInOrder(["--fan-mode", "max"]))
        XCTAssertFalse(command.arguments.contains("--require-max-fans"))
        XCTAssertTrue(command.arguments.containsInOrder(["--app-launch-id", "launch-123"]))
        XCTAssertEqual(command.environment["MTPLX_APP_LAUNCH_ID"], "launch-123")
        XCTAssertEqual(
            Int(command.environment["MTPLX_APP_PARENT_PID"] ?? ""),
            Int(ProcessInfo.processInfo.processIdentifier)
        )
    }

    func testAppConfigurationDefaultsToSmartFanMode() throws {
        let configuration = MTPLXAppConfiguration()

        XCTAssertEqual(configuration.fanMode, "smart")
        XCTAssertFalse(configuration.pinFansAtMaxOnStart)
    }

    func testAppConfigurationAdaptiveDepthDefaultsToTargetPresetAndRoundTrips() throws {
        // Unset keeps each launch target's shipped policy, so a settings
        // file without the key changes nothing; a choice round-trips.
        XCTAssertNil(MTPLXAppConfiguration().adaptiveDepth)
        let legacy = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: Data("{}".utf8))
        XCTAssertNil(legacy.adaptiveDepth)
        let unsetRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(MTPLXAppConfiguration()))
                as? [String: Any]
        )
        XCTAssertNil(unsetRoot["adaptive_depth"])
        for choice in [true, false] {
            var configuration = MTPLXAppConfiguration()
            configuration.adaptiveDepth = choice
            let decoded = try JSONDecoder().decode(
                MTPLXAppConfiguration.self, from: JSONEncoder().encode(configuration))
            XCTAssertEqual(decoded.adaptiveDepth, choice)
        }
    }

    func testCommandBuilderPassesExplicitNoneWhenAdaptiveDepthIsOff() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path, model: "/models/qwen", profile: "sustained")
        // The switch is an Advanced override; setting it puts the page in Advanced mode.
        configuration.setAdaptiveDepthOverride(false)
        let command = try builder.buildServeCommand(
            configuration: configuration, target: .hermes, launchID: "hermes-launch")
        // The daemon's default is no policy; off is still explicit so a
        // launch preset cannot re-enable it.
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-policy", "none"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-min-depth"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-base-depth"))
    }

    func testCommandBuilderPassesExpectedValueWhenAdaptiveDepthIsOn() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path, model: "/models/qwen", profile: "sustained")
        configuration.setAdaptiveDepthOverride(true)
        let command = try builder.buildServeCommand(
            configuration: configuration, target: .hermes, launchID: "hermes-launch")
        // The daemon starts with no policy, so "on" has to name it at
        // launch for the switch to survive a relaunch. The Hermes preset
        // names the policy itself and carries its tuned parameters.
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--adaptive-policy", "none"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-min-depth", "1"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-ev-base-depth", "2"]))

        // Chat has no preset policy: "on" still names it, and states the
        // same tuning values Hermes does, as `mtplx start` passes them with
        // the policy. One switch, one argv shape on every target.
        let chat = try builder.buildServeCommand(
            configuration: configuration, target: .chat, launchID: "chat-launch")
        XCTAssertTrue(chat.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        for flag in [
            "--adaptive-min-depth", "--adaptive-ev-base-depth",
            "--adaptive-ev-warmup-full-depth-cycles", "--adaptive-ev-exploration-interval",
        ] {
            XCTAssertEqual(
                MTPLXCommandBuilder.flagValue(flag, in: chat.arguments),
                MTPLXCommandBuilder.flagValue(flag, in: command.arguments),
                flag
            )
            XCTAssertNotNil(MTPLXCommandBuilder.flagValue(flag, in: chat.arguments), flag)
        }
    }

    func testCommandBuilderKeepsTargetPresetPolicyWhenAdaptiveDepthIsUnset() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let configuration = MTPLXAppConfiguration(
            executablePath: fake.path, model: "/models/qwen", profile: "sustained")
        XCTAssertNil(configuration.adaptiveDepth)
        // Shipped behavior per target: Hermes and Pi name the policy through
        // their presets, chat passes no policy at all.
        let hermes = try builder.buildServeCommand(
            configuration: configuration, target: .hermes, launchID: "hermes-launch")
        XCTAssertTrue(hermes.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        let pi = try builder.buildServeCommand(
            configuration: configuration, target: .pi, launchID: "pi-launch")
        XCTAssertTrue(pi.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        let chat = try builder.buildServeCommand(
            configuration: configuration, target: .chat, launchID: "chat-launch")
        XCTAssertFalse(chat.arguments.contains("--adaptive-policy"))
    }

    func testCommandBuilderLaunchesFlashNextAtTheChosenDepthUnlessTheSwitchIsOn() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        // Flash-Next resolves by name (qwen4_exp) without local metadata.
        let flashNext = "/models/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path, model: flashNext, profile: "sustained")
        XCTAssertNil(configuration.adaptiveDepth)
        // Unset: the Pi and Hermes presets' expected_value stays home on
        // this family (measured 7 to 8 percent slower than fixed depth 3).
        for target in [LaunchTarget.hermes, .pi, .chat] {
            let command = try builder.buildServeCommand(
                configuration: configuration, target: target, launchID: "unset-\(target)")
            XCTAssertFalse(
                command.arguments.contains("--adaptive-policy"),
                "\(target) passed a depth policy for Flash-Next with the switch unset")
        }
        // On: the switch names the policy on every target, this family included.
        configuration.setAdaptiveDepthOverride(true)
        let on = try builder.buildServeCommand(
            configuration: configuration, target: .hermes, launchID: "on-hermes")
        XCTAssertTrue(on.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        // Off: still explicit, so a relaunch cannot inherit a policy.
        configuration.setAdaptiveDepthOverride(false)
        let off = try builder.buildServeCommand(
            configuration: configuration, target: .pi, launchID: "off-pi")
        XCTAssertTrue(off.arguments.containsInOrder(["--adaptive-policy", "none"]))
    }

    func testAppConfigurationMigratesLegacyPinnedFansToMax() throws {
        let configuration = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data("""
            {
              "pin_fans_at_max_on_start": true
            }
            """.utf8)
        )

        XCTAssertEqual(configuration.fanMode, "max")
        XCTAssertTrue(configuration.pinFansAtMaxOnStart)
    }

    func testAppConfigurationExplicitFanModeWinsOverLegacyPinnedFans() throws {
        let configuration = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data("""
            {
              "fan_mode": "smart",
              "pin_fans_at_max_on_start": true
            }
            """.utf8)
        )

        XCTAssertEqual(configuration.fanMode, "smart")
        XCTAssertFalse(configuration.pinFansAtMaxOnStart)
    }

    @MainActor
    func testSetFanModeWhileStoppedPersistsNextLaunchMode() async throws {
        let root = temporaryDirectory()
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                port: try freeTCPPort(),
                fanMode: "max"
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        )

        try await backend.setFanMode("smart")

        XCTAssertEqual(backend.configuration.fanMode, "smart")
        XCTAssertFalse(backend.configuration.pinFansAtMaxOnStart)
        XCTAssertNil(backend.currentFanMode)
    }

    /// Issue #448: the stall watchdog deadline is an app setting that rides
    /// on argv only when the user changed it; 0 is the documented off switch.
    func testCommandBuilderPassesStreamStallDeadlineOnlyWhenChanged() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let untouched = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: "/models/qwen"),
            target: nil,
            launchID: "stall-default"
        )
        XCTAssertFalse(untouched.arguments.contains("--stream-stall-deadline-s"))

        let disabled = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                streamStallDeadlineSeconds: 0
            ),
            target: nil,
            launchID: "stall-off"
        )
        XCTAssertTrue(disabled.arguments.containsInOrder(["--stream-stall-deadline-s", "0"]))

        let longer = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                streamStallDeadlineSeconds: 900
            ),
            target: nil,
            launchID: "stall-long"
        )
        XCTAssertTrue(longer.arguments.containsInOrder(["--stream-stall-deadline-s", "900"]))
    }

    /// The Speed and quality dial is retired. `--precision` is never sent,
    /// and a settings file that still carries the dial away from Quality
    /// becomes the one thing the dial did there: the 8-bit KV cache.
    func testTheRetiredPrecisionDialIsNeverSentAndMigratesToTheKVCacheWidth() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let decoder = JSONDecoder()
        let model = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"

        let missing = try decoder.decode(MTPLXAppConfiguration.self, from: Data(#"{"model":"/models/qwen"}"#.utf8))
        XCTAssertEqual(missing.pagedKVQuantization, "off")
        XCTAssertEqual(missing.modelControlsMode, "simple")

        for stored in ["balanced", "speed", " Speed "] {
            var migrated = try decoder.decode(
                MTPLXAppConfiguration.self,
                from: Data(#"{"model":"\#(model)","precision":"\#(stored)"}"#.utf8)
            )
            XCTAssertEqual(migrated.pagedKVQuantization, "q8", stored)
            // The choice was in force, so the file opens in Advanced mode and it stays in force.
            XCTAssertEqual(migrated.modelControlsMode, "advanced", stored)
            migrated.executablePath = fake.path
            let command = try builder.buildServeCommand(configuration: migrated, target: nil, launchID: "precision")
            XCTAssertFalse(command.arguments.contains("--precision"), stored)
            XCTAssertTrue(command.arguments.containsInOrder(["--kv-quant", "q8"]), stored)
            let rewritten = try XCTUnwrap(String(data: JSONEncoder().encode(migrated), encoding: .utf8))
            XCTAssertFalse(rewritten.contains("\"precision\""), "the retired key is not written again")
        }

        for stored in ["quality", "fast", ""] {
            let kept = try decoder.decode(
                MTPLXAppConfiguration.self,
                from: Data(#"{"model":"\#(model)","precision":"\#(stored)"}"#.utf8)
            )
            XCTAssertEqual(kept.pagedKVQuantization, "off", stored)
            XCTAssertEqual(kept.modelControlsMode, "simple", stored)
        }

        // A width the user already picked is never overwritten by the dial.
        let explicit = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"model":"\#(model)","precision":"speed","paged_kv_quantization":"q4"}"#.utf8)
        )
        XCTAssertEqual(explicit.pagedKVQuantization, "q4")
    }

    func testStreamStallDeadlineDecodesWithDefaultAndClampsNegative() throws {
        let decoder = JSONDecoder()
        let legacy = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"model":"/models/qwen"}"#.utf8)
        )
        XCTAssertEqual(legacy.streamStallDeadlineSeconds, MTPLXAppConfiguration.defaultStreamStallDeadlineSeconds)
        let negative = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: Data(#"{"model":"/models/qwen","stream_stall_deadline_s":-5}"#.utf8)
        )
        XCTAssertEqual(negative.streamStallDeadlineSeconds, 0)
        let roundTrip = try decoder.decode(
            MTPLXAppConfiguration.self,
            from: try JSONEncoder().encode(
                MTPLXAppConfiguration(model: "/models/qwen", streamStallDeadlineSeconds: 0)
            )
        )
        XCTAssertEqual(roundTrip.streamStallDeadlineSeconds, 0)
    }

    func testCommandBuilderOpenCodePresetKeepsMeasuredSamplerButUsesAppReasoning() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                temperature: 1.0,
                topP: 0.8,
                topK: 64,
                reasoning: "off"
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-max-size", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-min-prefix-tokens", "512"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "off"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "3"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        // Draft sampler is model/stamp-owned: the target preset must not pin
        // it (the 3.6-era 0.7 here silently overrode the 3.8 stamp's 1.0).
        XCTAssertFalse(command.arguments.contains("--draft-temperature"))
        XCTAssertFalse(command.arguments.contains("--draft-top-p"))
        XCTAssertFalse(command.arguments.contains("--draft-top-k"))
        XCTAssertTrue(command.arguments.containsInOrder(["--tool-prompt-mode", "hybrid"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertFalse(command.arguments.contains("--adaptive-min-depth"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-base-depth"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-warmup-full-depth-cycles"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-exploration-interval"))
        XCTAssertFalse(command.arguments.contains("--max-response-tokens"))
        XCTAssertTrue(command.arguments.contains("--no-stats-footer"))
        XCTAssertFalse(command.arguments.contains("--context-window"))
        XCTAssertFalse(command.arguments.containsInOrder(["--reasoning-parser", "on"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--reasoning-parser", "off"]))
    }

    func testCommandBuilderCarriesQwenFamilySettingsAcrossForgeInstalledModelSwap() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Qwen3.5-4B-MTPLX-Optimized-Speed",
                temperature: 0.2,
                topP: 0.7,
                topK: 9,
                liveSettingsModelFamily: "qwen3_6"
            ),
            target: .chat,
            launchID: "qwen-family-swap"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.7"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "9"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.7"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "9"]))
    }

    func testConfigurationContextWindowCarriesAcrossQwenFamiliesOnly() {
        let qwen35 = MTPLXAppConfiguration(
            model: "/models/Qwen3.5-4B-MTPLX-Optimized-Speed",
            contextWindow: 12_345,
            contextWindowModelFamily: "qwen3_6"
        )
        let gemma = MTPLXAppConfiguration(
            model: "/models/Gemma4-MTPLX-Optimized-Speed",
            contextWindow: 12_345,
            contextWindowModelFamily: "qwen3_6"
        )

        XCTAssertEqual(qwen35.compatibleContextWindowOverride(), 12_288)
        XCTAssertNil(gemma.compatibleContextWindowOverride())
    }

    func testQwen4DeclaredCheckpointWindowBeatsFamilyCatalog() throws {
        let root = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        let moeDir = root.appendingPathComponent("qwen4-35b", isDirectory: true)
        try FileManager.default.createDirectory(at: moeDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen4_moe_text", "text_config": {"max_position_embeddings": 1048576}}"#
            .write(to: moeDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        // The engine serves the window the Qwen4 checkpoint declares (this
        // pack's config.json says 1M, and the server resolves its model max
        // from it); the app must not silently clamp Qwen4-35B-A3B back to 256k.
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: moeDir.path), "qwen4_moe")
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: moeDir.path), 1_048_576)

        let configuration = MTPLXAppConfiguration(
            model: moeDir.path,
            contextWindow: 1_048_576,
            contextWindowModelFamily: "qwen4_moe"
        )
        XCTAssertEqual(configuration.compatibleContextWindowOverride(), 1_048_576)

        // A checkpoint that declares 262k stays at 262k: the declared value
        // REPLACES the catalog, even for a 1M family (qwen4_moe) or Flash-Next.
        let flashDir = root.appendingPathComponent("flash-next", isDirectory: true)
        try FileManager.default.createDirectory(at: flashDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen4_exp_text", "text_config": {"max_position_embeddings": 262144}}"#
            .write(to: flashDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: flashDir.path), 262_144)

        let cappedMoeDir = root.appendingPathComponent("qwen4-35b-262k", isDirectory: true)
        try FileManager.default.createDirectory(at: cappedMoeDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen4_moe_text", "text_config": {"max_position_embeddings": 262144}}"#
            .write(to: cappedMoeDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: cappedMoeDir.path), 262_144)

        // Matches server _resolve_context_window: a larger sane
        // tokenizer_config.json model_max_length beats a smaller config.json
        // value, while huge sentinel values (> 1M) and booleans are ignored.
        let tokExtendedDir = root.appendingPathComponent("qwen38-tok-131k", isDirectory: true)
        try FileManager.default.createDirectory(at: tokExtendedDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen3_5", "max_position_embeddings": 32768}"#
            .write(to: tokExtendedDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"model_max_length": 131072}"#
            .write(to: tokExtendedDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: tokExtendedDir.path), 131_072)
        let tokExtendedCfg = MTPLXAppConfiguration(
            model: tokExtendedDir.path,
            contextWindow: 131_072,
            contextWindowModelFamily: "qwen3_8"
        )
        XCTAssertEqual(tokExtendedCfg.compatibleContextWindowOverride(), 131_072)

        let sentinelDir = root.appendingPathComponent("sentinel-tok", isDirectory: true)
        try FileManager.default.createDirectory(at: sentinelDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen4_exp_text", "text_config": {"max_position_embeddings": 262144}}"#
            .write(to: sentinelDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"model_max_length": 1000000000000000019884624838656}"#
            .write(to: sentinelDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: sentinelDir.path), 262_144)

        // The family catalog stays the fallback for hub refs and unreadable
        // folders: qwen4_moe is 1M, qwen4_exp and qwen4 dense stay 262k.
        XCTAssertNil(MTPLXModelOption.declaredContextWindow(for: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"))
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(forFamily: "qwen4_moe"), 1_048_576)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(forFamily: "qwen4_exp"), 262_144)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(forFamily: "qwen4"), 262_144)
        XCTAssertEqual(
            MTPLXModelOption.maxContextWindow(for: "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"),
            1_048_576
        )
    }

    func testCommandBuilderOpenCodeReasoningOnStillUsesMeasuredSampler() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                temperature: 1.0,
                topP: 0.8,
                topK: 64,
                reasoning: "on"
            ),
            target: .openCode,
            launchID: "opencode-reasoning-on"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertFalse(command.arguments.contains("--draft-temperature"))
        XCTAssertFalse(command.arguments.contains("--draft-top-p"))
    }

    func testCommandBuilderOpenCodePresetKeepsLiteralD3OverTunedDepth() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                lastTunedDepth: 1
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "3"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--depth", "1"]))
    }

    func testLaunchTargetIncludesHermesAgentMode() throws {
        XCTAssertTrue(LaunchTarget.allCases.contains(.hermes))
        XCTAssertEqual(LaunchTarget.hermes.title, "Hermes")
        XCTAssertEqual(
            LaunchTarget.hermes.tagline,
            "Use Hermes Desktop, powered by MTPLX."
        )
        XCTAssertEqual(LaunchTarget.hermes.systemImage, "sparkles")
        XCTAssertTrue(LaunchTarget.hermes.spawnsDaemon)
    }

    func testOpenCodeLaunchCopyIsClear() throws {
        XCTAssertEqual(
            LaunchTarget.openCode.tagline,
            "Use OpenCode Desktop, powered by MTPLX."
        )
    }

    func testCommandBuilderHermesPresetUsesFastSingleAgentLane() throws {
        // Auto scheduling ("target-default") keeps Hermes on the measured
        // single-agent latency lane. An explicit Settings Performance mode
        // now overrides it (#325) - that case is pinned separately below.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .hermes,
            launchID: "hermes-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        // PX.0: presets never pin the prefill chunk; the engine's family block owns it.
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-max-size", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-min-prefix-tokens", "512"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        XCTAssertFalse(command.arguments.contains("--draft-temperature"))
        XCTAssertFalse(command.arguments.contains("--draft-top-p"))
        XCTAssertFalse(command.arguments.contains("--draft-top-k"))
        XCTAssertTrue(command.arguments.containsInOrder(["--tool-prompt-mode", "hybrid"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-min-depth", "1"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-ev-base-depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-ev-warmup-full-depth-cycles", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-ev-exploration-interval", "32"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--app-launch-id", "hermes-launch"]))
        XCTAssertEqual(command.environment["MTPLX_CLIENT"], "hermes")
        XCTAssertEqual(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"], "async_per_head")
        XCTAssertNil(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"])
    }

    func testCommandBuilderHermesHonorsExplicitSchedulingPreset() throws {
        // #325 contract: an explicit Settings Performance mode wins over
        // the Hermes target preset; only Auto keeps the latency lane.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                schedulingPreset: "agent",
                maxActiveRequests: 4,
                decodeBatchMax: 4,
                batchWaitMs: 50
            ),
            target: .hermes,
            launchID: "hermes-agent-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "agent"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "50.0"]))
        // The rest of the Hermes lane identity is untouched by the
        // scheduling override.
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertEqual(command.environment["MTPLX_CLIENT"], "hermes")
    }

    // Issue #325: Settings -> Performance mode "Handle multiple at once"
    // (scheduling_preset "throughput", max_active_requests 2 in
    // settings.json) was silently discarded by the native Chat launch
    // target - /health reported serial/solo/1 while the same saved
    // settings launched ar_batch/throughput/2 under the "Other" target.
    // An explicit Settings mode now wins on every serving target; the
    // chat preset only fills the Auto case.
    func testCommandBuilderChatHonorsExplicitThroughputSchedulingPreset() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "throughput",
                schedulingPreset: "throughput",
                maxActiveRequests: 2
            ),
            target: .chat,
            launchID: "chat-throughput-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "throughput"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "2"]))
        // Knobs the user left unset fall to the throughput preset's own
        // daemon defaults, exactly as they do for the "Other" target.
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "20.0"]))
        // PX.0: presets never pin the prefill chunk; the engine's family block owns it.
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
    }

    func testCommandBuilderChatAutoKeepsSingleStreamSerialLane() throws {
        // Auto ("target-default", no numeric overrides) keeps the chat
        // preset byte-identical to the pre-#325 launch: solo serial MTP
        // with no batching knobs on the argv.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .chat,
            launchID: "chat-auto-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "solo"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
    }

    func testCommandBuilderOpenWebUIHonorsExplicitSchedulingPreset() throws {
        // Web UI is chat's sibling single-stream surface and shared the
        // same silent discard (#325); explicit Settings modes win there
        // too, with unset knobs on the preset's daemon defaults.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                schedulingPreset: "agent"
            ),
            target: .openWebUI,
            launchID: "webui-agent-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "agent"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "50.0"]))
    }

    func testCommandBuilderBenchmarkPresetStartsSoloBenchmarkDaemon() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                modelControlsMode: "advanced"
            ),
            target: .benchmark,
            launchID: "benchmark-launch"
        )

        XCTAssertTrue(LaunchTarget.benchmark.spawnsDaemon)
        XCTAssertTrue(command.arguments.containsInOrder(["--profile", "sustained"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "off"]))
        // PX.0: presets never pin the prefill chunk; the engine's family block owns it.
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        XCTAssertFalse(command.arguments.contains("--draft-temperature"))
        XCTAssertFalse(command.arguments.contains("--draft-top-p"))
        XCTAssertFalse(command.arguments.contains("--draft-top-k"))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--app-launch-id", "benchmark-launch"]))
    }

    func testCommandBuilderBenchmarkHonorsPersistedSamplerAndReasoning() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                temperature: 1.0,
                topP: 0.8,
                topK: 64,
                reasoning: "off"
            ),
            target: .benchmark,
            launchID: "benchmark-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "off"]))
    }

    func testCommandBuilderBenchmarkIgnoresBatchingOverrides() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "throughput",
                schedulingPreset: "throughput",
                maxActiveRequests: 8,
                decodeBatchMax: 8,
                batchWaitMs: 20
            ),
            target: .benchmark,
            launchID: "benchmark-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
    }

    func testCommandBuilderBenchmarkKeepsConfiguredProfileForGemmaBundles() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained",
                modelControlsMode: "advanced"
            ),
            target: .benchmark,
            launchID: "benchmark-gemma-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--profile", "sustained"]))
        // Depth 2: assistant-pair acceptance collapse makes deeper blocks
        // EV-negative (2026-07-03 in-app measurement, 23.2 vs ~31 tok/s).
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "gemma4"]))
    }

    func testCommandBuilderChatPresetUsesGemmaLaunchDefaultsForGemmaBundles() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained"
            ),
            target: .chat,
            launchID: "chat-gemma-launch"
        )

        XCTAssertEqual(MTPLXCommandBuilder.defaultReasoningMode(for: .chat), "auto")
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "solo"]))
        // Depth 2: see the Gemma preset comment in MTPLXCommandBuilder.
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "64"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "gemma4"]))
    }

    func testCommandBuilderOpenCodeHonorsExplicitSSDOff() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                ssdSessionCache: "off"
            ),
            target: .openCode,
            launchID: "opencode-ssd-off"
        )

        // "off" must be passed explicitly: the serve CLI default became
        // "on" in 2.0.0, so omitting the flag would silently re-enable
        // the cache the user disabled (issue #140).
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "off"]))
        XCTAssertFalse(command.arguments.contains("--ssd-session-cache-max-size"))
        XCTAssertFalse(command.arguments.contains("--ssd-session-cache-min-prefix-tokens"))
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-base-depth"))
    }

    // Issue #140: Settings "Persistent Cache (SSD) = Off" + Play ->
    // "Other, Custom client" launched the daemon with the SSD cache ON,
    // because the .other preset says "on" and, before the fix, an
    // explicit user "off" was expressed by omitting the flag - which the
    // 2.0.0 serve CLI (default "on") reads as on with default limits.
    func testCommandBuilderOtherTargetHonorsExplicitSSDOff() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                ssdSessionCache: "off"
            ),
            target: .other,
            launchID: "other-ssd-off"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "off"]))
        XCTAssertFalse(command.arguments.contains("--ssd-session-cache-max-size"))
        XCTAssertFalse(command.arguments.contains("--ssd-session-cache-min-prefix-tokens"))
    }

    func testCommandBuilderHonorsExplicitLatencySchedulingPresetForCodingAgents() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulingPreset: "latency"
            ),
            target: .openCode,
            launchID: "opencode-latency"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
    }

    func testCommandBuilderPiPresetKeepsServeAppOwned() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                profile: "sustained",
                host: "127.0.0.1",
                port: 8000
            ),
            target: .pi,
            launchID: "pi-launch"
        )

        XCTAssertFalse(command.arguments.contains("--launch-pi"))
        XCTAssertFalse(command.arguments.contains("--pi-launch-command"))
        XCTAssertTrue(command.arguments.containsInOrder(["--app-launch-id", "pi-launch"]))
        XCTAssertFalse(command.arguments.contains("--max-response-tokens"))
        // PX.1: Pi is serial + latency from the app and from `mtplx start pi`
        // (one constant, mtplx/launch_lane.py PI_SCHEDULER_MODE).
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        // PX.0: presets never pin the prefill chunk; the engine's family block owns it.
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--tool-prompt-mode", "hybrid"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "20"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-policy", "expected_value"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--adaptive-ev-base-depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--preserve-thinking", "auto"]))
        XCTAssertEqual(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"], "async_per_head")
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MIN_CONTEXT"])
        XCTAssertNil(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"])
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH_POLICY"])
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH_THRESHOLD"])
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH"])
        XCTAssertNil(command.environment["MTPLX_LAZY_TARGET_DISTRIBUTIONS"])
        XCTAssertNil(command.environment["MTPLX_LAZY_BONUS_VERIFY"])
        // #282 passthrough: the app must not export the compaction battery -
        // explicit envs re-arm those compactors past the engine default.
        XCTAssertNil(command.environment["MTPLX_TOOL_RESULT_COMPACT_THRESHOLD_CHARS"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_COMPACT_MAX_LINES"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_LINE_MAX_CHARS"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_TOTAL_MAX_LINES"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_MIN_LINES_PER_FILE"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_MULTI_FILE_LINE_MAX_CHARS"])
        XCTAssertNil(command.environment["MTPLX_READ_ONLY_INSPECTION_FORCE_ANSWER_AFTER_TOOLS"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_TOOL_RESULT_COMPACT_MAX_LINES"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_TOOL_RESULT_LINE_MAX_CHARS"])
        XCTAssertEqual(
            PiIntegration.launchCommand(for: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed"),
            "pi --model mtplx/mtplx-qwen36-27b-optimized-speed --tools read,bash,edit,write,grep,find,ls "
                + "--append-system-prompt '\(PiIntegration.agentOperatingHintsURL().path)'"
        )
    }

    func testCommandBuilderPiPresetUsesGemmaLaunchDefaultsForGemmaBundles() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained",
                lastTunedDepth: 3
            ),
            target: .pi,
            launchID: "pi-gemma-launch"
        )

        // Depth 2 is the Gemma launch default (see MTPLXCommandBuilder);
        // the incompatible Qwen tune (3) above must NOT leak through.
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "64"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "gemma4"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertFalse(command.arguments.contains("--adaptive-ev-base-depth"))
        XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "tokenizer")
    }

    func testCommandBuilderOpenCodePresetUsesGemmaLaunchDefaultsForGemmaBundles() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained"
            ),
            target: .openCode,
            launchID: "opencode-gemma-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        // Depth 2: Gemma launch default, see MTPLXCommandBuilder preset.
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "2"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "64"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "gemma4"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "tokenizer")
    }

    func testCommandBuilderOpenCodePresetUsesHy3NativeDefaults() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Hy3-295B-A21B-MTPLX-Optimized-Speed",
                profile: "turbo"
            ),
            target: .openCode,
            launchID: "opencode-hy3-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "1"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.9"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.9"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "0"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
        XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "tokenizer")
    }

    func testCommandBuilderOpenCodePresetUsesStepLaunchDefaultsForStepfun() throws {
        let fake = try makeExecutable(named: "mtplx")
        let adapter = "/tmp/step37-134243.npz"
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
            "MTPLX_STEP_MTP_ADAPTER": adapter,
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                profile: "sustained",
                pagedKVQuantization: "q8",
                liveSettingsModelFamily: "step",
                lastTunedDepth: 3
            ),
            target: .openCode,
            launchID: "opencode-step-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "latency"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--depth", "1"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--verify-strategy", "trim_commit"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--verify-core", "stock"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--mtp-adapter", adapter]))
        XCTAssertTrue(command.arguments.containsInOrder(["--mtp-quant-bits", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--mtp-quant-group-size", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--mtp-quant-mode", "affine"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "20"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "0.6"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "0.95"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "20"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--chat-template-profile", "tokenizer"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--preserve-thinking", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "step3p5"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-effort", "low"]))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_KV_QUANT"])
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"])
        XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "tokenizer")
    }

    func testCommandBuilderOpenCodePresetUsesBundledStepAdapterWithoutEnvOverride() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                profile: "sustained",
                pagedKVQuantization: "q8",
                liveSettingsModelFamily: "step",
                lastTunedDepth: 3
            ),
            target: .openCode,
            launchID: "opencode-step-launch"
        )

        let adapterIndex = try XCTUnwrap(command.arguments.firstIndex(of: "--mtp-adapter"))
        let adapterPathIndex = command.arguments.index(after: adapterIndex)
        XCTAssertLessThan(adapterPathIndex, command.arguments.endIndex)
        let adapterPath = command.arguments[adapterPathIndex]
        XCTAssertTrue(adapterPath.hasSuffix("StepAdapters/c4-mtp-adapter-20260603-134243-r4.npz"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapterPath))
        XCTAssertTrue(command.arguments.containsInOrder(["--verify-strategy", "trim_commit"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--mtp-quant-bits", "4"]))
    }

    func testCommandBuilderUsesExplicitStepReasoningEffortWhenEnabled() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                reasoning: "on",
                reasoningEffort: "high",
                liveSettingsModelFamily: "step"
            ),
            target: .chat,
            launchID: "chat-step-reasoning"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--preserve-thinking", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "step3p5"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-effort", "high"]))
    }

    func testCommandBuilderStripsStepReasoningEffortWhenExplicitlyOff() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                reasoning: "off",
                reasoningEffort: "high",
                liveSettingsModelFamily: "step"
            ),
            target: .chat,
            launchID: "chat-step-no-reasoning"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "off"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--preserve-thinking", "off"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning-parser", "step3p5"]))
        XCTAssertFalse(command.arguments.contains("--reasoning-effort"))
    }

    func testCommandBuilderDoesNotPassLegacyQwenContextWindowToGemma() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained",
                contextWindow: 131_072
            ),
            target: .chat,
            launchID: "gemma-context-launch"
        )

        XCTAssertFalse(command.arguments.contains("--context-window"))
    }

    func testCommandBuilderPassesGemmaContextWindowWhenFamilyMatches() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Gemma4-MTPLX-Optimized-Speed",
                profile: "sustained",
                contextWindow: 131_072,
                contextWindowModelFamily: "gemma4"
            ),
            target: .chat,
            launchID: "gemma-context-launch"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--context-window", "131072"]))
    }

    func testCommandBuilderOpenCodePresetEnablesMeasuredLongContextGQARoute() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "137438953472",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertEqual(command.environment["MTPLX_APP_LAUNCH_ID"], "opencode-launch")
        XCTAssertEqual(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"], "async_per_head")
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MIN_CONTEXT"])
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MIN_Q"])
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_MAX_Q"])
        XCTAssertEqual(command.environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"], "1")
        XCTAssertNil(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"])
        // "auto": the engine budgets half the post-model RAM surplus.
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S"], "30.0")
        XCTAssertEqual(command.environment["MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS"], "4096")
        XCTAssertNil(command.environment["MTPLX_LAZY_TARGET_DISTRIBUTIONS"])
        XCTAssertNil(command.environment["MTPLX_LAZY_BONUS_VERIFY"])
        XCTAssertEqual(command.environment["MTPLX_OPENCODE_TOOL_HISTORY_LIVE_FRONTIER"], "1")
        XCTAssertEqual(command.environment["MTPLX_SESSION_LIVE_FRONTIER_REFERENCE_RESTORE"], "1")
        // #282 passthrough: the coding-agent lane no longer exports the
        // read-inspection compactor or the force-answer contract.
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_TOTAL_MAX_LINES"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_MIN_LINES_PER_FILE"])
        XCTAssertNil(command.environment["MTPLX_ACTIVE_READ_INSPECTION_MULTI_FILE_LINE_MAX_CHARS"])
        XCTAssertNil(command.environment["MTPLX_READ_ONLY_INSPECTION_FORCE_ANSWER_AFTER_TOOLS"])
        XCTAssertEqual(command.environment["MTPLX_TOOL_PROMPT_MODE"], "hybrid")
        XCTAssertEqual(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], "local_qwen36")
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH_POLICY"])
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH_THRESHOLD"])
        XCTAssertNil(command.environment["MTPLX_LONG_CONTEXT_MTP_DEPTH"])
    }

    func testCommandBuilderOpenCodePresetKeepsConservativeRAMLimitsOnLowerMemoryMachines() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": fake.deletingLastPathComponent().path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": "68719476736",
        ])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertNil(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"])
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"], "async_per_head")
    }

    func testCommandBuilderSettingsOverrideOpenCodeRAMSessionCacheLimits() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                ramSessionCachePolicy: "bounded",
                ramSessionBlockPrefixRestore: false,
                ramSessionCacheMaxEntries: 2,
                ramSessionCacheMaxSize: "4G",
                ramSessionCachePerSessionMaxSize: "2G"
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertEqual(command.environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"], "0")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"], "2")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_BYTES"], "4G")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"], "2G")
        XCTAssertEqual(command.environment["MTPLX_POSTCOMMIT_WAIT_TIMEOUT_S"], "30.0")
        XCTAssertEqual(command.environment["MTPLX_TOOL_PROMPT_MODE"], "hybrid")
    }

    func testCommandBuilderMinimalRAMSessionCachePolicyUsesTinyBoundedEnv() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                ramSessionCachePolicy: "minimal",
                ramSessionBlockPrefixRestore: true,
                ramSessionCacheMaxEntries: 8,
                ramSessionCacheMaxSize: "24G",
                ramSessionCachePerSessionMaxSize: "8G"
            ),
            target: .openCode
        )

        XCTAssertEqual(command.environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"], "0")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"], "1")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_BYTES"], "1G")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"], "1G")
    }

    func testCommandBuilderBoundedPolicyPassesAutoCacheSizesThrough() throws {
        // The default bounded selections are "auto": the engine budgets half
        // of the RAM left after the model weights. Explicit sizes still pass
        // through verbatim (previous test); auto must too, not be rewritten.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                ramSessionCachePolicy: "bounded",
                ramSessionCacheMaxEntries: 8,
                ramSessionCacheMaxSize: "auto",
                ramSessionCachePerSessionMaxSize: "auto"
            ),
            target: .openCode,
            launchID: "opencode-launch"
        )

        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_PER_SESSION_BYTES"], "auto")
        XCTAssertEqual(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"], "8")
    }

    func testConfigurationDefaultsUseAutoCacheBudgets() throws {
        let defaults = MTPLXAppConfiguration()
        XCTAssertEqual(defaults.ramSessionCacheMaxSize, "auto")
        XCTAssertEqual(defaults.ramSessionCachePerSessionMaxSize, "auto")
        XCTAssertEqual(defaults.ssdSessionCacheMaxSize, "auto")

        // Persisted configs from older builds decode their explicit values.
        let legacy = try decodeConfiguration(json: """
        {"model": "/models/qwen", "ram_session_cache_max_size": "8G",
         "ssd_session_cache_max_size": "100GB"}
        """)
        XCTAssertEqual(legacy.ramSessionCacheMaxSize, "8G")
        XCTAssertEqual(legacy.ssdSessionCacheMaxSize, "100GB")
    }

    func testCommandBuilderChatPresetMirrorsWebUISoloServing() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained"
            ),
            target: .chat
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "solo"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
        // Chat aligns with CLI `start chat` / `serve` on SSD session cache.
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-max-size", "auto"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-min-prefix-tokens", "512"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "auto"]))
        XCTAssertFalse(command.arguments.contains("--top-k"))
        XCTAssertFalse(command.arguments.contains("--draft-temperature"))
        XCTAssertFalse(command.arguments.contains("--draft-top-p"))
        XCTAssertFalse(command.arguments.contains("--draft-top-k"))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertFalse(command.arguments.contains("--chat-template-profile"))
        XCTAssertFalse(command.arguments.contains("--adaptive-policy"))
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_GQA_SDPA_ROUTE"])
        XCTAssertNil(command.environment["MTPLX_SESSION_BLOCK_PREFIX_RESTORE"])
        XCTAssertNil(command.environment["MTPLX_TOOL_PROMPT_MODE"])
        XCTAssertNil(command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"])
        XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_KV_QUANT"])
    }

    func testCommandBuilderChatCarriesPersistedQwenReasoningOn() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                reasoning: "on",
                liveSettingsModelFamily: "qwen3_6"
            ),
            target: .chat
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "on"]))
    }

    func testCommandBuilderChatPresetMigratesLegacyAgentPairToSolo() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        var configuration = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data("""
            {
              "scheduler_mode": "ar_batch",
              "batching_preset": "agent"
            }
            """.utf8)
        )
        configuration.executablePath = fake.path
        configuration.model = "/models/qwen"
        let command = try builder.buildServeCommand(
            configuration: configuration,
            target: .chat
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "solo"]))
        XCTAssertFalse(command.arguments.contains("--max-active-requests"))
        XCTAssertFalse(command.arguments.contains("--decode-batch-max"))
        XCTAssertFalse(command.arguments.contains("--batch-wait-ms"))
    }

    func testCommandBuilderChatHonorsExplicitAgentSchedulingOverrides() throws {
        // Until #325 this pinned the opposite: chat silently discarded an
        // explicit Settings scheduling preset and its numeric overrides.
        // The Settings picker must never lie - explicit wins; only the
        // legacy scheduler_mode pair without a scheduling_preset key (see
        // testCommandBuilderChatPresetMigratesLegacyAgentPairToSolo)
        // still resolves to the Auto lane.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                schedulingPreset: "agent",
                maxActiveRequests: 4,
                decodeBatchMax: 4,
                batchWaitMs: 50
            ),
            target: .chat
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "agent"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "50.0"]))
    }

    func testCommandBuilderOpenWebUIUsesAppOwnedSamplerAndHonorsExplicitScheduling() throws {
        // Sampler and reasoning stay app-owned exactly as before; the
        // scheduling half flipped with #325 - an explicit Settings
        // throughput preset (plus explicit numeric overrides) now reaches
        // the Web UI daemon instead of being silently reset to solo.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                schedulingPreset: "throughput",
                maxActiveRequests: 8,
                decodeBatchMax: 8,
                batchWaitMs: 20,
                temperature: 1.0,
                topP: 1.0,
                topK: 64,
                reasoning: "off"
            ),
            target: .openWebUI
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "throughput"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "20.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertFalse(command.arguments.contains("--tool-prompt-mode"))
        XCTAssertTrue(command.arguments.containsInOrder(["--temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-p", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-temperature", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-p", "1.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--draft-top-k", "64"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--reasoning", "off"]))
    }

    func testChatReasoningPolicyUsesModelDefaultForAuto() throws {
        let controls = ModelControls(
            modelFamily: "qwen3_6",
            reasoning: ReasoningPolicy(
                supported: true,
                parser: "qwen3",
                defaultMode: "off"
            )
        )

        XCTAssertEqual(
            ChatReasoningPolicy.enableThinking(
                explicitMode: "auto",
                liveMode: "auto",
                modelControls: controls,
                modelFamily: "qwen3_6"
            ),
            false
        )
    }

    func testChatReasoningPolicyDefaultsKnownFamiliesToAuto() throws {
        XCTAssertNil(ChatReasoningPolicy.enableThinking(
            explicitMode: "auto",
            modelFamily: "qwen3_6"
        ))
        XCTAssertNil(ChatReasoningPolicy.enableThinking(
            explicitMode: "auto",
            modelFamily: "qwen3_8"
        ))
        XCTAssertNil(ChatReasoningPolicy.enableThinking(
            explicitMode: "auto",
            modelFamily: "gemma4"
        ))
    }

    func testChatReasoningPolicyHonorsExplicitOnOff() throws {
        XCTAssertEqual(
            ChatReasoningPolicy.enableThinking(
                explicitMode: "on",
                modelFamily: "qwen3_6"
            ),
            true
        )
        XCTAssertEqual(
            ChatReasoningPolicy.enableThinking(
                explicitMode: "off",
                modelFamily: "gemma4"
            ),
            false
        )
    }

    func testHermesDesktopDiscoveryFindsBootstrapBundleAndReturnsNilWhenAbsent() throws {
        let root = temporaryDirectory()
        let hermesHome = root.appendingPathComponent(".hermes", isDirectory: true)
        // Override pins discovery away from LaunchServices so the test is
        // hermetic on machines that have a real Hermes installed.
        let missingOverride = root.appendingPathComponent("Nowhere/Hermes.app", isDirectory: true)
        let cliOnly = HermesIntegration(
            hermesHome: hermesHome,
            desktopApplicationOverride: missingOverride
        )
        XCTAssertNil(cliOnly.desktopApplicationURL())

        let bundle = hermesHome
            .appendingPathComponent("hermes-agent/apps/desktop/release/mac-arm64/Hermes.app", isDirectory: true)
        try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
        let bootstrapped = HermesIntegration(hermesHome: hermesHome)
        XCTAssertEqual(bootstrapped.desktopApplicationURL()?.path, bundle.path)
    }

    func testHermesActiveDesktopProfilePinWritesMTPLXAndReturnsPrevious() throws {
        let root = temporaryDirectory()
        let activeProfile = root
            .appendingPathComponent("Library/Application Support/Hermes", isDirectory: true)
            .appendingPathComponent("active-profile.json")
        let integration = HermesIntegration(
            hermesHome: root.appendingPathComponent(".hermes", isDirectory: true),
            activeProfileURL: activeProfile
        )

        // First pin: no previous file, directory created on demand.
        XCTAssertNil(try integration.writeActiveDesktopProfile())
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: activeProfile)) as? [String: Any]
        )
        XCTAssertEqual(object["profile"] as? String, "mtplx")

        // Re-pin over a user's own selection: previous name is surfaced,
        // file ends pinned to mtplx.
        try #"{"profile": "research"}"#.write(to: activeProfile, atomically: true, encoding: .utf8)
        XCTAssertEqual(try integration.writeActiveDesktopProfile(), "research")
        object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: activeProfile)) as? [String: Any]
        )
        XCTAssertEqual(object["profile"] as? String, "mtplx")
    }

    func testHermesIntegrationSyncsMTPLXProfileAndLaunchEnvironment() throws {
        let root = temporaryDirectory()
        let hermesHome = root.appendingPathComponent(".hermes", isDirectory: true)
        let profilesRoot = hermesHome.appendingPathComponent("profiles", isDirectory: true)
        try FileManager.default.createDirectory(
            at: profilesRoot.appendingPathComponent("research"),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: profilesRoot.appendingPathComponent("invalid profile"),
            withIntermediateDirectories: true
        )
        try """
        TELEGRAM_BOT_TOKEN=fake-token
        TELEGRAM_ALLOWED_USERS=123,456
        TELEGRAM_HOME_CHANNEL=-10042
        """.write(to: hermesHome.appendingPathComponent(".env"), atomically: true, encoding: .utf8)
        try """
        {"platforms":{"telegram":[{"id":"-10042","name":"launch-room","type":"channel"}]}}
        """.write(to: hermesHome.appendingPathComponent("channel_directory.json"), atomically: true, encoding: .utf8)
        let workspace = root.appendingPathComponent("Hermes Workspace", isDirectory: true)
        try FileManager.default.createDirectory(
            at: workspace,
            withIntermediateDirectories: true
        )
        let integration = HermesIntegration(
            hermesHome: hermesHome,
            environment: [
                "HOME": root.path,
                "PATH": "/usr/bin:/bin",
            ],
            terminalCommandURL: root.appendingPathComponent(".mtplx").appendingPathComponent("open-hermes.command")
        )

        let profiles = integration.discoverProfiles()
        XCTAssertEqual(profiles.map(\.name), ["default", "research"])
        XCTAssertTrue(try XCTUnwrap(profiles.first).isDefault)

        let environment = integration.launchEnvironment(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8123,
                apiKey: "",
                hermesWorkspacePath: workspace.path
            )
        )

        XCTAssertEqual(environment["OPENAI_BASE_URL"], "http://127.0.0.1:8123/v1")
        XCTAssertEqual(environment["CUSTOM_BASE_URL"], "http://127.0.0.1:8123/v1")
        XCTAssertEqual(environment["OPENAI_API_KEY"], PiIntegration.localAPIKey)
        XCTAssertEqual(environment["HERMES_MODEL"], "mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(environment["HERMES_INFERENCE_MODEL"], "mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(environment["HERMES_INFERENCE_PROVIDER"], "custom")
        XCTAssertEqual(environment["HERMES_YOLO_MODE"], "1")
        XCTAssertEqual(environment["HERMES_MTPLX_TOOLSETS"], "terminal,file,web,browser")
        XCTAssertEqual(environment["HERMES_MTPLX_CAPABILITIES"], HermesIntegration.capabilitySummary)
        XCTAssertEqual(environment["HERMES_MTPLX_MESSAGING_NOTE"], HermesIntegration.messagingSetupHint)
        XCTAssertEqual(environment["HERMES_MTPLX_GATEWAY_STATUS_COMMAND"], HermesIntegration.gatewayStatusCommand)
        XCTAssertEqual(environment["HERMES_MTPLX_GATEWAY_TRUTH_NOTE"], HermesIntegration.gatewayTruthHint)
        XCTAssertEqual(environment["HERMES_MTPLX_MESSAGING_SUMMARY"], "Telegram configured with a home channel.")
        XCTAssertEqual(environment["HERMES_SESSION_PLATFORM"], "mtplx-app")
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("`hermes send --list`"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("profile-local Gateway state"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("mirrors the root Gateway channel directory"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("distinguish configured credentials"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("env -u HERMES_HOME hermes gateway status"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("Never print token"))
        XCTAssertTrue(HermesIntegration.messagingSetupHint.contains("prefer `hermes gateway start`"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("`hermes send --list`"))
        XCTAssertFalse(HermesIntegration.systemPrompt.contains("send_message"), "a tool no Hermes since 0.17 has")
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("never use it by itself to conclude Telegram cannot connect"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("mirrors the root Gateway channel directory"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("env -u HERMES_HOME hermes gateway status"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("no connected or discovered destinations yet"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("sanitized presence check"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("MTPLXApp on macOS"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("do not recommend sudo"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("systemd"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("do not recommend sudo, systemd, system services, `hermes gateway install`"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("hermes gateway install --system"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("not valid UTF-8"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("Never print token"))
        XCTAssertTrue(HermesIntegration.systemPrompt.contains("explicitly name browser"))
        XCTAssertEqual(environment["HERMES_WORKSPACE"], workspace.path)
        XCTAssertEqual(environment["TERMINAL_CWD"], workspace.path)

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8123,
                apiKey: "",
                hermesWorkspacePath: workspace.path
            )
        )

        XCTAssertEqual(result.profileName, "mtplx")
        XCTAssertEqual(result.baseURL, "http://127.0.0.1:8123/v1")
        XCTAssertEqual(result.modelReference, "mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(result.workspacePath, workspace.path)
        XCTAssertTrue(result.didChange)
        XCTAssertNil(result.configBackupPath)
        XCTAssertNil(result.envBackupPath)
        let configText = try String(contentsOfFile: result.configPath, encoding: .utf8)
        let envText = try String(contentsOfFile: result.envPath, encoding: .utf8)
        XCTAssertTrue(configText.contains("provider: custom"))
        XCTAssertTrue(configText.contains("base_url: 'http://127.0.0.1:8123/v1'"))
        XCTAssertTrue(configText.contains("  - terminal"))
        XCTAssertTrue(configText.contains("  - file"))
        XCTAssertTrue(configText.contains("  - web"))
        XCTAssertTrue(configText.contains("  - browser"))
        XCTAssertFalse(configText.contains("  - messaging"))
        XCTAssertTrue(configText.contains("system_prompt:"))
        XCTAssertTrue(configText.contains("hermes gateway setup"))
        XCTAssertFalse(configText.contains("gateway setup telegram"))
        XCTAssertTrue(configText.contains("env -u HERMES_HOME hermes gateway status"))
        XCTAssertTrue(configText.contains("profile-local Gateway state"))
        XCTAssertTrue(configText.contains("mirrors the root Gateway channel directory"))
        XCTAssertTrue(configText.contains("hermes gateway start"))
        XCTAssertTrue(configText.contains("MTPLXApp on macOS"))
        XCTAssertTrue(configText.contains("do not recommend sudo"))
        XCTAssertTrue(configText.contains("prefer `hermes gateway start`"))
        XCTAssertTrue(configText.contains("hermes gateway install --system"))
        XCTAssertTrue(configText.contains("not valid UTF-8"))
        XCTAssertTrue(configText.contains("hermes send --list"))
        XCTAssertTrue(configText.contains("list"))
        XCTAssertTrue(configText.contains("Never print token"))
        XCTAssertTrue(configText.contains("TELEGRAM_BOT_TOKEN"))
        XCTAssertTrue(configText.contains("TELEGRAM_ALLOWED_USERS"))
        XCTAssertTrue(configText.contains("TELEGRAM_HOME_CHANNEL"))
        XCTAssertTrue(configText.contains("tool_use_enforcement: auto"))
        XCTAssertTrue(configText.contains("cwd: '\(workspace.path)'"))
        XCTAssertTrue(configText.contains("show_reasoning: true"))
        XCTAssertTrue(envText.contains("HERMES_INFERENCE_PROVIDER=custom"))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_REASONING=\"auto\""))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_SHOW_REASONING=1"))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_TOOLSETS=\"terminal,file,web,browser\""))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_MESSAGING_NOTE=\""))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_GATEWAY_STATUS_COMMAND=\"env -u HERMES_HOME hermes gateway status\""))
        XCTAssertTrue(envText.contains("HERMES_MTPLX_GATEWAY_TRUTH_NOTE=\""))
        XCTAssertFalse(envText.contains("'\\''"))
        XCTAssertTrue(envText.contains("hermes gateway setup"))
        XCTAssertFalse(envText.contains("gateway setup telegram"))
        XCTAssertTrue(envText.contains("env -u HERMES_HOME hermes gateway status"))
        XCTAssertTrue(envText.contains("profile-local Gateway state"))
        XCTAssertTrue(envText.contains("mirrors the root Gateway channel directory"))
        XCTAssertTrue(envText.contains("prefer `hermes gateway start`"))
        XCTAssertTrue(envText.contains("hermes send --list"))
        XCTAssertTrue(envText.contains("list"))
        XCTAssertTrue(envText.contains("Never print token"))
        XCTAssertTrue(envText.contains("OPENAI_BASE_URL=\"http://127.0.0.1:8123/v1\""))
        XCTAssertTrue(envText.contains("HERMES_WORKSPACE=\"\(workspace.path)\""))
        XCTAssertFalse(envText.contains("TERMINAL_CWD="), "deprecated .env key must not be written; terminal.cwd in config.yaml carries the workspace")
        XCTAssertTrue(envText.contains("HERMES_SESSION_PLATFORM=\"mtplx-app\""))
        XCTAssertTrue(envText.contains("TELEGRAM_BOT_TOKEN=\"fake-token\""))
        XCTAssertTrue(envText.contains("TELEGRAM_ALLOWED_USERS=\"123,456\""))
        XCTAssertTrue(envText.contains("TELEGRAM_HOME_CHANNEL=\"-10042\""))
        let channelDirectoryText = try String(
            contentsOf: URL(fileURLWithPath: result.profilePath).appendingPathComponent("channel_directory.json"),
            encoding: .utf8
        )
        XCTAssertTrue(channelDirectoryText.contains("launch-room"))
        XCTAssertEqual(integration.discoverProfiles().map(\.name), ["default", "mtplx", "research"])
    }

    // Issue #131: the app regenerated the Hermes profile config from its
    // template on every launch, silently dropping every top-level section
    // it does not own (memory/providers/delegation/…) and user-added child
    // keys such as model.max_tokens. These tests drive the reporter's exact
    // repro through the real sync() path.

    func testHermesSyncPreservesUserConfigSectionsAcrossLaunches() throws {
        let root = temporaryDirectory()
        let hermesHome = root.appendingPathComponent(".hermes", isDirectory: true)
        let workspace = root.appendingPathComponent("ws", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        let integration = HermesIntegration(
            hermesHome: hermesHome,
            environment: ["HOME": root.path, "PATH": "/usr/bin:/bin"],
            terminalCommandURL: root.appendingPathComponent(".mtplx").appendingPathComponent("open-hermes.command")
        )
        let configuration = MTPLXAppConfiguration(
            model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
            host: "127.0.0.1",
            port: 8123,
            apiKey: "",
            hermesWorkspacePath: workspace.path
        )

        // First launch writes the template.
        let first = try integration.sync(configuration: configuration)
        let configURL = URL(fileURLWithPath: first.configPath)

        // The user adds non-template sections and a model override -
        // the issue #131 repro.
        var text = try String(contentsOf: configURL, encoding: .utf8)
        text = text.replacingOccurrences(
            of: "  api_mode: chat_completions\n",
            with: "  api_mode: chat_completions\n  max_tokens: 32768\n"
        )
        text += """
        # external memory (issue #131 repro)
        memory:
          provider: honcho
          workspace: mtplx
        providers:
          openrouter:
            api_key: sk-fake
        """ + "\n"
        try text.write(to: configURL, atomically: true, encoding: .utf8)

        // Next launch must preserve all of it.
        _ = try integration.sync(configuration: configuration)
        let preserved = try String(contentsOf: configURL, encoding: .utf8)
        XCTAssertTrue(preserved.contains("# external memory (issue #131 repro)"))
        XCTAssertTrue(preserved.contains("memory:\n  provider: honcho\n  workspace: mtplx"))
        XCTAssertTrue(preserved.contains("providers:\n  openrouter:\n    api_key: sk-fake"))
        XCTAssertTrue(preserved.contains("  max_tokens: 32768"))

        // A repeat launch with an unchanged configuration must not rewrite
        // the file at all (no rewrite loop, no backup spam).
        let repeated = try integration.sync(configuration: configuration)
        XCTAssertFalse(repeated.didChange)
        XCTAssertNil(repeated.configBackupPath)

        // App-owned keys still update in place while user content survives.
        let moved = MTPLXAppConfiguration(
            model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
            host: "127.0.0.1",
            port: 9001,
            apiKey: "",
            hermesWorkspacePath: workspace.path
        )
        let rewritten = try integration.sync(configuration: moved)
        XCTAssertTrue(rewritten.didChange)
        let final = try String(contentsOf: configURL, encoding: .utf8)
        XCTAssertTrue(final.contains("9001/v1"))
        XCTAssertFalse(final.contains("8123/v1"))
        XCTAssertTrue(final.contains("memory:\n  provider: honcho\n  workspace: mtplx"))
        XCTAssertTrue(final.contains("  max_tokens: 32768"))
    }

    func testHermesMergedConfigOwnsTemplateShapedSections() {
        let template = """
        model:
          default: "m"
          provider: custom
          base_url: "http://127.0.0.1:9001/v1"
        toolsets:
          - terminal
          - file
        display:
          streaming: true
        """ + "\n"
        let existing = """
        # user preamble comment
        model:
          default: "old"
          provider: custom
          base_url: "http://127.0.0.1:8123/v1"
          max_tokens: 32768
          reasoning_effort: "high"
        toolsets:
          - terminal
          - custom-extra
        memory:
          provider: honcho
        """ + "\n"

        let merged = HermesIntegration.mergedConfigYAML(existing: existing, template: template)

        // Preamble comment survives at the top.
        XCTAssertTrue(merged.hasPrefix("# user preamble comment\n"))
        // App-owned model keys come from the template; the user's unknown
        // child key is kept.
        XCTAssertTrue(merged.contains("base_url: \"http://127.0.0.1:9001/v1\""))
        XCTAssertFalse(merged.contains("8123"))
        XCTAssertTrue(merged.contains("  max_tokens: 32768"))
        // reasoning_effort is conditionally app-owned: the template omits
        // it, so a stale line must not be resurrected as user content.
        XCTAssertFalse(merged.contains("reasoning_effort"))
        // Sequence-shaped owned sections are rewritten wholly.
        XCTAssertFalse(merged.contains("custom-extra"))
        // Unknown sections survive verbatim.
        XCTAssertTrue(merged.contains("memory:\n  provider: honcho"))
        // The merge is idempotent.
        XCTAssertEqual(
            HermesIntegration.mergedConfigYAML(existing: merged, template: template),
            merged
        )
    }

    func testHermesMergedConfigWithoutExistingFileIsTemplate() {
        let template = "model:\n  default: \"m\"\n"
        XCTAssertEqual(
            HermesIntegration.mergedConfigYAML(existing: nil, template: template),
            template
        )
        XCTAssertEqual(
            HermesIntegration.mergedConfigYAML(existing: "  \n", template: template),
            template
        )
    }

    func testHermesIntegrationSurfacesInvalidMessagingEnvWarning() throws {
        let root = temporaryDirectory()
        let hermesHome = root.appendingPathComponent(".hermes", isDirectory: true)
        try FileManager.default.createDirectory(at: hermesHome, withIntermediateDirectories: true)
        try Data([0x48, 0x9d, 0x49]).write(to: hermesHome.appendingPathComponent(".env"))
        let integration = HermesIntegration(
            hermesHome: hermesHome,
            environment: [
                "HOME": root.path,
                "PATH": "/usr/bin:/bin",
            ],
            terminalCommandURL: root.appendingPathComponent(".mtplx").appendingPathComponent("open-hermes.command")
        )

        let environment = integration.launchEnvironment(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 8123,
                apiKey: "",
                hermesWorkspacePath: root.path
            )
        )

        XCTAssertTrue(environment["HERMES_MTPLX_MESSAGING_WARNINGS"]?.contains("invalid UTF-8") == true)
    }

    func testHermesReadyStatusSurfacesUpdateCommand() throws {
        let status = HermesInstallStatus.ready(
            executablePath: "/usr/local/bin/hermes",
            versionSummary: "Hermes Agent v0.5.0",
            updateSummary: "Update available: 7163 commits behind - run 'hermes update'"
        )

        XCTAssertEqual(status.updateCommand, "hermes update")
    }

    func testHermesInstallStatusChecksGatewayOutsideProfileHome() async throws {
        let fakeHermes = try makeExecutable(
            named: "hermes",
            body: """
            #!/bin/sh
            if [ "$1" = "--version" ]; then
              echo "Hermes Agent v0.5.0"
              exit 0
            fi
            if [ "$1" = "chat" ] && [ "$2" = "--help" ]; then
              echo "--query"
              echo "--source"
              exit 0
            fi
            if [ "$1" = "gateway" ] && [ "$2" = "status" ]; then
              if [ -n "$HERMES_HOME" ]; then
                echo "profile HERMES_HOME leaked into gateway status"
                exit 9
              fi
              echo "Gateway service is loaded"
              echo '{ "PID" = 42; };'
              exit 0
            fi
            echo ok
            """
        )
        let root = temporaryDirectory()
        let integration = HermesIntegration(
            hermesHome: root.appendingPathComponent(".hermes", isDirectory: true),
            environment: [
                "HOME": root.path,
                "PATH": fakeHermes.deletingLastPathComponent().path,
                "HERMES_HOME": root.appendingPathComponent(".hermes/profiles/mtplx").path,
            ]
        )

        let status = await integration.installStatus()

        XCTAssertEqual(status.kind, .ready)
        XCTAssertEqual(status.gatewayHealth, .healthy)
        XCTAssertEqual(status.gatewaySummary, "Gateway service loaded; PID 42")
    }

    func testHermesGatewayStatusClassifiesStaleLaunchAgent() throws {
        let output = """
        Launchd plist: /Users/tester/Library/LaunchAgents/ai.hermes.gateway.plist
        Service definition is stale relative to the current Hermes install
          Run: hermes gateway start
        Gateway service is loaded
        {
            "PID" = 1374;
        };
        """

        XCTAssertEqual(HermesIntegration.gatewayHealth(fromStatusOutput: output), .warning)
        XCTAssertTrue(HermesIntegration.gatewayWarnings(fromStatusOutput: output).first?.contains("hermes gateway start") == true)
        let status = HermesInstallStatus.ready(
            executablePath: "/usr/local/bin/hermes",
            versionSummary: "Hermes Agent v0.5.0",
            gatewaySummary: "service definition stale",
            gatewayHealth: .warning
        )
        XCTAssertTrue(status.gatewayNeedsRepair)
    }

    func testHermesGatewayRepairStartsGatewayAndRefreshesStatus() async throws {
        let fakeHermes = try makeExecutable(
            named: "hermes",
            body: """
            #!/bin/sh
            if [ "$1" = "gateway" ] && [ -n "$HERMES_HOME" ]; then
              echo "profile HERMES_HOME leaked into gateway repair"
              exit 9
            fi
            if [ "$1" = "gateway" ] && [ "$2" = "start" ]; then
              echo "Gateway service loaded"
              exit 0
            fi
            if [ "$1" = "gateway" ] && [ "$2" = "status" ]; then
              echo "Gateway service is loaded"
              echo '{ "PID" = 42; };'
              exit 0
            fi
            echo ok
            """
        )
        let root = temporaryDirectory()
        let integration = HermesIntegration(
            hermesHome: root.appendingPathComponent(".hermes", isDirectory: true),
            environment: [
                "HOME": root.path,
                "PATH": fakeHermes.deletingLastPathComponent().path,
                "HERMES_HOME": root.appendingPathComponent(".hermes/profiles/mtplx").path,
            ]
        )

        let result = try await integration.repairGateway()

        XCTAssertEqual(result.startSummary, "Gateway service loaded")
        XCTAssertEqual(result.statusSummary, "Gateway service loaded; PID 42")
        XCTAssertEqual(result.statusHealth, .healthy)
    }

    func testHermesIntegrationLaunchCommandUsesProfileChatAndToolset() throws {
        let command = HermesIntegration.launchCommand(
            for: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed"
        )

        XCTAssertTrue(command.contains("'hermes' -p 'mtplx' chat"))
        XCTAssertTrue(command.contains("--model 'mtplx-qwen36-27b-optimized-speed'"))
        // Hermes 1.x refuses to start with a group or a source it does not know.
        XCTAssertTrue(command.contains("--toolsets 'terminal,file,web,browser' "))
        XCTAssertTrue(command.contains("--yolo"))
        XCTAssertTrue(command.contains("--source 'cli'"))
    }

    func testOnlyAHermesChatThisAppOpenedCountsAsOne() {
        let chat = "-p mtplx chat --model mtplx-qwen36-27b-optimized-speed --toolsets terminal,file,web,browser --yolo"
        let hermes = "/Users/tester/.local/bin/hermes"
        let python = "/Users/tester/.hermes/hermes-agent/venv/bin/python3"
        // As `ps` shows Hermes 1.1: the whole start script, its line ends as \012.
        let startScript = #"/Users/tester/.hermes/tools/python-3.14.9/bin/python3 -I -c import os, re, sys\012from hermes_cli.main import main\012sys.exit(main())\012"#
        for opened in [
            "\(hermes) \(chat) --source cli",
            "\(python) \(hermes) \(chat) --source cli",
            "\(startScript) \(chat) --source cli",
            "\(python) \(hermes) \(chat) --source mtplx-app",  // by MTPLX 3.1
        ] {
            XCTAssertTrue(HermesIntegration.isAppLaunchedTerminalAgentCommand(opened), opened)
        }
        for other in [
            "\(hermes) \(chat)",  // `mtplx start hermes`
            "\(hermes) -p personal chat --source cli",
            "\(python) -m hermes_cli.main --profile default gateway run --quiet",
            #"/bin/zsh -lc ps -axo pid=,command= | grep "hermes -p mtplx chat --yolo --source cli""#,
            "",
        ] {
            XCTAssertFalse(HermesIntegration.isAppLaunchedTerminalAgentCommand(other), other)
        }
    }

    /// The KV cache width reaches the daemon as `--kv-quant`, the flag
    /// `mtplx serve` documents, never as a private environment variable:
    /// an app launch and a typed launch must read the same.
    func testCommandBuilderSendsKVQuantAsAFlagNeverAsAnEnvironmentVariable() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        for model in [
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
        ] {
            for width in ["q8", "q4"] {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: model,
                        profile: "turbo",
                        pagedKVQuantization: width,
                        modelControlsMode: "advanced"
                    ),
                    target: .openCode
                )
                XCTAssertTrue(command.arguments.containsInOrder(["--kv-quant", width]), "\(model) \(width)")
                XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_KV_QUANT"], "\(model) \(width)")
            }
        }
    }

    /// In Simple mode a stored width is kept in the file and not sent: the
    /// engine keeps its own. A model without a quantized KV lane never gets
    /// the flag. (Off picked in Advanced is stated outright; see
    /// `testKVQuantOffIsStatedInAdvancedModeAndLeftToTheEngineInSimple`.)
    func testCommandBuilderSendsNoKVQuantInSimpleModeOrOnAModelWithoutTheLane() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let qwen38 = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        let cases: [(String, MTPLXAppConfiguration)] = [
            ("off stored, Simple mode", MTPLXAppConfiguration(
                executablePath: fake.path, model: qwen38, pagedKVQuantization: "off", modelControlsMode: "simple"
            )),
            ("q8 stored, Simple mode", MTPLXAppConfiguration(
                executablePath: fake.path, model: qwen38, pagedKVQuantization: "q8", modelControlsMode: "simple"
            )),
            ("q8 on Flash-Next", MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                pagedKVQuantization: "q8",
                modelControlsMode: "advanced"
            )),
        ]
        for (name, configuration) in cases {
            let command = try builder.buildServeCommand(configuration: configuration, target: .openCode)
            XCTAssertFalse(command.arguments.contains("--kv-quant"), name)
            XCTAssertNil(command.environment["MTPLX_VLLM_METAL_PAGED_KV_QUANT"], name)
        }
    }

    func testOfficialModelCatalogIncludesOptimizedQuality() throws {
        let quality = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-27b-optimized-quality")
        )

        XCTAssertEqual(quality.id, "optimized-quality")
        XCTAssertEqual(quality.displayName, "Qwen 3.6 27B Optimized Quality")
        XCTAssertEqual(quality.shortName, "Qwen 3.6 27B Optimized Quality")
        XCTAssertEqual(
            MTPLXModelOption.displayName(
                for: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality"
            ),
            "Qwen 3.6 27B Optimized Quality"
        )
        XCTAssertTrue(
            quality.matches("/tmp/Qwen3.6-27B-MTPLX-Optimized-Quality")
        )
        XCTAssertTrue(
            MTPLXModelOption.officialCatalog.contains { $0.id == "optimized-speed" }
        )
    }

    func testOfficialModelCatalogIncludesQwen359BOptimizedSpeed() throws {
        let qwen9b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen35-9b-optimized-speed")
        )

        XCTAssertEqual(qwen9b.id, "qwen35-9b-optimized-speed")
        XCTAssertEqual(qwen9b.hfModelID, "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed")
        XCTAssertEqual(qwen9b.displayName, "Qwen 3.5 9B Optimized Speed")
        XCTAssertEqual(qwen9b.shortName, "Qwen 3.5 9B Optimized Speed")
        XCTAssertTrue(
            qwen9b.matches(
                "/Users/tester/Documents/MTPLX/models/Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI"
            )
        )
        XCTAssertEqual(
            MTPLXModelOption.displayName(
                for: "/Users/tester/Documents/MTPLX/models/Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-OfficialCLI"
            ),
            "Qwen 3.5 9B Optimized Speed"
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen9b.resolvedReference), "qwen3_5")
    }

    func testOfficialModelCatalogIncludesQwen359BOptimizedSpeedFP16() throws {
        let qwen9b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen35-9b-optimized-speed-fp16")
        )

        XCTAssertEqual(qwen9b.id, "qwen35-9b-optimized-speed-fp16")
        XCTAssertEqual(qwen9b.hfModelID, "Youssofal/Qwen3.5-9B-MTPLX-Optimized-Speed-FP16")
        XCTAssertEqual(qwen9b.displayName, "Qwen 3.5 9B Optimized Speed FP16")
        XCTAssertEqual(qwen9b.shortName, "Qwen 3.5 9B Optimized Speed FP16")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen9b.resolvedReference), "qwen3_5")
    }

    func testOfficialModelCatalogIncludesGemmaOptimizedSpeed() throws {
        let gemma = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx/gemma4-mtplx-optimized-speed")
        )

        XCTAssertEqual(gemma.id, "gemma4-optimized-speed")
        XCTAssertEqual(gemma.hfModelID, "Youssofal/Gemma4-MTPLX-Optimized-Speed")
        XCTAssertEqual(gemma.displayName, "Gemma 4 31B Optimized Speed")
        XCTAssertEqual(gemma.shortName, "Gemma 4 31B Optimized Speed")
        XCTAssertTrue(gemma.matches("/tmp/Gemma4-MTPLX-Optimized-Speed"))
        XCTAssertEqual(
            MTPLXModelOption.displayName(for: "gemma4-mtplx-optimized-speed"),
            "Gemma 4 31B Optimized Speed"
        )
    }

    func testOfficialModelCatalogIncludesQwen36ThirtyFiveBOptimizedSpeed() throws {
        let qwen35b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-35b-a3b-optimized-speed")
        )

        XCTAssertEqual(qwen35b.id, "qwen36-35b-a3b-optimized-speed")
        XCTAssertEqual(qwen35b.hfModelID, "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed")
        XCTAssertEqual(qwen35b.displayName, "Qwen 3.6 35B-A3B Optimized Speed")
        XCTAssertEqual(qwen35b.shortName, "Qwen 3.6 35B-A3B Optimized Speed")
        XCTAssertTrue(
            qwen35b.matches(
                "/Users/tester/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe"
            )
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen35b.resolvedReference), "qwen3_6")
    }

    func testOfficialModelCatalogIncludesQwen36ThirtyFiveBOptimizedSpeedFP16() throws {
        let qwen35b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-35b-a3b-optimized-speed-fp16")
        )

        XCTAssertEqual(qwen35b.id, "qwen36-35b-a3b-optimized-speed-fp16")
        XCTAssertEqual(qwen35b.hfModelID, "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16")
        XCTAssertEqual(qwen35b.displayName, "Qwen 3.6 35B-A3B Optimized Speed FP16")
        XCTAssertEqual(qwen35b.shortName, "Qwen 3.6 35B-A3B Optimized Speed FP16")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen35b.resolvedReference), "qwen3_6")
    }

    func testOfficialModelCatalogIncludesQwen36ThirtyFiveBOptimizedBalance() throws {
        let qwen35b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-35b-a3b-optimized-balance")
        )

        XCTAssertEqual(qwen35b.id, "qwen36-35b-a3b-optimized-balance")
        XCTAssertEqual(qwen35b.hfModelID, "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance")
        XCTAssertEqual(qwen35b.displayName, "Qwen 3.6 35B-A3B Optimized Balance")
        XCTAssertEqual(qwen35b.shortName, "Qwen 3.6 35B-A3B Optimized Balance")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen35b.resolvedReference), "qwen3_6")
    }

    func testOfficialModelCatalogIncludesQwen36ThirtyFiveBOptimizedBalanceFP16() throws {
        let qwen35b = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-35b-a3b-optimized-balance-fp16")
        )

        XCTAssertEqual(qwen35b.id, "qwen36-35b-a3b-optimized-balance-fp16")
        XCTAssertEqual(qwen35b.hfModelID, "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16")
        XCTAssertEqual(qwen35b.displayName, "Qwen 3.6 35B-A3B Optimized Balance FP16")
        XCTAssertEqual(qwen35b.shortName, "Qwen 3.6 35B-A3B Optimized Balance FP16")
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwen35b.resolvedReference), "qwen3_6")
    }

    func testDefaultAppModelIsPortableHuggingFaceReference() throws {
        let hardware = DetectedHardware(chipName: "Apple M5", appleSiliconGeneration: "m5", unifiedMemoryBytes: 128 * 1_073_741_824)
        let model = MTPLXAppConfiguration.defaultLocalModelPath(for: hardware)

        // Qwen 4 35B-A3B Optimized Quality leads every tier from 64 GiB (MTPLX 3),
        // so it is the fresh-install default on a 128 GB Mac.
        XCTAssertEqual(model, "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality")
        XCTAssertFalse(model.contains("/Users/"))
        XCTAssertFalse(model.contains("Documents/MTPLX"))
    }

    func testAppConfigurationCompatibleTunedDepthMatchesQwen35BLocalPath() throws {
        let tunedAt = Date(timeIntervalSince1970: 1_780_000_000)
        let config = MTPLXAppConfiguration(
            model: "/Users/tester/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Official4-CyanKiwiMTP-CleanRecipe",
            tunedControlRecord: TunedControlRecord(
                modelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                modelFamily: "qwen3_6",
                backendID: "qwen3_next",
                controlField: "depth",
                controlValue: 1,
                candidates: ["AR", "D1", "D2", "D3"],
                tunedAt: tunedAt
            )
        )

        XCTAssertEqual(config.compatibleTunedDepth(), 1)
    }

    func testAppConfigurationCompatibleTunedDepthDoesNotLeakAcrossModels() throws {
        let tunedAt = Date(timeIntervalSince1970: 1_780_000_000)
        let record = TunedControlRecord(
            modelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
            modelFamily: "qwen3_6",
            backendID: "qwen3_next",
            controlField: "depth",
            controlValue: 2,
            candidates: ["AR", "D1", "D2", "D3"],
            tunedAt: tunedAt
        )
        let qwen27B = MTPLXAppConfiguration(
            model: "/Users/tester/.mtplx/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
            tunedControlRecord: record
        )
        let gemmaLegacy = MTPLXAppConfiguration(
            model: "/tmp/Gemma4-MTPLX-Optimized-Speed",
            lastTunedDepth: 2
        )

        XCTAssertNil(qwen27B.compatibleTunedDepth())
        XCTAssertNil(gemmaLegacy.compatibleTunedDepth())
    }

    func testAppConfigurationCompatibleTunedControlMatchesGemmaBlock() throws {
        let tunedAt = Date(timeIntervalSince1970: 1_780_000_000)
        let config = MTPLXAppConfiguration(
            model: "/tmp/Gemma4-MTPLX-Optimized-Speed",
            tunedControlRecord: TunedControlRecord(
                modelID: "Youssofal/Gemma4-MTPLX-Optimized-Speed",
                modelFamily: "gemma4",
                backendID: "gemma4_assistant",
                controlField: "draft_block_size",
                controlValue: 6,
                candidates: ["AR", "Block 2", "Block 3", "Block 4", "Block 5", "Block 6", "Block 7", "Block 8"],
                tunedAt: tunedAt
            )
        )

        XCTAssertEqual(config.compatibleTunedControlValue(controlField: "draft_block_size"), 6)
        XCTAssertNil(config.compatibleTunedDepth())
    }

    func testAppConfigurationSavesPostDownloadTuneByModelAlias() throws {
        let localPath = "/tmp/Example--Qwen3.6-Downloaded"
        let repoID = "Example/Qwen3.6-Downloaded"
        var config = MTPLXAppConfiguration(model: localPath, generationMode: "ar", loadMTP: false)

        config.saveTuneResult(
            modelPath: localPath,
            repoID: repoID,
            family: "qwen3_6",
            result: TuneResult(
                bestCandidate: .d1,
                bestDepth: 1,
                bestTokS: 70,
                bestMultiplierVsAR: 1.2,
                allCandidates: [
                    TuneCandidateResult(candidate: .ar, tokS: 58, multiplierVsAR: 1, acceptanceByDepth: []),
                    TuneCandidateResult(candidate: .d1, tokS: 70, multiplierVsAR: 1.2, acceptanceByDepth: [0.82]),
                ]
            )
        )

        XCTAssertEqual(config.generationMode, "mtp")
        XCTAssertTrue(config.loadMTP)
        XCTAssertEqual(config.compatibleTunedDepth(), 1)

        config.model = repoID
        XCTAssertEqual(config.compatibleTunedDepth(), 1)
    }

    func testAppConfigurationPostDownloadTuneDoesNotAutoPromoteARWinner() throws {
        var config = MTPLXAppConfiguration(
            model: "/tmp/Example--Qwen3.6-Downloaded",
            generationMode: "ar",
            loadMTP: false
        )

        config.saveTuneResult(
            modelPath: config.model,
            repoID: "Example/Qwen3.6-Downloaded",
            family: "qwen3_6",
            result: TuneResult(
                bestCandidate: .ar,
                bestDepth: 0,
                bestTokS: 132,
                bestMultiplierVsAR: 1,
                allCandidates: [
                    TuneCandidateResult(candidate: .ar, tokS: 132, multiplierVsAR: 1, acceptanceByDepth: []),
                    TuneCandidateResult(candidate: .d1, tokS: 91, multiplierVsAR: 0.69, acceptanceByDepth: [0.83]),
                    TuneCandidateResult(candidate: .d2, tokS: 99, multiplierVsAR: 0.75, acceptanceByDepth: [0.82, 0.54]),
                ]
            )
        )

        XCTAssertEqual(config.generationMode, "mtp")
        XCTAssertTrue(config.loadMTP)
        XCTAssertEqual(config.compatibleTunedDepth(), 2)
    }

    func testOnboardingQwen36ThirtyFiveBResolvesToTuneableCuratedModel() throws {
        let state = OnboardingFeatureState(
            step: .modelPick,
            pick: .curatedQwen35BSpeed
        )

        let model = try XCTUnwrap(state.resolvedModel)
        XCTAssertEqual(model.id, "qwen36-35b-a3b-optimized-speed")
        XCTAssertEqual(state.resolvedRepoID, "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed")
        XCTAssertEqual(state.resolvedModelFamily, "qwen3_6")
        XCTAssertTrue(state.supportsTune)
        XCTAssertTrue(model.supportsOnboardingTune)
        XCTAssertTrue(state.canAdvance)
    }

    func testOfficialModelCatalogExcludesStep37FlashMTPLX() throws {
        XCTAssertNil(MTPLXModelOption.option(matching: "stepfun-step37-flash"))
        XCTAssertNil(MTPLXModelOption.option(matching: "StepFun/Step-3.7-Flash-MTPLX-step3p5"))
        XCTAssertFalse(MTPLXModelOption.officialCatalog.contains { option in
            option.id.contains("step")
                || option.hfModelID.localizedCaseInsensitiveContains("StepFun")
        })
    }

    func testFourBPairCarriesModernTierMarkerSoInstalledCopiesStayVisible() throws {
        // The picker's installed-override hides any official entry whose
        // recommendedFor is empty (the orphan-protection that hid the broken
        // 4B). All official 4B entries must carry the modern tier marker or an
        // installed copy is invisible on big-RAM Macs (2026-07-19 bug).
        let speedV2 = try XCTUnwrap(MTPLXModelOption.option(matching: "qwen35-4b-optimized-speed-v2"))
        let speedV2FP16 = try XCTUnwrap(MTPLXModelOption.option(matching: "qwen35-4b-optimized-speed-v2-fp16"))
        let speed = try XCTUnwrap(MTPLXModelOption.option(matching: "qwen35-4b-optimized-speed"))
        let quality = try XCTUnwrap(MTPLXModelOption.option(matching: "qwen35-4b-optimized-quality"))

        XCTAssertEqual(speedV2.recommendedFor, [.modernApple])
        XCTAssertEqual(speedV2FP16.recommendedFor, [.legacyApple])
        XCTAssertEqual(speed.recommendedFor, [.modernApple])
        XCTAssertEqual(quality.recommendedFor, [.modernApple])
        // Unknown hardware lists the big models first and the 4B trio last.
        XCTAssertEqual(
            Array(MTPLXModelOption.recommendedCatalogIDs(for: nil).suffix(3)),
            [speedV2.id, speed.id, quality.id]
        )
    }

    func testFreshLegacySmallMemoryCatalogLeadsWith9BFP16AndOffersFourBPair() throws {
        let m2 = DetectedHardware(
            chipName: "Apple M2",
            appleSiliconGeneration: "m2",
            unifiedMemoryBytes: 16 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m2,
            includeInstalledOverrides: false
        ).map(\.id)

        // The 9B FP16 leads; 4B V2 FP16 leads the 4B tail ahead of the original
        // 4B pair on M1 and M2 Macs.
        XCTAssertEqual(ids, [
            "qwen35-9b-optimized-speed-fp16",
            "qwen35-4b-optimized-speed-v2-fp16",
            "qwen35-4b-optimized-speed",
            "qwen35-4b-optimized-quality",
        ])
        XCTAssertFalse(ids.contains("qwen35-9b-optimized-speed"))
        XCTAssertFalse(ids.contains { $0.contains("step") })
    }

    func testFreshLegacyLargeMemoryCatalogRoutesQualityToFP16Sibling() throws {
        // The M1/M2 quality pick resolves the Quality-FP16 sibling
        // (2.0.1, 2026-07-07) - same policy as the speed lane.
        let m2 = DetectedHardware(
            chipName: "Apple M2 Ultra",
            appleSiliconGeneration: "m2",
            unifiedMemoryBytes: 64 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m2,
            includeInstalledOverrides: false
        ).map(\.id)

        // Qwen 4 35B-A3B leads as its FP16 siblings (Optimized Speed #1 on 64 GiB,
        // with Bare Speed next and Optimized Quality listed below as a tight fit),
        // then Mistral 5 Nano Bare Speed, whose experts partly stay on the SSD here,
        // the Inkling 2 Mini and Qwen 3.8 FP16 trios, the 3.6 lane and the 4B pair.
        XCTAssertEqual(ids, [
            "qwen4-35b-a3b-optimized-speed-fp16",
            "qwen4-35b-a3b-bare-speed-fp16",
            "qwen4-35b-a3b-optimized-quality-fp16",
            "mistral5-nano-bare-speed-fp16",
            "inkling2-mini-bare-speed-fp16",
            "inkling2-mini-optimized-speed-fp16",
            "inkling2-mini-optimized-quality-fp16",
            "qwen38-27b-optimized-speed-fp16",
            "qwen38-27b-bare-speed-fp16",
            "qwen38-27b-optimized-quality-fp16",
            "optimized-speed-fp16",
            "optimized-quality-fp16",
            "qwen36-35b-a3b-optimized-speed-fp16",
            "qwen36-35b-a3b-optimized-balance-fp16",
            "gemma4-optimized-speed",
            "qwen35-9b-optimized-speed-fp16",
            "qwen35-4b-optimized-speed-v2-fp16",
            "qwen35-4b-optimized-speed",
            "qwen35-4b-optimized-quality",
        ])
        XCTAssertFalse(ids.contains("inkling2-mini-bare-speed"))
        XCTAssertFalse(ids.contains("optimized-quality"))
        XCTAssertFalse(ids.contains("qwen38-27b-optimized-speed"))
    }

    func testFreshLegacy32GiBCatalogLeadsWithInklingFP16AndDropsQualityFP16() throws {
        // A 32 GiB M1/M2 keeps Optimized Speed FP16 (25 GiB peak) and Bare
        // Speed FP16 (20 GiB) but not Optimized Quality FP16 (33 GiB peak).
        let m1 = DetectedHardware(
            chipName: "Apple M1 Max",
            appleSiliconGeneration: "m1",
            unifiedMemoryBytes: 32 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m1,
            includeInstalledOverrides: false
        ).map(\.id)

        // Inkling 2 Mini Bare Speed FP16 leads at 32 GiB (MTPLX 3), Qwen 3.8
        // Optimized Speed FP16 follows, then the rest of both trios and Qwen 4
        // 35B-A3B Bare Speed FP16 as a tight fit.
        XCTAssertEqual(Array(ids.prefix(6)), [
            "inkling2-mini-bare-speed-fp16",
            "qwen38-27b-optimized-speed-fp16",
            "inkling2-mini-optimized-speed-fp16",
            "inkling2-mini-optimized-quality-fp16",
            "qwen38-27b-bare-speed-fp16",
            "qwen4-35b-a3b-bare-speed-fp16",
        ])
        XCTAssertFalse(ids.contains("qwen38-27b-optimized-quality-fp16"))
        XCTAssertFalse(ids.contains("qwen38-27b-optimized-speed"))
    }

    func testQwen38FP16SiblingsMirrorParentsAndResolveOnLegacySilicon() throws {
        for base in ["qwen38-27b-bare-speed", "qwen38-27b-optimized-speed", "qwen38-27b-optimized-quality"] {
            let parent = try XCTUnwrap(MTPLXModelOption.option(matching: base))
            let sibling = try XCTUnwrap(MTPLXModelOption.option(matching: "mtplx-\(base)-fp16"))
            XCTAssertEqual(sibling.id, "\(base)-fp16")
            XCTAssertEqual(sibling.hfModelID, parent.hfModelID + "-FP16")
            XCTAssertEqual(sibling.peakMemoryGiB, parent.peakMemoryGiB)
            XCTAssertEqual(sibling.recommendedFor, [.legacyApple])
            XCTAssertEqual(parent.recommendedFor, [.modernApple])
            XCTAssertTrue(sibling.detail.contains("FP16 build for M1 and M2 Macs"))
        }
        // The OpenCode config names the id the server advertises for the sibling.
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed-FP16"),
            "mtplx-qwen38-27b-optimized-speed-fp16"
        )
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "/Users/example/.mtplx/models/Youssofal--Qwen3.8-27B-MTPLX-Bare-Speed-FP16"),
            "mtplx-qwen38-27b-bare-speed-fp16"
        )
        XCTAssertEqual(
            OpenCodeIntegration.modelID(for: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality"),
            "mtplx-qwen38-27b-optimized-quality"
        )
    }

    func testOpenCodeOutputLimitReservesHalfTheWindow() {
        // Issue #480: OpenCode reserves the output limit out of the context
        // before deciding whether the conversation still fits; equal numbers
        // left a zero-token window on small seats.
        XCTAssertEqual(OpenCodeIntegration.outputLimit(forContextWindow: 8_192), 4_096)
        XCTAssertEqual(OpenCodeIntegration.outputLimit(forContextWindow: 32_768), 16_384)
        XCTAssertEqual(OpenCodeIntegration.outputLimit(forContextWindow: 262_144), 32_000)
        XCTAssertEqual(OpenCodeIntegration.outputLimit(forContextWindow: 1), 1)
    }

    func testOfficialModelCatalogIncludesOptimizedQualityFP16() throws {
        let quality = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen36-27b-optimized-quality-fp16")
        )
        XCTAssertEqual(quality.id, "optimized-quality-fp16")
        XCTAssertEqual(
            quality.hfModelID,
            "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality-FP16"
        )
        XCTAssertTrue(quality.recommendedFor.contains(.legacyApple))
    }

    func testOfficialModelCatalogIncludesQwen38BareSpeed() throws {
        let bare = try XCTUnwrap(
            MTPLXModelOption.option(matching: "mtplx-qwen38-27b-bare-speed")
        )

        XCTAssertEqual(bare.id, "qwen38-27b-bare-speed")
        XCTAssertEqual(bare.hfModelID, "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed")
        XCTAssertEqual(bare.displayName, "Qwen 3.8 27B Bare Speed")
        XCTAssertEqual(bare.shortName, "Qwen 3.8 27B Bare Speed")
        XCTAssertTrue(bare.recommendedFor.contains(.modernApple))
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: bare.hfModelID), "qwen3_8")
    }

    func testFreshModernSmallMemoryCatalogLeadsWithMiMoAndOffersFourBPair() throws {
        // The 16 GB tier leads with the 9B class, MiMo first (MTPLX 3), then
        // Bonsai and both 4B lanes.
        let m5 = DetectedHardware(
            chipName: "Apple M5",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 16 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m5,
            includeInstalledOverrides: false
        ).map(\.id)

        XCTAssertEqual(ids, [
            "mimo-v26-qwen-9b-optimized-speed",
            "qwen35-9b-optimized-speed",
            "bonsai-2-27b-optimized-speed",
            "qwen35-4b-optimized-speed-v2",
            "qwen35-4b-optimized-speed",
            "qwen35-4b-optimized-quality",
        ])
        XCTAssertFalse(ids.contains("qwen35-9b-optimized-speed-fp16"))
        XCTAssertFalse(ids.contains { $0.contains("step") })
    }

    func testFreshModernMidMemoryCatalogShowsStrongOptionsWithFourBTail() throws {
        let m5 = DetectedHardware(
            chipName: "Apple M5 Pro",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 32 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m5,
            includeInstalledOverrides: false
        ).map(\.id)

        // 32 GiB: Inkling 2 Mini Bare Speed leads (MTPLX 3), Qwen 3.8 Optimized
        // Speed follows, and Qwen 4 35B-A3B Bare Speed sits right below Inkling/27B
        // as a tight fit; the memory filter hides Qwen 3.8 Optimized Quality
        // (33 GiB peak) and the heavier Qwen 4 tiers on this tier.
        XCTAssertEqual(ids, [
            "inkling2-mini-bare-speed",
            "qwen38-27b-optimized-speed",
            "inkling2-mini-optimized-speed",
            "inkling2-mini-optimized-quality",
            "qwen38-27b-bare-speed",
            "qwen4-35b-a3b-bare-speed",
            "optimized-speed-v2",
            "optimized-speed",
            "mimo-v26-qwen-9b-optimized-speed",
            "qwen35-9b-optimized-speed",
            "gemma4-optimized-speed",
            "qwen36-35b-a3b-optimized-speed",
            "optimized-quality",
            "bonsai-2-27b-optimized-speed",
            "qwen35-4b-optimized-speed-v2",
            "qwen35-4b-optimized-speed",
            "qwen35-4b-optimized-quality",
        ])
        XCTAssertFalse(ids.contains { $0.hasSuffix("-fp16") })
        XCTAssertFalse(ids.contains { $0.contains("step") })
    }

    func testFreshModern36GiBCatalogLeadsWithQwen4BareSpeed() throws {
        let m5 = DetectedHardware(
            chipName: "Apple M5 Pro",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 36 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m5,
            includeInstalledOverrides: false
        ).map(\.id)

        // 36 GiB: Qwen 4 35B-A3B Bare Speed leads (MTPLX 3; its n-gram table
        // streams from SSD), then Inkling 2 Mini Bare Speed and the Qwen 3.8
        // trio, whose Optimized Quality (33 GiB peak) now fits.
        XCTAssertEqual(Array(ids.prefix(8)), [
            "qwen4-35b-a3b-bare-speed",
            "inkling2-mini-bare-speed",
            "qwen38-27b-optimized-speed",
            "inkling2-mini-optimized-speed",
            "inkling2-mini-optimized-quality",
            "qwen38-27b-bare-speed",
            "qwen38-27b-optimized-quality",
            "optimized-speed-v2",
        ])
    }

    func testFreshModernLargeMemoryCatalogUnlocksBalanceWithoutFP16Siblings() throws {
        let m5 = DetectedHardware(
            chipName: "Apple M5 Max",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 128 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m5,
            includeInstalledOverrides: false
        ).map(\.id)

        // Qwen 4 35B-A3B leads; the Flash-Next pair that fits a 128 GB Mac
        // (78 and 87 GiB) rides between its Optimized Speed and Bare Speed.
        // Mistral 5 Nano comes right behind them.
        XCTAssertEqual(ids, [
            "qwen4-35b-a3b-optimized-quality",
            "qwen4-35b-a3b-optimized-speed",
            "flash-next-bare-speed",
            "flash-next-optimized-speed",
            "qwen4-35b-a3b-bare-speed",
            "mistral5-nano-optimized-speed",
            "mistral5-nano-bare-speed",
            "mistral5-nano-optimized-quality",
            "inkling2-mini-bare-speed",
            "inkling2-mini-optimized-speed",
            "inkling2-mini-optimized-quality",
            "qwen38-27b-optimized-speed",
            "qwen38-27b-bare-speed",
            "qwen38-27b-optimized-quality",
            "optimized-speed-v2",
            "optimized-speed",
            "optimized-quality",
            "qwen36-35b-a3b-optimized-speed",
            "qwen36-35b-a3b-optimized-balance",
            "gemma4-optimized-speed",
            "mimo-v26-qwen-9b-optimized-speed",
            "qwen35-9b-optimized-speed",
            "bonsai-2-27b-optimized-speed",
            "qwen35-4b-optimized-speed-v2",
            "qwen35-4b-optimized-speed",
            "qwen35-4b-optimized-quality",
        ])
        XCTAssertFalse(ids.contains("qwen36-35b-a3b-optimized-speed-fp16"))
        XCTAssertFalse(ids.contains("qwen36-35b-a3b-optimized-balance-fp16"))
        XCTAssertFalse(ids.contains { $0.contains("step") })
    }

    func testFreshModernLargeMemoryOnboardingIDsCarryFlashNextPairInsideTheQwen4Lead() throws {
        let m5 = DetectedHardware(
            chipName: "Apple M5 Max",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 128 * 1_073_741_824
        )

        let ids = MTPLXModelOption.recommendedCatalogIDs(for: m5)

        // First-run onboarding builds its recommendation rows straight
        // from this id stream (no peak-memory pre-filter), so the
        // Flash-Next pair must ride inside the Qwen 4 lead here too,
        // with Mistral 5 Nano right behind it.
        XCTAssertEqual(Array(ids.prefix(8)), [
            "qwen4-35b-a3b-optimized-quality",
            "qwen4-35b-a3b-optimized-speed",
            "flash-next-bare-speed",
            "flash-next-optimized-speed",
            "qwen4-35b-a3b-bare-speed",
            "mistral5-nano-optimized-speed",
            "mistral5-nano-bare-speed",
            "mistral5-nano-optimized-quality",
        ])
    }

    func testCurrentModelStaysVisibleEvenWhenHardwareWouldHideIt() throws {
        let m5 = DetectedHardware(
            chipName: "Apple M5",
            appleSiliconGeneration: "m5",
            unifiedMemoryBytes: 16 * 1_073_741_824
        )

        let ids = MTPLXModelOption.hardwareAwareOfficialCatalog(
            hardware: m5,
            currentModel: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
            includeInstalledOverrides: false
        ).map(\.id)

        XCTAssertTrue(ids.contains("qwen36-35b-a3b-optimized-balance"))
    }

    func testModelInstallDetectionAcceptsGemmaAssistantPairBundle() throws {
        let root = temporaryDirectory()
        let pair = root.appendingPathComponent("Gemma4-MTPLX-Optimized-Speed", isDirectory: true)
        let target = pair.appendingPathComponent("target", isDirectory: true)
        let assistant = pair.appendingPathComponent("assistant", isDirectory: true)
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: assistant, withIntermediateDirectories: true)
        try "{}".write(to: pair.appendingPathComponent("mtplx_pair.json"), atomically: true, encoding: .utf8)
        for directory in [target, assistant] {
            try "{}".write(to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: directory.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([0]).write(to: directory.appendingPathComponent("model.safetensors"))
        }

        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: pair.path))
    }

    func testModelInstallDetectionAcceptsConfiguredNestedMTPSidecar() throws {
        let root = temporaryDirectory()
        let model = root.appendingPathComponent("Qwen3.6-27B-MTPLX-Optimized-Speed", isDirectory: true)
        let mtp = model.appendingPathComponent("mtp", isDirectory: true)
        try FileManager.default.createDirectory(at: mtp, withIntermediateDirectories: true)
        try """
        {"mlx_lm_extra_tensors": {"mtp_file": "mtp/weights.safetensors"}}
        """.write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        try Data([0]).write(to: mtp.appendingPathComponent("weights.safetensors"))

        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: model.path))
    }

    func testModelInstallDetectionAcceptsThirdPartyRepoWithoutMTPLXBranding() throws {
        // Issue #359: mtplx_runtime.json and the MTP sidecar are MTPLX
        // branding, not load requirements - a byte-complete third-party
        // repo (which never ships them) is a complete install and the
        // engine serves it (AR when no MTP head can attach).
        let root = temporaryDirectory()
        let model = root.appendingPathComponent("Tiel-Coder-35B-A3B-MLX-oQ4e-MTP", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{}".write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        try """
        {"repo_id": "peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ4e-MTP", "files": {"config.json": {}, "tokenizer.json": {}, "model.safetensors": {}}}
        """.write(to: model.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)

        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: model.path))
    }

    func testModelInstallDetectionStillRequiresMarkerListedFiles() throws {
        // True download completeness: a curated repo's source marker lists
        // mtplx_runtime.json because the repo actually ships it - its
        // absence is a genuinely incomplete download, not optional branding.
        let root = temporaryDirectory()
        let model = root.appendingPathComponent("Qwen3.8-27B-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{}".write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: model.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        try Data([0]).write(to: model.appendingPathComponent("mtp.safetensors"))
        try """
        {"repo_id": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", "files": {"config.json": {}, "tokenizer.json": {}, "model.safetensors": {}, "model.safetensors.index.json": {}, "mtp.safetensors": {}, "mtplx_runtime.json": {}}}
        """.write(to: model.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: model.path))

        try "{}".write(to: model.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: model.path))
    }

    func testModelInstallDetectionCanBeDisabledForFreshUserQA() throws {
        unsetenv("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN")
        let root = temporaryDirectory()
        let model = root.appendingPathComponent("Qwen3.6-27B-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{}".write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: model.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        let option = MTPLXModelOption(
            id: "qa",
            displayName: "QA",
            shortName: "QA",
            detail: "QA",
            hfModelID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
            localCandidates: [model.path]
        )

        // The library is pinned to the temporary root: on a Mac that has this
        // pack installed in the default library, the ordered library search
        // (PR #387) would otherwise answer with that copy before the
        // explicit candidate and the assertion would read the machine, not
        // the code.
        let library = ModelLibrary(primaryDirectory: root.path)
        XCTAssertEqual(option.installedLocalPath(in: library), model.path)

        setenv("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN", "1", 1)
        defer { unsetenv("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN") }

        XCTAssertNil(option.installedLocalPath(in: library))
        XCTAssertEqual(option.resolvedReference(in: library), "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed")
    }

    func testModelInstallDetectionRespectsLaunchHomeForTildeCandidates() throws {
        unsetenv("MTPLX_APP_DISABLE_LOCAL_MODEL_SCAN")
        let previousHome = getenv("HOME").map { String(cString: $0) }
        let root = temporaryDirectory()
        setenv("HOME", root.path, 1)
        defer {
            if let previousHome {
                setenv("HOME", previousHome, 1)
            } else {
                unsetenv("HOME")
            }
        }

        let model = root
            .appendingPathComponent(".mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{}".write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: model.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        let option = MTPLXModelOption(
            id: "qwen35-4b-optimized-speed",
            displayName: "Qwen 3.5 4B Optimized Speed",
            shortName: "Qwen 3.5 4B Optimized Speed",
            detail: "QA",
            hfModelID: "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed",
            localCandidates: ["~/.mtplx/models/Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed"]
        )

        XCTAssertEqual(option.installedLocalPath, model.path)
        XCTAssertEqual(option.resolvedReference, model.path)
    }

    func testCustomHuggingFaceModelNormalizesAndMatchesCachePath() throws {
        let option = try XCTUnwrap(
            MTPLXModelOption.customHuggingFaceModel(
                repoID: "https://huggingface.co/Foo/Bar-7B/tree/main"
            )
        )

        XCTAssertEqual(option.id, "custom-foo--bar-7b")
        XCTAssertEqual(option.hfModelID, "Foo/Bar-7B")
        XCTAssertEqual(option.shortName, "Bar-7B")
        XCTAssertEqual(option.localCandidates.first, "~/.mtplx/models/Foo--Bar-7B")
        XCTAssertTrue(option.matches("Foo/Bar-7B"))
        XCTAssertTrue(option.matches("~/Documents/MTPLX/models/Bar-7B"))
        XCTAssertTrue(option.matches("~/Documents/MTPLX/hf-staging/Bar-7B"))
        XCTAssertTrue(option.matches("~/Documents/MTPLX/models/hf-release/Bar-7B"))
        XCTAssertTrue(option.matches("~/.mtplx/models/Foo--Bar-7B"))
        XCTAssertNil(MTPLXModelOption.customHuggingFaceModel(repoID: "not-a-repo"))
    }

    func testPickerCatalogAppendsUserModelsWithoutDuplicatingOfficialModels() throws {
        var config = MTPLXAppConfiguration()
        config.rememberCustomModel(repoID: "Foo/Bar")
        config.rememberCustomModel(repoID: "Foo/Bar")
        config.rememberCustomModel(repoID: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed")

        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: config.customModels,
            currentModel: "Foo/Bar"
        )

        XCTAssertEqual(config.customModels.map(\.hfModelID), ["Foo/Bar"])
        XCTAssertEqual(catalog.filter { $0.matches("Foo/Bar") }.count, 1)
        XCTAssertEqual(
            catalog.filter { $0.matches("Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed") }.count,
            1
        )
    }

    func testRemoveCustomModelByIDPreservesUnrelatedModelsAndOfficialCatalog() throws {
        var config = MTPLXAppConfiguration()
        config.rememberCustomModel(repoID: "Foo/Bar")
        config.rememberCustomModel(repoID: "Foo/Baz")
        let officialIDs = Set(MTPLXModelOption.officialCatalog.map(\.id))
        let removedID = try XCTUnwrap(config.customModels.first?.id)

        XCTAssertTrue(config.removeCustomModel(id: removedID))
        XCTAssertFalse(config.customModels.contains { $0.id == removedID })
        XCTAssertEqual(config.customModels.map(\.hfModelID), ["Foo/Baz"])
        XCTAssertEqual(Set(MTPLXModelOption.officialCatalog.map(\.id)), officialIDs)
        XCTAssertFalse(config.removeCustomModel(id: "missing-model"))
    }

    func testRemovingCustomModelDoesNotDeleteItsLocalFiles() throws {
        let directory = temporaryDirectory().appendingPathComponent("custom-model", isDirectory: true)
        let file = directory.appendingPathComponent("weights.bin")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data([1, 2, 3]).write(to: file)
        defer { try? FileManager.default.removeItem(at: directory) }

        var config = MTPLXAppConfiguration()
        config.rememberForgedModel(brandedName: "Custom", localPath: directory.path)
        let modelID = try XCTUnwrap(config.customModels.first?.id)

        XCTAssertTrue(config.removeCustomModel(id: modelID))
        XCTAssertTrue(FileManager.default.fileExists(atPath: directory.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
    }

    func testRemovingCurrentCustomRegistrationPreservesCurrentModelSynthesis() throws {
        var config = MTPLXAppConfiguration()
        config.rememberCustomModel(repoID: "Foo/Current")
        config.model = "Foo/Current"
        let modelID = try XCTUnwrap(config.customModels.first?.id)

        XCTAssertTrue(config.removeCustomModel(id: modelID))
        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: config.customModels,
            currentModel: config.model
        )

        XCTAssertTrue(catalog.contains { $0.matches(config.model) })
    }

    func testCommandBuilderEmitsBatchingRuntimeSettings() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulerMode: "ar_batch",
                batchingPreset: "agent",
                maxActiveRequests: 4,
                decodeBatchMax: 4,
                batchWaitMs: 3,
                prefillChunkTokens: 2048,
                experimentalMTPCohorts: true
            )
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "agent"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "4"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "3.0"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--prefill-chunk-tokens", "2048"]))
        XCTAssertFalse(
            command.arguments.contains("--experimental-mtp-cohorts"),
            "retired experimental cohorts flag must never be emitted even if persisted true"
        )
        var sanitized = MTPLXAppConfiguration(experimentalMTPCohorts: true)
        sanitized.sanitizeLaunchCriticalFields()
        XCTAssertFalse(sanitized.experimentalMTPCohorts)
    }

    func testSSDWriteTimeoutPersistsAndBoundsInvalidSettings() throws {
        XCTAssertEqual(try decodeConfiguration(json: "{}").ssdWriteTimeoutSeconds, 90)
        var config = try decodeConfiguration(json: #"{"ssd_write_timeout_seconds": 0}"#)
        XCTAssertEqual(config.ssdWriteTimeoutSeconds, 1)
        config.ssdWriteTimeoutSeconds = 120
        XCTAssertEqual(config.ssdWriteTimeoutSeconds, 90)
        config.ssdWriteTimeoutSeconds = 37
        let data = try JSONEncoder().encode(config)
        let restored = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(restored.ssdWriteTimeoutSeconds, 37)
    }

    func testCommandBuilderEmitsSSDSessionCacheRuntimeSettings() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path,
            model: "/models/qwen",
            profile: "sustained",
            ssdSessionCache: "on",
            ssdSessionCacheDir: "/tmp/mtplx-session-bank",
            ssdSessionCacheMaxSize: "100GB",
            ssdSessionCacheMinPrefixTokens: 512
        )
        let command = try builder.buildServeCommand(configuration: configuration)

        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache", "on"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-dir", "/tmp/mtplx-session-bank"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-max-size", "100GB"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--ssd-session-cache-min-prefix-tokens", "512"]))
        XCTAssertEqual(command.environment["MTPLX_LAST_WAY_OUT_SSD_MAX_S"], "90")
        configuration.ssdWriteTimeoutSeconds = 42
        let tuned = try builder.buildServeCommand(configuration: configuration)
        XCTAssertEqual(tuned.environment["MTPLX_LAST_WAY_OUT_SSD_MAX_S"], "42")

        // Chats deleted while the cache is off leave a folder of the user's own as well (#802).
        configuration.ssdSessionCache = "off"
        let off = try builder.buildServeCommand(configuration: configuration)
        XCTAssertNil(off.environment["MTPLX_LAST_WAY_OUT_SSD_MAX_S"])
        XCTAssertTrue(off.arguments.containsInOrder(["--ssd-session-cache", "off", "--ssd-session-cache-dir", "/tmp/mtplx-session-bank"]))
    }

    // MARK: - Issue #398: the Performance mode must survive a model restart

    /// The reporter picked a non-Auto mode, restarted the model, and the
    /// daemon still came up `--scheduler-mode serial --batching-preset solo`
    /// with the picker back on Auto. This is the whole round trip: the
    /// selection lands in settings.json, comes back off disk unchanged, and
    /// the very next serve command carries it into argv.
    func testSchedulingPresetSurvivesSettingsRoundTripIntoTheNextLaunch() throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        let fake = try makeExecutable(named: "mtplx")

        var configuration = MTPLXAppConfiguration(
            executablePath: fake.path,
            model: "/models/qwen"
        )
        configuration.applySchedulingPreset("throughput")
        try store.save(configuration)

        let reloaded = try store.load()
        XCTAssertEqual(reloaded.schedulingPreset, "throughput")

        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        // Chat is the target whose preset produced the reported serial/solo
        // launch; the persisted selection has to outrank it.
        let command = try builder.buildServeCommand(
            configuration: reloaded,
            target: .chat,
            launchID: "restart-398"
        )
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "throughput"]))
        XCTAssertFalse(command.arguments.containsInOrder(["--batching-preset", "solo"]))
    }

    /// An untouched picker still gets the target preset, so Auto launches
    /// stay byte-identical to before the fix.
    func testAutoSchedulingPresetStillYieldsTheChatTargetPreset() throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        let fake = try makeExecutable(named: "mtplx")
        try store.save(
            MTPLXAppConfiguration(executablePath: fake.path, model: "/models/qwen")
        )

        let reloaded = try store.load()
        XCTAssertEqual(reloaded.schedulingPreset, "target-default")

        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: reloaded,
            target: .chat,
            launchID: "auto-398"
        )
        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "serial"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "solo"]))
    }

    /// The Settings picker and the persisted configuration must read a tag
    /// through the same table, or the menu can show a mode the launch
    /// resolver does not honor.
    func testSchedulingPresetSelectionMatchesWhatApplyPersists() throws {
        for (raw, expected) in [
            ("target-default", "target-default"),
            ("auto", "target-default"),
            ("", "target-default"),
            ("nonsense", "target-default"),
            ("latency", "latency"),
            ("serial-latency", "latency"),
            ("throughput", "throughput"),
            ("ar_batch_throughput", "throughput"),
            ("AR-BATCH-AGENT", "agent"),
            ("agent", "agent"),
        ] {
            XCTAssertEqual(
                MTPLXAppConfiguration.schedulingPresetSelection(raw),
                expected,
                raw
            )
            var configuration = MTPLXAppConfiguration()
            configuration.applySchedulingPreset(raw)
            XCTAssertEqual(configuration.schedulingPreset, expected, raw)
        }
    }

    /// The launch record the app writes to its diagnostics reads the flags
    /// back out of the argv the daemon actually receives.
    func testFlagValueReadsSchedulingFlagsBackOutOfTheBuiltArgv() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                schedulingPreset: "agent"
            ),
            target: .chat,
            launchID: "record-398"
        )

        XCTAssertEqual(
            MTPLXCommandBuilder.flagValue("--scheduler-mode", in: command.arguments),
            "ar_batch"
        )
        XCTAssertEqual(
            MTPLXCommandBuilder.flagValue("--batching-preset", in: command.arguments),
            "agent"
        )
        XCTAssertNil(MTPLXCommandBuilder.flagValue("--not-a-flag", in: command.arguments))
        // A flag whose value is missing must not report the next flag as one.
        XCTAssertNil(MTPLXCommandBuilder.flagValue("--depth", in: ["--depth", "--profile"]))
        XCTAssertNil(MTPLXCommandBuilder.flagValue("--depth", in: ["--depth"]))
    }

    // MARK: - Issues #431 / #427: Settings memory card

    func testMemoryOverrideEnvironmentConvertsGigabytesToBytes() throws {
        XCTAssertEqual(
            MTPLXAppConfiguration.memoryOverrideEnvironment(memoryLimitGB: 116, allowSwap: false),
            ["MTPLX_MEMORY_LIMIT_BYTES": "124554051584"]
        )
        XCTAssertEqual(
            MTPLXAppConfiguration.memoryOverrideEnvironment(memoryLimitGB: 1, allowSwap: false),
            ["MTPLX_MEMORY_LIMIT_BYTES": "1073741824"]
        )
    }

    func testMemoryOverrideEnvironmentIsEmptyWhenTheCardIsUntouched() throws {
        XCTAssertTrue(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: nil,
                allowSwap: false
            ).isEmpty
        )
        // Zero and negatives are not "no memory": they fall back to the
        // engine's own plan rather than launching an unusable cap.
        XCTAssertTrue(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: 0,
                allowSwap: false
            ).isEmpty
        )
        XCTAssertTrue(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: -8,
                allowSwap: false
            ).isEmpty
        )
    }

    func testMemoryOverrideEnvironmentSetsAllowSwapOnlyWhenEnabled() throws {
        XCTAssertEqual(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: nil,
                allowSwap: true
            ),
            ["MTPLX_ALLOW_SWAP": "1"]
        )
        XCTAssertNil(
            MTPLXAppConfiguration.memoryOverrideEnvironment(
                memoryLimitGB: 64,
                allowSwap: false
            )["MTPLX_ALLOW_SWAP"]
        )
    }

    func testMemoryLimitIsClampedAndRoundTripsThroughSettings() throws {
        XCTAssertNil(MTPLXAppConfiguration.normalizedMemoryLimitGB(nil))
        XCTAssertNil(MTPLXAppConfiguration.normalizedMemoryLimitGB(0))
        XCTAssertEqual(MTPLXAppConfiguration.normalizedMemoryLimitGB(124), 124)
        XCTAssertEqual(
            MTPLXAppConfiguration.normalizedMemoryLimitGB(999_999),
            MTPLXAppConfiguration.maximumMemoryLimitGB
        )

        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        try store.save(
            MTPLXAppConfiguration(model: "/models/qwen", memoryLimitGB: 116, allowSwap: true)
        )
        let reloaded = try store.load()
        XCTAssertEqual(reloaded.memoryLimitGB, 116)
        XCTAssertTrue(reloaded.allowSwap)

        let raw = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        )
        XCTAssertEqual(raw["memory_limit_gb"] as? Int, 116)
        XCTAssertEqual(raw["allow_swap"] as? Bool, true)
    }

    func testEachModelKeepsItsOwnMemoryLimit() throws {
        let nano = "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed"
        let flashNext = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
        let macGB = Int(HardwareInspector.memoryBytes / 1_073_741_824)
        var config = MTPLXAppConfiguration(model: nano, memoryLimitGB: 8)

        // A limit that suits one model would stop the next from loading.
        config.model = flashNext
        XCTAssertNil(config.memoryLimitGB)
        XCTAssertEqual(config.memoryLimitByModel, ["mistral5-nano-bare-speed": 8])

        // It is there again, also after the settings were saved and read.
        let store = MTPLXSettingsStore(settingsURL: temporaryDirectory().appendingPathComponent("settings.json"))
        try store.save(config)
        var reloaded = try store.load()
        reloaded.model = nano
        XCTAssertEqual(reloaded.memoryLimitGB, 8)
        XCTAssertEqual(reloaded.memoryLimitByModel, [:])

        // The same model by its folder's name is the same model.
        reloaded.model = "/models/Mistral-5-Nano-MTPLX-Bare-Speed"
        XCTAssertEqual(reloaded.memoryLimitGB, 8)

        // Above what the engine takes by itself the limit holds every model.
        var raised = MTPLXAppConfiguration(model: nano, memoryLimitGB: macGB)
        raised.model = flashNext
        XCTAssertEqual(raised.memoryLimitGB, macGB)
    }

    func testServeCommandCarriesTheMemoryCardIntoTheDaemonEnvironment() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                memoryLimitGB: 116,
                allowSwap: true
            ),
            target: .chat,
            launchID: "memory-431"
        )

        XCTAssertEqual(command.environment["MTPLX_MEMORY_LIMIT_BYTES"], "124554051584")
        XCTAssertEqual(command.environment["MTPLX_ALLOW_SWAP"], "1")
        XCTAssertTrue(command.arguments.containsInOrder(["--memory-limit", "116G"]))
    }

    func testServeCommandCarriesMemoryLimitMaxAcrossArgvAndEnvironment() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                memoryLimitMax: true
            ),
            target: .pi,
            launchID: "memory-max-548"
        )

        XCTAssertEqual(command.environment["MTPLX_MEMORY_LIMIT_BYTES"], "max")
        XCTAssertTrue(command.arguments.containsInOrder(["--memory-limit", "max"]))
        XCTAssertNil(command.environment["MTPLX_SESSION_BANK_MAX_ENTRIES"])

        // Round-trip persistence of memory_limit_max.
        let url = temporaryDirectory().appendingPathComponent("settings-max.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        try store.save(MTPLXAppConfiguration(model: "/models/qwen", memoryLimitMax: true))
        let reloaded = try store.load()
        XCTAssertNil(reloaded.memoryLimitGB)
        XCTAssertTrue(reloaded.memoryLimitMax)

        // Explicit GB takes precedence over memoryLimitMax.
        let explicitWins = MTPLXAppConfiguration(
            model: "/models/qwen",
            memoryLimitGB: 104,
            memoryLimitMax: true
        )
        XCTAssertEqual(explicitWins.memoryLimitGB, 104)
        XCTAssertFalse(explicitWins.memoryLimitMax)
        XCTAssertEqual(
            MTPLXAppConfiguration.memoryLimitCLIValue(
                memoryLimitGB: explicitWins.memoryLimitGB,
                memoryLimitMax: explicitWins.memoryLimitMax
            ),
            "104G"
        )
    }

    func testServeCommandOmitsMemoryOverridesWhenTheCardIsUntouched() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen"
            ),
            target: .chat,
            launchID: "memory-default"
        )

        XCTAssertNil(command.environment["MTPLX_MEMORY_LIMIT_BYTES"])
        XCTAssertNil(command.environment["MTPLX_ALLOW_SWAP"])
        XCTAssertFalse(command.arguments.contains("--memory-limit"))
    }

    func testSettingsStoreRoundTripsConfiguration() throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        let configuration = MTPLXAppConfiguration(
            executablePath: "/usr/local/bin/mtplx",
            model: "model-a",
            profile: "performance-cold",
            host: "127.0.0.1",
            port: 9000,
            generationMode: "ar",
            loadMTP: false,
            schedulerMode: "ar_batch",
            batchingPreset: "agent",
            schedulingPreset: "agent",
            maxActiveRequests: 4,
            decodeBatchMax: 4,
            batchWaitMs: 3,
            prefillChunkTokens: 2048,
            experimentalMTPCohorts: true,
            ramSessionCachePolicy: "bounded",
            ramSessionBlockPrefixRestore: false,
            ramSessionCacheMaxEntries: 2,
            ramSessionCacheMaxSize: "4G",
            ramSessionCachePerSessionMaxSize: "2G",
            pagedKVQuantization: "q8",
            ssdSessionCache: "on",
            ssdSessionCacheDir: "/tmp/mtplx-session-bank",
            ssdSessionCacheMaxSize: "100GB",
            ssdSessionCacheMinPrefixTokens: 512,
            contextWindow: 8192,
            apiKey: "key",
            enableThermalPolling: true,
            streamSnapshotIntervalMs: 1000,
            performanceLock: true,
            launchDaemonOnOpen: false
        )

        try store.save(configuration)
        // Decode runs sanitize (one-shot migrations consume their
        // flags); the loaded config is the sanitized form.
        var expected = configuration
        expected.sanitizeLaunchCriticalFields()
        XCTAssertEqual(try store.load(), expected)
    }

    func testSettingsStoreSupportsEnvironmentOverride() throws {
        let url = MTPLXSettingsStore.defaultSettingsURL(
            environment: ["MTPLX_APP_SETTINGS_PATH": "~/tmp/mtplx-settings.json"],
            arguments: ["MTPLXApp"]
        )

        XCTAssertTrue(url.path.hasSuffix("/tmp/mtplx-settings.json"))
        XCTAssertFalse(url.path.contains("~"))
    }

    func testSettingsStoreSupportsArgumentOverride() throws {
        let expected = temporaryDirectory().appendingPathComponent("settings.json")
        let url = MTPLXSettingsStore.defaultSettingsURL(
            environment: [:],
            arguments: ["MTPLXApp", "--mtplx-app-settings", expected.path]
        )

        XCTAssertEqual(url.path, expected.path)
    }

    func testSettingsStoreSupportsEqualsArgumentOverride() throws {
        let expected = temporaryDirectory().appendingPathComponent("settings-equals.json")
        let url = MTPLXSettingsStore.defaultSettingsURL(
            environment: [:],
            arguments: ["MTPLXApp", "--mtplx-settings-path=\(expected.path)"]
        )

        XCTAssertEqual(url.path, expected.path)
    }

    @MainActor
    func testBackendStoreExposesActualSettingsURL() throws {
        let expected = temporaryDirectory().appendingPathComponent("settings-about.json")
        let backend = MTPLXBackendStore(
            settingsStore: MTPLXSettingsStore(settingsURL: expected)
        )

        XCTAssertEqual(backend.settingsURL, expected)
    }

    func testAppConfigurationPersistsHermesResumeState() throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let store = MTPLXSettingsStore(settingsURL: url)
        let configuration = MTPLXAppConfiguration(
            lastLaunchTarget: LaunchTarget.hermes.rawValue,
            hermesWorkspacePath: "/tmp/hermes-workspace",
            lastHermesProfile: "research",
            lastHermesSessionID: "session-123",
            lastHermesSessionTitle: "Fix the app"
        )

        try store.save(configuration)
        let loaded = try store.load()

        XCTAssertEqual(loaded.lastLaunchTarget, LaunchTarget.hermes.rawValue)
        XCTAssertEqual(loaded.hermesWorkspacePath, "/tmp/hermes-workspace")
        XCTAssertEqual(loaded.lastHermesProfile, "research")
        XCTAssertEqual(loaded.lastHermesSessionID, "session-123")
        XCTAssertEqual(loaded.lastHermesSessionTitle, "Fix the app")
    }

    func testSettingsDecodeTreatsLegacySerialLatencyAsTargetDefault() throws {
        let data = Data("""
        {
          "scheduler_mode": "serial",
          "batching_preset": "latency"
        }
        """.utf8)

        let configuration = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)

        XCTAssertEqual(configuration.schedulingPreset, "target-default")
        XCTAssertEqual(configuration.schedulerMode, "serial")
        XCTAssertEqual(configuration.batchingPreset, "latency")
    }

    func testSettingsDecodeTreatsLegacyAgentPairAsTargetDefault() throws {
        let data = Data("""
        {
          "scheduler_mode": "ar_batch",
          "batching_preset": "agent"
        }
        """.utf8)

        let configuration = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)

        XCTAssertEqual(configuration.schedulingPreset, "target-default")
        XCTAssertEqual(configuration.schedulerMode, "ar_batch")
        XCTAssertEqual(configuration.batchingPreset, "agent")
    }

    func testSettingsDecodePreservesExplicitAgentSchedulingOverride() throws {
        let data = Data("""
        {
          "scheduler_mode": "ar_batch",
          "batching_preset": "agent",
          "scheduling_preset": "agent"
        }
        """.utf8)

        let configuration = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)

        XCTAssertEqual(configuration.schedulingPreset, "agent")
        XCTAssertEqual(configuration.schedulerMode, "ar_batch")
        XCTAssertEqual(configuration.batchingPreset, "agent")
    }

    func testApplySchedulingPresetClearsStaleAdvancedBatchOverrides() throws {
        var configuration = MTPLXAppConfiguration(
            schedulerMode: "ar_batch",
            batchingPreset: "agent",
            schedulingPreset: "agent",
            maxActiveRequests: 4,
            decodeBatchMax: 4,
            batchWaitMs: 50
        )

        configuration.applySchedulingPreset("latency")

        XCTAssertEqual(configuration.schedulingPreset, "latency")
        XCTAssertEqual(configuration.schedulerMode, "serial")
        XCTAssertEqual(configuration.batchingPreset, "latency")
        XCTAssertNil(configuration.maxActiveRequests)
        XCTAssertNil(configuration.decodeBatchMax)
        XCTAssertNil(configuration.batchWaitMs)
    }

    func testCommandBuilderThroughputOverrideUsesBackendThroughputPreset() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                schedulingPreset: "throughput"
            ),
            target: .openCode,
            launchID: "opencode-throughput"
        )

        XCTAssertTrue(command.arguments.containsInOrder(["--scheduler-mode", "ar_batch"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batching-preset", "throughput"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--max-active-requests", "8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--decode-batch-max", "8"]))
        XCTAssertTrue(command.arguments.containsInOrder(["--batch-wait-ms", "20.0"]))
        // PX.0: presets never pin the prefill chunk; the engine's family block owns it.
        XCTAssertFalse(command.arguments.contains("--prefill-chunk-tokens"))
    }

    func testMutableSettingsIncludesPrefillChunkTokens() throws {
        let settings = MutableSettings(
            generationMode: "ar",
            depth: 3,
            temperature: 0.6,
            topP: 0.95,
            topK: 20,
            prefillChunkTokens: 8192
        )
        let data = try JSONEncoder().encode(settings)
        let root = try JSONDecoder().decode([String: JSONValue].self, from: data)

        XCTAssertEqual(root["generation_mode"]?.stringValue, "ar")
        XCTAssertEqual(root["depth"]?.intValue, 3)
        XCTAssertEqual(root["temperature"]?.doubleValue, 0.6)
        XCTAssertEqual(root["top_p"]?.doubleValue, 0.95)
        XCTAssertEqual(root["top_k"]?.intValue, 20)
        XCTAssertEqual(root["prefill_chunk_tokens"]?.intValue, 8192)

        let decoded = try JSONDecoder().decode(MutableSettings.self, from: data)
        XCTAssertEqual(decoded.generationMode, "ar")
        XCTAssertEqual(decoded.prefillChunkTokens, 8192)
    }

    func testMetricsLatestBuildsPerDepthAcceptanceRows() throws {
        let latest = try JSONDecoder().decode(
            MetricsLatest.self,
            from: Data("""
            {
              "accepted_by_depth": [4, 2],
              "drafted_by_depth": [5, 4],
              "accepted_drafts": 10,
              "drafted_tokens": 20
            }
            """.utf8)
        )

        XCTAssertEqual(
            latest.acceptanceCounterRows(),
            [
                AcceptanceCounterRow(label: "D1", accepted: 4, drafted: 5),
                AcceptanceCounterRow(label: "D2", accepted: 2, drafted: 4),
            ]
        )
    }

    func testMetricsLatestBuildsAggregateAcceptanceFallback() throws {
        let latest = try JSONDecoder().decode(
            MetricsLatest.self,
            from: Data("""
            {
              "accepted_drafts": 7,
              "drafted_tokens": 10
            }
            """.utf8)
        )

        let rows = latest.acceptanceCounterRows()

        XCTAssertEqual(rows, [AcceptanceCounterRow(label: "ALL", accepted: 7, drafted: 10)])
        let rate = try XCTUnwrap(rows.first?.rate)
        XCTAssertEqual(rate, 0.7, accuracy: 0.0001)
    }

    func testMetricsLatestDistinguishesMissingCacheVerdictFromMiss() throws {
        let unknown = try JSONDecoder().decode(
            MetricsLatest.self,
            from: Data(#"{}"#.utf8)
        )
        let miss = try JSONDecoder().decode(
            MetricsLatest.self,
            from: Data(#"{"session_cache_hit":false}"#.utf8)
        )
        let hit = try JSONDecoder().decode(
            MetricsLatest.self,
            from: Data(#"{"session_cache_hit":true}"#.utf8)
        )

        XCTAssertEqual(unknown.requestCacheVerdict, .unknown)
        XCTAssertEqual(miss.requestCacheVerdict, .miss)
        XCTAssertEqual(hit.requestCacheVerdict, .hit)
    }

    @MainActor
    func testStoppedLiveSettingsStayAvailableForBenchmarkStart() async throws {
        let settingsStore = MTPLXSettingsStore(
            settingsURL: temporaryDirectory().appendingPathComponent("settings.json")
        )
        // The model is named: the default one follows the Mac the test runs
        // on, and persisted settings seed only for a family with a saved or
        // tunable depth (Qwen 3.x), not for the Qwen 4 default of a big Mac.
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed", port: 9),
            settingsStore: settingsStore
        )
        let wanted = MutableSettings(
            generationMode: "ar",
            depth: 3,
            temperature: 1.0,
            topP: 0.8,
            topK: 64,
            enableThinking: true,
            reasoning: "on"
        )

        try await backend.updateLiveSettings(wanted)
        // A stopped backend serves the persisted settings, and those always
        // carry the client-control policy since the explicit switch landed
        // (a1152ee3): the default configuration lets the app control clients.
        var expected = wanted
        expected.managedClientControls = "app"
        XCTAssertEqual(backend.settings, expected)

        let options = BenchmarkStartOptions(settings: backend.settings)
        XCTAssertEqual(options.temperature, 1.0)
        XCTAssertEqual(options.topP, 0.8)
        XCTAssertEqual(options.topK, 64)
        XCTAssertEqual(options.enableThinking, true)
        XCTAssertEqual(options.questionProcessIsolation, "per_question")

        let reloadedBackend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: 9),
            settingsStore: settingsStore
        )
        reloadedBackend.loadPersistedSettings()
        let reloadedOptions = BenchmarkStartOptions(settings: reloadedBackend.settings)
        XCTAssertEqual(reloadedBackend.settings?.generationMode, "ar")
        XCTAssertEqual(reloadedOptions.temperature, 1.0)
        XCTAssertEqual(reloadedOptions.topP, 0.8)
        XCTAssertEqual(reloadedOptions.topK, 64)
        XCTAssertEqual(reloadedOptions.enableThinking, true)
        XCTAssertEqual(reloadedOptions.questionProcessIsolation, "per_question")
    }

    @MainActor
    func testPartialLiveSettingsUpdatesPreserveExistingSamplerDraft() async throws {
        let settingsStore = MTPLXSettingsStore(
            settingsURL: temporaryDirectory().appendingPathComponent("settings.json")
        )
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: "/models/qwen",
                port: 9
            ),
            settingsStore: settingsStore
        )

        try await backend.updateLiveSettings(MutableSettings(
            generationMode: "ar",
            depth: 3,
            temperature: 1.0,
            topP: 0.8,
            topK: 35,
            enableThinking: true,
            reasoning: "on",
            prefillChunkTokens: 2048
        ))
        try await backend.updateLiveSettings(MutableSettings(
            enableThinking: false,
            reasoning: "off"
        ))

        XCTAssertEqual(backend.settings?.temperature, 1.0)
        XCTAssertEqual(backend.settings?.generationMode, "ar")
        XCTAssertEqual(backend.settings?.topP, 0.8)
        XCTAssertEqual(backend.settings?.topK, 35)
        XCTAssertEqual(backend.settings?.depth, 3)
        XCTAssertEqual(backend.settings?.prefillChunkTokens, 2048)
        XCTAssertEqual(backend.settings?.reasoning, "off")
        XCTAssertEqual(backend.settings?.enableThinking, false)

        backend.clearLiveMetricsState()
        XCTAssertEqual(backend.settings?.temperature, 1.0)
        XCTAssertEqual(backend.settings?.generationMode, "ar")
        XCTAssertEqual(backend.settings?.topP, 0.8)
        XCTAssertEqual(backend.settings?.topK, 35)
        XCTAssertEqual(backend.settings?.reasoning, "off")
        XCTAssertEqual(backend.settings?.enableThinking, false)
    }

    @MainActor
    func testLiveSettingsRiderWithoutDepthDoesNotClobberTunedRecord() async throws {
        // QA-104 leg B: chat-open pushes reasoning/sampler riders whose
        // MERGED snapshot carries the daemon's current depth. Persisting
        // that as a "tuned" record erased the user's onboarding tune
        // with the launch preset's depth. Only an explicit depth in the
        // caller's own patch may write the tuned record.
        let settingsStore = MTPLXSettingsStore(
            settingsURL: temporaryDirectory().appendingPathComponent("settings.json")
        )
        let model = "/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed"
        let tunedAt = Date(timeIntervalSince1970: 1_780_000_000)
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: model,
                port: 9,
                lastTunedDepth: 2,
                tunedControlRecord: TunedControlRecord(
                    modelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                    modelFamily: "qwen3_6",
                    backendID: "qwen3_next",
                    controlField: "depth",
                    controlValue: 2,
                    candidates: ["Base speeds", "MTP 1", "MTP 2", "MTP 3"],
                    tunedAt: tunedAt
                )
            ),
            settingsStore: settingsStore
        )

        // Reasoning-only rider: no depth in the caller's patch.
        try await backend.updateLiveSettings(MutableSettings(
            reasoning: "off"
        ))

        XCTAssertEqual(
            backend.configuration.lastTunedDepth, 2,
            "a reasoning rider must not rewrite the tuned depth"
        )
        XCTAssertEqual(backend.configuration.tunedControlRecord?.controlValue, 2)
        XCTAssertEqual(backend.configuration.tunedControlRecord?.tunedAt, tunedAt)

        // An explicit depth choice still persists (existing contract).
        try await backend.updateLiveSettings(MutableSettings(
            generationMode: "mtp",
            depth: 3
        ))
        XCTAssertEqual(backend.configuration.lastTunedDepth, 3)
        XCTAssertEqual(backend.configuration.tunedControlRecord?.controlValue, 3)
    }

    @MainActor
    func testLiveSettingsPersistReasoningAndDraftDepthAcrossReload() async throws {
        let settingsStore = MTPLXSettingsStore(
            settingsURL: temporaryDirectory().appendingPathComponent("settings.json")
        )
        let model = "/models/Qwen3.6-27B-MTPLX-Optimized-Speed"
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: model,
                port: 9
            ),
            settingsStore: settingsStore
        )

        try await backend.updateLiveSettings(MutableSettings(
            generationMode: "mtp",
            depth: 2,
            temperature: 0.7,
            topP: 0.9,
            topK: 32,
            enableThinking: true,
            reasoning: "on",
            prefillChunkTokens: 2048
        ))

        XCTAssertEqual(backend.configuration.reasoning, "on")
        XCTAssertEqual(backend.configuration.generationMode, "mtp")
        XCTAssertEqual(backend.configuration.lastTunedDepth, 2)
        XCTAssertEqual(backend.configuration.tunedControlRecord?.controlField, "depth")
        XCTAssertEqual(backend.configuration.tunedControlRecord?.controlValue, 2)

        let reloadedBackend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: model,
                port: 9
            ),
            settingsStore: settingsStore
        )
        reloadedBackend.loadPersistedSettings()

        XCTAssertEqual(reloadedBackend.settings?.generationMode, "mtp")
        XCTAssertEqual(reloadedBackend.settings?.depth, 2)
        XCTAssertEqual(reloadedBackend.settings?.temperature, 0.7)
        XCTAssertEqual(reloadedBackend.settings?.topP, 0.9)
        XCTAssertEqual(reloadedBackend.settings?.topK, 32)
        XCTAssertEqual(reloadedBackend.settings?.reasoning, "on")
        XCTAssertEqual(reloadedBackend.settings?.enableThinking, true)
    }

    func testLiveSettingsUpdatePatchCarriesAdaptivePolicyAndTheCarriedPatchDoesNot() throws {
        var settings = MutableSettings(depth: 3, temperature: 1.0)
        settings.adaptivePolicy = "expected_value"
        settings.adaptiveDepthSupported = true

        let update = MTPLXBackendStore.liveSettingsUpdatePatch(from: settings)
        let updateRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(update)) as? [String: Any]
        )
        // The direct live update names the policy; the daemon builds its
        // depth policy per request, so the switch applies without a restart.
        XCTAssertEqual(updateRoot["adaptive_policy"] as? String, "expected_value")
        XCTAssertEqual(updateRoot["depth"] as? Int, 3)
        XCTAssertNil(updateRoot["adaptive_depth_supported"])

        let carried = MTPLXBackendStore.liveMutableSettingsPatch(from: settings)
        let carriedRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(carried)) as? [String: Any]
        )
        // The patch carried into the next launch leaves the policy to the
        // launch arguments: a family that owns its draft policy rejects it.
        XCTAssertNil(carriedRoot["adaptive_policy"])
        XCTAssertEqual(carriedRoot["depth"] as? Int, 3)
    }

    func testLiveSettingsPatchDoesNotEchoDescriptorFields() throws {
        let fullSettings = MutableSettings(
            generationMode: "ar",
            depth: 1,
            depthMax: 3,
            draftControl: DraftControl(
                supported: true,
                requestField: "depth",
                displayLabel: "Draft depth",
                defaultValue: 1,
                minimum: 1,
                maximum: 3,
                unit: "depth",
                valueLabels: ["D1", "D2", "D3"]
            ),
            modelControls: ModelControls(
                schemaVersion: 1,
                modelFamily: "step",
                backendID: "step3p5_mtp",
                reasoning: ReasoningPolicy(
                    supported: true,
                    parser: "step3p5",
                    defaultMode: "auto",
                    effortLevels: ["low", "medium", "high"],
                    defaultEffort: "low"
                )
            ),
            modelFamily: "step",
            architectureID: "step3p5-mtp",
            supportLevel: "experimental_contract_gated",
            reasoningPolicy: ReasoningPolicy(
                supported: true,
                parser: "step3p5",
                defaultMode: "auto",
                effortLevels: ["low", "medium", "high"],
                defaultEffort: "low"
            ),
            samplingDefaults: SamplingDefaults(
                temperature: 0.6,
                topP: 0.95,
                topK: 20,
                familyDefaultReason: "Step native MTP sampler"
            ),
            temperature: 0.6,
            topP: 0.95,
            topK: 20,
            enableThinking: false,
            reasoningParser: "step3p5",
            reasoning: "off",
            reasoningEffort: "low",
            prefillChunkTokens: 2048
        )

        let patch = MTPLXBackendStore.liveMutableSettingsPatch(from: fullSettings)
        let data = try JSONEncoder().encode(patch)
        let root = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )

        XCTAssertEqual(root["reasoning"] as? String, "off")
        XCTAssertEqual(root["enable_thinking"] as? Bool, false)
        XCTAssertEqual(root["reasoning_effort"] as? String, "low")
        XCTAssertEqual(root["generation_mode"] as? String, "ar")
        XCTAssertNil(root["model_controls"])
        XCTAssertNil(root["draft_control"])
        XCTAssertNil(root["reasoning_policy"])
        XCTAssertNil(root["model_family"])
        XCTAssertNil(root["sampling_defaults"])
        XCTAssertNil(root["depth_max"])
    }

    func testChatTargetKeepsQwenReasoningWhenCarryingLiveSettings() throws {
        let settings = MutableSettings(
            generationMode: "mtp",
            depth: 3,
            temperature: 1.0,
            topP: 0.8,
            topK: 35,
            enableThinking: true,
            reasoningParser: "qwen3",
            reasoning: "on",
            reasoningEffort: "high",
            prefillChunkTokens: 2048
        )
        let configuration = MTPLXAppConfiguration(
            model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
            liveSettingsModelFamily: "qwen3_6",
            lastLaunchTarget: LaunchTarget.chat.rawValue
        )

        let carried = try XCTUnwrap(MTPLXBackendStore.liveSettingsCarriedIntoTarget(
            settings,
            target: .chat,
            configuration: configuration
        ))

        XCTAssertEqual(carried.temperature, 1.0)
        XCTAssertEqual(carried.topP, 0.8)
        XCTAssertEqual(carried.topK, 35)
        XCTAssertEqual(carried.prefillChunkTokens, 2048)
        XCTAssertEqual(carried.reasoningParser, "qwen3")
        XCTAssertEqual(carried.enableThinking, true)
        XCTAssertEqual(carried.reasoning, "on")
        XCTAssertEqual(carried.reasoningEffort, "high")
    }

    func testChatTargetKeepsStepReasoningWhenCarryingLiveSettings() throws {
        let settings = MutableSettings(
            temperature: 0.6,
            enableThinking: true,
            reasoning: "on",
            reasoningEffort: "high"
        )
        let configuration = MTPLXAppConfiguration(
            model: "/models/Step-3.7-Flash-MTPLX-step3p5",
            liveSettingsModelFamily: "step",
            lastLaunchTarget: LaunchTarget.chat.rawValue
        )

        let carried = try XCTUnwrap(MTPLXBackendStore.liveSettingsCarriedIntoTarget(
            settings,
            target: .chat,
            configuration: configuration
        ))

        XCTAssertEqual(carried.temperature, 0.6)
        XCTAssertEqual(carried.enableThinking, true)
        XCTAssertEqual(carried.reasoning, "on")
        XCTAssertEqual(carried.reasoningEffort, "high")
    }

    /// The live settings handed to a fresh daemon follow the launch argv's
    /// own rule. A chat lane takes the Settings sampler; a coding agent is
    /// launched on its preset's (or the family's) and keeps it, as
    /// `mtplx start` leaves it. Reasoning is carried to both.
    @MainActor
    func testLaunchTargetsCarryTheSettingsSamplerOnlyWhereTheLaunchArgvDoes() async throws {
        for (target, carriesSampler) in [(LaunchTarget.chat, true), (.openCode, false), (.pi, false)] {
            let settingsStore = MTPLXSettingsStore(
                settingsURL: temporaryDirectory().appendingPathComponent("settings.json")
            )
            let backend = MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(
                    model: "/models/qwen",
                    port: 9
                ),
                settingsStore: settingsStore
            )

            try await backend.updateLiveSettings(MutableSettings(
                temperature: 1.0,
                topP: 0.8,
                topK: 35,
                reasoning: "on"
            ))

            backend.clearLiveMetricsState(target: target)

            XCTAssertEqual(backend.settings?.temperature, carriesSampler ? 1.0 : nil, "\(target)")
            XCTAssertEqual(backend.settings?.topP, carriesSampler ? 0.8 : nil, "\(target)")
            XCTAssertEqual(backend.settings?.topK, carriesSampler ? 35 : nil, "\(target)")
            XCTAssertEqual(backend.settings?.reasoning, "on", "\(target)")
        }
    }

    func testOpenCodeIntegrationWritesCurrentPortProviderHeadersAndNoHiddenCaps() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        // The CLI's package layout: plugins/mtplx-session-headers beside
        // opencode.json. Earlier app versions wrote a single file next to
        // opencode.json and registered that instead.
        let managedPluginURL = url.deletingLastPathComponent()
            .appendingPathComponent("plugins")
            .appendingPathComponent("mtplx-session-headers")
        let legacyPluginURL = url.deletingLastPathComponent()
            .appendingPathComponent("mtplx-session-headers.js")
        let existing = """
        {
          "$schema": "https://opencode.ai/config.json",
          "provider": {
            "other-provider": {"name": "keep me"},
            "mtplx": {"options": {"baseURL": "http://127.0.0.1:18119/v1"}}
          },
          "plugin": ["/tmp/keep-plugin.js", "/tmp/mtplx-session-headers.js", "\(legacyPluginURL.path)"],
          "model": "mtplx/stale"
        }
        """
        try FileManager.default.createDirectory(
            at: managedPluginURL,
            withIntermediateDirectories: true
        )
        try Data(existing.utf8).write(to: url)
        try Data("stale plugin body".utf8).write(to: legacyPluginURL)
        try Data("stale plugin body".utf8).write(to: managedPluginURL.appendingPathComponent("index.js"))

        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )
        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8000,
                contextWindow: nil
            )
        )

        XCTAssertTrue(result.didChange)
        XCTAssertEqual(result.baseURL, "http://127.0.0.1:8000/v1")
        XCTAssertEqual(result.modelReference, "mtplx/mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(result.sessionHeadersPluginPath, managedPluginURL.path)
        XCTAssertNotNil(result.backupPath)
        XCTAssertEqual(result.reasoningVisibilityPath, desktopSettingsURL.path)
        XCTAssertTrue(result.reasoningVisibilityDidChange)

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        // The managed package is installed and registered once: a stale
        // registration under a foreign path and the single file earlier
        // versions registered are both replaced, so the V1 hooks never
        // double-fire, and the unrelated plugin is kept.
        XCTAssertEqual(
            root["plugin"]?.arrayValue,
            [.string("/tmp/keep-plugin.js"), .string(managedPluginURL.path)]
        )
        XCTAssertEqual(root["model"]?.stringValue, "mtplx/mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(root["small_model"]?.stringValue, "mtplx/mtplx-qwen36-27b-optimized-speed")

        let providers = try XCTUnwrap(root["provider"]?.objectValue)
        XCTAssertNotNil(providers["other-provider"])
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let options = try XCTUnwrap(mtplx["options"]?.objectValue)
        XCTAssertEqual(options["baseURL"]?.stringValue, "http://127.0.0.1:8000/v1")
        XCTAssertEqual(options["headers"]?.objectValue?["x-mtplx-client"]?.stringValue, "opencode")

        let models = try XCTUnwrap(mtplx["models"]?.objectValue)
        let model = try XCTUnwrap(models["mtplx-qwen36-27b-optimized-speed"]?.objectValue)
        // Qwen3.6 trunk: verified reasoning codec so reasoning_content
        // round-trips; no family effort dial so OpenCode's built-in effort
        // picker is disabled tier by tier; temperature declared so explicit
        // client choices transmit (nothing is injected for MTPLX ids).
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
        XCTAssertNil(model["interleaved"])
        XCTAssertEqual(model["tool_call"]?.boolValue, true)
        XCTAssertEqual(model["temperature"]?.boolValue, true)
        XCTAssertNil(model["options"])
        let variants = try XCTUnwrap(model["variants"]?.objectValue)
        XCTAssertEqual(Set(variants.keys), ["none", "minimal", "low", "medium", "high", "xhigh"])
        for value in variants.values {
            XCTAssertEqual(value.objectValue?["disabled"]?.boolValue, true)
        }
        XCTAssertFalse(root.recursivelyContainsKey("maxTokens"))
        XCTAssertFalse(root.recursivelyContainsKey("max_response_tokens"))

        XCTAssertTrue(FileManager.default.fileExists(atPath: desktopSettingsURL.path))
        let desktopRoot = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: desktopSettingsURL))
        let settingsText = try XCTUnwrap(desktopRoot["settings.v3"]?.stringValue)
        let settingsData = try XCTUnwrap(settingsText.data(using: .utf8))
        let settingsRoot = try JSONDecoder().decode([String: JSONValue].self, from: settingsData)
        XCTAssertEqual(settingsRoot["general"]?.objectValue?["showReasoningSummaries"]?.boolValue, true)
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: url.deletingLastPathComponent().appendingPathComponent("package.json").path
            )
        )
        // The package is managed in place: stale content is replaced with
        // the V1 template that replaces exactly OpenCode's own output
        // default, min(limit.output, 32,000), and strips the <=1.18.20 qwen
        // sampler pair; the V2 entrypoint and package.json sit beside it.
        let pluginSource = try XCTUnwrap(
            String(data: Data(contentsOf: managedPluginURL.appendingPathComponent("index.js")), encoding: .utf8)
        )
        XCTAssertEqual(pluginSource, OpenCodeIntegration.sessionHeadersPluginSource)
        XCTAssertEqual(
            try String(contentsOf: managedPluginURL.appendingPathComponent("server.js"), encoding: .utf8),
            OpenCodeIntegration.sessionHeadersServerSource
        )
        XCTAssertEqual(
            try String(contentsOf: managedPluginURL.appendingPathComponent("package.json"), encoding: .utf8),
            OpenCodeIntegration.sessionHeadersPackageJSON
        )
        // The legacy file is left as it was, and inert: nothing registers it.
        XCTAssertEqual(try Data(contentsOf: legacyPluginURL), Data("stale plugin body".utf8))
        XCTAssertTrue(pluginSource.contains("const mtplxInjectedOutputCap = 32000;"))
        XCTAssertTrue(pluginSource.contains("const mtplxInjectedQwenTemperature = 0.55;"))
        XCTAssertTrue(pluginSource.contains("if (output.maxOutputTokens === opencodeDefault)"))
        XCTAssertTrue(pluginSource.contains("const mtplxRequestedOutputHeader = \"x-mtplx-max-response-tokens\";"))
        XCTAssertTrue(pluginSource.contains("x-mtplx-session-id"))

        // Repeat sync with unchanged configuration: no rewrite churn.
        let repeated = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8000,
                contextWindow: nil
            )
        )
        XCTAssertFalse(repeated.didChange)
        XCTAssertNil(repeated.backupPath)
    }

    func testOpenCodeIntegrationUsesGemmaModelIdentityForGemmaBundles() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/hf-release/Gemma4-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18095,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/gemma4-mtplx-optimized-speed")

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        XCTAssertEqual(root["model"]?.stringValue, "mtplx/gemma4-mtplx-optimized-speed")
        XCTAssertEqual(root["small_model"]?.stringValue, "mtplx/gemma4-mtplx-optimized-speed")
        let providers = try XCTUnwrap(root["provider"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let models = try XCTUnwrap(mtplx["models"]?.objectValue)
        let model = try XCTUnwrap(models["gemma4-mtplx-optimized-speed"]?.objectValue)
        // Gemma has no verified reasoning codec: reasoning stays declared
        // off and no effort dial or picker is written.
        XCTAssertEqual(model["reasoning"]?.boolValue, false)
        XCTAssertEqual(model["temperature"]?.boolValue, true)
        XCTAssertNil(model["interleaved"])
        XCTAssertNil(model["options"])
        XCTAssertNil(model["variants"])
    }

    func testOpenCodeIntegrationKeepsQwen35BModelIdentity() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18097,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/mtplx-qwen36-35b-a3b-optimized-speed")

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        XCTAssertEqual(root["model"]?.stringValue, "mtplx/mtplx-qwen36-35b-a3b-optimized-speed")
        let providers = try XCTUnwrap(root["provider"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let models = try XCTUnwrap(mtplx["models"]?.objectValue)
        XCTAssertNotNil(models["mtplx-qwen36-35b-a3b-optimized-speed"])
    }

    func testOpenCodeIntegrationKeepsQwen4BModelIdentity() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/Qwen3.5-4B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18098,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/qwen3.5-4b-mtplx-optimized-speed")

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        XCTAssertEqual(root["model"]?.stringValue, "mtplx/qwen3.5-4b-mtplx-optimized-speed")
        let providers = try XCTUnwrap(root["provider"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let models = try XCTUnwrap(mtplx["models"]?.objectValue)
        XCTAssertNotNil(models["qwen3.5-4b-mtplx-optimized-speed"])
    }

    func testOpenCodeIntegrationUsesStepfunModelIdentityAndStepPolicy() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                host: "127.0.0.1",
                port: 18096,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/step-3.7-flash-mtplx-step3p5")

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        XCTAssertEqual(root["model"]?.stringValue, "mtplx/step-3.7-flash-mtplx-step3p5")
        XCTAssertEqual(root["small_model"]?.stringValue, "mtplx/step-3.7-flash-mtplx-step3p5")
        let providers = try XCTUnwrap(root["provider"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let models = try XCTUnwrap(mtplx["models"]?.objectValue)
        let model = try XCTUnwrap(models["step-3.7-flash-mtplx-step3p5"]?.objectValue)
        // Step ships a low/medium/high effort dial with a low default; the
        // dial default rides options.reasoningEffort and OpenCode's built-in
        // picker is trimmed to the family levels.
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
        XCTAssertEqual(model["temperature"]?.boolValue, true)
        XCTAssertNil(model["interleaved"])
        XCTAssertEqual(
            model["options"]?.objectValue?["reasoningEffort"]?.stringValue,
            "low"
        )
        let variants = try XCTUnwrap(model["variants"]?.objectValue)
        XCTAssertEqual(
            Set(variants.keys),
            ["none", "minimal", "xhigh", "low", "medium", "high"]
        )
        for tier in ["none", "minimal", "xhigh"] {
            XCTAssertEqual(variants[tier]?.objectValue?["disabled"]?.boolValue, true, tier)
        }
        for tier in ["low", "medium", "high"] {
            XCTAssertEqual(
                variants[tier]?.objectValue?["reasoningEffort"]?.stringValue,
                tier,
                tier
            )
        }
    }

    func testOpenCodeIntegrationMirrorsQwen38EffortDial() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        // No app dial set: the family default (medium) is mirrored.
        _ = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.8-27B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18099,
                contextWindow: nil
            )
        )
        var root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        var model = try XCTUnwrap(
            root["provider"]?.objectValue?["mtplx"]?.objectValue?["models"]?
                .objectValue?["mtplx-qwen38-27b-optimized-speed"]?.objectValue
        )
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
        XCTAssertEqual(model["temperature"]?.boolValue, true)
        XCTAssertEqual(
            model["options"]?.objectValue?["reasoningEffort"]?.stringValue,
            "medium"
        )
        // OpenCode's effort picker is trimmed to the official Qwen3.8 dial:
        // the client's none/minimal/high tiers are disabled, xhigh/medium/low
        // stay selectable (an explicit pick wins for that request).
        var variants = try XCTUnwrap(model["variants"]?.objectValue)
        // Tiers outside the family dial are disabled; every family tier is
        // an explicit variant (Desktop 1.18.21 does not surface its built-in
        // effort list for custom openai-compatible providers - xhigh was
        // missing from the live picker until declared explicitly).
        XCTAssertEqual(
            Set(variants.keys),
            ["none", "minimal", "high", "xhigh", "medium", "low"]
        )
        for tier in ["none", "minimal", "high"] {
            XCTAssertEqual(variants[tier]?.objectValue?["disabled"]?.boolValue, true, tier)
        }
        for tier in ["xhigh", "medium", "low"] {
            XCTAssertEqual(
                variants[tier]?.objectValue?["reasoningEffort"]?.stringValue,
                tier,
                tier
            )
        }

        // Changing the effort dial in the app updates OpenCode like a mirror.
        let dialed = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.8-27B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18099,
                contextWindow: nil,
                reasoningEffort: "xhigh"
            )
        )
        XCTAssertTrue(dialed.didChange)
        root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        model = try XCTUnwrap(
            root["provider"]?.objectValue?["mtplx"]?.objectValue?["models"]?
                .objectValue?["mtplx-qwen38-27b-optimized-speed"]?.objectValue
        )
        XCTAssertEqual(
            model["options"]?.objectValue?["reasoningEffort"]?.stringValue,
            "xhigh"
        )
        variants = try XCTUnwrap(model["variants"]?.objectValue)
        XCTAssertEqual(
            Set(variants.keys),
            ["none", "minimal", "high", "xhigh", "medium", "low"]
        )
    }

    func testOpenCodeReasoningEffortRoutesFlashNextBeforeQwen38Markers() {
        // Both served ids carry the qwen4_exp dial (xhigh/medium/low).
        // The OpenCode surface writes the AGENT-lane default medium (engine
        // codec default_agent_effort, 2026-08-28 wall-clock A/B: xhigh
        // 150.2s vs medium 44.2s, same correct output); chat keeps xhigh.
        for served in ["mtplx-flash-next-bare-speed", "mtplx-flash-next-optimized-speed"] {
            XCTAssertEqual(
                OpenCodeIntegration.reasoningEffortLevels(forModelID: served),
                ["xhigh", "medium", "low"],
                served
            )
            XCTAssertEqual(OpenCodeIntegration.reasoningEffort(forModelID: served), "medium", served)
        }
        // The HF repo id carries BOTH markers ("Qwen3.8" and "Flash-Next");
        // flash-next must win or the 27B arm would claim it (same value
        // today, distinct rationale and comment trail).
        XCTAssertEqual(
            OpenCodeIntegration.reasoningEffort(
                forModelID: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
            ),
            "medium"
        )
        // The other collision direction: plain 27B ids keep medium.
        XCTAssertEqual(
            OpenCodeIntegration.reasoningEffortLevels(forModelID: "mtplx-qwen38-27b-bare-speed"),
            ["xhigh", "medium", "low"]
        )
        XCTAssertEqual(
            OpenCodeIntegration.reasoningEffort(forModelID: "mtplx-qwen38-27b-bare-speed"),
            "medium"
        )
    }

    func testOpenCodeIntegrationMirrorsFlashNextEffortDial() throws {
        let url = temporaryDirectory().appendingPathComponent("opencode.json")
        let desktopSettingsURL = temporaryDirectory().appendingPathComponent("default.dat")
        let integration = OpenCodeIntegration(
            configURL: url,
            desktopSettingsStoreURL: desktopSettingsURL
        )

        // No app dial set: the qwen4_exp AGENT-lane default (medium, engine
        // codec default_agent_effort; chat keeps xhigh) is mirrored, and the
        // "Qwen3.8-Flash-Next" name resolves the Flash-Next served id, never
        // the dense-27B one it also substring-matches.
        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Youssofal--Qwen3.8-Flash-Next-MTPLX-Bare-Speed",
                host: "127.0.0.1",
                port: 18100,
                contextWindow: nil
            )
        )
        XCTAssertEqual(result.modelReference, "mtplx/mtplx-flash-next-bare-speed")

        var root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        var models = try XCTUnwrap(
            root["provider"]?.objectValue?["mtplx"]?.objectValue?["models"]?.objectValue
        )
        XCTAssertNil(models["mtplx-qwen38-27b-bare-speed"])
        var model = try XCTUnwrap(models["mtplx-flash-next-bare-speed"]?.objectValue)
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
        XCTAssertEqual(
            model["options"]?.objectValue?["reasoningEffort"]?.stringValue,
            "medium"
        )
        var variants = try XCTUnwrap(model["variants"]?.objectValue)
        // Tiers outside the family dial are disabled; every family tier is
        // an explicit variant (Desktop 1.18.21 does not surface its built-in
        // effort list for custom openai-compatible providers - xhigh was
        // missing from the live picker until declared explicitly).
        XCTAssertEqual(
            Set(variants.keys),
            ["none", "minimal", "high", "xhigh", "medium", "low"]
        )
        for tier in ["none", "minimal", "high"] {
            XCTAssertEqual(variants[tier]?.objectValue?["disabled"]?.boolValue, true, tier)
        }
        for tier in ["xhigh", "medium", "low"] {
            XCTAssertEqual(
                variants[tier]?.objectValue?["reasoningEffort"]?.stringValue,
                tier,
                tier
            )
        }

        // The Optimized Speed sibling resolves its own served id with the
        // same dial.
        _ = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18100,
                contextWindow: nil
            )
        )
        root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        models = try XCTUnwrap(
            root["provider"]?.objectValue?["mtplx"]?.objectValue?["models"]?.objectValue
        )
        model = try XCTUnwrap(models["mtplx-flash-next-optimized-speed"]?.objectValue)
        XCTAssertEqual(
            model["options"]?.objectValue?["reasoningEffort"]?.stringValue,
            "medium"
        )
        variants = try XCTUnwrap(model["variants"]?.objectValue)
        XCTAssertEqual(
            Set(variants.keys),
            ["none", "minimal", "high", "xhigh", "medium", "low"]
        )
    }

    func testPiIntegrationWritesCurrentPortAndNoHiddenCaps() throws {
        let url = temporaryDirectory().appendingPathComponent("models.json")
        let existing = """
        {
          "providers": {
            "anthropic": {"baseUrl": "https://api.anthropic.com"},
            "mtplx": {
              "baseUrl": "http://127.0.0.1:18119/v1",
              "models": [{"id": "mtplx-stale", "maxTokens": 4096}]
            }
          }
        }
        """
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(existing.utf8).write(to: url)

        let integration = PiIntegration(configURL: url)
        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8000,
                contextWindow: nil
            )
        )

        XCTAssertTrue(result.didChange)
        XCTAssertEqual(result.baseURL, "http://127.0.0.1:8000/v1")
        XCTAssertEqual(result.modelReference, "mtplx/mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(
            result.launchCommand,
            "pi --model mtplx/mtplx-qwen36-27b-optimized-speed --tools read,bash,edit,write,grep,find,ls "
                + "--append-system-prompt '\(PiIntegration.agentOperatingHintsURL().path)'"
        )
        XCTAssertNotNil(result.backupPath)

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        let providers = try XCTUnwrap(root["providers"]?.objectValue)
        XCTAssertNotNil(providers["anthropic"])
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        XCTAssertEqual(mtplx["baseUrl"]?.stringValue, "http://127.0.0.1:8000/v1")
        XCTAssertEqual(mtplx["api"]?.stringValue, "openai-completions")
        XCTAssertEqual(mtplx["apiKey"]?.stringValue, PiIntegration.localAPIKey)
        XCTAssertEqual(mtplx["authHeader"]?.boolValue, true)
        XCTAssertEqual(mtplx["headers"]?.objectValue?["x-mtplx-client"]?.stringValue, "pi")
        XCTAssertEqual(mtplx["compat"]?.objectValue?["maxTokensField"]?.stringValue, "max_tokens")
        XCTAssertEqual(mtplx["compat"]?.objectValue?["supportsDeveloperRole"]?.boolValue, false)
        XCTAssertEqual(mtplx["compat"]?.objectValue?["supportsReasoningEffort"]?.boolValue, true)
        XCTAssertEqual(mtplx["compat"]?.objectValue?["thinkingFormat"]?.stringValue, "qwen")

        let models = try XCTUnwrap(mtplx["models"]?.arrayValue)
        let model = try XCTUnwrap(models.first?.objectValue)
        XCTAssertEqual(model["id"]?.stringValue, "mtplx-qwen36-27b-optimized-speed")
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
        let thinkingLevelMap = try XCTUnwrap(model["thinkingLevelMap"]?.objectValue)
        XCTAssertEqual(thinkingLevelMap["minimal"], .null)
        XCTAssertEqual(thinkingLevelMap["xhigh"]?.stringValue, "xhigh")
        XCTAssertEqual(model["contextWindow"]?.intValue, 131_072)
        // Pi silently substitutes a 16,384 output ceiling for models whose
        // metadata omits maxTokens, so the real context ceiling must be
        // advertised (SYNC PAIR: mtplx/pi.py build_pi_provider_config); the
        // request-policy extension owns stripping Pi's generated wire cap.
        XCTAssertEqual(model["maxTokens"]?.intValue, 131_072)
        XCTAssertFalse(root.recursivelyContainsKey("max_response_tokens"))

        let extensionURL = url.deletingLastPathComponent()
            .appendingPathComponent("extensions", isDirectory: true)
            .appendingPathComponent(PiIntegration.requestPolicyExtensionName)
        let extensionSource = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(
            extensionSource.contains(
                "const mtplxModelID = \"mtplx-qwen36-27b-optimized-speed\";"
            )
        )
        // The ceiling the extension strips is the maxTokens advertised
        // above, the value Pi serializes on each request (SYNC PAIR:
        // mtplx/pi.py write_pi_models_config injected_max_tokens).
        XCTAssertTrue(
            extensionSource.contains("const mtplxPiInjectedDefaultMaxTokens = 131072;")
        )
        XCTAssertTrue(extensionSource.contains("x-mtplx-session-id"))
        XCTAssertTrue(extensionSource.contains("x-mtplx-client-entry-id"))

        // A repeat sync with an unchanged configuration must not report a
        // change: both the config and the extension are content-compared.
        let repeated = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "0.0.0.0",
                port: 8000,
                contextWindow: nil
            )
        )
        XCTAssertFalse(repeated.didChange)
    }

    func testPiIntegrationSyncPreservesUserEditsInMtplxBlock() throws {
        // #282 (intensifi): a re-sync must not clobber user edits inside the
        // MTPLX provider block; only connection identity is corrected.
        let url = temporaryDirectory().appendingPathComponent("models.json")
        let integration = PiIntegration(configURL: url)
        _ = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 8000,
                contextWindow: nil
            )
        )

        var root = try JSONDecoder().decode(
            [String: JSONValue].self, from: Data(contentsOf: url)
        )
        var providers = try XCTUnwrap(root["providers"]?.objectValue)
        var mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        var models = try XCTUnwrap(mtplx["models"]?.arrayValue)
        var model = try XCTUnwrap(models[0].objectValue)
        model["input"] = .array([.string("text"), .string("image")])
        model["maxTokens"] = .number(20_000)
        model["name"] = .string("My Local Qwen")
        model["thinkingLevelMap"] = .object([
            "minimal": .null,
            "low": .string("low"),
            "xhigh": .string("xhigh"),
        ])
        models[0] = .object(model)
        models.append(.object(["id": .string("user-second-model")]))
        mtplx["models"] = .array(models)
        var headers = mtplx["headers"]?.objectValue ?? [:]
        headers["x-user-header"] = .string("kept")
        mtplx["headers"] = .object(headers)
        providers["mtplx"] = .object(mtplx)
        root["providers"] = .object(providers)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try (try encoder.encode(root)).write(to: url)

        // The next launch lands on a new port: identity updates, edits stay.
        _ = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 9099,
                contextWindow: nil
            )
        )

        let merged = try JSONDecoder().decode(
            [String: JSONValue].self, from: Data(contentsOf: url)
        )
        let mergedProvider = try XCTUnwrap(merged["providers"]?.objectValue?["mtplx"]?.objectValue)
        XCTAssertEqual(mergedProvider["baseUrl"]?.stringValue, "http://127.0.0.1:9099/v1")
        XCTAssertEqual(
            mergedProvider["headers"]?.objectValue?["x-mtplx-client"]?.stringValue, "pi"
        )
        XCTAssertEqual(
            mergedProvider["headers"]?.objectValue?["x-user-header"]?.stringValue, "kept"
        )
        let mergedModels = try XCTUnwrap(mergedProvider["models"]?.arrayValue)
        let mergedModel = try XCTUnwrap(mergedModels[0].objectValue)
        XCTAssertEqual(
            mergedModel["input"]?.arrayValue?.compactMap(\.stringValue),
            ["text", "image"]
        )
        XCTAssertEqual(mergedModel["maxTokens"]?.intValue, 20_000)
        XCTAssertEqual(mergedModel["name"]?.stringValue, "My Local Qwen")
        XCTAssertEqual(
            mergedModel["thinkingLevelMap"]?.objectValue?["low"]?.stringValue, "low"
        )
        XCTAssertEqual(mergedModels[1].objectValue?["id"]?.stringValue, "user-second-model")
    }

    func testPiIntegrationExtensionRespectsUserOwnership() throws {
        // A user who replaces the managed extension owns it; MTPLX never
        // overwrites a file without the managed markers (#282).
        let url = temporaryDirectory().appendingPathComponent("models.json")
        let integration = PiIntegration(configURL: url)
        let configuration = MTPLXAppConfiguration(
            model: "/models/Qwen3.6-27B-MTPLX-Optimized-Speed",
            host: "127.0.0.1",
            port: 8000,
            contextWindow: nil
        )
        _ = try integration.sync(configuration: configuration)
        let extensionURL = url.deletingLastPathComponent()
            .appendingPathComponent("extensions", isDirectory: true)
            .appendingPathComponent(PiIntegration.requestPolicyExtensionName)
        let managedSource = try String(contentsOf: extensionURL, encoding: .utf8)
        XCTAssertTrue(managedSource.contains("MTPLX-managed"))

        let userSource = "export default function (pi) {}\n"
        try Data(userSource.utf8).write(to: extensionURL)
        _ = try integration.sync(configuration: configuration)
        XCTAssertEqual(
            try String(contentsOf: extensionURL, encoding: .utf8),
            userSource
        )

        // Restoring a managed copy re-enables updates.
        try Data(managedSource.utf8).write(to: extensionURL)
        _ = try integration.sync(configuration: configuration)
        XCTAssertTrue(
            try String(contentsOf: extensionURL, encoding: .utf8)
                .contains("MTPLX-managed")
        )
    }

    func testPiIntegrationUsesGemmaModelIdentityForGemmaBundles() throws {
        let url = temporaryDirectory().appendingPathComponent("models.json")
        let integration = PiIntegration(configURL: url)

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/hf-release/Gemma4-MTPLX-Optimized-Speed",
                host: "127.0.0.1",
                port: 18095,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/gemma4-mtplx-optimized-speed")
        XCTAssertTrue(result.launchCommand.contains("--model mtplx/gemma4-mtplx-optimized-speed"))

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        let providers = try XCTUnwrap(root["providers"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        let models = try XCTUnwrap(mtplx["models"]?.arrayValue)
        let model = try XCTUnwrap(models.first?.objectValue)
        XCTAssertEqual(model["id"]?.stringValue, "gemma4-mtplx-optimized-speed")
    }

    func testPiIntegrationUsesStepfunModelIdentity() throws {
        let url = temporaryDirectory().appendingPathComponent("models.json")
        let integration = PiIntegration(configURL: url)

        let result = try integration.sync(
            configuration: MTPLXAppConfiguration(
                model: "/Users/tester/Documents/MTPLX/models/Step-3.7-Flash-MTPLX-step3p5",
                host: "127.0.0.1",
                port: 18096,
                contextWindow: nil
            )
        )

        XCTAssertEqual(result.modelReference, "mtplx/step-3.7-flash-mtplx-step3p5")
        XCTAssertTrue(result.launchCommand.contains("--model mtplx/step-3.7-flash-mtplx-step3p5"))

        let root = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: url))
        let providers = try XCTUnwrap(root["providers"]?.objectValue)
        let mtplx = try XCTUnwrap(providers["mtplx"]?.objectValue)
        XCTAssertEqual(mtplx["compat"]?.objectValue?["supportsReasoningEffort"]?.boolValue, true)
        XCTAssertEqual(mtplx["compat"]?.objectValue?["thinkingFormat"]?.stringValue, "qwen")
        // The old per-family compat "reasoningEffort" hint is gone: it is not
        // a Pi 0.84.x schema key, and the server owns per-family narrowing.
        XCTAssertNil(mtplx["compat"]?.objectValue?["reasoningEffort"])
        let models = try XCTUnwrap(mtplx["models"]?.arrayValue)
        let model = try XCTUnwrap(models.first?.objectValue)
        XCTAssertEqual(model["id"]?.stringValue, "step-3.7-flash-mtplx-step3p5")
        XCTAssertEqual(model["reasoning"]?.boolValue, true)
    }

    func testPiLaunchUsesConfiguredAgentWorkspace() throws {
        let workspace = temporaryDirectory()
            .appendingPathComponent("bowmasters", isDirectory: true)
        try FileManager.default.createDirectory(
            at: workspace,
            withIntermediateDirectories: true
        )

        let configuration = MTPLXAppConfiguration(
            hermesWorkspacePath: workspace.path
        )

        XCTAssertEqual(
            PiIntegration.resolvedWorkspacePath(configuration: configuration),
            workspace.path
        )
        XCTAssertTrue(
            PiIntegration.launchCommand(for: configuration.model)
                .contains("--tools read,bash,edit,write,grep,find,ls")
        )
        XCTAssertTrue(
            PiIntegration.launchCommand(for: configuration.model)
                .contains("--append-system-prompt")
        )
        XCTAssertTrue(
            PiIntegration.agentOperatingHints.contains("converge after roughly 10 to 14 tool calls")
        )
        XCTAssertTrue(PiIntegration.isPiAgentCommand("pi"))
        XCTAssertTrue(
            PiIntegration.isPiAgentCommand(
                "/opt/homebrew/bin/pi --model mtplx/mtplx-qwen36-27b-optimized-speed --tools read,bash,edit,write,grep,find,ls --append-system-prompt /Users/example/.mtplx/pi-agent-operating-hints.md"
            )
        )
        XCTAssertTrue(
            PiIntegration.isPiAgentCommand(
                "/opt/homebrew/bin/node /opt/homebrew/lib/node_modules/@earendil-works/pi-coding-agent/dist/cli.js --model mtplx/mtplx-qwen36-27b-optimized-speed --tools read,bash"
            )
        )
        XCTAssertTrue(
            PiIntegration.isPiAgentCommand(
                "/opt/homebrew/bin/node /opt/homebrew/bin/pi --model mtplx/mtplx-qwen36-27b-optimized-speed"
            )
        )
        XCTAssertFalse(
            PiIntegration.isPiAgentCommand("/bin/zsh -lc ps -axo pid=,command= | rg pi")
        )
        XCTAssertFalse(
            PiIntegration.isPiAgentCommand(
                "/opt/homebrew/bin/node /tmp/other/cli.js --model mtplx/mtplx-qwen36-27b-optimized-speed"
            )
        )
    }

    @MainActor
    func testOpenCodeDesktopReloadReportsUnavailableWhenAppIsMissing() async {
        let integration = OpenCodeIntegration(
            configURL: temporaryDirectory().appendingPathComponent("opencode.json"),
            desktopApplicationURL: temporaryDirectory().appendingPathComponent("MissingOpenCode.app")
        )

        let result = await integration.reloadDesktopAfterDaemonReady()

        XCTAssertEqual(result.action, .unavailable)
        XCTAssertFalse(result.wasRunning)
        XCTAssertFalse(result.didOpen)
        XCTAssertTrue(result.detail.contains("OpenCode.app not found"))
    }

    func testClientHandoffNoticeSurfacesOpenCodeMissing() {
        let result = OpenCodeDesktopResult(
            action: .unavailable,
            wasRunning: false,
            didTerminateExistingInstance: false,
            didOpen: false,
            detail: "OpenCode.app not found at /Applications/OpenCode.app"
        )

        let notice = ClientHandoffNotice.openCode(result: result)

        XCTAssertEqual(notice.target, .openCode)
        XCTAssertEqual(notice.status, "Needs OpenCode Desktop")
        XCTAssertTrue(notice.detail.contains("/Applications/OpenCode.app"))
        XCTAssertTrue(notice.isWarning)
    }

    func testClientHandoffNoticeSurfacesPiTerminalWithoutAgent() {
        let result = PiLaunchResult(
            action: .launched,
            command: "pi --model mtplx/qwen3.5-4b-mtplx-optimized-speed",
            detail: "opened Pi in Terminal for the MTPLX daemon",
            launchedProcessIDs: []
        )

        let notice = ClientHandoffNotice.pi(result: result)

        XCTAssertEqual(notice?.target, .pi)
        XCTAssertEqual(notice?.status, "Pi not detected")
        XCTAssertTrue(notice?.detail.contains("no Pi agent process") == true)
        XCTAssertEqual(notice?.isWarning, true)
    }

    func testClientHandoffNoticeStaysQuietForRunningPiAgent() {
        let result = PiLaunchResult(
            action: .launched,
            command: "pi --model mtplx/qwen3.5-4b-mtplx-optimized-speed",
            detail: "opened Pi in Terminal for the MTPLX daemon",
            launchedProcessIDs: [12345]
        )

        XCTAssertNil(ClientHandoffNotice.pi(result: result))
    }

    func testClientHandoffNoticeSurfacesHermesUnavailable() {
        let result = HermesLaunchResult(
            action: .unavailable,
            command: "hermes chat --profile mtplx",
            detail: "Hermes is not installed or not on PATH."
        )

        let notice = ClientHandoffNotice.hermes(result: result)

        XCTAssertEqual(notice?.target, .hermes)
        XCTAssertEqual(notice?.status, "Hermes did not start")
        XCTAssertTrue(notice?.detail.contains("not installed") == true)
        XCTAssertEqual(notice?.isWarning, true)
    }

    func testOpenCodeDesktopStateRepairPrunesMissingWorkspace() throws {
        let directory = temporaryDirectory()
        let storeURL = directory.appendingPathComponent("opencode.global.dat")
        let presentProject = directory.appendingPathComponent("live-project")
        try FileManager.default.createDirectory(at: presentProject, withIntermediateDirectories: true)
        let missingProject = "/private/tmp/mtplx-opencode-desktop-qa"

        func projectKey(_ path: String) -> String {
            Data(path.utf8)
                .base64EncodedString()
                .replacingOccurrences(of: "+", with: "-")
                .replacingOccurrences(of: "/", with: "_")
                .trimmingCharacters(in: CharacterSet(charactersIn: "="))
        }

        let root: [String: String] = [
            "layout": """
            {"sessionTabs":{"\(projectKey(missingProject))/ses_dead":{"all":[]},"\(projectKey(presentProject.path))/ses_live":{"all":["context"]}},"sessionView":{"\(projectKey(missingProject))/ses_dead":{"scroll":{}},"\(projectKey(presentProject.path))/ses_live":{"scroll":{}}}}
            """,
            "layout.page": """
            {"lastProjectSession":{"\(missingProject)":{"directory":"\(missingProject)","id":"ses_dead"},"\(presentProject.path)":{"directory":"\(presentProject.path)","id":"ses_live"}},"workspaceExpanded":{"\(missingProject)":true,"\(presentProject.path)":true}}
            """,
            "server": """
            {"projects":{"local":[{"worktree":"\(missingProject)","expanded":true},{"worktree":"\(presentProject.path)","expanded":true}]},"lastProject":{"local":"\(presentProject.path)"}}
            """
        ]
        let data = try JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted])
        try data.write(to: storeURL)

        let result = OpenCodeIntegration.repairDeadWorkspaceState(globalStoreURL: storeURL)

        XCTAssertEqual(result.status, "repaired")
        XCTAssertTrue(result.didChange)
        XCTAssertNotNil(result.backupPath)
        XCTAssertGreaterThanOrEqual(result.removedEntries, 4)
        let repaired = try String(contentsOf: storeURL, encoding: .utf8)
        XCTAssertFalse(repaired.contains("mtplx-opencode-desktop-qa"))
        let repairedRoot = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(repaired.utf8)) as? [String: String]
        )
        let serverText = try XCTUnwrap(repairedRoot["server"])
        let server = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(serverText.utf8)) as? [String: Any]
        )
        let projects = try XCTUnwrap(server["projects"] as? [String: Any])
        let local = try XCTUnwrap(projects["local"] as? [[String: Any]])
        XCTAssertEqual(local.count, 1)
        XCTAssertEqual(local.first?["worktree"] as? String, presentProject.path)
    }

    func testBackendStoreAppliesConfigurationToSettingsStore() async throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let settingsStore = MTPLXSettingsStore(settingsURL: url)
        let backend = await MTPLXBackendStore(settingsStore: settingsStore)
        let configuration = MTPLXAppConfiguration(
            model: "model-b",
            profile: "sustained",
            port: 8124,
            generationMode: "ar",
            loadMTP: false,
            contextWindow: 16384
        )

        try await backend.applyConfiguration(configuration, restartIfRunning: true)

        // Loading decodes through sanitize (one-shot migrations consume
        // their flags); the backend's live copy holds the configuration
        // exactly as applied. Both are correct for their surface.
        var loadedExpected = configuration
        loadedExpected.sanitizeLaunchCriticalFields()
        XCTAssertEqual(try settingsStore.load(), loadedExpected)
        let observed = await backend.configuration
        XCTAssertEqual(observed, configuration)
    }

    @MainActor
    func testStartDaemonPromptsToDownloadPartialModelInsteadOfGoingDegraded() async throws {
        let root = temporaryDirectory()
        let partialModel = root.appendingPathComponent("PartialQuality", isDirectory: true)
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        try FileManager.default.createDirectory(at: partialModel, withIntermediateDirectories: true)
        let option = MTPLXModelOption(
            id: "partial-quality",
            displayName: "Partial Quality",
            shortName: "Quality",
            detail: "Test partial model",
            hfModelID: "Example/PartialQuality",
            localCandidates: [partialModel.path],
            sizeBytes: 123_456_789
        )
        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: partialModel.path,
                customModels: [option]
            ),
            settingsStore: settingsStore,
            modelDownloader: ModelDownloader(modelCacheRoot: cacheRoot)
        )

        await backend.startDaemon(target: .chat)

        let pending = try XCTUnwrap(backend.pendingModelDownload)
        XCTAssertEqual(pending.repoID, "Example/PartialQuality")
        XCTAssertEqual(pending.shortName, "Quality")
        XCTAssertEqual(pending.target, .chat)
        XCTAssertEqual(pending.launchAction, .start)
        XCTAssertEqual(pending.totalBytes, 123_456_789)
        XCTAssertEqual(
            pending.destinationPath,
            cacheRoot.appendingPathComponent("Example--PartialQuality", isDirectory: true).path
        )
        XCTAssertEqual(backend.daemonState, .stopped)
        XCTAssertEqual(backend.startupPhase, .idle)
        XCTAssertNil(backend.modelDownloadFailure)
        XCTAssertNil(backend.modelDownloadProgress)
        XCTAssertEqual(try settingsStore.load().lastLaunchTarget, LaunchTarget.chat.rawValue)
    }

    @MainActor
    func testStartDaemonPromptsToDownloadCurrentHuggingFaceModel() async {
        let root = temporaryDirectory()
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: cacheRoot)
        )

        await backend.startDaemon(target: .openCode)

        let pending = backend.pendingModelDownload
        XCTAssertEqual(pending?.repoID, "Example/NewModel")
        XCTAssertEqual(pending?.displayName, "NewModel")
        XCTAssertEqual(pending?.target, .openCode)
        XCTAssertEqual(pending?.launchAction, .start)
        XCTAssertNil(pending?.totalBytes)
        XCTAssertEqual(
            pending?.destinationPath,
            cacheRoot.appendingPathComponent("Example--NewModel", isDirectory: true).path
        )
    }

    @MainActor
    func testModelDownloadRetryClearsFailureAndIncompleteFinishDoesNotStart() async throws {
        let root = temporaryDirectory()
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        let incompletePath = cacheRoot.appendingPathComponent("Example--NewModel", isDirectory: true)
        try FileManager.default.createDirectory(at: incompletePath, withIntermediateDirectories: true)
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: cacheRoot)
        )

        await backend.startDaemon(target: .chat)
        let request = try XCTUnwrap(backend.pendingModelDownload)

        await backend.handleModelDownloadEvent(
            .failed(exitCode: 1, stderrTail: "network failed"),
            request: request
        )
        let failure = try XCTUnwrap(backend.modelDownloadFailure)
        XCTAssertTrue(
            failure.hasPrefix(
                "The download could not reach Hugging Face. Check the network connection and try again."
            ),
            failure
        )
        // No mirror is configured in this fixture, so the failure copy
        // points at the mirror option.
        XCTAssertTrue(failure.contains("HF download mirror"), failure)

        await backend.handleModelDownloadEvent(
            .progress(
                bytesOnDisk: 142 * 1_024 * 1_024,
                totalBytes: 28 * 1_024 * 1_024 * 1_024,
                smoothedBytesPerSecond: 24_000_000,
                etaSeconds: 120
            ),
            request: request
        )
        XCTAssertNil(backend.modelDownloadFailure)
        XCTAssertEqual(backend.modelDownloadProgress?.statusMessage, "Downloading")

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 28 * 1_024 * 1_024 * 1_024, path: incompletePath.path),
            request: request
        )

        XCTAssertFalse(backend.modelDownloadProgress?.isComplete ?? true)
        XCTAssertEqual(backend.modelDownloadProgress?.statusMessage, "Incomplete")
        XCTAssertEqual(backend.pendingModelDownload, request)
        XCTAssertEqual(backend.daemonState, .stopped)
        XCTAssertTrue(backend.modelDownloadFailure?.contains("files the source repo ships are still missing") ?? false)
    }

    @MainActor
    func testModelDownloadCancelMarksProgressPaused() async throws {
        let root = temporaryDirectory()
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: cacheRoot)
        )

        await backend.startDaemon(target: .chat)
        let request = try XCTUnwrap(backend.pendingModelDownload)
        await backend.handleModelDownloadEvent(
            .progress(
                bytesOnDisk: 512 * 1_024 * 1_024,
                totalBytes: 28 * 1_024 * 1_024 * 1_024,
                smoothedBytesPerSecond: 30_000_000,
                etaSeconds: 920
            ),
            request: request
        )

        backend.cancelModelDownload()

        let progress = try XCTUnwrap(backend.modelDownloadProgress)
        XCTAssertEqual(progress.statusMessage, "Paused")
        XCTAssertEqual(progress.bytesPerSecond, 0)
        XCTAssertNil(progress.etaSeconds)
        XCTAssertFalse(progress.isComplete)
    }

    @MainActor
    func testDismissModelDownloadPromptClearsPromptState() async {
        let root = temporaryDirectory()
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true))
        )

        await backend.startDaemon(target: .chat)
        XCTAssertNotNil(backend.pendingModelDownload)

        backend.dismissModelDownloadPrompt()

        XCTAssertNil(backend.pendingModelDownload)
        XCTAssertNil(backend.modelDownloadProgress)
        XCTAssertNil(backend.modelDownloadFailure)
    }

    @MainActor
    func testCompletedQwenDownloadOffersPostDownloadTune() async throws {
        let root = temporaryDirectory()
        let modelDir = try makeCompleteModel(named: "Example--Qwen3.6-Downloaded")
        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/Qwen3.6-Downloaded"),
            settingsStore: settingsStore
        )
        let request = PendingModelDownload(
            repoID: "Example/Qwen3.6-Downloaded",
            displayName: "Qwen 3.6 Downloaded",
            shortName: "Qwen Downloaded",
            target: .chat,
            launchAction: .restart,
            totalBytes: 10,
            destinationPath: modelDir.path
        )

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 10, path: modelDir.path),
            request: request
        )

        let pendingTune = try XCTUnwrap(backend.pendingModelTune)
        XCTAssertEqual(pendingTune.repoID, "Example/Qwen3.6-Downloaded")
        XCTAssertEqual(pendingTune.installedPath, modelDir.path)
        XCTAssertEqual(pendingTune.modelFamily, "qwen3_6")
        XCTAssertEqual(pendingTune.candidates, [.ar, .d1, .d2, .d3])
        XCTAssertTrue(backend.modelDownloadProgress?.isComplete ?? false)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsStore.settingsURL.path))
    }

    @MainActor
    func testCompletedUnsupportedDownloadSkipsTuneOffer() async throws {
        let root = temporaryDirectory()
        let modelDir = try makeCompleteModel(named: "PlainDownloadedModel", archID: nil)
        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/PlainDownloadedModel"),
            settingsStore: settingsStore
        )
        let request = PendingModelDownload(
            repoID: "Example/PlainDownloadedModel",
            displayName: "Plain Model",
            shortName: "Plain",
            target: .chat,
            launchAction: .restart,
            totalBytes: 10,
            destinationPath: modelDir.path
        )

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 10, path: modelDir.path),
            request: request
        )

        XCTAssertNil(backend.pendingModelTune)
        XCTAssertNil(backend.pendingModelDownload)
        XCTAssertEqual(try settingsStore.load().model, modelDir.path)
    }

    @MainActor
    func testSkippingPostDownloadTunePersistsMTPDefaultInsteadOfAR() async throws {
        let root = temporaryDirectory()
        let modelDir = try makeCompleteModel(named: "Example--Qwen3.6-Downloaded")
        let settingsStore = MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                model: "Example/Qwen3.6-Downloaded",
                generationMode: "ar",
                loadMTP: false
            ),
            settingsStore: settingsStore
        )
        let request = PendingModelDownload(
            repoID: "Example/Qwen3.6-Downloaded",
            displayName: "Qwen 3.6 Downloaded",
            shortName: "Qwen Downloaded",
            target: .chat,
            launchAction: .restart,
            totalBytes: 10,
            destinationPath: modelDir.path
        )

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 10, path: modelDir.path),
            request: request
        )
        backend.skipPendingModelTune()

        let deadline = Date().addingTimeInterval(2)
        while backend.pendingModelTune != nil && Date() < deadline {
            try await Task.sleep(nanoseconds: 10_000_000)
        }

        let saved = try settingsStore.load()
        XCTAssertEqual(saved.model, modelDir.path)
        XCTAssertEqual(saved.generationMode, "mtp")
        XCTAssertTrue(saved.loadMTP)
        XCTAssertEqual(saved.compatibleTunedDepth(), 2)
        XCTAssertNil(backend.pendingModelTune)
        XCTAssertNil(backend.pendingModelDownload)
    }

    func testModelOptionDecodesLegacyRowsWithoutLaunchPolicy() throws {
        let option = try JSONDecoder().decode(
            MTPLXModelOption.self,
            from: Data("""
            {
              "id": "custom-example",
              "displayName": "Example",
              "shortName": "Example",
              "detail": "Legacy row",
              "hfModelID": "Example/Model",
              "localCandidates": ["~/.mtplx/models/Example--Model"]
            }
            """.utf8)
        )

        XCTAssertEqual(option.id, "custom-example")
        XCTAssertEqual(option.aliases, [])
        XCTAssertEqual(option.sizeBytes, 0)
        XCTAssertEqual(option.recommendedFor, [])
    }

    func testOptimizedQualityCatalogEntryIsSelectable() throws {
        let option = try XCTUnwrap(MTPLXModelOption.option(matching: "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality"))

        XCTAssertEqual(option.id, "optimized-quality")
        XCTAssertEqual(option.shortName, "Qwen 3.6 27B Optimized Quality")
        XCTAssertEqual(option.hfModelID, "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality")
    }

    /// A healthy server the app does not hold is not a ready daemon (#528):
    /// the benchmark used to run against whatever answered on the port and
    /// post settings to it. This one carries an app launch id, so readiness
    /// goes to a start, which would adopt it; here the start first needs
    /// the model downloaded, and stops there, before any launch step. The
    /// app's own daemon passing the check is covered in
    /// DaemonReconnectTests.
    func testBenchmarkReadinessDoesNotTakeAServerTheAppDoesNotHold() async throws {
        let port = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }
        let root = temporaryDirectory()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel", port: port),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true))
        )

        do {
            _ = try await backend.ensureDaemonReadyForBenchmark()
            XCTFail("a server the app does not hold is not a ready daemon")
        } catch BenchmarkDaemonReadinessError.modelDownloadRequired {
            // Readiness went to a start of the app's own daemon instead.
        }

        let storedHealth = await backend.health
        XCTAssertNil(storedHealth, "the other server's /health never becomes the app's")
    }

    func testStopDaemonRestoresFansWhenFanModeCacheIsStale() async throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let postLog = root.appendingPathComponent("fan-posts.jsonl")
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-mtplx-fans",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            HEALTH = json.loads(r'''\(Self.healthJSON)''')
            POST_LOG = r'''\(postLog.path)'''

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def _json(self, payload):
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self):
                    if self.path == "/health":
                        self._json(HEALTH)
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    if self.path == "/v1/mtplx/thermal/fan_mode":
                        length = int(self.headers.get("Content-Length", "0") or "0")
                        raw = self.rfile.read(length) if length else b"{}"
                        request = json.loads(raw.decode("utf-8") or "{}")
                        with open(POST_LOG, "a", encoding="utf-8") as handle:
                            json.dump(request, handle)
                            handle.write("\\n")
                        self._json({
                            "verified": True,
                            "current_mode": request.get("mode") or "auto",
                            "result": {"ok": True},
                            "fan_summary": {"ok": True},
                        })
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let server = Process()
        server.executableURL = script
        try server.run()
        defer { server.terminate() }

        let client = MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:\(port)")!)
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if let health = try? await client.health(), health.ok {
                break
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }

        let probe = FanFallbackProbe()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: port, pinFansAtMaxOnStart: true),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )
        // This copy's own server ran (the store launches or adopts one).
        await MainActor.run { backend.ownServerRanSinceFanRestore = true }

        await backend.stopDaemon()
        // Fan restore + process reap now run in a detached teardown task so
        // the Stop/Play button isn't frozen for the ~5s reap; await it so we
        // observe the restore the app's quit path also waits on.
        await backend.awaitDaemonTeardown()

        let postLogText = (try? String(contentsOf: postLog, encoding: .utf8)) ?? ""
        XCTAssertTrue(
            postLogText.isEmpty,
            "Stop should not depend on daemon HTTP fan restore, got POST log: \(postLogText)"
        )
        let currentFanMode = await backend.currentFanMode
        XCTAssertEqual(currentFanMode, "default")
        let fallbackCalls = await probe.count()
        XCTAssertGreaterThanOrEqual(fallbackCalls, 1)
    }

    func testStopDaemonUsesLocalThermalForgeFallbackWhenDaemonFanRestoreFails() async throws {
        let root = temporaryDirectory()
        let probe = FanFallbackProbe()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: try freeTCPPort(), pinFansAtMaxOnStart: true),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )
        await MainActor.run { backend.ownServerRanSinceFanRestore = true }

        await backend.stopDaemon()
        await backend.awaitDaemonTeardown()

        let fallbackCalls = await probe.count()
        XCTAssertGreaterThanOrEqual(fallbackCalls, 1)
        let currentFanMode = await backend.currentFanMode
        XCTAssertEqual(currentFanMode, "default")
    }

    func testStopDaemonRestoresFansEvenWhenStateLooksDefaultOnceItsOwnServerRan() async throws {
        let root = temporaryDirectory()
        let probe = FanFallbackProbe()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                port: try freeTCPPort(),
                fanMode: MTPLXFanMode.default.rawValue
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )
        await MainActor.run { backend.ownServerRanSinceFanRestore = true }

        await backend.stopDaemon()
        await backend.awaitDaemonTeardown()

        let fallbackCalls = await probe.count()
        XCTAssertGreaterThanOrEqual(fallbackCalls, 1)
        let currentFanMode = await backend.currentFanMode
        XCTAssertEqual(currentFanMode, "default")
    }

    /// 17 Nov: a QA copy of the app that never started a server reset the
    /// Mac's fans to auto when it quit (Quit runs Stop), during another
    /// tool's run that had pinned them at max. A copy that ran no server
    /// set nothing, so it leaves the fans alone, whatever its saved Smart or
    /// Max preference says.
    func testStopAndQuitLeaveTheFansAloneWhenThisCopyRanNoServer() async throws {
        for fanMode in [MTPLXFanMode.smart, .max, .default] {
            let root = temporaryDirectory()
            let probe = FanFallbackProbe()
            let backend = await MTPLXBackendStore(
                configuration: MTPLXAppConfiguration(
                    port: try freeTCPPort(),
                    fanMode: fanMode.rawValue,
                    pinFansAtMaxOnStart: fanMode == .max
                ),
                settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
                localFanRestorer: {
                    await probe.restore()
                }
            )

            await backend.stopDaemon()
            await backend.awaitDaemonTeardown()

            let calls = await probe.count()
            XCTAssertEqual(calls, 0, "a copy that ran no server touched the fans (preference \(fanMode))")
        }
    }

    /// A server of this copy's own started with fan mode Default leaves the
    /// fans to macOS, and so does Stop (and Quit, which runs Stop): resetting
    /// them would override whatever holds them (17 Nov: a run's keeper held
    /// them at max while the final block's QA copy quit). Smart and Max set
    /// the fans, so Stop still puts them back after those.
    @MainActor
    func testStopLeavesTheFansAloneAfterThisCopysServerRanWithDefaultFans() async throws {
        for (fanMode, restores) in [(MTPLXFanMode.default, false), (.smart, true), (.max, true)] {
            let probe = FanFallbackProbe()
            let backend = try fanTestBackend(fanMode: fanMode, probe: probe, engine: """
            #!/bin/sh
            echo "This is the long step; MTPLX is mapping the model into MLX."
            while true; do sleep 1; done
            """)

            let startTask = Task { @MainActor in
                await backend.startDaemon(target: .chat)
            }
            let deadline = Date().addingTimeInterval(3)
            while Date() < deadline, backend.daemonState != .starting {
                try? await Task.sleep(nanoseconds: 50_000_000)
            }
            XCTAssertEqual(backend.daemonState, .starting, "fan mode \(fanMode)")

            await backend.stopDaemon()
            await startTask.value
            await backend.awaitDaemonTeardown()

            let calls = await probe.count()
            if restores {
                XCTAssertGreaterThanOrEqual(calls, 1, "fan mode \(fanMode): Stop must put the fans back")
            } else {
                XCTAssertEqual(calls, 0, "fan mode \(fanMode): Stop touched fans this copy never set")
            }
        }
    }

    /// The same when the engine ends by itself before it was ready.
    @MainActor
    func testAFailedStartWithDefaultFansLeavesTheFansAlone() async throws {
        for (fanMode, restores) in [(MTPLXFanMode.default, false), (.smart, true), (.max, true)] {
            let probe = FanFallbackProbe()
            let backend = try fanTestBackend(fanMode: fanMode, probe: probe, engine: "#!/bin/sh\nsleep 0.2\nexit 1\n")
            await backend.startDaemon(target: .chat)
            // The app hears of the exit a moment after the start has failed.
            try await Task.sleep(nanoseconds: 300_000_000)
            await backend.awaitDaemonTeardown()

            let calls = await probe.count()
            XCTAssertEqual(calls > 0, restores, "fan mode \(fanMode): \(calls) fan resets after a failed start")
        }
    }

    /// A store with a complete fixture model and `engine` in place of MTPLX.
    @MainActor
    private func fanTestBackend(fanMode: MTPLXFanMode, probe: FanFallbackProbe, engine: String) throws -> MTPLXBackendStore {
        let root = temporaryDirectory()
        let modelDir = root.appendingPathComponent("complete-model", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "mtplx_runtime.json"] {
            try "{}".data(using: .utf8)!.write(to: modelDir.appendingPathComponent(file))
        }
        try Data([0]).write(to: modelDir.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: modelDir.appendingPathComponent("model.safetensors"))
        let fake = try makeExecutable(
            named: "mtplx-slow-start-\(fanMode.rawValue)",
            body: engine
        )
        return MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: modelDir.path,
                port: try freeTCPPort(),
                fanMode: fanMode.rawValue,
                pinFansAtMaxOnStart: fanMode == .max,
                customModels: [
                    MTPLXModelOption(
                        id: "complete-model",
                        displayName: "Complete Model",
                        shortName: "Complete",
                        detail: "Fixture model",
                        hfModelID: "Example/CompleteModel",
                        localCandidates: [modelDir.path]
                    )
                ]
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )
    }

    /// After its own server's fans are restored, a later Stop (or the Quit
    /// after a Stop) does not reset them again: by then another copy or
    /// tool may have set them.
    func testAFanRestoreIsNotRepeatedByALaterStop() async throws {
        let root = temporaryDirectory()
        let probe = FanFallbackProbe()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: try freeTCPPort()),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )
        await MainActor.run { backend.ownServerRanSinceFanRestore = true }

        await backend.stopDaemon()
        await backend.awaitDaemonTeardown()
        let afterFirstStop = await probe.count()
        XCTAssertGreaterThanOrEqual(afterFirstStop, 1)

        await backend.stopDaemon()
        await backend.awaitDaemonTeardown()
        let afterSecondStop = await probe.count()
        XCTAssertEqual(afterSecondStop, afterFirstStop)
    }

    @MainActor
    func testCancelDuringStartupLeavesAppStoppedAndRestoresFans() async throws {
        let root = temporaryDirectory()
        let modelDir = root.appendingPathComponent("complete-model", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "mtplx_runtime.json"] {
            try "{}".data(using: .utf8)!.write(to: modelDir.appendingPathComponent(file))
        }
        try Data([0]).write(to: modelDir.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: modelDir.appendingPathComponent("model.safetensors"))
        let fake = try makeExecutable(
            named: "mtplx-slow-start",
            body: """
            #!/bin/sh
            echo "This is the long step; MTPLX is mapping the model into MLX."
            while true; do sleep 1; done
            """
        )
        let probe = FanFallbackProbe()
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: modelDir.path,
                port: try freeTCPPort(),
                pinFansAtMaxOnStart: true,
                customModels: [
                    MTPLXModelOption(
                        id: "complete-model",
                        displayName: "Complete Model",
                        shortName: "Complete",
                        detail: "Fixture model",
                        hfModelID: "Example/CompleteModel",
                        localCandidates: [modelDir.path]
                    )
                ]
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            localFanRestorer: {
                await probe.restore()
            }
        )

        let startTask = Task { @MainActor in
            await backend.startDaemon(target: .chat)
        }
        let deadline = Date().addingTimeInterval(3)
        while Date() < deadline {
            if backend.daemonState == .starting {
                break
            }
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertEqual(backend.daemonState, .starting)

        await backend.stopDaemon()
        await startTask.value
        await backend.awaitDaemonTeardown()

        XCTAssertEqual(backend.daemonState, .stopped)
        XCTAssertEqual(backend.startupPhase, .idle)
        XCTAssertEqual(backend.currentFanMode, "default")
        let fallbackCalls = await probe.count()
        XCTAssertGreaterThanOrEqual(fallbackCalls, 1)
    }

    func testBenchmarkReadinessPromptsForModelDownloadWhenCold() async throws {
        let root = temporaryDirectory()
        let cacheRoot = root.appendingPathComponent("cache", isDirectory: true)
        let port = try freeTCPPort()
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/NewModel", port: port),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            modelDownloader: ModelDownloader(modelCacheRoot: cacheRoot)
        )

        do {
            _ = try await backend.ensureDaemonReadyForBenchmark()
            XCTFail("expected model download readiness failure")
        } catch BenchmarkDaemonReadinessError.modelDownloadRequired(let model) {
            XCTAssertEqual(model, "NewModel")
            let pendingModelDownload = await backend.pendingModelDownload
            XCTAssertEqual(pendingModelDownload?.target, .benchmark)
        } catch {
            XCTFail("unexpected error: \(error)")
        }
    }

    func testOpenWebUIStartFiresDaemonReadyHandoff() async throws {
        let root = temporaryDirectory()
        let modelDir = root.appendingPathComponent("complete-model", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "mtplx_runtime.json"] {
            try "{}".data(using: .utf8)!.write(to: modelDir.appendingPathComponent(file))
        }
        try Data([0]).write(to: modelDir.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: modelDir.appendingPathComponent("model.safetensors"))
        let port = try freeTCPPort()
        let healthJSON = Self.healthJSON.replacingOccurrences(of: "/models/test", with: modelDir.path)
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: healthJSON
        )
        defer { server.terminate() }

        let fake = try makeExecutable(named: "mtplx")
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: modelDir.path,
                port: port,
                customModels: [
                    MTPLXModelOption(
                        id: "complete-model",
                        displayName: "Complete Model",
                        shortName: "Complete",
                        detail: "Fixture model",
                        hfModelID: "Example/CompleteModel",
                        localCandidates: [modelDir.path]
                    )
                ]
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        )
        let handoff = expectation(description: "Open WebUI daemon-ready handoff")
        let readyTarget = LaunchTargetRecorder()
        await MainActor.run {
            backend.onDaemonReady = { target in
                readyTarget.target = target
                handoff.fulfill()
            }
        }

        await backend.startDaemon(target: .openWebUI)
        await fulfillment(of: [handoff], timeout: 2)

        let daemonState = await backend.daemonState
        let webChatURL = await backend.webChatURL.absoluteString

        let observedReadyTarget = await readyTarget.target

        XCTAssertEqual(observedReadyTarget, .openWebUI)
        XCTAssertEqual(daemonState, .running)
        XCTAssertEqual(webChatURL, "http://127.0.0.1:\(port)")
    }

    func testOpenWebUIHandoffSkipsIncompatiblePostStartSettingsPatch() async throws {
        let root = temporaryDirectory()
        let modelDir = root.appendingPathComponent("Qwen3.6-complete-model", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        for file in ["config.json", "tokenizer.json", "mtplx_runtime.json"] {
            try "{}".data(using: .utf8)!.write(to: modelDir.appendingPathComponent(file))
        }
        try Data([0]).write(to: modelDir.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: modelDir.appendingPathComponent("model.safetensors"))
        let port = try freeTCPPort()
        let healthJSON = Self.healthJSON.replacingOccurrences(of: "/models/test", with: modelDir.path)
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: healthJSON
        )
        defer { server.terminate() }

        let fake = try makeExecutable(named: "mtplx")
        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: modelDir.path,
                port: port,
                reasoning: "off"
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json"))
        )
        let handoff = expectation(description: "Open WebUI opens without an incompatible post-start settings patch")
        let readyTarget = LaunchTargetRecorder()
        await MainActor.run {
            backend.onDaemonReady = { target in
                readyTarget.target = target
                handoff.fulfill()
            }
        }

        await backend.startDaemon(target: .openWebUI)
        await fulfillment(of: [handoff], timeout: 2)
        await backend.refreshLogs()

        let daemonState = await backend.daemonState
        let logs = await backend.logs.map(\.message).joined(separator: "\n")
        let observedReadyTarget = await readyTarget.target

        XCTAssertEqual(observedReadyTarget, .openWebUI)
        XCTAssertEqual(daemonState, .running)
        XCTAssertFalse(logs.contains("post-start settings sync failed"))
    }

    @MainActor
    func testOpenWebUIBrowserURLIsChatRootNotDashboard() {
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(host: "127.0.0.1", port: 18083)
        )

        XCTAssertEqual(backend.webChatURL.absoluteString, "http://127.0.0.1:18083")
        XCTAssertEqual(backend.browserDashboardURL.absoluteString, "http://127.0.0.1:18083/dashboard")
    }

    @MainActor
    func testOpenWebUIBrowserURLBootstrapsBrowserAuthWhenAPIKeyIsConfigured() throws {
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                host: "127.0.0.1",
                port: 18083,
                apiKey: "dashboard-secret"
            )
        )

        let chatComponents = try XCTUnwrap(
            URLComponents(url: backend.webChatURL, resolvingAgainstBaseURL: false)
        )
        let chatQuery = Dictionary(
            uniqueKeysWithValues: (chatComponents.queryItems ?? []).compactMap { item in
                item.value.map { (item.name, $0) }
            }
        )
        XCTAssertEqual(chatComponents.path, "/mtplx/browser-auth")
        XCTAssertEqual(chatQuery["mtplx_api_key"], "dashboard-secret")
        XCTAssertEqual(chatQuery["next"], "/")

        let dashboardComponents = try XCTUnwrap(
            URLComponents(url: backend.browserDashboardURL, resolvingAgainstBaseURL: false)
        )
        let dashboardQuery = Dictionary(
            uniqueKeysWithValues: (dashboardComponents.queryItems ?? []).compactMap { item in
                item.value.map { (item.name, $0) }
            }
        )
        XCTAssertEqual(dashboardComponents.path, "/mtplx/browser-auth")
        XCTAssertEqual(dashboardQuery["mtplx_api_key"], "dashboard-secret")
        XCTAssertEqual(dashboardQuery["next"], "/dashboard/")
    }

    @MainActor
    func testOpenWebUIReadyHandoffOpensWebChatRoot() {
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(host: "127.0.0.1", port: 18083)
        )
        var openedURL: URL?
        let openWebChat = {
            openedURL = backend.webChatURL
        }
        backend.onDaemonReady = { target in
            if target == .openWebUI {
                openWebChat()
            }
        }

        backend.onDaemonReady?(.openWebUI)

        XCTAssertEqual(openedURL?.absoluteString, "http://127.0.0.1:18083")
    }

    @MainActor
    func testBackendStoreMigratesOpenCodeShapedChatSettings() throws {
        let url = temporaryDirectory().appendingPathComponent("settings.json")
        let settingsStore = MTPLXSettingsStore(settingsURL: url)
        let stale = MTPLXAppConfiguration(
            model: "/models/qwen",
            port: 18083,
            schedulerMode: "ar_batch",
            batchingPreset: "agent",
            ssdSessionCache: "on",
            lastLaunchTarget: LaunchTarget.chat.rawValue
        )
        try settingsStore.save(stale)
        let backend = MTPLXBackendStore(settingsStore: settingsStore)

        backend.loadPersistedSettings()

        XCTAssertEqual(backend.configuration.lastLaunchTarget, LaunchTarget.openCode.rawValue)
        XCTAssertEqual(try settingsStore.load().lastLaunchTarget, LaunchTarget.openCode.rawValue)
    }

    func testSSEParserAndDecoderHandleDashboardEvents() throws {
        let parser = SSEParser()
        let messages = parser.parse(
            """
            \(Self.sseBlock(event: "progress", json: #"{"kind":"progress","request_id":"r1","progress":{"decode_tok_s":42.0}}"#))

            \(Self.sseBlock(event: "snapshot", json: Self.snapshotJSON))
            """
        )
        XCTAssertEqual(messages.count, 2)
        XCTAssertEqual(messages[0].event, "progress")
        XCTAssertEqual(messages[1].event, "snapshot")

        let client = MetricsStreamClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:8000")!)
        )
        if case .progress(let payload) = try client.decode(message: messages[0]) {
            XCTAssertEqual(payload.values["request_id"]?.stringValue, "r1")
        } else {
            XCTFail("expected progress event")
        }
        if case .snapshot(let snapshot) = try client.decode(message: messages[1]) {
            XCTAssertEqual(snapshot.modelId, "mtplx-test-model")
            XCTAssertEqual(snapshot.latest?.decodeTokS, 55)
            XCTAssertEqual(snapshot.machine.chipName, "Apple M5 Max")
        } else {
            XCTFail("expected snapshot event")
        }
    }

    /// A stream snapshot that leaves the request rows out as unchanged keeps
    /// the rows the app holds; a full one replaces them.
    func testSnapshotWithUnchangedRowsKeepsTheRowsHeld() throws {
        let decoder = JSONDecoder()
        let full = try decoder.decode(DashboardSnapshot.self, from: Data(Self.snapshotJSON.utf8))
        XCTAssertNil(full.rowsUnchanged)
        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(Self.snapshotJSON.utf8)) as? [String: Any]
        )
        object["latest"] = NSNull()
        object["recent"] = [Any]()
        object["rows_unchanged"] = true
        let lean = try decoder.decode(
            DashboardSnapshot.self,
            from: JSONSerialization.data(withJSONObject: object)
        )
        XCTAssertEqual(lean.rowsUnchanged, true)
        XCTAssertNil(lean.latest)

        let kept = lean.keepingRows(of: full)
        XCTAssertEqual(kept.latest, full.latest)
        XCTAssertEqual(kept.recent, full.recent)
        XCTAssertEqual(kept.ts, lean.ts)
        XCTAssertEqual(full.keepingRows(of: lean), full)
        XCTAssertEqual(lean.keepingRows(of: nil), lean)
    }

    /// Two snapshots of an idle engine differ only in the engine's clock:
    /// its timestamp, its uptime and the lifetime block's copy of the
    /// uptime. That alone must not count as a change, or every view is
    /// woken once a second for nothing.
    func testSnapshotsThatDifferOnlyInTheEnginesClockAreTheSameSnapshot() throws {
        let first = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(Self.snapshotJSON.utf8))
        var later = first
        later.ts += 1
        later.uptimeS += 1
        later.lifetime.uptimeS += 1
        XCTAssertNotEqual(first, later)
        XCTAssertTrue(DashboardSnapshot.sameOffTheClock(first, later))
        later.activeRequests += 1
        XCTAssertFalse(DashboardSnapshot.sameOffTheClock(first, later))
        XCTAssertFalse(DashboardSnapshot.sameOffTheClock(first, nil))
        XCTAssertTrue(DashboardSnapshot.sameOffTheClock(nil, nil))
    }

    /// An idle engine as it really reports, after it has served a request:
    /// all three clocks move in every snapshot and nothing else does. The
    /// views are woken for the ages they draw from the clock, once in
    /// fifteen seconds, and at once when something real changes.
    @MainActor
    func testAnIdleEnginesSnapshotsWakeTheViewsOnceInFifteenSeconds() throws {
        var snapshot = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(Self.snapshotJSON.utf8))
        XCTAssertNotNil(snapshot.latest)
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-idle-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(),
            settingsStore: MTPLXSettingsStore(settingsURL: folder.appendingPathComponent("settings.json"))
        )
        store.setDaemonStateForTesting(.running)
        func send() {
            snapshot.ts += 1
            snapshot.uptimeS += 1
            snapshot.lifetime.uptimeS += 1
            store.applyMetricsEventForTesting(.snapshot(snapshot))
        }
        for _ in 0..<3 { send() }
        var wakes = 0
        let observer = store.objectWillChange.sink { wakes += 1 }
        defer { observer.cancel() }

        for _ in 0..<60 { send() }
        XCTAssertEqual(wakes, 4, "one snapshot a second for a minute")
        XCTAssertEqual(store.snapshot?.ts, snapshot.ts, "the stored snapshot fell behind the engine's clock")

        snapshot.lifetime.requestsTotal += 1
        send()
        XCTAssertEqual(wakes, 5, "a real change waited for the clock")
    }

    func testWaitingCountRequiresMatchingLiveQwen4Slots() throws {
        var frame = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(Self.snapshotJSON.utf8))
        frame.modelId = "mtplx-qwen4-35b-a3b-b4-plus-dn8"
        frame.inFlight = ["a", "b", "c", "d"].map {
            InFlightRequest(requestId: $0, startedS: 0, ageS: 1, promptPreview: "",
                            lastProgress: DynamicObject(), cancelled: false)
        }
        frame.activeRequests = 4
        frame.scheduler = DynamicObject(values: [
            "active_requests": .number(4), "v3_scheduler": .object([
                "active": .number(2), "waiting": .number(1), "prefix_waiting": .number(1),
                "active_slots": .array([.object(["request_id": .string("b")]), .object(["request_id": .string("a")])])
            ])
        ])
        XCTAssertEqual(frame.waitingRequestCount(now: 1.1, maxAge: 1), 2)
        XCTAssertNil(frame.waitingRequestCount(now: 3, maxAge: 1))
        frame.inFlight[0].requestId = "replacement"
        XCTAssertNil(frame.waitingRequestCount(now: 1.1, maxAge: 1))
        frame.scheduler = nil
        XCTAssertNil(frame.waitingRequestCount(now: 1.1, maxAge: 1))
    }

    func testInklingBatchPartitionWaitingCountAndNeutralSubtitle() throws {
        L10n.activate(.english)
        var frame = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(Self.snapshotJSON.utf8))
        let ids16 = (0..<16).map { "ink-\($0)" }
        let active8 = Array(ids16.prefix(8))
        let pending8 = Array(ids16.suffix(8))
        frame.modelId = "mtplx-inkling-2-mini-optimized-quality"

        func setInFlight(_ ids: [String]) {
            frame.inFlight = ids.map {
                InFlightRequest(requestId: $0, startedS: 0, ageS: 1, promptPreview: "",
                                lastProgress: DynamicObject(), cancelled: false)
            }
            frame.activeRequests = ids.count
        }
        func makeScheduler(
            total: Int,
            active: Int,
            pending: Int,
            activeIDs: [String]?,
            pendingIDs: [String]?,
            backend: JSONValue? = .string("inkling2_loop")
        ) -> DynamicObject {
            var batch: [String: JSONValue] = [
                "active": .number(Double(active)),
                "pending": .number(Double(pending)),
            ]
            if let backend { batch["backend"] = backend }
            if let activeIDs { batch["active_request_ids"] = .array(activeIDs.map { .string($0) }) }
            if let pendingIDs { batch["pending_request_ids"] = .array(pendingIDs.map { .string($0) }) }
            return DynamicObject(values: [
                "active_requests": .number(Double(total)),
                "mtp_batch": .object(batch),
            ])
        }
        func subtitle(now: TimeInterval = 1.1) -> String {
            MTPLXBackendStore.inFlightSubtitle(
                inFlight: frame.inFlight, snapshot: frame,
                daemonState: .running, connectionState: .open,
                now: now, maxAge: 1
            )
        }

        // Observed 8 active + 8 waiting, 8 + 3 shift, 8 + 0 waiters, 8 + 7 after waiter cancel, 0 + 16 pre-pump.
        setInFlight(ids16)
        frame.scheduler = makeScheduler(total: 16, active: 8, pending: 8, activeIDs: active8, pendingIDs: pending8)
        let part16 = try XCTUnwrap(frame.liveRequestPartition(now: 1.1, maxAge: 1))
        XCTAssertEqual(part16.activeRequestIDs, Set(active8))
        XCTAssertEqual(part16.waitingRequestIDs, Set(pending8))
        XCTAssertEqual(frame.waitingRequestCount(now: 1.1, maxAge: 1), 8)
        XCTAssertEqual(subtitle(), "8 active · 8 waiting")
        XCTAssertNil(frame.liveRequestPartition(now: 3, maxAge: 1))
        XCTAssertEqual(subtitle(now: 3), "16 requests")

        // Counts alone without IDs or mismatched cancelled waiter stay neutral ("16 requests" / "15 requests"), never "active".
        frame.scheduler = makeScheduler(total: 16, active: 8, pending: 8, activeIDs: nil, pendingIDs: nil)
        XCTAssertNil(frame.waitingRequestCount(now: 1.1, maxAge: 1))
        XCTAssertEqual(subtitle(), "16 requests")

        let ids15 = Array(ids16.dropLast())
        let pending7 = Array(pending8.dropLast())
        setInFlight(ids15)
        frame.scheduler = makeScheduler(total: 15, active: 8, pending: 8, activeIDs: active8, pendingIDs: pending8)
        XCTAssertNil(frame.waitingRequestCount(now: 1.1, maxAge: 1))
        XCTAssertEqual(subtitle(), "15 requests")
        frame.scheduler = makeScheduler(total: 15, active: 8, pending: 7, activeIDs: active8, pendingIDs: pending7)
        XCTAssertEqual(frame.waitingRequestCount(now: 1.1, maxAge: 1), 7)
        XCTAssertEqual(subtitle(), "8 active · 7 waiting")

        let ids11 = Array(ids16.prefix(11))
        setInFlight(ids11)
        frame.scheduler = makeScheduler(total: 11, active: 8, pending: 3, activeIDs: active8, pendingIDs: Array(ids11.suffix(3)))
        XCTAssertEqual(subtitle(), "8 active · 3 waiting")

        setInFlight(pending8)
        frame.scheduler = makeScheduler(total: 8, active: 8, pending: 0, activeIDs: pending8, pendingIDs: [])
        XCTAssertNil(frame.waitingRequestCount(now: 1.1, maxAge: 1))
        XCTAssertEqual(subtitle(), "8 active")

        setInFlight(ids16)
        frame.scheduler = makeScheduler(total: 16, active: 0, pending: 16, activeIDs: [], pendingIDs: ids16)
        XCTAssertEqual(frame.waitingRequestCount(now: 1.1, maxAge: 1), 16)
        XCTAssertEqual(subtitle(), "0 active · 16 waiting")

        // Overlapping IDs or non-Inkling models never match mtp_batch; lone non-batch Inkling stays "1 active".
        frame.scheduler = makeScheduler(total: 16, active: 8, pending: 8, activeIDs: active8, pendingIDs: ["ink-0"] + Array(pending8.dropFirst()))
        XCTAssertNil(frame.liveRequestPartition(now: 1.1, maxAge: 1))
        XCTAssertEqual(subtitle(), "16 requests")

        frame.modelId = "mtplx-qwen3.6-35b-a3b-speed"
        frame.scheduler = makeScheduler(total: 16, active: 8, pending: 8, activeIDs: active8, pendingIDs: pending8, backend: nil)
        XCTAssertNil(frame.liveRequestPartition(now: 1.1, maxAge: 1))
        frame.modelId = "mtplx-qwen4-35b-a3b-b4-plus-dn8"
        frame.scheduler = makeScheduler(total: 16, active: 8, pending: 8, activeIDs: active8, pendingIDs: pending8)
        XCTAssertNil(frame.liveRequestPartition(now: 1.1, maxAge: 1))

        frame.modelId = "mtplx-inkling-2-mini-optimized-quality"
        setInFlight(["solo-1"])
        frame.scheduler = makeScheduler(total: 1, active: 0, pending: 0, activeIDs: [], pendingIDs: [])
        XCTAssertEqual(subtitle(), "1 active")
    }

    func testSSEDecoderHandlesFlatPrefillEvents() throws {
        let client = MetricsStreamClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:8000")!)
        )
        let event = try client.decode(
            message: SSEMessage(
                event: "prefill",
                data: """
                {
                  "kind": "prefill",
                  "request_id": "r-prefill",
                  "session_id": "s1",
                  "phase": "chunk",
                  "tokens_done": 4096,
                  "tokens_total": 44988,
                  "live_prefill_tok_s": 212.5,
                  "elapsed_s": 19.2
                }
                """
            )
        )

        guard case .prefill(let payload) = event else {
            return XCTFail("expected prefill event")
        }
        XCTAssertEqual(payload.values["request_id"]?.stringValue, "r-prefill")
        XCTAssertEqual(payload.values["phase"]?.stringValue, "chunk")
        XCTAssertEqual(payload.values["live_prefill_tok_s"]?.doubleValue, 212.5)
    }

    func testAPIClientBuildsExpectedMetricsStreamURL() {
        let client = MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:8000")!)
        XCTAssertEqual(
            client.metricsStreamURL(snapshotIntervalMs: 500).absoluteString,
            "http://127.0.0.1:8000/v1/mtplx/metrics/stream?snapshot_interval_ms=500&rows=changed"
        )
    }

    func testMetricsStreamRequestCarriesAppAPIKey() throws {
        let client = MetricsStreamClient(
            apiClient: MTPLXAPIClient(
                baseURL: URL(string: "http://127.0.0.1:8000")!,
                apiKey: "dashboard-secret"
            )
        )

        let request = client.makeRequest(snapshotIntervalMs: 500)

        XCTAssertEqual(request.httpMethod, "GET")
        XCTAssertEqual(
            request.url?.absoluteString,
            "http://127.0.0.1:8000/v1/mtplx/metrics/stream?snapshot_interval_ms=500&rows=changed"
        )
        XCTAssertEqual(request.value(forHTTPHeaderField: "Accept"), "text/event-stream")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Cache-Control"), "no-cache")
        XCTAssertEqual(
            request.value(forHTTPHeaderField: "Authorization"),
            "Bearer dashboard-secret"
        )
    }

    @MainActor
    func testChatViewModelUsesRequestLocalDecodeReading() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length:
                        self.rfile.read(length)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    chunks = [
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                        },
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"index": 0, "delta": {"reasoning_content": "thinking"}}],
                            "mtplx_progress": {
                                "completion_tokens": 8,
                                "decode_tok_s": 36.5,
                                "display_decode_tok_s": 49.0,
                            },
                        },
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"index": 0, "delta": {"content": "done"}}],
                            "mtplx_progress": {
                                "completion_tokens": 12,
                                "decode_tok_s": 36.5,
                                "display_decode_tok_s": 49.0,
                            },
                        },
                        {
                            "id": "chatcmpl-test",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": 4,
                                "completion_tokens": 12,
                                "total_tokens": 16,
                            },
                            "mtplx_stats": {
                                "raw_decode_tok_s": 36.5,
                                "display_decode_tok_s": 49.0,
                            },
                        },
                    ]
                    for chunk in chunks:
                        self.wfile.write(sse(chunk))
                        self.wfile.flush()
                        time.sleep(0.02)
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("hello")

        let deadline = Date().addingTimeInterval(5)
        var heldDecode: Double?
        while Date() < deadline {
            if case .held(let value, _) = viewModel.chatDecodeReading {
                heldDecode = value
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertEqual(heldDecode ?? -1, 36.5, accuracy: 0.01)
        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "done")
    }

    @MainActor
    func testChatViewModelDoesNotCapNormalChatOutputTokens() async throws {
        let port = try freeTCPPort()
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let requestURL = root.appendingPathComponent("request.json")
        let script = try makeExecutable(
            named: "fake-chat-request-capture",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            REQUEST = r'''\(requestURL.path)'''

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(length) if length else b"{}"
                    with open(REQUEST, "wb") as f:
                        f.write(body)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse({
                        "id": "chatcmpl-no-token-cap",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-no-token-cap",
                        "choices": [{"index": 0, "delta": {"content": "unrestricted"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-no-token-cap",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("write a detailed answer")

        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if !viewModel.isStreaming,
               FileManager.default.fileExists(atPath: requestURL.path) {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        let payload = try chatRequestPayload(at: requestURL)
        XCTAssertNil(payload["max_tokens"])
        XCTAssertEqual(payload["stream"] as? Bool, true)
    }

    @MainActor
    func testChatViewModelPublishesSettledAssistantOnlyAfterStreamStops() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-delayed-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length:
                        self.rfile.read(length)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse({
                        "id": "chatcmpl-transition",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-transition",
                        "choices": [{"index": 0, "delta": {"reasoning_content": "thinking\\n"}}],
                    }))
                    self.wfile.flush()
                    time.sleep(0.20)
                    self.wfile.write(sse({
                        "id": "chatcmpl-transition",
                        "choices": [{"index": 0, "delta": {"content": "```python\\nprint('ok')\\n```"}}],
                    }))
                    self.wfile.flush()
                    time.sleep(0.35)
                    self.wfile.write(sse({
                        "id": "chatcmpl-transition",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 6, "total_tokens": 8},
                        "mtplx_stats": {"raw_decode_tok_s": 42.0},
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("generate code")

        let reasoningDeadline = Date().addingTimeInterval(5)
        var sawLiveReasoning = false
        while Date() < reasoningDeadline {
            if viewModel.isStreaming, viewModel.hasStreamingReasoning {
                sawLiveReasoning = true
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertTrue(sawLiveReasoning)
        XCTAssertTrue(viewModel.streamingContent.isEmpty)
        XCTAssertFalse(viewModel.hasStreamingContent)
        XCTAssertEqual(viewModel.visibleMessages.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.last?.role, .user)

        // Wait for the code line to reach the REVEALED document, not the
        // arrival buffer: `streamingContent` concatenates the unrevealed
        // buffer, and since the typewriter paces reveal over wall-clock
        // arrival (2026-09-02) the buffer holds the whole chunk while the
        // document is still one partial line. The old whole-chunk paste is
        // exactly the burst the pacer removed.
        let streamingDeadline = Date().addingTimeInterval(5)
        var sawLiveCode = false
        while Date() < streamingDeadline {
            if viewModel.isStreaming,
               viewModel.streamingContentDocument.rawText.contains("print('ok')") {
                sawLiveCode = true
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertTrue(sawLiveCode)
        XCTAssertTrue(viewModel.isStreaming)
        XCTAssertTrue(viewModel.hasStreamingReasoning)
        XCTAssertTrue(viewModel.hasStreamingContent)
        XCTAssertTrue(viewModel.shouldRenderStreamingAssistant)
        XCTAssertFalse(viewModel.streamingReasoningDocument.isEmpty)
        XCTAssertFalse(viewModel.streamingContentDocument.isEmpty)
        // "```python" is a finalized line block and print('ok') is at least
        // the live tail, so the document holds two or more line blocks.
        XCTAssertGreaterThanOrEqual(viewModel.streamingContentDocument.blocks.count, 2)
        XCTAssertFalse(viewModel.streamingContentDocument.blocks.contains { block in
            if case .codeFence = block.kind {
                return true
            }
            return false
        })
        XCTAssertEqual(viewModel.visibleMessages.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.last?.role, .user)

        let finishedDeadline = Date().addingTimeInterval(5)
        while Date() < finishedDeadline {
            if !viewModel.isStreaming {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertFalse(viewModel.hasStreamingReasoning)
        XCTAssertFalse(viewModel.hasStreamingContent)
        XCTAssertFalse(viewModel.shouldRenderStreamingAssistant)
        XCTAssertNil(viewModel.handoffAssistantMessageID)
        XCTAssertEqual(viewModel.visibleMessages.count, 2)
        XCTAssertEqual(viewModel.visibleMessages.last?.role, .assistant)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "```python\nprint('ok')\n```")
        XCTAssertEqual(viewModel.visibleMessages.last?.reasoningContent, "thinking\n")
        XCTAssertEqual(viewModel.visibleMessages.last?.finishReason, "stop")
    }

    @MainActor
    func testChatViewModelMovesLeakedThinkingTagsOutOfVisibleContent() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-thinking-tag-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length:
                        self.rfile.read(length)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for fragment in ["<thi", "nk>hidden plan", "</think>Visible answer."]:
                        self.wfile.write(sse({
                            "id": "chatcmpl-thinking-tags",
                            "choices": [{"index": 0, "delta": {"content": fragment}}],
                        }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-thinking-tags",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("answer visibly")

        let finishedDeadline = Date().addingTimeInterval(5)
        while Date() < finishedDeadline {
            if !viewModel.isStreaming,
               viewModel.visibleMessages.last?.role == .assistant {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        let assistant = try XCTUnwrap(viewModel.visibleMessages.last)
        XCTAssertEqual(assistant.visibleContent, "Visible answer.")
        XCTAssertEqual(assistant.reasoningContent, "hidden plan")
        XCTAssertFalse(assistant.visibleContent.contains("<think>"))
        XCTAssertFalse(assistant.visibleContent.contains("</think>"))
    }

    @MainActor
    func testChatViewModelNotifiesBackendWhenDaemonIsUnreachable() async throws {
        let port = try freeTCPPort()
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        var notified = false
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" },
            onDaemonUnreachable: {
                notified = true
            }
        )

        viewModel.send("hello")

        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if viewModel.lastError == .daemonStopped {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertEqual(viewModel.lastError, .daemonStopped)
        XCTAssertTrue(notified)
        XCTAssertFalse(viewModel.isStreaming)
    }

    @MainActor
    func testChatViewModelRetriesHTTPErrorWithoutDuplicatingUserTurn() async throws {
        let port = try freeTCPPort()
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let firstRequestURL = root.appendingPathComponent("request-1.json")
        let secondRequestURL = root.appendingPathComponent("request-2.json")
        let script = try makeExecutable(
            named: "fake-retry-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            FIRST = r'''\(firstRequestURL.path)'''
            SECOND = r'''\(secondRequestURL.path)'''

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                count = 0

                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(length) if length else b"{}"
                    Handler.count += 1
                    with open(FIRST if Handler.count == 1 else SECOND, "wb") as f:
                        f.write(body)
                    if Handler.count == 1:
                        payload = b"temporary retry failure"
                        self.send_response(500)
                        self.send_header("Content-Type", "text/plain")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse({
                        "id": "chatcmpl-retry",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-retry",
                        "choices": [{"index": 0, "delta": {"content": "retry ok"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-retry",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("retry me")

        let errorDeadline = Date().addingTimeInterval(5)
        while Date() < errorDeadline {
            if viewModel.lastError == .http(500, "temporary retry failure") {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertEqual(viewModel.lastError, .http(500, "temporary retry failure"))
        XCTAssertTrue(viewModel.canRetryLastUserMessage)
        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.visibleMessages.filter { $0.role == .user }.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "retry me")

        viewModel.retryLastUserMessage()

        let retryDeadline = Date().addingTimeInterval(5)
        while Date() < retryDeadline {
            if !viewModel.isStreaming,
               viewModel.visibleMessages.last?.visibleContent == "retry ok" {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertNil(viewModel.lastError)
        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.visibleMessages.filter { $0.role == .user }.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.filter { $0.role == .assistant }.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "retry ok")

        let firstRequest = try chatRequestPayload(at: firstRequestURL)
        let secondRequest = try chatRequestPayload(at: secondRequestURL)
        XCTAssertEqual(chatRoles(in: firstRequest), ["user"])
        XCTAssertEqual(chatRoles(in: secondRequest), ["user"])
        XCTAssertEqual(chatMessages(in: firstRequest).first?["content"] as? String, "retry me")
        XCTAssertEqual(chatMessages(in: secondRequest).first?["content"] as? String, "retry me")
    }

    @MainActor
    func testChatViewModelForcesAnswerAfterOneWebToolRound() async throws {
        let port = try freeTCPPort()
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let firstRequestURL = root.appendingPathComponent("web-request-1.json")
        let secondRequestURL = root.appendingPathComponent("web-request-2.json")
        let thirdRequestURL = root.appendingPathComponent("web-request-3.json")
        let script = try makeExecutable(
            named: "fake-web-tool-loop-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            FIRST = r'''\(firstRequestURL.path)'''
            SECOND = r'''\(secondRequestURL.path)'''
            THIRD = r'''\(thirdRequestURL.path)'''

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                count = 0

                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(length) if length else b"{}"
                    Handler.count += 1
                    target = FIRST if Handler.count == 1 else SECOND if Handler.count == 2 else THIRD
                    with open(target, "wb") as f:
                        f.write(body)

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()

                    if Handler.count == 1:
                        self.wfile.write(sse({
                            "id": "chatcmpl-web",
                            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-web",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": "call_fetch",
                                        "type": "function",
                                        "function": {"name": "fetch_url", "arguments": ""},
                                    }],
                                },
                            }],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-web",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "function": {"arguments": "{\\"url\\":\\"https://example.com/release\\"}"},
                                    }],
                                },
                            }],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-web",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        }))
                    else:
                        self.wfile.write(sse({
                            "id": "chatcmpl-web-final",
                            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-web-final",
                            "choices": [{"index": 0, "delta": {"content": "web answer"}}],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-web-final",
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let toolFactory = MTPLXChatToolFactory(
            urlFetcher: URLFetcher(
                transport: FixtureWebTransport(
                    body: "<html><title>Release</title><body>MTPLX_WEB_SINGLE_ROUND_0606</body></html>"
                ),
                cache: URLFetchCache()
            )
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            toolFactory: toolFactory,
            modelName: { "mtplx-test-model" }
        )
        _ = viewModel.createNewConversation()
        viewModel.webSearchEnabled = true

        viewModel.send("Read the latest release page.")

        let finishedDeadline = Date().addingTimeInterval(5)
        while Date() < finishedDeadline {
            if !viewModel.isStreaming,
               viewModel.visibleMessages.last?.visibleContent == "web answer" {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.lastError, nil)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "web answer")

        let firstRequest = try chatRequestPayload(at: firstRequestURL)
        let secondRequest = try chatRequestPayload(at: secondRequestURL)
        XCTAssertEqual(firstRequest["tool_choice"] as? String, "auto")
        XCTAssertEqual(secondRequest["tool_choice"] as? String, "none")
        XCTAssertEqual(chatRoles(in: secondRequest), ["user", "assistant", "tool"])
        let toolMessage = try XCTUnwrap(chatMessages(in: secondRequest).first { $0["role"] as? String == "tool" })
        XCTAssertTrue((toolMessage["content"] as? String ?? "").contains("MTPLX_WEB_SINGLE_ROUND_0606"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: thirdRequestURL.path))
    }

    // Issue #349: a "tool_calls" finish that arrives past the round budget
    // (here: the server ignores tool_choice "none" and emits another call)
    // used to persist the calls with NO results - the replayed transcript
    // then showed the model unanswered tool calls forever, which the model
    // reports as "I invoke the tool, but I do not receive any result or
    // output back". Every undispatched call must get a truthful, non-empty
    // tool result in the persisted conversation.
    @MainActor
    func testUndispatchedToolCallsBeyondRoundBudgetGetNonEmptyResults() async throws {
        let port = try freeTCPPort()
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let script = try makeExecutable(
            named: "fake-dangling-tool-loop-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                count = 0

                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    self.rfile.read(length) if length else b"{}"
                    Handler.count += 1

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()

                    call_id = "call_fetch" if Handler.count == 1 else "call_term"
                    name = "fetch_url" if Handler.count == 1 else "terminal"
                    args = (
                        "{\\"url\\":\\"https://example.com/release\\"}"
                        if Handler.count == 1
                        else "{\\"command\\":\\"ls ~/Dev\\"}"
                    )
                    self.wfile.write(sse({
                        "id": "chatcmpl-dangling",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-dangling",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": call_id,
                                    "type": "function",
                                    "function": {"name": name, "arguments": args},
                                }],
                            },
                        }],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-dangling",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let toolFactory = MTPLXChatToolFactory(
            urlFetcher: URLFetcher(
                transport: FixtureWebTransport(
                    body: "<html><title>Release</title><body>MTPLX_DANGLING_349</body></html>"
                ),
                cache: URLFetchCache()
            )
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            toolFactory: toolFactory,
            modelName: { "mtplx-test-model" }
        )
        _ = viewModel.createNewConversation()
        viewModel.webSearchEnabled = true

        viewModel.send("look at ~/Dev")

        let finishedDeadline = Date().addingTimeInterval(5)
        while Date() < finishedDeadline {
            if !viewModel.isStreaming { break }
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertFalse(viewModel.isStreaming)

        // The round-2 "terminal" call was never dispatched (budget spent).
        // It must still have a persisted, NON-EMPTY tool result.
        let repaired = try XCTUnwrap(
            viewModel.visibleMessages.first {
                $0.role == .tool && $0.toolCallId == "call_term"
            },
            "no tool-result message persisted for the undispatched call"
        )
        XCTAssertFalse(
            repaired.visibleContent
                .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        )
        XCTAssertTrue(repaired.visibleContent.contains("tool_not_executed"))

        // And the NEXT request's payload replays that non-empty result for
        // the call id - the exact surface the model reads.
        let payload = ChatViewModel.buildRequestMessages(
            from: viewModel.visibleMessages
        )
        let toolEntry = try XCTUnwrap(
            payload.first { $0.role == "tool" && $0.toolCallId == "call_term" }
        )
        XCTAssertFalse((toolEntry.content ?? "").isEmpty)
    }

    @MainActor
    func testUnreadableAttachmentDoesNotSendEmptyPrompt() throws {
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )
        let unreadable = ChatAttachment(
            filename: "empty.pdf",
            mimeType: "application/pdf",
            sizeBytes: 12,
            extractedText: ""
        )
        viewModel.pendingAttachments = [unreadable]

        XCTAssertFalse(viewModel.hasSendablePendingAttachments)
        viewModel.send("")

        XCTAssertNil(viewModel.current)
        XCTAssertTrue(viewModel.visibleMessages.isEmpty)
        XCTAssertEqual(viewModel.pendingAttachments.map(\.filename), ["empty.pdf"])
    }

    @MainActor
    func testRemovingUnreadableAttachmentRestoresComposerToPlainTextOnly() throws {
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )
        let unreadable = ChatAttachment(
            filename: "empty.pdf",
            mimeType: "application/pdf",
            sizeBytes: 12,
            extractedText: ""
        )
        viewModel.pendingAttachments = [unreadable]

        XCTAssertFalse(viewModel.hasSendablePendingAttachments)
        viewModel.removeAttachment(unreadable)

        XCTAssertTrue(viewModel.pendingAttachments.isEmpty)
        XCTAssertFalse(viewModel.hasSendablePendingAttachments)

        viewModel.send("")

        XCTAssertNil(viewModel.current)
        XCTAssertTrue(viewModel.visibleMessages.isEmpty)

        viewModel.send("plain text still sends")

        XCTAssertEqual(viewModel.visibleMessages.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.first?.visibleContent, "plain text still sends")
        XCTAssertTrue(viewModel.visibleMessages.first?.attachments.isEmpty ?? false)
        XCTAssertTrue(viewModel.pendingAttachments.isEmpty)
    }

    @MainActor
    func testUnreadableAttachmentIsNotPersistedWithReadableAttachment() async throws {
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )
        let unreadable = ChatAttachment(
            filename: "empty.pdf",
            mimeType: "application/pdf",
            sizeBytes: 12,
            extractedText: ""
        )
        let readable = ChatAttachment(
            filename: "notes.md",
            mimeType: "text/markdown",
            sizeBytes: 32,
            extractedText: "MTPLX_ATTACHMENT_MARKER"
        )
        viewModel.pendingAttachments = [unreadable, readable]

        XCTAssertTrue(viewModel.hasSendablePendingAttachments)
        viewModel.send("")

        XCTAssertEqual(viewModel.visibleMessages.count, 1)
        XCTAssertEqual(viewModel.visibleMessages.first?.attachments.map(\.filename), ["notes.md"])
        XCTAssertEqual(viewModel.pendingAttachments.map(\.filename), ["empty.pdf"])
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if viewModel.lastError == .daemonStopped {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }
        XCTAssertEqual(viewModel.lastError, .daemonStopped)
        XCTAssertFalse(viewModel.isStreaming)
    }

    func testFileExtractorReadsMarkdownDocxAndPDF() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-attachment-fixtures-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let mdURL = root.appendingPathComponent("notes.md")
        try "MTPLX_MARKDOWN_ATTACHMENT_0606".write(to: mdURL, atomically: true, encoding: .utf8)

        let docxURL = root.appendingPathComponent("brief.docx")
        try makeMinimalDocx(
            at: docxURL,
            text: "MTPLX_DOCX_ATTACHMENT_0606"
        )

        let pdfURL = root.appendingPathComponent("paper.pdf")
        try makeTextPDF(
            at: pdfURL,
            text: "MTPLX_PDF_ATTACHMENT_0606"
        )

        XCTAssertEqual(try FileExtractor.extract(from: mdURL).combinedText, "MTPLX_MARKDOWN_ATTACHMENT_0606")
        XCTAssertTrue(try FileExtractor.extract(from: docxURL).combinedText.contains("MTPLX_DOCX_ATTACHMENT_0606"))
        XCTAssertTrue(try FileExtractor.extract(from: pdfURL).combinedText.contains("MTPLX_PDF_ATTACHMENT_0606"))
    }

    @MainActor
    func testChatViewModelSendsReadableAttachmentFormatsOnly() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-attachment-send-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let mdURL = root.appendingPathComponent("notes.md")
        try "MTPLX_MARKDOWN_SEND_0606".write(to: mdURL, atomically: true, encoding: .utf8)
        let emptyURL = root.appendingPathComponent("empty.md")
        try "\n".write(to: emptyURL, atomically: true, encoding: .utf8)
        let docxURL = root.appendingPathComponent("brief.docx")
        try makeMinimalDocx(at: docxURL, text: "MTPLX_DOCX_SEND_0606")
        let pdfURL = root.appendingPathComponent("paper.pdf")
        try makeTextPDF(at: pdfURL, text: "MTPLX_PDF_SEND_0606")

        let port = try freeTCPPort()
        let captureURL = root.appendingPathComponent("request.json")
        let script = try makeExecutable(
            named: "fake-attachment-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            CAPTURE = r'''\(captureURL.path)'''

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    if self.path != "/v1/chat/completions":
                        self.send_response(404)
                        self.end_headers()
                        return
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(length) if length else b"{}"
                    with open(CAPTURE, "wb") as f:
                        f.write(body)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(sse({
                        "id": "chatcmpl-attachments",
                        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-attachments",
                        "choices": [{"index": 0, "delta": {"content": "attachments ok"}}],
                    }))
                    self.wfile.write(sse({
                        "id": "chatcmpl-attachments",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }))
                    self.wfile.write(b"data: [DONE]\\n\\n")
                    self.wfile.flush()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        await viewModel.attach([mdURL, emptyURL, docxURL, pdfURL], visionEnabled: true)
        XCTAssertEqual(viewModel.pendingAttachments.count, 4)
        XCTAssertTrue(viewModel.hasSendablePendingAttachments)

        viewModel.send("Use the attached files.")

        let finishedDeadline = Date().addingTimeInterval(5)
        while Date() < finishedDeadline {
            if !viewModel.isStreaming, FileManager.default.fileExists(atPath: captureURL.path) {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "attachments ok")
        XCTAssertEqual(viewModel.pendingAttachments.map(\.filename), ["empty.md"])

        let request = try String(contentsOf: captureURL, encoding: .utf8)
        XCTAssertTrue(request.contains("MTPLX_MARKDOWN_SEND_0606"))
        XCTAssertTrue(request.contains("MTPLX_DOCX_SEND_0606"))
        XCTAssertTrue(request.contains("MTPLX_PDF_SEND_0606"))
        XCTAssertTrue(request.contains("[Attached file: notes.md]"))
        XCTAssertTrue(request.contains("[Attached file: brief.docx]"))
        XCTAssertTrue(request.contains("[Attached file: paper.pdf]"))
        XCTAssertFalse(request.contains("[Attached file: empty.md]"))
    }

    @MainActor
    func testChatRequestMessagesCompactLargeToolResultsBeforePrefill() throws {
        let conversation = ChatConversation(title: "Web thread")
        let pageContent = """
        OpenAI News | OpenAI
        \(String(repeating: ".css-rule { color: var(--token); }\n", count: 700))
        LATEST_WEB_SIGNAL useful page text after stylesheet noise.
        """
        let payload: [String: Any] = [
            "query": "openai.com/news latest announcement",
            "results": [
                [
                    "title": "OpenAI News | OpenAI",
                    "url": "https://openai.com/news/",
                    "host": "openai.com",
                    "snippet": "LATEST_WEB_SIGNAL headline from search snippet.",
                    "page_content": pageContent,
                ],
            ],
        ]
        let toolData = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        let toolContent = try XCTUnwrap(String(data: toolData, encoding: .utf8))
        let toolCallsJSON = try XCTUnwrap(String(
            data: JSONEncoder().encode([
                ToolCallRecord(
                    id: "call_web",
                    name: "web_search",
                    arguments: #"{"query":"openai.com/news latest announcement"}"#
                ),
            ]),
            encoding: .utf8
        ))
        let persisted = [
            ChatMessage(
                role: .user,
                visibleContent: "find current news",
                createdAt: Date(timeIntervalSince1970: 200),
                conversation: conversation
            ),
            ChatMessage(
                role: .assistant,
                visibleContent: "",
                toolCallsJSON: toolCallsJSON,
                createdAt: Date(timeIntervalSince1970: 201),
                conversation: conversation
            ),
            ChatMessage(
                role: .tool,
                visibleContent: toolContent,
                toolCallId: "call_web",
                createdAt: Date(timeIntervalSince1970: 202),
                conversation: conversation
            ),
            ChatMessage(
                role: .user,
                visibleContent: "answer from that web result",
                createdAt: Date(timeIntervalSince1970: 203),
                conversation: conversation
            ),
        ]

        let requestMessages = ChatViewModel.buildRequestMessages(
            from: persisted
        )
        let toolMessage = try XCTUnwrap(requestMessages.first { $0.role == "tool" })
        let compactedToolContent = try XCTUnwrap(toolMessage.content)

        XCTAssertEqual(toolMessage.toolCallId, "call_web")
        XCTAssertLessThan(compactedToolContent.count, 3_000)
        XCTAssertTrue(compactedToolContent.contains("compact_notice"))
        XCTAssertTrue(compactedToolContent.contains("OpenAI News"))
        XCTAssertTrue(compactedToolContent.contains("LATEST_WEB_SIGNAL"))
        XCTAssertFalse(compactedToolContent.contains(".css-rule"))
        XCTAssertEqual(requestMessages.first { $0.role == "assistant" }?.toolCalls?.first?.id, "call_web")
        XCTAssertEqual(requestMessages.last?.content, "answer from that web result")
    }

    @MainActor
    func testToolResultCompactionKeepsUsefulWebSourceExcerpt() throws {
        let pageContent = String(repeating: "Detailed source paragraph with concrete evidence. ", count: 600)
        let payload: [String: Any] = [
            "query": "why is the answer shallow",
            "results": [
                [
                    "title": "Detailed Source",
                    "url": "https://example.com/source",
                    "host": "example.com",
                    "snippet": "Useful source snippet.",
                    "page_content": pageContent,
                ],
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        let content = try XCTUnwrap(String(data: data, encoding: .utf8))

        let compacted = ChatViewModel.compactToolResultContent(content)
        let compactedData = try XCTUnwrap(compacted.data(using: .utf8))
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: compactedData) as? [String: Any]
        )
        let results = try XCTUnwrap(object["results"] as? [[String: Any]])
        let excerpt = try XCTUnwrap(results.first?["page_excerpt"] as? String)

        XCTAssertGreaterThanOrEqual(excerpt.count, 2_000)
        XCTAssertTrue(excerpt.contains("Detailed source paragraph"))
    }

    @MainActor
    func testChatRequestMessagesKeepModerateToolResultFullForWebAnswering() throws {
        let conversation = ChatConversation(title: "RSS thread")
        let rssContent = """
        <?xml version="1.0" encoding="UTF-8"?>
        <rss><channel><title>OpenAI News</title>
        \(String(repeating: "<item><title>Older item</title></item>", count: 90))
        <item><title>KEEP_RSS_HEADLINE</title><link>https://openai.com/news/example</link></item>
        </channel></rss>
        """
        XCTAssertLessThan(rssContent.count, 6_000)
        let payload: [String: Any] = [
            "url": "https://openai.com/news/rss.xml",
            "content": rssContent,
        ]
        let toolData = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        let toolContent = try XCTUnwrap(String(data: toolData, encoding: .utf8))
        let persisted = [
            ChatMessage(
                role: .tool,
                visibleContent: toolContent,
                toolCallId: "call_rss",
                createdAt: Date(timeIntervalSince1970: 210),
                conversation: conversation
            ),
        ]

        let requestMessages = ChatViewModel.buildRequestMessages(
            from: persisted
        )
        let requestContent = try XCTUnwrap(requestMessages.first?.content)

        XCTAssertEqual(requestMessages.first?.toolCallId, "call_rss")
        XCTAssertEqual(requestContent, toolContent)
        XCTAssertTrue(requestContent.contains("KEEP_RSS_HEADLINE"))
        XCTAssertFalse(requestContent.contains("compact_notice"))
    }

    @MainActor
    func testChatViewModelMarksCancelledPartialAssistantTurn() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-cancellable-chat-stream",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            def sse(payload):
                return ("data: " + json.dumps(payload) + "\\n\\n").encode("utf-8")

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if length:
                        self.rfile.read(length)
                    if self.path.startswith("/v1/mtplx/cancel/"):
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b"{\\"ok\\": true}")
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        self.wfile.write(sse({
                            "id": "chatcmpl-cancel-test",
                            "choices": [{"index": 0, "delta": {"role": "assistant"}}],
                        }))
                        self.wfile.write(sse({
                            "id": "chatcmpl-cancel-test",
                            "choices": [{"index": 0, "delta": {"content": "partial answer\\nline two"}}],
                        }))
                        self.wfile.flush()
                        time.sleep(3)
                    except BrokenPipeError:
                        return

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let startupDeadline = Date().addingTimeInterval(5)
        while Date() < startupDeadline {
            if (try? await URLSession.shared.data(from: baseURL)) != nil {
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        viewModel.send("start a long answer")

        let liveDeadline = Date().addingTimeInterval(5)
        while Date() < liveDeadline {
            if viewModel.hasStreamingContent {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertTrue(viewModel.hasStreamingContent)

        await viewModel.cancel()

        let cancelDeadline = Date().addingTimeInterval(5)
        while Date() < cancelDeadline {
            if !viewModel.isStreaming {
                break
            }
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertFalse(viewModel.isStreaming)
        XCTAssertEqual(viewModel.visibleMessages.count, 2)
        XCTAssertEqual(viewModel.visibleMessages.last?.role, .assistant)
        XCTAssertEqual(viewModel.visibleMessages.last?.visibleContent, "partial answer\nline two")
        XCTAssertEqual(viewModel.visibleMessages.last?.finishReason, "cancelled")
    }

    func testChatStoreSupportsExplicitQAStorePathOverride() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-chat-store-\(UUID().uuidString)", isDirectory: true)
        let store = root.appendingPathComponent("chats.store")
        defer { try? FileManager.default.removeItem(at: root) }

        XCTAssertEqual(
            ChatStore.explicitStorePath(
                environment: [ChatStore.storePathEnvironmentVariable: store.path],
                arguments: ["MTPLXApp"]
            ),
            store.path
        )
        XCTAssertEqual(
            ChatStore.explicitStorePath(
                environment: [:],
                arguments: ["MTPLXApp", "--mtplx-chat-store-path=\(store.path)"]
            ),
            store.path
        )
        XCTAssertEqual(
            ChatStore.explicitStorePath(
                environment: [:],
                arguments: ["MTPLXApp", "--mtplx-chat-store", store.path]
            ),
            store.path
        )

        let resolved = try ChatStore.explicitStoreURL(store.path)
        XCTAssertEqual(resolved.path, store.path)
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.path))
    }

    @MainActor
    func testChatViewModelLoadsMessagesWithDirectFetchOnSelection() throws {
        let container = try ChatStore.makeInMemoryContainer()
        let context = container.mainContext
        let conversation = ChatConversation(
            id: UUID(),
            title: "Recovered transcript",
            createdAt: Date(timeIntervalSince1970: 100),
            updatedAt: Date(timeIntervalSince1970: 102)
        )
        let first = ChatMessage(
            role: .user,
            visibleContent: "first",
            createdAt: Date(timeIntervalSince1970: 101),
            conversation: conversation
        )
        let second = ChatMessage(
            role: .assistant,
            visibleContent: "second",
            createdAt: Date(timeIntervalSince1970: 102),
            conversation: conversation
        )
        context.insert(conversation)
        context.insert(first)
        context.insert(second)
        try context.save()

        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" }
        )

        XCTAssertEqual(viewModel.current?.id, conversation.id)
        XCTAssertEqual(viewModel.visibleMessages.map(\.visibleContent), ["first", "second"])
        XCTAssertEqual(viewModel.visibleMessages.map(\.conversationID), [conversation.id, conversation.id])
    }

    @MainActor
    func testChatReasoningOffStartsWithGeneratingPhase() async throws {
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" },
            reasoningEnabledProvider: { false }
        )

        viewModel.send("hello")

        XCTAssertEqual(viewModel.streamingPhase, .generating)
        XCTAssertTrue(viewModel.isStreaming)
        await viewModel.cancel()
    }

    @MainActor
    func testChatReasoningOnStartsWithThinkingPhase() async throws {
        let container = try ChatStore.makeInMemoryContainer()
        let chatClient = MTPLXChatClient(
            apiClient: MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:9")!)
        )
        let viewModel = ChatViewModel(
            container: container,
            chatClientProvider: { chatClient },
            modelName: { "mtplx-test-model" },
            reasoningEnabledProvider: { true }
        )

        viewModel.send("hello")

        XCTAssertEqual(viewModel.streamingPhase, .thinking)
        XCTAssertTrue(viewModel.isStreaming)
        await viewModel.cancel()
    }

    func testMetricsStreamConnectsWithAppAPIKey() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-auth-metrics",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            SNAPSHOT = json.loads(r'''\(Self.snapshotJSON)''')

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    if self.path.startswith("/v1/mtplx/metrics/stream"):
                        if self.headers.get("Authorization") != "Bearer dashboard-secret":
                            self.send_response(401)
                            self.end_headers()
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(
                            ("event: snapshot\\n"
                             f"data: {json.dumps(SNAPSHOT)}\\n\\n").encode("utf-8")
                        )
                        self.wfile.flush()
                        time.sleep(1)
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let eventSeen = expectation(description: "authorized metrics snapshot")
        let client = MetricsStreamClient(
            apiClient: MTPLXAPIClient(
                baseURL: URL(string: "http://127.0.0.1:\(port)")!,
                apiKey: "dashboard-secret"
            )
        )
        let task = Task {
            await client.connect(
                snapshotIntervalMs: 500,
                onState: { _ in },
                onEvent: { event in
                    if case .snapshot(let snapshot) = event,
                       snapshot.modelId == "mtplx-test-model" {
                        eventSeen.fulfill()
                    }
                }
            )
        }

        await fulfillment(of: [eventSeen], timeout: 5)
        task.cancel()
    }

    @MainActor
    func testBackendHeadlineDecodeUsesRawCompletionTPSBeforeDisplayTPS() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-raw-tps-metrics",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    if self.path.startswith("/v1/mtplx/metrics/stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        payload = {
                            "kind": "completed",
                            "envelope": {
                                "request_id": "r-raw-tps",
                                "decode_tok_s": 30.0,
                                "display_decode_tok_s": 39.0,
                            },
                        }
                        self.wfile.write(("event: completed\\n"
                                          f"data: {json.dumps(payload)}\\n\\n").encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(1)
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: port),
            settingsStore: MTPLXSettingsStore(settingsURL: temporaryDirectory().appendingPathComponent("settings.json"))
        )

        backend.startMetricsStream()

        let deadline = Date().addingTimeInterval(5)
        var heldDecode: Double?
        while Date() < deadline {
            if case .held(let value, _) = backend.headlineDecode {
                heldDecode = value
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertEqual(heldDecode ?? -1, 30.0, accuracy: 0.01)
    }

    @MainActor
    func testBackendHeadlineDecodeIgnoresCumulativeAndStaleSnapshotMaxDuringLiveRequest() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-live-tps-bounce-metrics",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import copy
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            BASE = json.loads(r'''\(Self.snapshotJSON)''')

            def write_event(writer, event, payload):
                writer.write((f"event: {event}\\n"
                              f"data: {json.dumps(payload)}\\n\\n").encode("utf-8"))
                writer.flush()

            def zero_snapshot():
                snap = copy.deepcopy(BASE)
                snap["latest"] = None
                snap["active_requests"] = 0
                snap["in_flight"] = []
                snap["rolling"]["count"] = 0
                snap["rolling"]["min"] = None
                snap["rolling"]["max"] = None
                snap["rolling"]["mean"] = None
                snap["rolling"]["p50"] = None
                snap["rolling"]["p95"] = None
                snap["rolling"]["history"] = []
                snap["rolling"]["live_history"] = []
                snap["rolling"]["sticky_all_time_max"] = 0.0
                return snap

            def stale_peak_snapshot():
                snap = copy.deepcopy(BASE)
                snap["active_requests"] = 1
                snap["in_flight"] = [{
                    "request_id": "current-request",
                    "started_s": 1.0,
                    "age_s": 0.2,
                    "session_id": "current-session",
                    "prompt_preview": "current request",
                    "prompt_tokens": 64,
                    "last_progress": {
                        "request_id": "current-request",
                        "session_id": "current-session",
                        "decode_tok_s": 21.0,
                        "completion_tokens": 210,
                        "decode_elapsed_s": 5.8333333333
                    },
                    "prefill_state": None,
                    "cancelled": False
                }]
                snap["latest"] = {
                    "request_id": "old-completed-request",
                    "session_id": "old-session",
                    "decode_tok_s": 36.0,
                    "completion_tokens": 360,
                    "decode_elapsed_s": 10.0
                }
                snap["rolling"]["max"] = 36.0
                snap["rolling"]["sticky_all_time_max"] = 36.0
                return snap

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    if self.path.startswith("/v1/mtplx/metrics/stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        write_event(self.wfile, "snapshot", zero_snapshot())
                        progress = {
                            "kind": "progress",
                            "request_id": "current-request",
                            "progress": {
                                "request_id": "current-request",
                                "session_id": "current-session",
                                "decode_tok_s": 21.0,
                                "display_decode_tok_s": 35.0,
                                "completion_tokens": 210,
                                "decode_elapsed_s": 5.8333333333
                            }
                        }
                        write_event(self.wfile, "progress", progress)
                        write_event(self.wfile, "snapshot", stale_peak_snapshot())
                        time.sleep(1)
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        defer { process.terminate() }

        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: port),
            settingsStore: MTPLXSettingsStore(settingsURL: temporaryDirectory().appendingPathComponent("settings.json"))
        )

        backend.startMetricsStream()

        let deadline = Date().addingTimeInterval(5)
        var liveDecode: Double?
        while Date() < deadline {
            if case .live(let value) = backend.headlineDecode {
                liveDecode = value
            }
            if liveDecode != nil, backend.latest?.values["request_id"]?.stringValue == "current-request" {
                try await Task.sleep(for: .milliseconds(300))
                if case .live(let value) = backend.headlineDecode {
                    liveDecode = value
                }
                break
            }
            try await Task.sleep(for: .milliseconds(50))
        }

        XCTAssertEqual(liveDecode ?? -1, 21.0, accuracy: 0.01)
        XCTAssertEqual(backend.latest?.values["request_id"]?.stringValue, "current-request")
    }

    func testPrefillStateDecodesChunkTiming() throws {
        let state = try JSONDecoder().decode(
            PrefillState.self,
            from: Data(
                """
                {
                  "phase": "chunk",
                  "tokens_done": 4096,
                  "tokens_total": 113281,
                  "elapsed_s": 12.5,
                  "prompt_eval_time_s": 10.0,
                  "prefill_tok_s": 327.68,
                  "prefill_compute_tok_s": 409.6,
                  "prefill_wall_tok_s": 327.68,
                  "cumulative_prefill_tok_s": 327.68,
                  "live_prefill_tok_s": 256.0,
                  "chunk_size": 2048,
                  "chunk_elapsed_s": 8.0,
                  "chunk_prefill_tok_s": 256.0
                }
                """.utf8
            )
        )

        XCTAssertEqual(state.chunkElapsedS, 8.0)
        XCTAssertEqual(state.chunkPrefillTokS, 256.0)
        XCTAssertEqual(state.promptEvalTimeS, 10.0)
        XCTAssertEqual(state.prefillComputeTokS, 409.6)
        XCTAssertEqual(state.prefillWallTokS, 327.68)
        XCTAssertEqual(state.cumulativePrefillTokS, 327.68)
        XCTAssertEqual(state.livePrefillTokS, 256.0)
    }

    func testAppConfigurationOnboardingFieldsRoundTrip() throws {
        let when = Date(timeIntervalSince1970: 1_780_000_000)
        let original = MTPLXAppConfiguration(
            onboardingCompletedAt: when,
            lastTunedDepth: 2,
            lastTunedAt: when,
            customModels: [
                try XCTUnwrap(MTPLXModelOption.customHuggingFaceModel(repoID: "Foo/Bar"))
            ]
        )
        let data = try JSONEncoder().encode(original)
        let root = try JSONDecoder().decode([String: JSONValue].self, from: data)
        XCTAssertTrue(root.keys.contains("onboarding_completed_at"))
        XCTAssertTrue(root.keys.contains("last_tuned_depth"))
        XCTAssertTrue(root.keys.contains("last_tuned_at"))
        XCTAssertTrue(root.keys.contains("custom_models"))
        if case .number(let depth) = root["last_tuned_depth"] {
            XCTAssertEqual(Int(depth), 2)
        } else {
            XCTFail("last_tuned_depth should encode as a JSON number")
        }
        let decoded = try JSONDecoder().decode(MTPLXAppConfiguration.self, from: data)
        XCTAssertEqual(decoded.onboardingCompletedAt, when)
        XCTAssertEqual(decoded.lastTunedDepth, 2)
        XCTAssertEqual(decoded.lastTunedAt, when)
        XCTAssertEqual(decoded.customModels.map(\.hfModelID), ["Foo/Bar"])
    }

    func testCommandBuilderForeignModelTuneDoesNotLeakDepth() throws {
        // QA-107: a 35B onboarding tune (record + legacy lastTunedDepth)
        // must not follow the user to a 27B launch - the legacy field
        // has no model identity and is the foreign record's residue.
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed",
                profile: "sustained",
                host: "127.0.0.1",
                port: 8000,
                lastTunedDepth: 2,
                tunedControlRecord: TunedControlRecord(
                    modelID: "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                    modelFamily: "qwen3_6",
                    backendID: "qwen3_next",
                    controlField: "depth",
                    controlValue: 2,
                    candidates: ["Base speeds", "MTP 1", "MTP 2", "MTP 3"],
                    tunedAt: Date(timeIntervalSince1970: 1_780_000_000)
                )
            ),
            target: .chat,
            launchID: "foreign-tune-leak"
        )
        XCTAssertFalse(
            command.arguments.containsInOrder(["--depth", "2"]),
            "the 35B tune must not pull the 27B off its contract depth"
        )
    }

    func testCommandBuilderChatLaneTunedDepthBeatsModelPresetDepth() throws {
        // QA-104 regression: the 35B Optimized Speed model preset pins
        // depth 1; a fresh compatible tune (depth 2) must win on the
        // chat lane or onboarding's "found your sweet spot" is a lie.
        // OpenCode keeps its literal D3 preset (separate pinned test).
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
                profile: "sustained",
                host: "127.0.0.1",
                port: 8000,
                lastTunedDepth: 2
            ),
            target: .chat,
            launchID: "chat-tuned-depth"
        )
        XCTAssertTrue(
            command.arguments.containsInOrder(["--depth", "2"]),
            "chat lane must honor the tuned depth over the 35B model preset depth"
        )
        XCTAssertFalse(command.arguments.containsInOrder(["--depth", "1"]))
    }

    func testCommandBuilderThreadsLastTunedDepthWhenSet() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                host: "127.0.0.1",
                port: 8000,
                lastTunedDepth: 2
            )
        )
        XCTAssertTrue(
            command.arguments.contains("--depth"),
            "Expected --depth argument when lastTunedDepth is set"
        )
        if let i = command.arguments.firstIndex(of: "--depth") {
            XCTAssertEqual(command.arguments[i + 1], "2")
        }
    }

    func testCommandBuilderThreadsGemmaTunedBlockWhenSet() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/Users/tester/Documents/MTPLX/models/hf-release/Gemma4-MTPLX-Optimized-Speed",
                tunedControlRecord: TunedControlRecord(
                    modelID: "Youssofal/Gemma4-MTPLX-Optimized-Speed",
                    modelFamily: "gemma4",
                    backendID: "gemma4_assistant",
                    controlField: "draft_block_size",
                    controlValue: 5,
                    candidates: ["AR", "Block 2", "Block 3", "Block 4", "Block 5", "Block 6", "Block 7", "Block 8"],
                    tunedAt: Date(timeIntervalSince1970: 1_780_000_000)
                )
            )
        )

        let i = try XCTUnwrap(command.arguments.firstIndex(of: "--depth"))
        XCTAssertEqual(command.arguments[i + 1], "5")
    }

    func testCommandBuilderOmitsDepthWhenUnsetOrOutOfRange() throws {
        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(environment: ["PATH": fake.deletingLastPathComponent().path])
        let unset = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen"
            )
        )
        XCTAssertFalse(unset.arguments.contains("--depth"))

        let outOfRange = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                lastTunedDepth: 99
            )
        )
        XCTAssertFalse(outOfRange.arguments.contains("--depth"))
    }

    @MainActor
    func testOnboardingStartTuneIgnoresCachedTuneAndRunsFreshProcess() async throws {
        let home = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: home.appendingPathComponent(".mtplx"),
            withIntermediateDirectories: true
        )
        let thermalBin = home
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: thermalBin, withIntermediateDirectories: true)
        let thermalforge = thermalBin.appendingPathComponent("thermalforge")
        try "#!/bin/sh\nexit 0\n".data(using: .utf8)!.write(to: thermalforge)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: thermalforge.path)
        let tuningJSON = """
        {
          "records": {
            "cached": {
              "key_material": {"model": "/models/qwen"},
              "payload": {
                "best": {"depth": 2, "tok_s": 44.0, "multiplier_vs_ar": 1.6},
                "best_multiplier": {"ar_tok_s": 27.5},
                "results": [
                  {"candidate": "ar", "tok_s": 27.5},
                  {"candidate": "2", "tok_s": 44.0, "multiplier_vs_ar": 1.6}
                ]
              }
            }
          }
        }
        """
        try tuningJSON.data(using: .utf8)!.write(
            to: home.appendingPathComponent(".mtplx").appendingPathComponent("tuning.json")
        )
        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            case "$1" in
              max)
                if [ "$2" = "--status" ]; then
                  echo '{"ok":true,"detection":{"available":true}}'
                else
                  echo '{"ok":true,"message":"fan command ok"}'
                fi
                exit 0
                ;;
              tune)
                echo fresh tune was attempted >&2
                exit 42
                ;;
            esac
            exit 9
            """
        )
        let orchestrator = OnboardingOrchestrator(
            autoTuner: AutoTuner(
                processEnvironment: [
                    "HOME": home.path,
                    "PATH": fake.deletingLastPathComponent().path,
                ],
                pollInterval: 0.01,
                preferDevelopmentWrapper: false
            ),
            initialState: OnboardingFeatureState(step: .tune, pick: .other(hfRepo: "/models/qwen"))
        )

        orchestrator.startTune()

        XCTAssertNil(orchestrator.tuneResult)
        XCTAssertTrue(orchestrator.isTuning)
        let deadline = Date().addingTimeInterval(1)
        while orchestrator.isTuning && Date() < deadline {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        XCTAssertFalse(orchestrator.isTuning)
        XCTAssertNil(orchestrator.tuneResult)
        XCTAssertTrue(orchestrator.tuneFailure?.contains("fresh tune was attempted") == true)
    }

    func testAutoTunerPassesRetuneSoCachedTuneDoesNotSkipRunArtifacts() async throws {
        let home = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: home.appendingPathComponent(".mtplx").appendingPathComponent("bin", isDirectory: true),
            withIntermediateDirectories: true
        )
        let thermalforge = home
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin")
            .appendingPathComponent("thermalforge")
        try "#!/bin/sh\nexit 0\n".data(using: .utf8)!.write(to: thermalforge)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: thermalforge.path)
        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            echo "$*" >> "$MTPLX_FAKE_LOG"
            if [ "$1" = "max" ]; then
              if [ "$2" = "--status" ]; then
                echo '{"ok":true,"detection":{"available":true}}'
              else
                echo '{"ok":true,"message":"fan command ok"}'
              fi
              exit 0
            fi
            has_retune=0
            output_dir=""
            run_id=""
            while [ "$#" -gt 0 ]; do
              case "$1" in
                --retune)
                  has_retune=1
                  shift
                  ;;
                --output-dir)
                  output_dir="$2"
                  shift 2
                  ;;
                --run-id)
                  run_id="$2"
                  shift 2
                  ;;
                *)
                  shift
                  ;;
              esac
            done
            if [ "$has_retune" -ne 1 ]; then
              echo '{"from_cache":true,"best":{"depth":2,"tok_s":44.0},"results":[]}'
              exit 0
            fi
            run_dir="$output_dir/$run_id"
            mkdir -p "$run_dir"
            cat > "$run_dir/ar.json" <<'JSON'
            {"ar_rows":[{"tok_s":50.0}]}
            JSON
            cat > "$run_dir/d1.json" <<'JSON'
            {"depths":[{"rows":[{"tok_s":80.0,"acceptance_by_depth":[0.82]}]}]}
            JSON
            cat > "$run_dir/tune.json" <<'JSON'
            {"best":{"depth":1,"tok_s":80.0,"multiplier_vs_ar":1.6},"best_multiplier":{"ar_tok_s":50.0},"results":[{"candidate":"ar","tok_s":50.0},{"candidate":"1","tok_s":80.0,"multiplier_vs_ar":1.6,"acceptance_by_depth":[0.82]}]}
            JSON
            exit 0
            """
        )
        let log = home.appendingPathComponent("mtplx.log")
        let tuner = AutoTuner(
            processEnvironment: [
                "HOME": home.path,
                "PATH": "\(fake.deletingLastPathComponent().path):/usr/bin:/bin",
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                "MTPLX_FAKE_LOG": log.path,
            ],
            pollInterval: 0.01
        )
        var completed: TuneResult?
        var failure: String?

        let modelPath = "/models/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed"
        for await event in tuner.stream(modelPath: modelPath, candidates: [.ar, .d1]) {
            switch event {
            case .completed(let result):
                completed = result
            case .failed(_, let stderrTail):
                failure = stderrTail
            default:
                continue
            }
        }

        XCTAssertNil(failure)
        XCTAssertEqual(completed?.bestDepth, 1)
        let commands = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(commands.contains("--retune"), commands)
        XCTAssertTrue(commands.contains("--profile turbo"), commands)
        // The CLI tune pins fans only when asked; the app's tuning asks.
        let tuneLine = commands.split(separator: "\n").first { $0.hasPrefix("tune ") }
        XCTAssertNotNil(tuneLine, commands)
        XCTAssertTrue(tuneLine?.split(separator: " ").contains("--max") == true, commands)
    }

    func testAutoTunerParsesGemmaBlockCandidates() throws {
        let payload: [String: Any] = [
            "best": [
                "mode": "Block 6",
                "depth": 6,
                "control_field": "draft_block_size",
                "tok_s": 61.0,
                "multiplier_vs_ar": 1.42,
            ],
            "best_multiplier": ["ar_tok_s": 43.0],
            "results": [
                ["candidate": "ar", "tok_s": 43.0],
                ["candidate": "2", "tok_s": 50.0, "multiplier_vs_ar": 1.16, "acceptance_by_depth": [0.82]],
                ["candidate": "6", "tok_s": 61.0, "multiplier_vs_ar": 1.42, "acceptance_by_depth": [0.86, 0.78, 0.71]],
                ["candidate": "block8", "tok_s": 55.0, "multiplier_vs_ar": 1.28, "acceptance_by_depth": [0.80]],
            ],
        ]

        let result = try XCTUnwrap(AutoTuner.parseFinal(payload: payload, candidates: TuneCandidate.gemmaCandidates))

        XCTAssertEqual(result.bestCandidate, .block6)
        XCTAssertEqual(result.bestDepth, 6)
        XCTAssertEqual(result.allCandidates.map(\.candidate), [.ar, .block2, .block6, .block8])
    }

    func testAutoTunerParsesUserFacingQwenCandidateLabels() throws {
        let payload: [String: Any] = [
            "best": [
                "depth": 2 as Int,
                "tok_s": 80.0,
                "multiplier_vs_ar": 1.6,
            ] as [String: Any],
            "best_multiplier": ["ar_tok_s": 50.0],
            "results": [
                ["candidate": "Base speeds", "tok_s": 50.0],
                ["candidate": "MTP 1", "tok_s": 72.0, "multiplier_vs_ar": 1.44],
                ["candidate": "MTP 2", "tok_s": 80.0, "multiplier_vs_ar": 1.6],
                ["candidate": "D3", "tok_s": 76.0, "multiplier_vs_ar": 1.52],
            ],
        ]

        let result = try XCTUnwrap(AutoTuner.parseFinal(payload: payload))

        XCTAssertEqual(result.bestCandidate, .d2)
        XCTAssertEqual(result.allCandidates.map(\.candidate), [.ar, .d1, .d2, .d3])
    }

    func testAutoTunerParsesCompletedARWinsPayloadWithoutBest() throws {
        let payload: [String: Any] = [
            "best": NSNull(),
            "best_multiplier": [
                "ar_tok_s": 132.8,
                "winner": NSNull(),
                "failure_reasons": ["mtp_acceptance_collapsed", "no_mtp_depth_beat_ar"],
            ] as [String: Any],
            "results": [
                ["candidate": "ar", "tok_s": 132.8, "multiplier_vs_ar": 1.0],
                ["candidate": "1", "depth": 1, "tok_s": 99.1, "multiplier_vs_ar": 0.75],
                ["candidate": "2", "depth": 2, "tok_s": 79.8, "multiplier_vs_ar": 0.60],
                ["candidate": "3", "depth": 3, "tok_s": 62.3, "multiplier_vs_ar": 0.47],
            ],
        ]

        let result = try XCTUnwrap(AutoTuner.parseFinal(payload: payload))

        XCTAssertEqual(result.bestCandidate, .ar)
        XCTAssertEqual(result.bestDepth, 0)
        XCTAssertEqual(result.bestTokS, 132.8, accuracy: 0.001)
        XCTAssertEqual(result.bestMultiplierVsAR, 1.0, accuracy: 0.001)
        XCTAssertEqual(result.allCandidates.map(\.candidate), [.ar, .d1, .d2, .d3])
    }

    func testAutoTunerInstallsFanControlBeforeRunningTuneWhenMissing() async throws {
        let home = temporaryDirectory()
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            echo "$*" >> "$MTPLX_FAKE_LOG"
            case "$1" in
              max)
                mkdir -p "$HOME/.mtplx/bin"
                cat > "$HOME/.mtplx/bin/thermalforge" <<'THERMAL'
            #!/bin/sh
            exit 0
            THERMAL
                chmod +x "$HOME/.mtplx/bin/thermalforge"
                echo '{"ok":true,"message":"Fan control ready"}'
                exit 0
                ;;
              tune)
                output_dir=""
                run_id=""
                while [ "$#" -gt 0 ]; do
                  case "$1" in
                    --output-dir)
                      output_dir="$2"
                      shift 2
                      ;;
                    --run-id)
                      run_id="$2"
                      shift 2
                      ;;
                    *)
                      shift
                      ;;
                  esac
                done
                run_dir="$output_dir/$run_id"
                mkdir -p "$run_dir"
                cat > "$run_dir/ar.json" <<'JSON'
            {"ar_rows":[{"tok_s":50.0}]}
            JSON
                cat > "$run_dir/d1.json" <<'JSON'
            {"depths":[{"rows":[{"tok_s":75.0,"acceptance_by_depth":[0.8]}]}]}
            JSON
                cat > "$run_dir/tune.json" <<'JSON'
            {"best":{"depth":1,"tok_s":75.0,"multiplier_vs_ar":1.5},"best_multiplier":{"ar_tok_s":50.0},"results":[{"candidate":"ar","tok_s":50.0},{"candidate":"1","tok_s":75.0,"multiplier_vs_ar":1.5,"acceptance_by_depth":[0.8]}]}
            JSON
                exit 0
                ;;
            esac
            exit 9
            """
        )
        let log = home.appendingPathComponent("mtplx.log")
        let tuner = AutoTuner(
            processEnvironment: [
                "HOME": home.path,
                "PATH": "\(fake.deletingLastPathComponent().path):/usr/bin:/bin",
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                "MTPLX_FAKE_LOG": log.path,
            ],
            pollInterval: 0.01
        )
        var statuses: [String] = []
        var completed: TuneResult?
        var failure: String?

        for await event in tuner.stream(modelPath: "/models/qwen", candidates: [.ar, .d1]) {
            switch event {
            case .installingFanControl(let message):
                statuses.append(message)
            case .completed(let result):
                completed = result
            case .failed(_, let stderrTail):
                failure = stderrTail
            default:
                continue
            }
        }

        XCTAssertEqual(statuses, [
            "Checking MTPLX runtime",
            "MTPLX runtime ready",
            "Checking fan control",
            "Installing fan control",
            "Fan control ready",
        ])
        XCTAssertNil(failure)
        XCTAssertEqual(completed?.bestDepth, 1)
        let commands = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(commands.contains("max --install --json"))
        XCTAssertFalse(commands.contains("max --on --json"))
        XCTAssertFalse(commands.contains("max --off --json"))
        XCTAssertTrue(commands.contains("tune --model /models/qwen"))
    }

    func testAutoTunerReportsCandidateLogFailureInsteadOfFanControlTail() async throws {
        let home = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: home.appendingPathComponent(".mtplx").appendingPathComponent("bin", isDirectory: true),
            withIntermediateDirectories: true
        )
        let thermalforge = home
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin")
            .appendingPathComponent("thermalforge")
        try "#!/bin/sh\nexit 0\n".data(using: .utf8)!.write(to: thermalforge)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: thermalforge.path)
        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            case "$1" in
              max)
                if [ "$2" = "--status" ]; then
                  echo '{"ok":true,"detection":{"available":true}}'
                  exit 0
                fi
                ;;
              tune)
                output_dir=""
                run_id=""
                while [ "$#" -gt 0 ]; do
                  case "$1" in
                    --output-dir)
                      output_dir="$2"
                      shift 2
                      ;;
                    --run-id)
                      run_id="$2"
                      shift 2
                      ;;
                    *)
                      shift
                      ;;
                  esac
                done
                run_dir="$output_dir/$run_id"
                mkdir -p "$run_dir"
                cat > "$run_dir/ar.log" <<'LOG'
            Traceback (most recent call last):
              File "mtp_patch.py", line 49, in validate
                raise ValueError("mtp_quant_policy must be None, 'all', or 'cyankiwi'")
            ValueError: mtp_quant_policy must be None, 'all', or 'cyankiwi'
            LOG
                cat > "$run_dir/tune.json" <<JSON
            {"results":[{"candidate":"ar","command":["/opt/homebrew/var/mtplx/venv-0.3.7/bin/python","-m","mtplx.cli"],"error":"candidate did not write an artifact","returncode":1,"stdout":"$run_dir/ar.log"}]}
            JSON
                echo "[max] running thermalforge max ..." >&2
                exit 1
                ;;
            esac
            exit 9
            """
        )
        let tuner = AutoTuner(
            processEnvironment: [
                "HOME": home.path,
                "PATH": "\(fake.deletingLastPathComponent().path):/usr/bin:/bin",
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            pollInterval: 0.01
        )
        var failure: String?

        for await event in tuner.stream(modelPath: "/models/qwen", candidates: [.ar]) {
            if case .failed(_, let stderrTail) = event {
                failure = stderrTail
            }
        }

        let message = try XCTUnwrap(failure)
        XCTAssertTrue(message.contains("MTPLX runtime failed while loading the model."), message)
        XCTAssertTrue(message.contains("venv-0.3.7"), message)
        XCTAssertTrue(message.contains("ValueError: mtp_quant_policy"), message)
        XCTAssertFalse(message.contains("[max] running thermalforge max"), message)
    }

    func testAutoTunerDoesNotToggleFansDuringReadinessCheck() async throws {
        let home = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: home.appendingPathComponent(".mtplx").appendingPathComponent("bin", isDirectory: true),
            withIntermediateDirectories: true
        )
        let thermalforge = home
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin")
            .appendingPathComponent("thermalforge")
        try "#!/bin/sh\nexit 0\n".data(using: .utf8)!.write(to: thermalforge)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: thermalforge.path)

        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            echo "$*" >> "$MTPLX_FAKE_LOG"
            marker="$HOME/.mtplx/fan-repaired"
            case "$1" in
              max)
                if [ "$2" = "--status" ]; then
                  echo '{"ok":true,"detection":{"available":true}}'
                  exit 0
                fi
                ;;
              tune)
                output_dir=""
                run_id=""
                while [ "$#" -gt 0 ]; do
                  case "$1" in
                    --output-dir)
                      output_dir="$2"
                      shift 2
                      ;;
                    --run-id)
                      run_id="$2"
                      shift 2
                      ;;
                    *)
                      shift
                      ;;
                  esac
                done
                run_dir="$output_dir/$run_id"
                mkdir -p "$run_dir"
                cat > "$run_dir/tune.json" <<'JSON'
            {"best":{"depth":1,"tok_s":75.0,"multiplier_vs_ar":1.5},"best_multiplier":{"ar_tok_s":50.0},"results":[{"candidate":"ar","tok_s":50.0},{"candidate":"1","tok_s":75.0,"multiplier_vs_ar":1.5,"acceptance_by_depth":[0.8]}]}
            JSON
                exit 0
                ;;
            esac
            exit 9
            """
        )
        let log = home.appendingPathComponent("mtplx.log")
        let tuner = AutoTuner(
            processEnvironment: [
                "HOME": home.path,
                "PATH": "\(fake.deletingLastPathComponent().path):/usr/bin:/bin",
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                "MTPLX_FAKE_LOG": log.path,
            ],
            pollInterval: 0.01
        )
        var statuses: [String] = []
        var completed: TuneResult?
        var failure: String?

        for await event in tuner.stream(modelPath: "/models/qwen", candidates: [.ar, .d1]) {
            switch event {
            case .installingFanControl(let message):
                statuses.append(message)
            case .completed(let result):
                completed = result
            case .failed(_, let stderrTail):
                failure = stderrTail
            default:
                continue
            }
        }

        XCTAssertEqual(statuses, [
            "Checking MTPLX runtime",
            "MTPLX runtime ready",
            "Checking fan control",
            "Fan control ready",
        ])
        XCTAssertNil(failure)
        XCTAssertEqual(completed?.bestDepth, 1)
        let commands = try String(contentsOf: log, encoding: .utf8)
        XCTAssertTrue(commands.contains("max --status --json"), commands)
        XCTAssertFalse(commands.contains("max --install --json"), commands)
        XCTAssertFalse(commands.contains("max --on --json"), commands)
        XCTAssertFalse(commands.contains("max --off --json"), commands)
        XCTAssertTrue(commands.contains("tune --model /models/qwen"), commands)
    }

    @MainActor
    func testPostDownloadTuneShowsPreparingStatusBeforeCandidateFiles() async throws {
        let root = temporaryDirectory()
        let modelDir = try makeCompleteModel(named: "Example--Qwen3.6-Downloaded")
        let home = temporaryDirectory()
        let fake = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            case "$1" in
              max)
                if [ "$2" = "--status" ]; then
                  echo '{"ok":true,"detection":{"available":true}}'
                  exit 0
                fi
                ;;
              tune)
                sleep 10
                exit 0
                ;;
            esac
            exit 9
            """
        )
        let backend = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(model: "Example/Qwen3.6-Downloaded"),
            settingsStore: MTPLXSettingsStore(settingsURL: root.appendingPathComponent("settings.json")),
            autoTuner: AutoTuner(
                processEnvironment: [
                    "HOME": home.path,
                    "PATH": "\(fake.deletingLastPathComponent().path):/usr/bin:/bin",
                    "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                ],
                pollInterval: 0.01
            )
        )
        let request = PendingModelDownload(
            repoID: "Example/Qwen3.6-Downloaded",
            displayName: "Qwen 3.6 Downloaded",
            shortName: "Qwen Downloaded",
            target: .chat,
            launchAction: .restart,
            totalBytes: 10,
            destinationPath: modelDir.path
        )

        await backend.handleModelDownloadEvent(
            .complete(bytesOnDisk: 10, path: modelDir.path),
            request: request
        )
        backend.runPendingModelTune()

        XCTAssertTrue(backend.isModelTuning)
        XCTAssertEqual(backend.modelTuneStatusMessage, "Preparing max fans and loading model")
        XCTAssertEqual(backend.modelTuneCandidatesLanded, [:])

        backend.cancelPendingModelTune()
    }

    @MainActor
    func testOnboardingSkipTuneUsesSafeDefaultWithoutStartingProcess() {
        let orchestrator = OnboardingOrchestrator(
            initialState: OnboardingFeatureState(step: .tune, pick: .other(hfRepo: "/models/qwen"))
        )

        orchestrator.skipTuneWithSafeDefault()

        XCTAssertFalse(orchestrator.isTuning)
        XCTAssertEqual(orchestrator.tuneResult?.bestDepth, 2)
        XCTAssertEqual(orchestrator.tuneResult?.bestCandidate, .d2)
        XCTAssertEqual(orchestrator.tuneResult?.allCandidates, [])
    }

    @MainActor
    func testOnboardingSkipTuneHonorsTheInstalledPacksDefault() throws {
        let cases: [([String: Any], TuneCandidate)] = [
            (["mtp_depth_default": 1], .d1),
            (["recommended_mtp_depth": 3], .d3),
            (["recommended_generation_mode": "ar", "mtp_depth_default": 1], .ar),
            (["mtp_depth_default": 9], .d2),
        ]
        for (values, expected) in cases {
            let model = temporaryDirectory().appendingPathComponent("Bonsai-2-27B")
            try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
            var metadata: [String: Any] = ["model_family": "qwen3_8", "mtp_depth_max": 3]
            metadata.merge(values) { _, value in value }
            try JSONSerialization.data(withJSONObject: metadata)
                .write(to: model.appendingPathComponent("mtplx_runtime.json"))
            let orchestrator = OnboardingOrchestrator(
                initialState: OnboardingFeatureState(step: .tune, pick: .local(path: model.path))
            )
            orchestrator.skipTuneWithSafeDefault()
            XCTAssertEqual(orchestrator.tuneResult?.bestCandidate, expected)
            XCTAssertEqual(orchestrator.tuneResult?.bestDepth, expected.controlValue)
            XCTAssertFalse(orchestrator.isTuning)
            XCTAssertEqual(orchestrator.tuneResult?.allCandidates, [])
        }
    }

    func testAppConfigurationBackCompatWithoutOnboardingFields() throws {
        let legacy = """
        {
          "model": "/models/qwen",
          "host": "127.0.0.1",
          "port": 8000,
          "last_launch_target": "chat"
        }
        """
        let decoded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data(legacy.utf8)
        )
        XCTAssertNil(decoded.onboardingCompletedAt)
        XCTAssertNil(decoded.lastTunedDepth)
        XCTAssertNil(decoded.lastTunedAt)
        XCTAssertEqual(decoded.customModels, [])
        XCTAssertEqual(decoded.model, "/models/qwen")
        XCTAssertEqual(decoded.port, 8000)
    }

    func testAPIClientModelsDecodeBackendFixtures() throws {
        let decoder = JSONDecoder()
        let health = try decoder.decode(HealthPayload.self, from: Data(Self.healthJSON.utf8))
        XCTAssertEqual(health.model, "mtplx-test-model")
        XCTAssertEqual(health.chipName, "Apple M5 Max")
        XCTAssertEqual(health.machineModel, "Mac16,1")
        XCTAssertEqual(health.startup?.launchId, "fixture-launch")
        XCTAssertEqual(health.thermal?.actualRampVerified, true)

        let capabilities = try decoder.decode(
            AppCapabilities.self,
            from: Data(Self.capabilitiesJSON.utf8)
        )
        XCTAssertEqual(capabilities.apiVersion, 1)
        XCTAssertEqual(capabilities.snapshotInterval.nativeDefaultMs, 500)
        XCTAssertTrue(capabilities.features["sse_metrics"] == true)
        XCTAssertTrue(capabilities.features["ssd_session_cache"] == true)
        XCTAssertTrue(capabilities.features["startup_ownership"] == true)
        XCTAssertTrue(capabilities.features["strict_max_fan_startup"] == true)
    }

    func testDaemonSupervisorStartsFakeProcessAndKeepsLogsBounded() async throws {
        let script = try makeExecutable(
            named: "fake-mtplx",
            body: """
            #!/bin/sh
            echo fake daemon ready
            while true; do sleep 1; done
            """
        )
        let logs = BoundedLogStore(capacity: 4)
        let supervisor = DaemonSupervisor(logStore: logs)

        _ = try await supervisor.start(
            command: DaemonCommand(executableURL: script, arguments: []),
            healthBaseURL: URL(string: "http://127.0.0.1:9")!,
            probeHealth: false
        )
        XCTAssertTrue(supervisor.isRunning())
        try await Task.sleep(nanoseconds: 200_000_000)
        await supervisor.stop(graceSeconds: 0.1)
        XCTAssertFalse(supervisor.isRunning())
        let snapshot = await logs.snapshot()
        XCTAssertLessThanOrEqual(snapshot.count, 4)
        XCTAssertTrue(snapshot.contains { $0.message.contains("fake daemon ready") })
    }

    func testDaemonSupervisorStopKillsChildProcessFamily() async throws {
        let root = temporaryDirectory()
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let childPIDFile = root.appendingPathComponent("child.pid")
        let script = try makeExecutable(
            named: "fake-mtplx-tree",
            body: """
            #!/bin/sh
            python3 -u - <<'PY' &
            import pathlib
            import signal
            import time
            import os

            pathlib.Path("\(childPIDFile.path)").write_text(str(os.getpid()))
            signal.signal(signal.SIGTERM, lambda *_: None)
            signal.signal(signal.SIGHUP, lambda *_: None)
            while True:
                time.sleep(1)
            PY
            echo fake daemon tree ready
            while true; do sleep 1; done
            """
        )
        let supervisor = DaemonSupervisor(logStore: BoundedLogStore(capacity: 8))

        _ = try await supervisor.start(
            command: DaemonCommand(executableURL: script, arguments: []),
            healthBaseURL: URL(string: "http://127.0.0.1:9")!,
            probeHealth: false
        )
        let childPID = try await waitForPIDFile(childPIDFile)
        XCTAssertTrue(pidIsAlive(childPID))

        await supervisor.stop(graceSeconds: 0.1)

        XCTAssertFalse(supervisor.isRunning())
        XCTAssertFalse(pidIsAlive(childPID), "Stop must reap child daemon processes, not only the wrapper")
    }

    func testDaemonSupervisorCleansLaunchedProcessAfterHealthTimeout() async throws {
        let script = try makeExecutable(
            named: "fake-mtplx-timeout",
            body: """
            #!/bin/sh
            while true; do sleep 1; done
            """
        )
        let supervisor = DaemonSupervisor(logStore: BoundedLogStore())

        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: script, arguments: []),
                healthBaseURL: URL(string: "http://127.0.0.1:9")!,
                probeHealth: true,
                timeoutSeconds: 0.3
            )
            XCTFail("expected healthTimeout")
        } catch DaemonSupervisorError.healthTimeout {
            XCTAssertFalse(supervisor.isRunning())
        }
    }

    func testFakeDaemonHealthProbeAndMetricsStreamSmoke() async throws {
        let port = try freeTCPPort()
        let script = try makeExecutable(
            named: "fake-mtplx-http",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            HEALTH = json.loads(r'''\(Self.healthJSON)''')
            SNAPSHOT = json.loads(r'''\(Self.snapshotJSON)''')

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def _json(self, payload):
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self):
                    if self.path == "/health":
                        self._json(HEALTH)
                    elif self.path == "/v1/mtplx/thermal/status":
                        self._json({
                            "ok": True,
                            "current_mode": "max",
                            "detection": {"available": True},
                            "fan_summary": {"ok": True},
                        })
                    elif self.path == "/v1/mtplx/app/capabilities":
                        self._json({
                            "ok": True,
                            "name": "MTPLX test daemon",
                            "api_version": 1,
                            "endpoints": {},
                            "mutable_settings": [],
                            "restart_required_settings": [],
                            "snapshot_interval": {
                                "default_ms": 500,
                                "min_ms": 250,
                                "max_ms": 5000,
                                "native_default_ms": 500,
                                "performance_lock_ms": 1000,
                            },
                            "features": {},
                            "scheduler": {},
                        })
                    elif self.path == "/admin/sessions":
                        self._json({"sessions": [], "count": 0})
                    elif self.path == "/v1/mtplx/prefill_history":
                        self._json({"capacity": 0, "history": []})
                    elif self.path == "/v1/models":
                        self._json({
                            "object": "list",
                            "data": [{
                                "id": "mtplx-test-model",
                                "object": "model",
                                "owned_by": "mtplx",
                            }],
                        })
                    elif self.path.startswith("/v1/mtplx/metrics/stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(
                            ("event: snapshot\\n"
                             f"data: {json.dumps(SNAPSHOT)}\\n\\n").encode("utf-8")
                        )
                        self.wfile.flush()
                        time.sleep(1)
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    if self.path == "/v1/mtplx/thermal/fan_mode":
                        length = int(self.headers.get("Content-Length", "0") or "0")
                        raw = self.rfile.read(length) if length else b"{}"
                        try:
                            request = json.loads(raw.decode("utf-8") or "{}")
                        except Exception:
                            request = {}
                        mode = request.get("mode") or "max"
                        self._json({
                            "verified": True,
                            "current_mode": mode,
                            "result": {"ok": True},
                            "fan_summary": {"ok": True},
                        })
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let logs = BoundedLogStore(capacity: 16)
        let supervisor = DaemonSupervisor(logStore: logs)

        _ = try await supervisor.start(
            command: DaemonCommand(executableURL: script, arguments: []),
            healthBaseURL: baseURL,
            probeHealth: true,
            timeoutSeconds: 5
        )
        XCTAssertTrue(supervisor.isRunning())

        let eventSeen = expectation(description: "snapshot event seen")
        let stream = MetricsStreamClient(apiClient: MTPLXAPIClient(baseURL: baseURL))
        let streamTask = Task {
            await stream.connect(
                snapshotIntervalMs: 500,
                onState: { _ in },
                onEvent: { event in
                    if case .snapshot(let snapshot) = event,
                       snapshot.modelId == "mtplx-test-model" {
                        eventSeen.fulfill()
                    }
                }
            )
        }

        await fulfillment(of: [eventSeen], timeout: 5)
        streamTask.cancel()
        await supervisor.stop(graceSeconds: 0.1)
        XCTAssertFalse(supervisor.isRunning())
    }

    func testDaemonSupervisorRejectsOccupiedPortBeforeLaunch() async throws {
        let port = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }

        let script = try makeExecutable(named: "fake-mtplx", body: "#!/bin/sh\nsleep 5\n")
        let supervisor = DaemonSupervisor(logStore: BoundedLogStore())

        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: script, arguments: []),
                healthBaseURL: URL(string: "http://127.0.0.1:\(port)")!,
                probeHealth: true,
                expectedLaunchID: "new-launch"
            )
            XCTFail("expected portOccupied")
        } catch DaemonSupervisorError.portOccupied(let pid, let launchID) {
            XCTAssertEqual(pid, 12345)
            XCTAssertEqual(launchID, "fixture-launch")
        }
    }

    func testDaemonSupervisorAdoptsHealthyAppOwnedDaemonOnOccupiedPort() async throws {
        let port = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }

        let script = try makeExecutable(named: "fake-mtplx", body: "#!/bin/sh\nsleep 5\n")
        let supervisor = DaemonSupervisor(logStore: BoundedLogStore())

        let health = try await supervisor.start(
            command: DaemonCommand(
                executableURL: script,
                arguments: ["--model", "/models/test"]
            ),
            healthBaseURL: URL(string: "http://127.0.0.1:\(port)")!,
            probeHealth: true,
            expectedLaunchID: "new-launch",
            requireActualFanRamp: true,
            adoptExistingAppOwnedDaemon: true
        )

        XCTAssertEqual(health?.startup?.launchId, "fixture-launch")
        XCTAssertTrue(supervisor.isRunning())
    }

    /// SYNC GUARD (report §10.6): the app's TargetPreset tables and the
    /// CLI's `mtplx start <target>` defaults must describe the same launch
    /// policy. Compares the OpenCode serve command the app would spawn
    /// against the CLI's own dry-run contract; skips cleanly when no
    /// runtime is resolvable so CI never flakes.
    func testTargetPresetParityWithCLIStartDryRun() throws {
        let runtime: URL
        if let wrapper = sourceTreeWrapper() {
            runtime = wrapper
        } else if let installed = try? MTPLXCommandBuilder.resolveInstalledExecutable(
            environment: ProcessInfo.processInfo.environment
        ) {
            runtime = installed
        } else {
            throw XCTSkip("no mtplx runtime resolvable; parity check needs the CLI")
        }

        let isolatedHome = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: isolatedHome,
            withIntermediateDirectories: true
        )
        let process = Process()
        process.executableURL = runtime
        process.arguments = [
            "start", "opencode",
            "--dry-run", "--json",
            "--model", "/tmp/Qwen3.6-parity-model",
        ]
        var environment = ProcessInfo.processInfo.environment
        environment["HOME"] = isolatedHome.path
        environment["MTPLX_START_ATTACH_PROBE"] = "off"
        process.environment = environment
        let stdout = Pipe()
        process.standardOutput = stdout
        // The child's stderr goes to a file, never to a pipe nobody drains:
        // an undrained pipe blocks the child in write() as soon as one buffer
        // (16 KB) is full. A file also keeps the text for the failure message.
        let stderrURL = isolatedHome.appendingPathComponent("dry-run.stderr")
        FileManager.default.createFile(atPath: stderrURL.path, contents: nil)
        process.standardError = try FileHandle(forWritingTo: stderrURL)
        try process.run()
        // Read to end-of-file BEFORE waiting. The old order (wait, then read)
        // deadlocked whenever the child wrote more than one pipe buffer: the
        // child sat in write(), waitUntilExit() never returned, and the whole
        // suite hung on this test (seen 2026-09-21 in the full debug run, in
        // a worktree whose wrapper can really start the CLI; in worktrees
        // without an environment the wrapper exits 1 and this test skips,
        // which is how the hazard stayed invisible).
        let data = stdout.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let stderrBytes = (try? Data(contentsOf: stderrURL).count) ?? 0
        print("mtplx start --dry-run wrote \(data.count) bytes of stdout and \(stderrBytes) bytes of stderr")
        guard process.terminationStatus == 0 else {
            throw XCTSkip(
                "mtplx start --dry-run exited \(process.terminationStatus); runtime not usable here"
            )
        }
        let payload = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        let opencode = try XCTUnwrap(payload["opencode"] as? [String: Any])
        let cliSampler = try XCTUnwrap(opencode["target_sampler"] as? [String: Any])

        let fake = try makeExecutable(named: "mtplx")
        let builder = MTPLXCommandBuilder(
            environment: ["PATH": fake.deletingLastPathComponent().path]
        )
        let command = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/tmp/Qwen3.6-parity-model"
            ),
            target: .openCode,
            launchID: "parity-launch"
        )

        func argumentValue(_ flag: String) -> String? {
            guard let index = command.arguments.firstIndex(of: flag),
                  index + 1 < command.arguments.count
            else { return nil }
            return command.arguments[index + 1]
        }

        XCTAssertEqual(
            argumentValue("--temperature").flatMap(Double.init),
            cliSampler["temperature"] as? Double,
            "app and CLI disagree on the OpenCode target temperature"
        )
        XCTAssertEqual(
            argumentValue("--top-p").flatMap(Double.init),
            cliSampler["top_p"] as? Double,
            "app and CLI disagree on the OpenCode target top_p"
        )
        XCTAssertEqual(
            argumentValue("--top-k").flatMap(Int.init),
            cliSampler["top_k"] as? Int,
            "app and CLI disagree on the OpenCode target top_k"
        )
        XCTAssertEqual(
            argumentValue("--tool-prompt-mode"),
            opencode["tool_prompt_mode"] as? String,
            "app and CLI disagree on the OpenCode tool prompt mode"
        )
        XCTAssertEqual(
            argumentValue("--chat-template-profile"),
            opencode["chat_template_profile"] as? String,
            "app and CLI disagree on the OpenCode chat template profile"
        )
        // The app emits no --profile on the default (auto) configuration,
        // so the CLI's own per-model resolution IS the launch profile and
        // parity holds by construction. Pin both halves of that contract:
        // the app side stays flagless (an accidental pin here re-creates
        // the F20 sustained lock) and the CLI side still resolves a
        // concrete engine profile for the same model.
        XCTAssertNil(
            argumentValue("--profile"),
            "auto must not pin a profile: the engine owns the default"
        )
        XCTAssertNotNil(
            payload["profile"] as? String,
            "CLI dry-run must resolve a concrete default launch profile"
        )
    }

    func testRuntimeBootstrapperPrefersBundledPythonOverSystem() throws {
        let bundled = try makeExecutable(
            named: "python3",
            body: "#!/bin/sh\necho \"Python 3.14.5\"\n"
        )
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: [
            "MTPLX_APP_BUNDLED_PYTHON": bundled.path,
            "PATH": "/nonexistent",
        ])

        let resolved = try bootstrapper.resolvePythonExecutable()

        XCTAssertEqual(resolved.path, bundled.path)
    }

    func testRuntimeBootstrapperExplicitPythonOverrideBeatsBundled() throws {
        let explicit = try makeExecutable(
            named: "python3-explicit",
            body: "#!/bin/sh\necho \"Python 3.13.2\"\n"
        )
        let bundled = try makeExecutable(
            named: "python3",
            body: "#!/bin/sh\necho \"Python 3.14.5\"\n"
        )
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: [
            "MTPLX_APP_PYTHON_PATH": explicit.path,
            "MTPLX_APP_BUNDLED_PYTHON": bundled.path,
        ])

        let resolved = try bootstrapper.resolvePythonExecutable()

        XCTAssertEqual(resolved.path, explicit.path)
    }

    func testBundledPythonPathRequiresExecutableOverride() throws {
        XCTAssertNil(
            MTPLXCommandBuilder.bundledPythonExecutablePath(
                environment: ["MTPLX_APP_BUNDLED_PYTHON": "/nonexistent/python3"]
            )
        )
        let bundled = try makeExecutable(
            named: "python3",
            body: "#!/bin/sh\necho \"Python 3.14.5\"\n"
        )
        XCTAssertEqual(
            MTPLXCommandBuilder.bundledPythonExecutablePath(
                environment: ["MTPLX_APP_BUNDLED_PYTHON": bundled.path]
            ),
            bundled.path
        )
    }

    func testPortPreflightClassifiesFreeMTPLXAndForeign() async throws {
        let freePort = try freeTCPPort()
        let freeKind = await PortPreflight.classify(
            baseURL: URL(string: "http://127.0.0.1:\(freePort)")!,
            apiKey: nil
        )
        XCTAssertEqual(freeKind, .free)

        let mtplxPort = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: mtplxPort,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }
        let mtplxKind = await PortPreflight.classify(
            baseURL: URL(string: "http://127.0.0.1:\(mtplxPort)")!,
            apiKey: nil
        )
        guard case .mtplxServer(let health) = mtplxKind else {
            XCTFail("expected mtplxServer, got \(mtplxKind)")
            return
        }
        XCTAssertEqual(health.startup?.launchId, "fixture-launch")

        let garbagePort = try freeTCPPort()
        let garbage = try startGarbageHTTPServer(port: garbagePort)
        defer { garbage.terminate() }
        let foreignKind = try await waitForNonFreeClassification(port: garbagePort)
        XCTAssertEqual(foreignKind, .foreign)
    }

    func testPortPreflightNextFreePortSkipsBoundPort() throws {
        let descriptor = socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        defer { Darwin.close(descriptor) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(0).bigEndian
        address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        var bindAddress = address
        let bindResult = withUnsafePointer(to: &bindAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(bindResult, 0)
        XCTAssertEqual(Darwin.listen(descriptor, 1), 0)
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        var boundAddress = sockaddr_in()
        _ = withUnsafeMutablePointer(to: &boundAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(descriptor, $0, &length)
            }
        }
        let boundPort = Int(UInt16(bigEndian: boundAddress.sin_port))

        let next = PortPreflight.nextFreePort(after: boundPort - 1)

        XCTAssertNotNil(next)
        XCTAssertNotEqual(next, boundPort)
    }

    // MARK: - Daemon watchdog liveness probes (QA-114)

    func testHealthWithinDeadlineTreatsWedgedServerAsMiss() async throws {
        // listen() with no accept(): connections complete the TCP
        // handshake in the kernel backlog and then hang - the wedge
        // shape from QA-113 (alive process, LISTENing port, HTTP that
        // never answers and never refuses).
        let descriptor = socket(AF_INET, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        defer { Darwin.close(descriptor) }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(0).bigEndian
        address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        var bindAddress = address
        let bindResult = withUnsafePointer(to: &bindAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(descriptor, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        XCTAssertEqual(bindResult, 0)
        XCTAssertEqual(Darwin.listen(descriptor, 4), 0)
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        var boundAddress = sockaddr_in()
        _ = withUnsafeMutablePointer(to: &boundAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(descriptor, $0, &length)
            }
        }
        let port = Int(UInt16(bigEndian: boundAddress.sin_port))

        let probe = MTPLXAPIClient.livenessProbe(
            baseURL: URL(string: "http://127.0.0.1:\(port)")!,
            apiKey: nil
        )
        let started = Date()
        let health = await probe.healthWithinDeadline(seconds: 1)
        let elapsed = Date().timeIntervalSince(started)

        XCTAssertNil(health, "a wedged daemon must register as a miss")
        XCTAssertLessThan(elapsed, 5, "the deadline must bound the probe")
    }

    func testHealthWithinDeadlineReturnsPayloadFromResponsiveServer() async throws {
        let port = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: port,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }

        let probe = MTPLXAPIClient.livenessProbe(
            baseURL: URL(string: "http://127.0.0.1:\(port)")!,
            apiKey: nil
        )
        let health = await probe.healthWithinDeadline(seconds: 5)

        XCTAssertEqual(health?.ok, true)
        XCTAssertEqual(health?.startup?.launchId, "fixture-launch")
    }

    func testLivenessProbeClientIsIsolatedFromSharedSessionAndTight() {
        let probe = MTPLXAPIClient.livenessProbe(
            baseURL: URL(string: "http://127.0.0.1:1")!,
            apiKey: nil
        )
        XCTAssertFalse(probe.session === URLSession.shared)
        let configuration = probe.session.configuration
        XCTAssertLessThanOrEqual(configuration.timeoutIntervalForRequest, 5)
        XCTAssertLessThanOrEqual(configuration.timeoutIntervalForResource, 10)
        XCTAssertEqual(configuration.httpMaximumConnectionsPerHost, 1)
    }

    // MARK: - Runtime venv wheel fingerprint (auto-update integrity)

    private func makeRuntimeFixture(
        wheelContents: String
    ) throws -> (environment: [String: String], runtimeDir: URL, managedExecutable: URL, wheel: URL, home: URL) {
        let home = temporaryDirectory()
        let runtimeDir = home
            .appendingPathComponent("Library")
            .appendingPathComponent("Application Support")
            .appendingPathComponent("MTPLX")
            .appendingPathComponent("runtime-venv")
        let bin = runtimeDir.appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
        let managed = bin.appendingPathComponent("mtplx")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: managed)
        let wheel = home.appendingPathComponent("mtplx-1.0.0-py3-none-any.whl")
        try Data(wheelContents.utf8).write(to: wheel)
        let environment = [
            "HOME": home.path,
            "MTPLX_BUNDLED_RUNTIME_WHEEL": wheel.path,
        ]
        return (environment, runtimeDir, managed, wheel, home)
    }

    func testManagedVenvWithoutFingerprintMarkerIsRefreshed() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        XCTAssertFalse(
            bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            ),
            "a venv with no recorded install fingerprint must reinstall once"
        )
    }

    func testManagedVenvMatchingBundledWheelIsReused() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(
            for: fixture.wheel,
            runtimeDir: fixture.runtimeDir
        )
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        XCTAssertTrue(
            bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            )
        )
    }

    func testNativeWheelSelectionOwnsTheManagedRuntimeFingerprint() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "pure-wheel")
        let nativeDir = fixture.home.appendingPathComponent("Native")
        try FileManager.default.createDirectory(at: nativeDir, withIntermediateDirectories: true)
        let native = nativeDir.appendingPathComponent("mtplx-1.0.0-cp314-cp314-macosx_15_0_arm64.whl")
        try Data("native-wheel".utf8).write(to: native)
        let python = fixture.runtimeDir.appendingPathComponent("bin/python")
        try Data("#!/bin/sh\nprintf '%s\\n' '\(native.path)'\n".utf8).write(to: python)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(for: fixture.wheel, runtimeDir: fixture.runtimeDir)
        XCTAssertFalse(bootstrapper.installedRuntimeMatchesBundledWheel(
            installedExecutable: fixture.managedExecutable
        ), "An OS upgrade that enables the native artifact must refresh a pure installation")
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(for: native, runtimeDir: fixture.runtimeDir)
        XCTAssertTrue(bootstrapper.installedRuntimeMatchesBundledWheel(
            installedExecutable: fixture.managedExecutable
        ))
        try Data("#!/bin/sh\nexit 1\n".utf8).write(to: python)
        XCTAssertFalse(bootstrapper.installedRuntimeMatchesBundledWheel(
            installedExecutable: fixture.managedExecutable
        ), "A failed selector must not silently bless an unknown installed artifact")
    }

    func testSameVersionWheelRebuildForcesVenvRefresh() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(
            for: fixture.wheel,
            runtimeDir: fixture.runtimeDir
        )
        // Same filename (same semantic version), new contents - the
        // auto-update shape the version floor cannot see.
        try Data("wheel-B".utf8).write(to: fixture.wheel)
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        XCTAssertFalse(
            bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            ),
            "a rebuilt wheel under the same version must refresh the venv"
        )
    }

    func testNativeSelectorFailureUsesThePureWheelAndItsExactFingerprint() throws {
        for script in ["exit 1", "printf '/missing/selected.whl\\n'"] {
            let fixture = try makeRuntimeFixture(wheelContents: "pure-wheel")
            let nativeDir = fixture.home.appendingPathComponent("Native")
            try FileManager.default.createDirectory(at: nativeDir, withIntermediateDirectories: true)
            let native = nativeDir.appendingPathComponent("mtplx-1.0.0-cp314-cp314-macosx_15_0_arm64.whl")
            try Data("native-wheel".utf8).write(to: native)
            let python = fixture.runtimeDir.appendingPathComponent("bin/python")
            try Data("#!/bin/sh\n\(script)\n".utf8).write(to: python)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: python.path)
            let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
            XCTAssertEqual(try bootstrapper.selectedBundledRuntimeWheel(
                fallback: fixture.wheel, python: python
            ), fixture.wheel)
            MTPLXRuntimeBootstrapper.recordWheelFingerprint(for: native, runtimeDir: fixture.runtimeDir)
            XCTAssertFalse(bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            ))
            MTPLXRuntimeBootstrapper.recordWheelFingerprint(for: fixture.wheel, runtimeDir: fixture.runtimeDir)
            XCTAssertTrue(bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            ))
            try Data("rebuilt-pure-wheel".utf8).write(to: fixture.wheel)
            XCTAssertFalse(bootstrapper.installedRuntimeMatchesBundledWheel(
                installedExecutable: fixture.managedExecutable
            ), "A selector error must not bypass the fallback wheel fingerprint")
        }
    }

    func testShimSymlinkToManagedVenvIsTreatedAsManaged() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        let shimDir = fixture.home
            .appendingPathComponent(".mtplx")
            .appendingPathComponent("bin")
        try FileManager.default.createDirectory(at: shimDir, withIntermediateDirectories: true)
        let shim = shimDir.appendingPathComponent("mtplx")
        try FileManager.default.createSymbolicLink(
            at: shim,
            withDestinationURL: fixture.managedExecutable
        )
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        XCTAssertFalse(
            bootstrapper.installedRuntimeMatchesBundledWheel(installedExecutable: shim),
            "the ~/.mtplx/bin shim resolves into the managed venv and must honor the fingerprint"
        )
    }

    func testForeignRuntimeKeepsVersionFloorContract() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        let foreign = fixture.home.appendingPathComponent("homebrew-mtplx")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: foreign)
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        XCTAssertTrue(
            bootstrapper.installedRuntimeMatchesBundledWheel(installedExecutable: foreign),
            "non-app-managed runtimes are not fingerprint-gated"
        )
    }

    func testWheelFingerprintRoundTripAndChange() throws {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        let first = try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(
            for: fixture.wheel,
            runtimeDir: fixture.runtimeDir
        )
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.recordedWheelFingerprint(runtimeDir: fixture.runtimeDir),
            first
        )
        try Data("wheel-B".utf8).write(to: fixture.wheel)
        XCTAssertNotEqual(try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel), first)
    }

    // MARK: - Runtime import health (self-healing venv)
    //
    // A venv whose mlx native extension can no longer dlopen its dylib
    // passes the version floor (`mtplx --version` never imports mlx) and
    // the wheel fingerprint (the wheel bytes never changed), so the
    // daemon dies before /health on every launch and app reinstalls
    // cannot heal it. The bootstrapper must prove imports before
    // trusting a venv, and rebuild from scratch when the proof fails.

    /// Fixture: an app-managed venv whose `bin/python` exits
    /// `probeExitCode` for import probes (`-I -c ...`) and logs every
    /// invocation, plus a bundled wheel with a recorded fingerprint.
    ///
    /// Standard search paths stay ENABLED: that is what puts the
    /// app-managed venv bin first in `searchPaths` (it follows the
    /// fixture's temp HOME, so nothing real leaks in). The outer fake
    /// python (venv/pip handler, same heredoc shape as
    /// `testRuntimeBootstrapperRepairsStaleRuntimeFromBundledWheel`)
    /// guards every fixture against ever reaching a real interpreter.
    private func makeImportHealthFixture(
        probeExitCode: Int32
    ) throws -> (environment: [String: String], runtimeDir: URL, wheel: URL, home: URL, probeLog: URL, installLog: URL) {
        let fixture = try makeRuntimeFixture(wheelContents: "wheel-A")
        MTPLXRuntimeBootstrapper.recordWheelFingerprint(
            for: fixture.wheel,
            runtimeDir: fixture.runtimeDir
        )
        let probeLog = fixture.home.appendingPathComponent("probe.log")
        let venvPython = fixture.runtimeDir
            .appendingPathComponent("bin")
            .appendingPathComponent("python")
        try """
        #!/bin/sh
        echo "$*" >> "\(probeLog.path)"
        if [ "$1" = "-I" ]; then
          exit \(probeExitCode)
        fi
        exit 0
        """.data(using: .utf8)!.write(to: venvPython)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: venvPython.path
        )
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: fixture.runtimeDir
                .appendingPathComponent("bin")
                .appendingPathComponent("mtplx").path
        )
        let installLog = fixture.home.appendingPathComponent("runtime-install.log")
        let outerPython = fixture.home.appendingPathComponent("fake-python")
        try """
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
          venv="$3"
          if [ "$venv" = "--clear" ]; then
            venv="$4"
            rm -rf "$venv"
          fi
          mkdir -p "$venv/bin"
          cat > "$venv/bin/python" <<'PYTHON'
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
          case "$*" in
            *mtplx-1.0.0-py3-none-any.whl*)
              cat > "$(dirname "$0")/mtplx" <<'MTPLX'
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 1.0.0 (1.0.0)"
          exit 0
        fi
        echo ok
        MTPLX
              chmod +x "$(dirname "$0")/mtplx"
              ;;
          esac
          exit 0
        fi
        exit 0
        PYTHON
          chmod +x "$venv/bin/python"
          exit 0
        fi
        exit 1
        """.data(using: .utf8)!.write(to: outerPython)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: outerPython.path
        )
        var environment = fixture.environment
        environment["PATH"] = "/usr/bin:/bin"
        environment["MTPLX_APP_PYTHON_PATH"] = outerPython.path
        environment["MTPLX_FAKE_LOG"] = installLog.path
        return (environment, fixture.runtimeDir, fixture.wheel, fixture.home, probeLog, installLog)
    }

    private func probeInvocations(_ probeLog: URL) -> [String] {
        ((try? String(contentsOf: probeLog, encoding: .utf8)) ?? "")
            .split(separator: "\n")
            .map(String.init)
            .filter { $0.hasPrefix("-I ") }
    }

    func testHealthyImportMarkerSkipsProbeOnReuse() throws {
        // Probe would FAIL if it ran - proving the marker fast path
        // never spawns a process on a healthy steady-state launch.
        let fixture = try makeImportHealthFixture(probeExitCode: 1)
        let fingerprint = try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        MTPLXRuntimeBootstrapper.recordImportHealth(
            fingerprint: fingerprint,
            runtimeDir: fixture.runtimeDir
        )

        let statuses = StatusCapture()
        let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
            .installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot(), ["Checking MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        XCTAssertEqual(probeInvocations(fixture.probeLog), [])
    }

    func testFirstAdoptionProbesAndRecordsImportHealth() throws {
        let fixture = try makeImportHealthFixture(probeExitCode: 0)

        let statuses = StatusCapture()
        let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
            .installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot(), ["Checking MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        XCTAssertEqual(
            probeInvocations(fixture.probeLog),
            [(MTPLXRuntimeBootstrapper.isolatedPythonOptions(environment: fixture.environment)
                + ["-c", MTPLXRuntimeBootstrapper.importHealthProbeSource]).joined(separator: " ")]
        )
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.recordedImportHealth(runtimeDir: fixture.runtimeDir),
            try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        )
    }

    func testDeathBreadcrumbForcesReprobeDespiteHealthyMarker() throws {
        let fixture = try makeImportHealthFixture(probeExitCode: 0)
        let fingerprint = try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        MTPLXRuntimeBootstrapper.recordImportHealth(
            fingerprint: fingerprint,
            runtimeDir: fixture.runtimeDir
        )
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)

        let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
            .installOrUpdate()

        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        // The quick probe, and because an engine died, everything the server imports.
        let probes = probeInvocations(fixture.probeLog)
        XCTAssertEqual(probes.map { $0.hasSuffix("import uvicorn, mtplx.server.openai") }, [false, true], "\(probes)")
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: MTPLXRuntimeBootstrapper
                    .importRecheckRequestURL(environment: fixture.environment).path
            ),
            "a passed probe must clear the recheck breadcrumb"
        )
    }

    func testFailingImportProbeRebuildsVenvFromScratch() throws {
        // The resident venv python fails the probe (the kstudio state:
        // mlx core extension ↔ libmlx symbol mismatch). The bootstrapper
        // must fall through to a --clear rebuild from the bundled wheel.
        let fixture = try makeImportHealthFixture(probeExitCode: 3)

        let statuses = StatusCapture()
        let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
            .installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot(), ["Checking MTPLX runtime", "Repairing MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        let calls = try String(contentsOf: fixture.installLog, encoding: .utf8)
        XCTAssertTrue(calls.contains("-m venv --clear"), calls)
        XCTAssertTrue(calls.contains("mtplx-1.0.0-py3-none-any.whl[server]"), calls)
        // The rebuilt venv passed the post-install probe and is now
        // vouched for - the next launch takes the marker fast path.
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.recordedImportHealth(runtimeDir: fixture.runtimeDir),
            try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        )
    }

    func testFailureClassifierMatchesDaemonDeathNotCancellationOrPorts() {
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited before /health became ready: ImportError: dlopen(...)"
                )
            )
        )
        XCTAssertTrue(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed("daemon exited during launch with status 1")
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed("daemon launch was cancelled")
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.launchFailed(
                    "daemon exited during launch with status 1: [Errno 48] address already in use"
                )
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.portOccupied(pid: 123, launchID: nil)
            )
        )
        XCTAssertFalse(
            MTPLXBackendStore.failureIndicatesRuntimeDeathBeforeReady(
                DaemonSupervisorError.healthTimeout
            )
        )
    }

    func testPreflightMovesPortAwayFromForeignOccupantWithoutPersisting() async throws {
        let occupiedPort = try freeTCPPort()
        let garbage = try startGarbageHTTPServer(port: occupiedPort)
        defer { garbage.terminate() }
        _ = try await waitForNonFreeClassification(port: occupiedPort)
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        // A steady foreign listener is still foreign after the settle
        // window; keep the window short so the test stays fast.
        await MainActor.run { backend.portSettleTimeoutSeconds = 0.5 }
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )

        XCTAssertNotEqual(port, occupiedPort)
        let fallbackNotice = try XCTUnwrap(notice)
        XCTAssertTrue(fallbackNotice.contains("another app"), fallbackNotice)
        XCTAssertTrue(fallbackNotice.contains("\(occupiedPort)"), fallbackNotice)
        XCTAssertTrue(fallbackNotice.contains("\(port)"), fallbackNotice)
        // Issue #503: the fallback is for this launch only; settings keep
        // the configured port so pinned clients find the daemon again.
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: settingsURL.path),
            "a port fallback must never be persisted"
        )
    }

    /// Issue #409: a foreign-looking occupant that clears inside the settle
    /// window (our own draining daemon on stop/start, the predecessor of an
    /// in-app update) must not cost the user the configured port.
    func testPreflightKeepsConfiguredPortWhenTransientOccupantClears() async throws {
        let occupiedPort = try freeTCPPort()
        let garbage = try startGarbageHTTPServer(port: occupiedPort)
        _ = try await waitForNonFreeClassification(port: occupiedPort)
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        await MainActor.run { backend.portSettleTimeoutSeconds = 5 }
        Task.detached {
            try? await Task.sleep(nanoseconds: 700_000_000)
            garbage.terminate()
        }
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )

        XCTAssertEqual(port, occupiedPort)
        XCTAssertNil(notice)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsURL.path))
    }

    func testPreflightMovesPortAwayFromExternalMTPLXServer() async throws {
        let occupiedPort = try freeTCPPort()
        let cliHealthJSON = Self.healthJSON.replacingOccurrences(
            of: "\"launch_id\": \"fixture-launch\"",
            with: "\"launch_id\": null"
        )
        let server = try await startFixtureHealthServer(
            port: occupiedPort,
            healthJSON: cliHealthJSON
        )
        defer { server.terminate() }
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )

        XCTAssertNotEqual(port, occupiedPort)
        let fallbackNotice = try XCTUnwrap(notice)
        XCTAssertTrue(
            fallbackNotice.contains("an MTPLX server started outside the app"),
            fallbackNotice
        )
        // Issue #503: the fallback is for this launch only; settings keep
        // the configured port so pinned clients find the daemon again.
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: settingsURL.path),
            "a port fallback must never be persisted"
        )
    }

    /// Issue #503: a daemon this app launched that wedged mid-inference keeps
    /// its listener while /health never answers; by probe alone it reads as
    /// "another app" and the app used to move, and persist, the port. The
    /// launch marker in its environment says it is ours: reap it in place and
    /// keep the configured port.
    func testPreflightReapsWedgedAppOwnedDaemonAndKeepsConfiguredPort() async throws {
        let occupiedPort = try freeTCPPort()
        let wedged = try startWedgedListener(port: occupiedPort, launchID: "wedged-launch")
        defer { if wedged.isRunning { wedged.terminate() } }
        let kind = try await waitForNonFreeClassification(port: occupiedPort)
        XCTAssertEqual(kind, .foreign)
        let owner = PortPreflight.appOwnedListener(port: occupiedPort)
        XCTAssertEqual(owner?.launchID, "wedged-launch")
        XCTAssertEqual(owner?.pid, wedged.processIdentifier)
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        await MainActor.run { backend.portSettleTimeoutSeconds = 0.5 }
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )

        XCTAssertEqual(port, occupiedPort)
        XCTAssertNil(notice)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsURL.path))
        let deadline = Date().addingTimeInterval(5)
        while wedged.isRunning, Date() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        XCTAssertFalse(wedged.isRunning, "the wedged app-owned daemon must be reaped")
        XCTAssertTrue(PortPreflight.portIsBindable(occupiedPort))
    }

    /// Issue #503: a listener without the app's launch marker is not ours to
    /// reap, wedged or not (a CLI-started `mtplx serve`, a stranger's app).
    func testPreflightNeverReapsAWedgedListenerWithoutTheLaunchMarker() async throws {
        let occupiedPort = try freeTCPPort()
        let wedged = try startWedgedListener(port: occupiedPort, launchID: nil)
        defer { wedged.terminate() }
        _ = try await waitForNonFreeClassification(port: occupiedPort)
        XCTAssertNil(PortPreflight.appOwnedListener(port: occupiedPort))
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        await MainActor.run { backend.portSettleTimeoutSeconds = 0.5 }
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )

        XCTAssertTrue(wedged.isRunning, "a listener without our marker is never signalled")
        XCTAssertNotEqual(port, occupiedPort)
        XCTAssertNotNil(notice)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsURL.path))
    }

    /// Issue #503: a fallback port is never persisted. Settings keep the
    /// configured port, a save made meanwhile writes the configured port
    /// back, changing the port on purpose still wins, and the next
    /// user-initiated start tries the configured port again.
    func testPortFallbackIsNotPersistedAndLaterSavesKeepTheConfiguredPort() async throws {
        let occupiedPort = try freeTCPPort()
        let garbage = try startGarbageHTTPServer(port: occupiedPort)
        defer { garbage.terminate() }
        _ = try await waitForNonFreeClassification(port: occupiedPort)
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(port: occupiedPort),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        await MainActor.run { backend.portSettleTimeoutSeconds = 0.5 }
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "test-launch"
        )
        XCTAssertNotEqual(port, occupiedPort)
        let fallbackNotice = try XCTUnwrap(notice)
        XCTAssertTrue(fallbackNotice.contains("for now"), fallbackNotice)
        XCTAssertTrue(fallbackNotice.contains("\(occupiedPort)"), fallbackNotice)
        XCTAssertFalse(FileManager.default.fileExists(atPath: settingsURL.path))

        // An unrelated save while on the fallback writes the configured port.
        try await MainActor.run {
            var next = backend.configuration
            next.automaticDaemonRestart.toggle()
            try backend.saveSettings(next)
        }
        var persisted = try MTPLXSettingsStore(settingsURL: settingsURL).load()
        XCTAssertEqual(persisted.port, occupiedPort)
        await MainActor.run {
            XCTAssertEqual(backend.configuration.port, port, "this launch stays on the fallback")
        }

        // Changing the port on purpose is the user's decision and persists.
        let chosen = try freeTCPPort()
        try await MainActor.run {
            var next = backend.configuration
            next.port = chosen
            try backend.saveSettings(next)
        }
        persisted = try MTPLXSettingsStore(settingsURL: settingsURL).load()
        XCTAssertEqual(persisted.port, chosen)
    }

    func testPreflightLeavesAdoptableAppOwnedDaemonAlone() async throws {
        let occupiedPort = try freeTCPPort()
        let server = try await startFixtureHealthServer(
            port: occupiedPort,
            healthJSON: Self.healthJSON
        )
        defer { server.terminate() }
        let fake = try makeExecutable(named: "mtplx")
        let settingsURL = temporaryDirectory().appendingPathComponent("settings.json")

        let backend = await MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/test",
                port: occupiedPort
            ),
            settingsStore: MTPLXSettingsStore(settingsURL: settingsURL)
        )
        let (port, notice) = await backend.preflightOutcomeForTest(
            target: nil,
            launchID: "new-launch"
        )

        XCTAssertEqual(port, occupiedPort)
        XCTAssertNil(notice)
    }

    func testHumanizedStartFailureExplainsPortOccupants() {
        let appOwned = MTPLXBackendStore.humanizedStartFailure(
            DaemonSupervisorError.portOccupied(pid: 1, launchID: "launch-1"),
            port: 8000
        )
        XCTAssertTrue(appOwned.contains("another MTPLX server"), appOwned)
        XCTAssertTrue(appOwned.contains("mtplx stop --port 8000"), appOwned)

        let external = MTPLXBackendStore.humanizedStartFailure(
            DaemonSupervisorError.portOccupied(pid: nil, launchID: nil),
            port: 8010
        )
        XCTAssertTrue(external.contains("started outside the app"), external)
        XCTAssertTrue(external.contains("Ctrl-C"), external)
        XCTAssertTrue(external.contains("mtplx stop --port 8010"), external)

        let other = MTPLXBackendStore.humanizedStartFailure(
            DaemonSupervisorError.healthTimeout,
            port: 8000
        )
        XCTAssertEqual(other, "MTPLX took too long to start up.")
    }

    func testDaemonSupervisorRejectsWrongLaunchID() async throws {
        let port = try freeTCPPort()
        let script = try makeHTTPFixtureScript(
            port: port,
            healthJSON: Self.healthJSON,
            snapshotJSON: Self.snapshotJSON
        )
        let supervisor = DaemonSupervisor(logStore: BoundedLogStore())

        do {
            _ = try await supervisor.start(
                command: DaemonCommand(executableURL: script, arguments: []),
                healthBaseURL: URL(string: "http://127.0.0.1:\(port)")!,
                probeHealth: true,
                timeoutSeconds: 5,
                expectedLaunchID: "expected-launch"
            )
            XCTFail("expected launchIdentityMismatch")
        } catch DaemonSupervisorError.launchIdentityMismatch(let expected, let observed) {
            XCTAssertEqual(expected, "expected-launch")
            XCTAssertEqual(observed, "fixture-launch")
        }

        await supervisor.stop(graceSeconds: 0.1)
    }

    func testBoundedLogStoreDropsOldEntries() async {
        let logs = BoundedLogStore(capacity: 2)
        await logs.append("one", stream: .stdout)
        await logs.append("two", stream: .stdout)
        await logs.append("three", stream: .stderr)
        let snapshot = await logs.snapshot()
        XCTAssertEqual(snapshot.map(\.message), ["two", "three"])
    }

    func testModelDownloaderFallbackSizeSkipsHubCacheStagingTree() throws {
        // Leftover `.cache/huggingface/download/*.incomplete` partials from
        // an earlier pull are not download progress; the fallback poll
        // must not report them.
        let root = temporaryDirectory()
        let model = root.appendingPathComponent("model", isDirectory: true)
        let staging = model
            .appendingPathComponent(".cache", isDirectory: true)
            .appendingPathComponent("huggingface", isDirectory: true)
            .appendingPathComponent("download", isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        try Data(repeating: 1, count: 100).write(to: model.appendingPathComponent("config.json"))
        try Data(repeating: 2, count: 4_000).write(to: model.appendingPathComponent("model.safetensors"))
        try Data(repeating: 3, count: 9_000).write(
            to: staging.appendingPathComponent("abc.incomplete")
        )

        XCTAssertEqual(ModelDownloader.recursiveSize(of: model), 4_100)
        XCTAssertEqual(ModelDownloader.recursiveSize(of: root.appendingPathComponent("missing")), 0)
    }

    func testModelDownloaderIgnoresBriefStructuredStallEvents() async throws {
        let root = temporaryDirectory()
        let cacheLog = root.appendingPathComponent("pycache-prefix.log")
        let script = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            printf '%s' "$PYTHONPYCACHEPREFIX" > "$MTPLX_FAKE_LOG"
            cat <<'JSON'
            {"event":"start","path":"/tmp/model","size_bytes":0,"total_bytes":100}
            {"event":"progress","path":"/tmp/model","size_bytes":11,"total_bytes":100,"rate_bps":0,"stalled_s":1}
            {"event":"progress","path":"/tmp/model","size_bytes":11,"total_bytes":100,"rate_bps":0,"stalled_s":29}
            {"event":"complete","path":"/tmp/model","size_bytes":100,"total_bytes":100}
            JSON
            """
        )
        let downloader = ModelDownloader(
            processEnvironment: [
                "HOME": root.path,
                "MTPLX_FAKE_LOG": cacheLog.path,
            ],
            modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true),
            executableOverride: script
        )
        var progressCount = 0
        var stalledCount = 0

        for await event in downloader.stream(
            repo: "Example/Quality",
            totalBytes: 100,
            extraEnvironment: [
                "PYTHONPYCACHEPREFIX": "/Applications/MTPLX.app/Contents/Resources/cache"
            ]
        ) {
            switch event {
            case .progress:
                progressCount += 1
            case .stalled:
                stalledCount += 1
            default:
                continue
            }
        }

        XCTAssertEqual(progressCount, 2)
        XCTAssertEqual(stalledCount, 0)
        XCTAssertEqual(
            try String(contentsOf: cacheLog, encoding: .utf8),
            root.appendingPathComponent("Library/Caches/MTPLX/PythonBytecode").path
        )
    }

    func testModelDownloaderBootstrapsRuntimeWithHomebrewWhenMtplxIsMissing() async throws {
        let root = temporaryDirectory()
        let fakeBin = root.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: fakeBin, withIntermediateDirectories: true)
        let fakeBrew = fakeBin.appendingPathComponent("brew")
        let brewLog = root.appendingPathComponent("brew.log")
        try """
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        case "$1" in
          update)
            exit 0
            ;;
          install)
            cat > "$MTPLX_FAKE_BIN/mtplx" <<'SCRIPT'
        #!/bin/sh
        cat <<'JSON'
        {"event":"complete","path":"/tmp/model","size_bytes":100,"total_bytes":100}
        JSON
        SCRIPT
            chmod +x "$MTPLX_FAKE_BIN/mtplx"
            exit 0
            ;;
          upgrade|link)
            exit 0
            ;;
        esac
        exit 0
        """.data(using: .utf8)!.write(to: fakeBrew)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeBrew.path)

        let downloader = ModelDownloader(
            processEnvironment: [
                "HOME": root.path,
                "PATH": "\(fakeBin.path):/usr/bin:/bin",
                "MTPLX_APP_HOMEBREW_PATH": fakeBrew.path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                "MTPLX_FAKE_BIN": fakeBin.path,
                "MTPLX_FAKE_LOG": brewLog.path,
            ],
            modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true)
        )
        var statuses: [String] = []
        var completed = false
        var failure: String?

        for await event in downloader.stream(repo: "Example/Quality", totalBytes: 100) {
            switch event {
            case .status(let message, _, _, _):
                statuses.append(message)
            case .complete:
                completed = true
            case .failed(_, let stderrTail):
                failure = stderrTail
            default:
                continue
            }
        }

        XCTAssertTrue(statuses.contains("Installing MTPLX runtime"))
        XCTAssertTrue(statuses.contains("MTPLX runtime ready"))
        XCTAssertNil(failure)
        XCTAssertTrue(completed, "statuses=\(statuses), failure=\(failure ?? "nil")")
        let log = try String(contentsOf: brewLog, encoding: .utf8)
        XCTAssertTrue(log.contains("update"))
        XCTAssertTrue(log.contains("install youssofal/mtplx/mtplx"))
        XCTAssertTrue(log.contains("upgrade youssofal/mtplx/mtplx"))
        XCTAssertTrue(log.contains("link --overwrite mtplx"))
    }

    func testModelDownloaderRepairsStaleHomebrewLinkWhenRuntimeIsStillMissing() async throws {
        let root = temporaryDirectory()
        let fakeBin = root.appendingPathComponent("bin", isDirectory: true)
        try FileManager.default.createDirectory(at: fakeBin, withIntermediateDirectories: true)
        let fakeBrew = fakeBin.appendingPathComponent("brew")
        let brewLog = root.appendingPathComponent("brew.log")
        let staleLinkState = root.appendingPathComponent("stale-link-state")
        try Data().write(to: staleLinkState)
        try """
        #!/bin/sh
        echo "$*" >> "$MTPLX_FAKE_LOG"
        case "$1" in
          update|install|upgrade)
            exit 0
            ;;
          unlink)
            rm -f "$MTPLX_FAKE_STALE_LINK"
            exit 0
            ;;
          link)
            if [ -f "$MTPLX_FAKE_STALE_LINK" ]; then
              echo "Warning: Already linked: /opt/homebrew/Cellar/mtplx/0.3.7" >&2
              exit 0
            fi
            cat > "$MTPLX_FAKE_BIN/mtplx" <<'SCRIPT'
        #!/bin/sh
        cat <<'JSON'
        {"event":"complete","path":"/tmp/model","size_bytes":100,"total_bytes":100}
        JSON
        SCRIPT
            chmod +x "$MTPLX_FAKE_BIN/mtplx"
            exit 0
            ;;
        esac
        exit 0
        """.data(using: .utf8)!.write(to: fakeBrew)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeBrew.path)

        let downloader = ModelDownloader(
            processEnvironment: [
                "HOME": root.path,
                "PATH": "\(fakeBin.path):/usr/bin:/bin",
                "MTPLX_APP_HOMEBREW_PATH": fakeBrew.path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
                "MTPLX_FAKE_BIN": fakeBin.path,
                "MTPLX_FAKE_LOG": brewLog.path,
                "MTPLX_FAKE_STALE_LINK": staleLinkState.path,
            ],
            modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true)
        )
        var completed = false
        var failure: String?

        for await event in downloader.stream(repo: "Example/Quality", totalBytes: 100) {
            switch event {
            case .complete:
                completed = true
            case .failed(_, let stderrTail):
                failure = stderrTail
            default:
                continue
            }
        }

        XCTAssertNil(failure)
        XCTAssertTrue(completed)
        let log = try String(contentsOf: brewLog, encoding: .utf8)
        XCTAssertTrue(log.contains("link --overwrite mtplx"))
        XCTAssertTrue(log.contains("unlink mtplx"))
    }

    func testModelDownloaderReportsMissingHomebrewWhenRuntimeCannotBootstrap() async throws {
        let root = temporaryDirectory()
        let downloader = ModelDownloader(
            processEnvironment: [
                "HOME": root.path,
                "PATH": "\(root.appendingPathComponent("bin", isDirectory: true).path):/usr/bin:/bin",
                "MTPLX_APP_HOMEBREW_PATH": root.appendingPathComponent("missing-brew").path,
                "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
            ],
            modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true)
        )
        var failure: String?

        for await event in downloader.stream(repo: "Example/Quality", totalBytes: 100) {
            if case .failed(_, let stderrTail) = event {
                failure = stderrTail
            }
        }

        XCTAssertEqual(
            failure,
            "Homebrew was not found, so MTPLX could not install its command-line runtime automatically. Install Homebrew from brew.sh, then press Retry."
        )
    }

    func testModelDownloaderSurfacesProgressJSONFailureDetail() async throws {
        let root = temporaryDirectory()
        let script = try makeExecutable(
            named: "mtplx",
            body: """
            #!/bin/sh
            cat <<'JSON'
            {"event":"failed","error":"pull_failed","detail":"cached model is incomplete: tokenizer.json"}
            JSON
            exit 1
            """
        )
        let downloader = ModelDownloader(
            processEnvironment: ["HOME": root.path],
            modelCacheRoot: root.appendingPathComponent("cache", isDirectory: true),
            executableOverride: script
        )
        var failure: String?

        for await event in downloader.stream(repo: "Example/Quality", totalBytes: 100) {
            if case .failed(_, let stderrTail) = event {
                failure = stderrTail
            }
        }

        XCTAssertEqual(failure, "cached model is incomplete: tokenizer.json")
    }

    private func makeExecutable(
        named name: String,
        body: String = "#!/bin/sh\necho ok\n"
    ) throws -> URL {
        let directory = temporaryDirectory()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent(name)
        try body.data(using: .utf8)!.write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    private func makeCompleteModel(
        named name: String,
        archID: String? = "qwen3_next"
    ) throws -> URL {
        let model = temporaryDirectory().appendingPathComponent(name, isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        let config = archID.map { "{\"arch_id\":\"\($0)\"}" } ?? "{}"
        try config.write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        let minimalSafetensors = Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d])
        try minimalSafetensors.write(to: model.appendingPathComponent("mtp.safetensors"))
        try minimalSafetensors.write(to: model.appendingPathComponent("model.safetensors"))
        return model
    }

    private func releaseManifest(
        minimumCLI: String,
        recommendedCLI: String
    ) -> MTPLXReleaseManifest {
        MTPLXReleaseManifest(
            appVersion: "1.0.0",
            appBuild: "10000",
            minimumCLIVersion: minimumCLI,
            recommendedCLIVersion: recommendedCLI,
            dmgURL: URL(string: "https://github.com/youssofal/mtplx/releases/download/v1.0.0/MTPLX-1.0.0.dmg")!,
            dmgSHA256: "sha",
            pypiVersion: "1.0.0",
            homebrewFormulaVersion: "1.0.0",
            releaseNotesURL: URL(string: "https://mtplx.com/releases/notes/v1.0.0.html")!,
            publishedAt: nil
        )
    }

    private func sourceTreeWrapper() -> URL? {
        var cursor = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 {
            cursor.deleteLastPathComponent()
        }
        let candidate = cursor.appendingPathComponent("bin").appendingPathComponent("mtplx")
        return FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
    }

    private func chatRequestPayload(at url: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: url)
        let payload = try JSONSerialization.jsonObject(with: data)
        return try XCTUnwrap(payload as? [String: Any])
    }

    private func chatMessages(in payload: [String: Any]) -> [[String: Any]] {
        payload["messages"] as? [[String: Any]] ?? []
    }

    private func chatRoles(in payload: [String: Any]) -> [String] {
        chatMessages(in: payload).compactMap { $0["role"] as? String }
    }

    private struct FixtureWebTransport: WebTransport {
        let body: String

        func data(for request: URLRequest) async throws -> (Data, URLResponse) {
            let response = HTTPURLResponse(
                url: request.url ?? URL(string: "https://example.com")!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "text/html"]
            )!
            return (Data(body.utf8), response)
        }
    }

    private func makeHTTPFixtureScript(
        port: Int,
        healthJSON: String,
        snapshotJSON: String
    ) throws -> URL {
        try makeExecutable(
            named: "fake-mtplx-http",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import json
            import time
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            PORT = \(port)
            HEALTH = json.loads(r'''\(healthJSON)''')
            SNAPSHOT = json.loads(r'''\(snapshotJSON)''')

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def _json(self, payload):
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self):
                    if self.path == "/health":
                        self._json(HEALTH)
                    elif self.path == "/v1/mtplx/thermal/status":
                        self._json({
                            "ok": True,
                            "current_mode": "max",
                            "detection": {"available": True},
                            "fan_summary": {"ok": True},
                        })
                    elif self.path == "/v1/mtplx/app/capabilities":
                        self._json({
                            "ok": True,
                            "name": "MTPLX test daemon",
                            "api_version": 1,
                            "endpoints": {},
                            "mutable_settings": [],
                            "restart_required_settings": [],
                            "snapshot_interval": {
                                "default_ms": 500,
                                "min_ms": 250,
                                "max_ms": 5000,
                                "native_default_ms": 500,
                                "performance_lock_ms": 1000,
                            },
                            "features": {},
                            "scheduler": {},
                        })
                    elif self.path == "/admin/sessions":
                        self._json({"sessions": [], "count": 0})
                    elif self.path == "/v1/mtplx/prefill_history":
                        self._json({"capacity": 0, "history": []})
                    elif self.path == "/v1/models":
                        self._json({
                            "object": "list",
                            "data": [{
                                "id": "mtplx-test-model",
                                "object": "model",
                                "owned_by": "mtplx",
                            }],
                        })
                    elif self.path.startswith("/v1/mtplx/metrics/stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        self.wfile.write(
                            ("event: snapshot\\n"
                             f"data: {json.dumps(SNAPSHOT)}\\n\\n").encode("utf-8")
                        )
                        self.wfile.flush()
                        time.sleep(1)
                    else:
                        self.send_response(404)
                        self.end_headers()

                def do_POST(self):
                    if self.path == "/v1/mtplx/thermal/fan_mode":
                        length = int(self.headers.get("Content-Length", "0") or "0")
                        raw = self.rfile.read(length) if length else b"{}"
                        try:
                            request = json.loads(raw.decode("utf-8") or "{}")
                        except Exception:
                            request = {}
                        mode = request.get("mode") or "max"
                        self._json({
                            "verified": True,
                            "current_mode": mode,
                            "result": {"ok": True},
                            "fan_summary": {"ok": True},
                        })
                    else:
                        self.send_response(404)
                        self.end_headers()

            ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
            PY
            """
        )
    }

    private func makeMinimalDocx(at url: URL, text: String) throws {
        let root = temporaryDirectory()
        let word = root.appendingPathComponent("word", isDirectory: true)
        try FileManager.default.createDirectory(at: word, withIntermediateDirectories: true)
        let xml = """
        <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t>\(text)</w:t></w:r></w:p>
          </w:body>
        </w:document>
        """
        try xml.write(
            to: word.appendingPathComponent("document.xml"),
            atomically: true,
            encoding: .utf8
        )
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/zip")
        process.currentDirectoryURL = root
        process.arguments = ["-q", "-r", url.path, "word"]
        try process.run()
        process.waitUntilExit()
        if process.terminationStatus != 0 {
            throw NSError(domain: "MTPLXAppCoreTests", code: Int(process.terminationStatus))
        }
    }

    private func makeTextPDF(at url: URL, text: String) throws {
        let data = NSMutableData()
        var mediaBox = CGRect(x: 0, y: 0, width: 612, height: 792)
        guard let consumer = CGDataConsumer(data: data),
            let context = CGContext(consumer: consumer, mediaBox: &mediaBox, nil)
        else {
            throw NSError(domain: "MTPLXAppCoreTests", code: 2)
        }

        context.beginPDFPage(nil)
        let font = CTFontCreateWithName("Helvetica" as CFString, 18, nil)
        let line = CTLineCreateWithAttributedString(
            NSAttributedString(
                string: text,
                attributes: [.font: font]
            )
        )
        context.textPosition = CGPoint(x: 72, y: 720)
        CTLineDraw(line, context)
        context.endPDFPage()
        context.closePDF()
        try data.write(to: url)
    }

    private func startFixtureHealthServer(
        port: Int,
        healthJSON: String
    ) async throws -> Process {
        let script = try makeHTTPFixtureScript(
            port: port,
            healthJSON: healthJSON,
            snapshotJSON: Self.snapshotJSON
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        let client = MTPLXAPIClient(baseURL: URL(string: "http://127.0.0.1:\(port)")!)
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if let health = try? await client.health(), health.ok {
                return process
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        process.terminate()
        throw DaemonSupervisorError.healthTimeout
    }

    /// HTTP listener that answers every request with HTML - a stand-in for
    /// a foreign (non-MTPLX) app squatting on the daemon port.
    private func startGarbageHTTPServer(port: Int) throws -> Process {
        let script = try makeExecutable(
            named: "fake-garbage-http",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *_args):
                    return

                def do_GET(self):
                    body = b"<html>definitely not mtplx</html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            ThreadingHTTPServer(("127.0.0.1", \(port)), Handler).serve_forever()
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        try process.run()
        return process
    }

    /// A listener that accepts connections and never answers: the shape of a
    /// daemon wedged mid-inference (issue #503). With `launchID` it carries
    /// the app's launch marker in its environment, exactly as the supervisor
    /// launches a daemon; without it, it is a stranger's process.
    private func startWedgedListener(port: Int, launchID: String?) throws -> Process {
        let script = try makeExecutable(
            named: "fake-wedged-listener",
            body: """
            #!/bin/sh
            exec python3 -u - <<'PY'
            import socket, time
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", \(port)))
            s.listen(16)
            time.sleep(3600)
            PY
            """
        )
        let process = Process()
        process.executableURL = script
        var environment = ProcessInfo.processInfo.environment
        if let launchID {
            environment["MTPLX_APP_LAUNCH_ID"] = launchID
        } else {
            environment.removeValue(forKey: "MTPLX_APP_LAUNCH_ID")
        }
        process.environment = environment
        try process.run()
        return process
    }

    private func waitForNonFreeClassification(port: Int) async throws -> PortOccupantKind {
        let baseURL = URL(string: "http://127.0.0.1:\(port)")!
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            let kind = await PortPreflight.classify(baseURL: baseURL, apiKey: nil)
            if kind != .free {
                return kind
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        throw DaemonSupervisorError.healthTimeout
    }

    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-app-tests-\(UUID().uuidString)", isDirectory: true)
    }

    private func freeTCPPort() throws -> Int {
        let socketFD = socket(AF_INET, SOCK_STREAM, 0)
        guard socketFD >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        var address = sockaddr_in()
        address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(0).bigEndian
        address.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))

        var bindAddress = address
        let bindResult = withUnsafePointer(to: &bindAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(socketFD, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindResult == 0 else {
            Darwin.close(socketFD)
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }

        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        var boundAddress = sockaddr_in()
        let nameResult = withUnsafeMutablePointer(to: &boundAddress) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(socketFD, $0, &length)
            }
        }
        Darwin.close(socketFD)
        guard nameResult == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        return Int(UInt16(bigEndian: boundAddress.sin_port))
    }

    private func waitForPIDFile(_ url: URL) async throws -> pid_t {
        let deadline = Date().addingTimeInterval(5)
        while Date() < deadline {
            if let raw = try? String(contentsOf: url, encoding: .utf8),
               let pid = pid_t(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
               pid > 1 {
                return pid
            }
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        throw DaemonSupervisorError.healthTimeout
    }

    private func pidIsAlive(_ pid: pid_t) -> Bool {
        if kill(pid, 0) != 0 {
            return errno != ESRCH
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/ps")
        process.arguments = ["-p", String(pid), "-o", "stat="]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = Pipe()
        do {
            try process.run()
            process.waitUntilExit()
        } catch {
            return true
        }
        guard process.terminationStatus == 0 else { return false }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        let state = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return !state.contains("Z")
    }

    private static func sseBlock(event: String, json: String) -> String {
        let data = json
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map { "data: \($0)" }
            .joined(separator: "\n")
        return "event: \(event)\n\(data)"
    }
}

@MainActor
private final class LaunchTargetRecorder {
    var target: LaunchTarget?
}

private extension MTPLXAppCoreTests {
    static let healthJSON = """
    {
      "ok": true,
      "model": "mtplx-test-model",
      "model_path": "/models/test",
      "generation_mode": "mtp",
      "load_mtp": true,
      "mtp_enabled": true,
      "depth": 3,
      "profile": {"name": "sustained"},
      "context_window": 4096,
      "max_response_tokens": 1024,
      "active_requests": 0,
      "reasoning_parser": "qwen3",
      "chip": "Apple M5 Max",
      "machine_model": "Mac16,1",
      "unified_memory_bytes": 137438953472,
      "startup": {
        "launch_id": "fixture-launch",
        "pid": 12345,
        "started_at": 1.0,
        "model_id": "mtplx-test-model",
        "warmup": {"ok": true}
      },
      "thermal": {
        "max_requested": true,
        "max_verified": true,
        "actual_ramp_verified": true,
        "fan_summary": {"ok": true},
        "verified_at": "1.0",
        "verified": {"ok": true}
      }
    }
    """

    static let capabilitiesJSON = """
    {
      "ok": true,
      "name": "MTPLX App Backend",
      "api_version": 1,
      "endpoints": {
        "snapshot": "/v1/mtplx/snapshot",
        "metrics_stream": "/v1/mtplx/metrics/stream"
      },
      "mutable_settings": ["depth", "temperature"],
      "restart_required_settings": ["model", "profile"],
      "snapshot_interval": {
        "default_ms": 200,
        "min_ms": 100,
        "max_ms": 5000,
        "native_default_ms": 500,
        "performance_lock_ms": 1000
      },
      "features": {
        "sse_metrics": true,
        "request_cancel": true,
        "cache_clear": true,
        "ssd_session_cache": true,
        "ssd_cache_archive": true,
        "session_clear": true,
        "prefill_history": true,
        "thermal_polling": true,
        "dashboard_static_bundle": true,
        "startup_ownership": true,
        "strict_max_fan_startup": true,
        "thermal_actual_ramp_verification": true
      }
    }
    """

    static let snapshotJSON = """
    {
      "ts": 1.0,
      "model_id": "mtplx-test-model",
      "profile": {"name": "sustained"},
      "context_window": 4096,
      "active_requests": 0,
      "in_flight": [],
      "latest": {"decode_tok_s": 55.0, "session_id": "s1"},
      "recent": [],
      "rolling": {
        "window_s": 300.0,
        "count": 1,
        "min": 55.0,
        "max": 55.0,
        "mean": 55.0,
        "p50": 55.0,
        "p95": 55.0,
        "history": [{"t": 1.0, "tok_s": 55.0, "session_id": "s1"}],
        "live_history": [],
        "sticky_all_time_max": 55.0
      },
      "lifetime": {
        "started_at_s": 1.0,
        "uptime_s": 2.0,
        "prompt_tokens_total": 10,
        "completion_tokens_total": 20,
        "cached_tokens_total": 5,
        "tokens_total": 30,
        "requests_total": 1,
        "cancelled_total": 0
      },
      "sessions": {"sessions": [], "count": 0, "session_bank": {"prefixes": []}},
      "session_bank": {"prefixes": []},
      "mem": {"ok": true},
      "thermal": null,
      "thermal_when_s": 0.0,
      "settings": {"depth": 3, "temperature": 0.6, "top_p": 0.95, "top_k": 20},
      "machine": {"chip": "Apple M5 Max", "machine_model": "Mac16,1", "unified_memory_bytes": 137438953472},
      "uptime_s": 2.0
    }
    """
}

private extension JSONValue {
    var objectValue: [String: JSONValue]? {
        if case .object(let value) = self { value } else { nil }
    }

    var arrayValue: [JSONValue]? {
        if case .array(let value) = self { value } else { nil }
    }
}

private extension Dictionary where Key == String, Value == JSONValue {
    func recursivelyContainsKey(_ wanted: String) -> Bool {
        for (key, value) in self {
            if key == wanted {
                return true
            }
            switch value {
            case .object(let object):
                if object.recursivelyContainsKey(wanted) {
                    return true
                }
            case .array(let array):
                if array.contains(where: { $0.recursivelyContainsKey(wanted) }) {
                    return true
                }
            default:
                continue
            }
        }
        return false
    }
}

private extension JSONValue {
    func recursivelyContainsKey(_ wanted: String) -> Bool {
        switch self {
        case .object(let object):
            return object.recursivelyContainsKey(wanted)
        case .array(let array):
            return array.contains(where: { $0.recursivelyContainsKey(wanted) })
        default:
            return false
        }
    }
}

private extension Array where Element == String {
    func containsInOrder(_ needle: [String]) -> Bool {
        guard !needle.isEmpty, needle.count <= count else { return false }
        return indices.contains { start in
            let end = start + needle.count
            guard end <= count else { return false }
            return Array(self[start..<end]) == needle
        }
    }
}

final class CompletionFingerprintTests: XCTestCase {
    private func values(_ json: String) throws -> [String: JSONValue] {
        try JSONDecoder().decode([String: JSONValue].self, from: Data(json.utf8))
    }

    func testWarmupAndIdleRowsProduceNoEvidence() throws {
        // The idle warm ladder must not light the acceptance panel or
        // displace a real request (2026-08-28 founder report).
        XCTAssertNil(MTPLXBackendStore.completionFingerprint(
            of: try values(#"{"warmup": true, "completion_tokens": 8, "decode_tok_s": 95.4}"#)))
        XCTAssertNil(MTPLXBackendStore.completionFingerprint(
            of: try values(#"{"completion_tokens": 0}"#)))
    }

    func testRequestIDWinsAndCompositeIsStable() throws {
        XCTAssertEqual(MTPLXBackendStore.completionFingerprint(
            of: try values(#"{"request_id": "chatcmpl-1", "completion_tokens": 128}"#)),
            "chatcmpl-1")
        let a = try MTPLXBackendStore.completionFingerprint(
            of: values(#"{"completion_tokens": 27530, "prompt_tokens": 59, "ttft_s": 0.561, "decode_tok_s": 51.4}"#))
        let b = try MTPLXBackendStore.completionFingerprint(
            of: values(#"{"completion_tokens": 27530, "prompt_tokens": 59, "ttft_s": 0.561, "decode_tok_s": 51.4}"#))
        let c = try MTPLXBackendStore.completionFingerprint(
            of: values(#"{"completion_tokens": 3963, "prompt_tokens": 59, "ttft_s": 0.146, "decode_tok_s": 87.6}"#))
        XCTAssertNotNil(a)
        XCTAssertEqual(a, b)
        XCTAssertNotEqual(a, c)
    }

    func testMemoryGuardShedRecencyKeysOffActualEvictions() {
        // The banner's "shedding caches" claim requires a recent event that
        // actually shed - a warning-level tick with an empty ring (or with
        // zero-eviction ceiling checks) is "memory running high", not
        // shedding (2026-08-28: the shedding copy showed on every
        // prefill-boundary tick while the guard ring stayed empty).
        let now = 1_000_000.0
        XCTAssertFalse(MTPLXBackendStore.guardShedRecently(nil, now: now))
        XCTAssertFalse(MTPLXBackendStore.guardShedRecently([], now: now))
        // Evicting event inside the window counts.
        let shed = MemoryGuardEvent(
            ts: now - 30, action: "dynamic_ceiling", bankEntriesEvicted: 2
        )
        XCTAssertTrue(MTPLXBackendStore.guardShedRecently([shed], now: now))
        // Same event outside the window does not.
        let stale = MemoryGuardEvent(
            ts: now - 500, action: "pressure_trim", bankEntriesEvicted: 3
        )
        XCTAssertFalse(MTPLXBackendStore.guardShedRecently([stale], now: now))
        // Zero-eviction trims are not sheds; allocation-failure sheds are
        // (they clear the allocator cache even at zero evictions).
        let noop = MemoryGuardEvent(
            ts: now - 10, action: "pressure_trim", bankEntriesEvicted: 0
        )
        XCTAssertFalse(MTPLXBackendStore.guardShedRecently([noop], now: now))
        let allocShed = MemoryGuardEvent(
            ts: now - 10, action: "allocation_failure_shed", bankEntriesEvicted: 0
        )
        XCTAssertTrue(MTPLXBackendStore.guardShedRecently([allocShed], now: now))
    }

    func testSnapshotPressureAttributionKeys() {
        // 2.10 daemons stamp which signal produced the pressure level so the
        // banner can distinguish an external allocation storm ("macos") from
        // the engine's own footprint ("allocator"). Older daemons omit both
        // (the properties are Optional), so only the wire names can drift -
        // pin them.
        XCTAssertEqual(
            DashboardSnapshot.CodingKeys.memoryPressureSource.rawValue,
            "memory_pressure_source"
        )
        XCTAssertEqual(
            DashboardSnapshot.CodingKeys.allocatorFraction.rawValue,
            "allocator_fraction"
        )
    }
}

final class Lane7AppCLIParityTests: XCTestCase {
    private func temporaryDirectory(prefix: String = "mtplx-lane7") throws -> URL {
        let base = FileManager.default.temporaryDirectory
        let url = base.appendingPathComponent("\(prefix)-\(String(UUID().uuidString.prefix(8)))", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeBuilder(in directory: URL) throws -> (MTPLXCommandBuilder, URL) {
        let fake = directory.appendingPathComponent("mtplx")
        try "#!/bin/sh\nexit 0\n".write(to: fake, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fake.path)
        let builder = MTPLXCommandBuilder(environment: [
            "PATH": directory.path,
            "HOME": directory.path,
            "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": String(UInt64(128) * 1024 * 1024 * 1024),
        ])
        return (builder, fake)
    }

    private final class MockThermalSocketServer: @unchecked Sendable {
        enum Mode: Sendable {
            case framedJSON(@Sendable ([String: Any]) -> [String: Any]?)
            case rawBytes(Data)
        }

        private let listenFD: Int32
        private let stopLock = NSLock()
        private var stopped = false
        private let finished = DispatchSemaphore(value: 0)

        init(listenFD: Int32, mode: Mode) {
            self.listenFD = listenFD
            let thread = Thread { [weak self] in
                self?.serve(mode: mode)
            }
            thread.start()
        }

        private var isStopped: Bool {
            stopLock.lock()
            defer { stopLock.unlock() }
            return stopped
        }

        func stop() {
            stopLock.lock()
            let alreadyStopped = stopped
            stopped = true
            stopLock.unlock()
            guard !alreadyStopped else { return }
            _ = Darwin.shutdown(listenFD, SHUT_RDWR)
            Darwin.close(listenFD)
            _ = finished.wait(timeout: .now() + 2.0)
        }

        deinit {
            stop()
        }

        private func serve(mode: Mode) {
            defer { finished.signal() }
            while !isStopped {
                var pfd = pollfd(fd: listenFD, events: Int16(POLLIN), revents: 0)
                let polled = Darwin.poll(&pfd, 1, 50)
                if polled <= 0 {
                    continue
                }
                if (pfd.revents & Int16(POLLERR | POLLNVAL | POLLHUP)) != 0 && (pfd.revents & Int16(POLLIN)) == 0 {
                    break
                }
                let clientFD = Darwin.accept(listenFD, nil, nil)
                guard clientFD >= 0 else {
                    if isStopped { break }
                    continue
                }
                handleClient(clientFD, mode: mode)
                Darwin.close(clientFD)
            }
        }

        private func handleClient(_ clientFD: Int32, mode: Mode) {
            var noSigPipe: Int32 = 1
            _ = Darwin.setsockopt(
                clientFD,
                SOL_SOCKET,
                SO_NOSIGPIPE,
                &noSigPipe,
                socklen_t(MemoryLayout<Int32>.size)
            )
            switch mode {
            case .rawBytes(let bytes):
                _ = Self.readExact(4, from: clientFD)
                Self.writeAll(bytes, to: clientFD)
            case .framedJSON(let handler):
                guard let header = Self.readExact(4, from: clientFD) else { return }
                let b0 = UInt32(header[0]) << 24
                let b1 = UInt32(header[1]) << 16
                let b2 = UInt32(header[2]) << 8
                let b3 = UInt32(header[3])
                let length: UInt32 = b0 | b1 | b2 | b3
                guard length > 0, length <= 4096,
                      let body = Self.readExact(Int(length), from: clientFD),
                      let request = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
                      let responseObj = handler(request),
                      let responseBody = try? JSONSerialization.data(withJSONObject: responseObj)
                else {
                    return
                }
                var frame = Data(capacity: 4 + responseBody.count)
                var lenBE = UInt32(responseBody.count).bigEndian
                withUnsafeBytes(of: &lenBE) { frame.append(contentsOf: $0) }
                frame.append(responseBody)
                Self.writeAll(frame, to: clientFD)
            }
        }

        private static func readExact(_ count: Int, from fd: Int32) -> Data? {
            var buffer = Data(count: count)
            var offset = 0
            let ok = buffer.withUnsafeMutableBytes { rawBuffer -> Bool in
                guard let base = rawBuffer.baseAddress else { return false }
                while offset < count {
                    var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                    guard Darwin.poll(&pfd, 1, 500) > 0 else { return false }
                    let n = Darwin.recv(fd, base.advanced(by: offset), count - offset, 0)
                    if n <= 0 { return false }
                    offset += n
                }
                return true
            }
            return ok ? buffer : nil
        }

        private static func writeAll(_ data: Data, to fd: Int32) {
            var offset = 0
            data.withUnsafeBytes { rawBuffer in
                guard let base = rawBuffer.baseAddress else { return }
                while offset < data.count {
                    let n = Darwin.send(fd, base.advanced(by: offset), data.count - offset, 0)
                    if n <= 0 { break }
                    offset += n
                }
            }
        }
    }

    private func bindUnixSocket(at path: String, listen: Bool = false) throws -> Int32 {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .ENOTSUP)
        }
        var addr = sockaddr_un()
        addr.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(path.utf8CString)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard pathBytes.count <= maxLen else {
            Darwin.close(fd)
            throw POSIXError(.ENAMETOOLONG)
        }
        withUnsafeMutableBytes(of: &addr.sun_path) { rawBuffer in
            pathBytes.withUnsafeBytes { src in
                rawBuffer.copyMemory(from: src)
            }
        }
        let result = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
            }
        }
        guard result == 0 else {
            let err = POSIXErrorCode(rawValue: errno) ?? .EIO
            Darwin.close(fd)
            throw POSIXError(err)
        }
        if listen {
            guard Darwin.listen(fd, 4) == 0 else {
                let err = POSIXErrorCode(rawValue: errno) ?? .EIO
                Darwin.close(fd)
                throw POSIXError(err)
            }
        }
        return fd
    }

    func testLagunaAndThirdPartyMlxLmArClearQwenCodingPinsOnAgentTargets() throws {
        let dir = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (builder, fake) = try makeBuilder(in: dir)

        let forbiddenFlags = [
            "--tool-prompt-mode",
            "--chat-template-profile",
            "--temperature",
            "--top-p",
            "--top-k",
            "--draft-temperature",
            "--draft-top-p",
            "--draft-top-k",
        ]
        let lagunaRefs = [
            "mlx-community/Laguna-S-2.1-oQ4e",
            "laguna-s21-oq4e",
            "mtplx-laguna-s-2-1-4bit",
        ]
        let genericRefs = [
            "mlx-community/Llama-3.3-70B-Instruct-4bit",
            "LiquidAI/LFM2-2.6B",
            "Qwen/Qwen3-8B",
            "zai-org/GLM-4.7-FP8",
            "deepseek-ai/DeepSeek-V3",
            "/Volumes/Models/Custom-AR",
        ]

        for model in lagunaRefs + genericRefs {
            for target in [LaunchTarget.openCode, .pi, .hermes] {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: model,
                        profile: "auto",
                        adaptiveDepth: lagunaRefs.contains(model) ? true : nil
                    ),
                    target: target,
                    launchID: "lane7-ar-\(target.rawValue)"
                )
                for flag in forbiddenFlags {
                    XCTAssertFalse(
                        command.arguments.contains(flag),
                        "\(model) on \(target.rawValue) must not emit \(flag): \(command.arguments)"
                    )
                }
                XCTAssertNil(
                    command.environment["MTPLX_TOOL_PROMPT_MODE"],
                    "\(model) on \(target.rawValue) must not inherit MTPLX_TOOL_PROMPT_MODE"
                )
                XCTAssertNil(
                    command.environment["MTPLX_CHAT_TEMPLATE_PROFILE"],
                    "\(model) on \(target.rawValue) must not inherit MTPLX_CHAT_TEMPLATE_PROFILE"
                )
                if lagunaRefs.contains(model) {
                    XCTAssertTrue(command.arguments.contains("--no-mtp"), "\(model) must emit --no-mtp")
                    XCTAssertFalse(command.arguments.contains("--depth"), "\(model) must omit --depth")
                    XCTAssertFalse(
                        command.arguments.contains("--adaptive-policy"),
                        "\(model) must omit --adaptive-policy even when adaptiveDepth is true"
                    )
                }
            }
        }

        XCTAssertEqual(MTPLXModelOption.modelFamily(for: "mlx-community/Laguna-S-2.1-oQ4e"), "laguna")
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(forFamily: "laguna"), 1_048_576)
        XCTAssertEqual(MTPLXModelOption.maxContextWindow(for: "mlx-community/Laguna-S-2.1-oQ4e"), 1_048_576)
    }

    func testCustomLocalFoldersDetectRealFamilyAndKeepFamilyContract() throws {
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let (builder, fake) = try makeBuilder(in: root)

        let qwenDir = root.appendingPathComponent("custom-local-a", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenDir, withIntermediateDirectories: true)
        try #"{"model_type": "qwen3_5"}"#.write(
            to: qwenDir.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: qwenDir.path), "qwen3_5")
        let qwenCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: qwenDir.path, profile: "auto"),
            target: .openCode
        )
        XCTAssertTrue(qwenCmd.arguments.containsInOrder(["--tool-prompt-mode", "hybrid"]))
        XCTAssertTrue(qwenCmd.arguments.containsInOrder(["--chat-template-profile", "local_qwen36"]))
        XCTAssertTrue(qwenCmd.arguments.containsInOrder(["--temperature", "0.6"]))

        let flashDir = root.appendingPathComponent("custom-local-b", isDirectory: true)
        try FileManager.default.createDirectory(at: flashDir, withIntermediateDirectories: true)
        try #"{"model_family": "qwen4_exp"}"#.write(
            to: flashDir.appendingPathComponent("mtplx_runtime.json"),
            atomically: true,
            encoding: .utf8
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: flashDir.path), "qwen4_exp")
        let flashCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: flashDir.path, profile: "auto"),
            target: .openCode
        )
        XCTAssertTrue(flashCmd.arguments.containsInOrder(["--reasoning-parser", "qwen3"]))
        XCTAssertTrue(flashCmd.arguments.containsInOrder(["--reasoning-effort", "xhigh"]))
        XCTAssertFalse(flashCmd.arguments.contains("--temperature"))

        let inklingDir = root.appendingPathComponent("custom-local-c", isDirectory: true)
        try FileManager.default.createDirectory(at: inklingDir, withIntermediateDirectories: true)
        try #"{"model_family": "inkling2"}"#.write(
            to: inklingDir.appendingPathComponent("mtplx_runtime.json"),
            atomically: true,
            encoding: .utf8
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: inklingDir.path), "inkling2")
        let inklingCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: inklingDir.path, profile: "auto"),
            target: .openCode
        )
        XCTAssertFalse(inklingCmd.arguments.contains("--tool-prompt-mode"))
        XCTAssertFalse(inklingCmd.arguments.contains("--chat-template-profile"))
        XCTAssertFalse(inklingCmd.arguments.contains("--temperature"))

        let lagunaDir = root.appendingPathComponent("custom-local-d", isDirectory: true)
        try FileManager.default.createDirectory(at: lagunaDir, withIntermediateDirectories: true)
        try #"{"model_type": "laguna"}"#.write(
            to: lagunaDir.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        XCTAssertEqual(MTPLXModelOption.modelFamily(for: lagunaDir.path), "laguna")
        XCTAssertTrue(MTPLXModelOption.isAROnlyReference(lagunaDir.path))
        let lagunaCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: lagunaDir.path,
                profile: "auto",
                adaptiveDepth: true
            ),
            target: .openCode
        )
        XCTAssertTrue(lagunaCmd.arguments.contains("--no-mtp"))
        XCTAssertFalse(lagunaCmd.arguments.contains("--depth"))
        XCTAssertFalse(lagunaCmd.arguments.contains("--tool-prompt-mode"))
        XCTAssertFalse(lagunaCmd.arguments.contains("--chat-template-profile"))
        XCTAssertFalse(lagunaCmd.arguments.contains("--temperature"))
        XCTAssertFalse(lagunaCmd.arguments.contains("--adaptive-policy"))
        XCTAssertNil(lagunaCmd.environment["MTPLX_TOOL_PROMPT_MODE"])
        XCTAssertNil(lagunaCmd.environment["MTPLX_CHAT_TEMPLATE_PROFILE"])

        // Generic Qwen2/Qwen3 and Gemma/Gemma2/Gemma3 local folders must resolve
        // to "unknown" (engine-owned mlx_lm_ar), never qwen3_6 or gemma4.
        let genericLocalConfigs: [(String, String)] = [
            ("Qwen3-8B", #"{"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}"#),
            ("Qwen2.5-7B", #"{"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"]}"#),
            ("Gemma-2-9B", #"{"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"]}"#),
            ("Gemma-3-27B", #"{"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]}"#),
        ]
        for (folderName, configJSON) in genericLocalConfigs {
            let folder = root.appendingPathComponent(folderName, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try configJSON.write(
                to: folder.appendingPathComponent("config.json"),
                atomically: true,
                encoding: .utf8
            )
            XCTAssertEqual(
                MTPLXModelOption.modelFamily(for: folder.path),
                "unknown",
                "\(folderName) must not be misclassified as qwen3_6 or gemma4"
            )
            let cmd = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: fake.path, model: folder.path, profile: "auto"),
                target: .openCode
            )
            XCTAssertFalse(cmd.arguments.contains("--tool-prompt-mode"), folderName)
            XCTAssertFalse(cmd.arguments.contains("--chat-template-profile"), folderName)
            XCTAssertFalse(cmd.arguments.contains("--temperature"), folderName)
            XCTAssertFalse(cmd.arguments.contains("--reasoning-parser"), folderName)
            XCTAssertNil(cmd.environment["MTPLX_TOOL_PROMPT_MODE"], folderName)
            XCTAssertNil(cmd.environment["MTPLX_CHAT_TEMPLATE_PROFILE"], folderName)
        }
    }

    func testLocalV2ManifestsUsePreflightWithoutCatalogIdentity() throws {
        let dir = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (builder, fake) = try makeBuilder(in: dir)
        let qwen = #"{"arch_id":"qwen3-next-mtp","artifact_role":"forge-local","base_trunk":"Qwen/Qwen3.5-4B","public_model_id":"Qwen3.5-4B-MTPLX-Optimized-Speed-V2-6bit"}"#
        let inkling = #"{"source":"thinkingmachines/Inkling-2-Mini","recipe":"bare-speed-v2","mtplx_inkling_calibration":{"version":1},"mtplx_inkling_rotation":{"type":"signed-sylvester"}}"#
        let cases = [
            ("mtplx_runtime.json", qwen, true),
            ("mtplx-pack.json", inkling, true),
            ("mtplx-pack.json", inkling.replacingOccurrences(of: "bare-speed-v2", with: "speed-v2"), true),
            ("mtplx-pack.json", inkling.replacingOccurrences(of: "bare-speed-v2", with: "custom"), false),
            ("mtplx_runtime.json", qwen.replacingOccurrences(of: "V2-6bit", with: "Custom"), false),
        ]
        for (index, (file, manifest, strict)) in cases.enumerated() {
            let folder = dir.appendingPathComponent("local-\(index)", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try manifest.write(to: folder.appendingPathComponent(file), atomically: true, encoding: .utf8)
            XCTAssertFalse(MTPLXModelOption.representsOfficialCatalogPack(folder.path), "case \(index)")
            let config = MTPLXAppConfiguration(executablePath: fake.path, model: folder.path, profile: "auto")
            let command = try builder.buildServeCommand(configuration: config, target: .chat)
            XCTAssertEqual(command.arguments.contains("--unsafe-force-unverified"), !strict, "case \(index)")
        }
    }

    func testUnsafeForceUnverifiedOnlyEmittedForUnregisteredModels() throws {
        let dir = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let (builder, fake) = try makeBuilder(in: dir)

        let officialModels = [
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "qwen38-27b-optimized-speed",
            "mlx-community/Laguna-S-2.1-oQ4e",
            "inkling2-mini-bare-speed",
            "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            "mtplx-gemma4-31b-assistant-mtp",
            "mtplx-laguna-s-2-1-4bit",
            "mtplx-qwen35-4b-speed",
        ]
        XCTAssertEqual(MTPLXModelOption.option(matching: "mtplx-gemma4-31b-assistant-mtp")?.id, "gemma4-optimized-speed")
        XCTAssertEqual(MTPLXModelOption.option(matching: "mtplx-laguna-s-2-1-4bit")?.id, "laguna-s21-oq4e")
        XCTAssertEqual(MTPLXModelOption.option(matching: "mtplx-qwen35-4b-speed")?.id, "qwen35-4b-optimized-speed")

        for model in officialModels {
            for target in [LaunchTarget.chat, .openCode, .hermes, .pi] {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(
                        executablePath: fake.path,
                        model: model,
                        profile: "auto"
                    ),
                    target: target
                )
                XCTAssertFalse(
                    command.arguments.contains("--unsafe-force-unverified"),
                    "official catalog pack \(model) on \(target.rawValue) must not bypass preflight"
                )
            }
        }

        // Corrupted official Inkling pack (mismatched mtplx-pack.json -> packIdentityProblem != nil)
        // must fail closed through real preflight, never receiving --unsafe-force-unverified.
        let corruptedInkling = dir.appendingPathComponent(
            "Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: corruptedInkling, withIntermediateDirectories: true)
        try #"{"display_name":"Inkling 2 Mini Research Q8 Experts","recipe":"research-all-q8","source":"thinkingmachines/Inkling-2-Mini"}"#
            .write(to: corruptedInkling.appendingPathComponent("mtplx-pack.json"), atomically: true, encoding: .utf8)
        XCTAssertNil(MTPLXModelOption.option(matching: corruptedInkling.path))
        let corruptedInklingCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: corruptedInkling.path, profile: "auto"),
            target: .chat
        )
        XCTAssertFalse(
            corruptedInklingCmd.arguments.contains("--unsafe-force-unverified"),
            "corrupted official Inkling pack must never receive --unsafe-force-unverified"
        )

        // Renamed directory carrying an official pack's .mtplx-source.json must also stay on preflight.
        let renamedLaguna = dir.appendingPathComponent("renamed-official-pack", isDirectory: true)
        try FileManager.default.createDirectory(at: renamedLaguna, withIntermediateDirectories: true)
        try #"{"repo_id":"mlx-community/Laguna-S-2.1-oQ4e"}"#
            .write(to: renamedLaguna.appendingPathComponent(".mtplx-source.json"), atomically: true, encoding: .utf8)
        let renamedLagunaCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: renamedLaguna.path, profile: "auto"),
            target: .chat
        )
        XCTAssertFalse(
            renamedLagunaCmd.arguments.contains("--unsafe-force-unverified"),
            "renamed official pack directory must never receive --unsafe-force-unverified"
        )

        // Direct HF Hub cache snapshot path under an official repo whose basename
        // is `<rev>` and whose manifest is corrupted (`research-all-q8`) MUST
        // inspect the enclosing `models--<owner>--<repo>` parent directory so it
        // recognizes the official catalog pack and NEVER emits --unsafe-force-unverified.
        let hfCorruptedInkling = dir
            .appendingPathComponent("hub/models--Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality/snapshots/newbadstamp", isDirectory: true)
        try FileManager.default.createDirectory(at: hfCorruptedInkling, withIntermediateDirectories: true)
        try #"{"display_name":"Inkling 2 Mini Research Q8 Experts","recipe":"research-all-q8","source":"thinkingmachines/Inkling-2-Mini"}"#
            .write(to: hfCorruptedInkling.appendingPathComponent("mtplx-pack.json"), atomically: true, encoding: .utf8)
        XCTAssertTrue(
            MTPLXModelOption.representsOfficialCatalogPack(hfCorruptedInkling.path),
            "HF cache snapshot under models--Youssofal--... must be recognized as an official catalog pack"
        )
        XCTAssertNil(
            MTPLXModelOption.option(matching: hfCorruptedInkling.path),
            "corrupted Inkling HF snapshot must still fail packIdentityProblem on option(matching:)"
        )
        let hfCorruptedInklingCmd = try builder.buildServeCommand(
            configuration: MTPLXAppConfiguration(executablePath: fake.path, model: hfCorruptedInkling.path, profile: "auto"),
            target: .chat
        )
        XCTAssertFalse(
            hfCorruptedInklingCmd.arguments.contains("--unsafe-force-unverified"),
            "corrupted official HF cache snapshot must never receive --unsafe-force-unverified"
        )

        // Third-party remote HF repos sharing an official repo basename MUST NOT
        // match the official catalog (owner/repo must match in full).
        let thirdPartyLookalikes = [
            "alice/Inkling-2-Mini-MTPLX-Optimized-Quality",
            "https://huggingface.co/alice/Inkling-2-Mini-MTPLX-Optimized-Quality",
            "alice/Qwen3.8-27B-MTPLX-Optimized-Speed",
        ]
        for ref in thirdPartyLookalikes {
            XCTAssertNil(
                MTPLXModelOption.option(matching: ref),
                "third-party remote repo \(ref) must not match an official catalog entry by basename"
            )
            XCTAssertFalse(
                MTPLXModelOption.representsOfficialCatalogPack(ref),
                "third-party remote repo \(ref) must not be treated as an official catalog pack"
            )
            let cmd = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: fake.path, model: ref, profile: "auto"),
                target: .chat
            )
            XCTAssertTrue(
                cmd.arguments.contains("--unsafe-force-unverified"),
                "third-party remote repo \(ref) should keep --unsafe-force-unverified"
            )
        }

        // Custom local folders sharing only a bare official basename (without
        // official metadata, enclosing `models--Youssofal--...`, or owner-qualified
        // `Youssofal--...` folder naming) MUST NOT suppress `--unsafe-force-unverified`.
        let customBasenameFolders = [
            "Qwen3.8-27B-MTPLX-Optimized-Speed",
            "Inkling-2-Mini-MTPLX-Optimized-Quality",
            "Laguna-S-2.1-oQ4e",
            "alice--Qwen3.8-27B-MTPLX-Optimized-Speed",
        ]
        for folderName in customBasenameFolders {
            let folder = dir.appendingPathComponent("custom-finetunes/\(folderName)", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try "{}".write(to: folder.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: folder.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([1]).write(to: folder.appendingPathComponent("model.safetensors"))
            XCTAssertFalse(
                MTPLXModelOption.representsOfficialCatalogPack(folder.path),
                "custom local folder \(folderName) without official metadata must not be treated as an official catalog pack"
            )
            let cmd = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(executablePath: fake.path, model: folder.path, profile: "auto"),
                target: .chat
            )
            XCTAssertTrue(
                cmd.arguments.contains("--unsafe-force-unverified"),
                "custom local folder \(folderName) should keep --unsafe-force-unverified"
            )
        }

        let customModels = [
            "mlx-community/Llama-3.3-70B-Instruct-4bit",
            "/models/qwen",
            "/Volumes/Models/Custom-AR",
        ]
        for model in customModels {
            let command = try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(
                    executablePath: fake.path,
                    model: model,
                    profile: "auto"
                ),
                target: .chat
            )
            XCTAssertTrue(
                command.arguments.contains("--unsafe-force-unverified"),
                "unregistered/custom model \(model) should keep --unsafe-force-unverified"
            )
        }
    }

    func testFanControlInstallerDetectsThermalForgeDaemonSockets() throws {
        XCTAssertEqual(
            FanControlInstaller.defaultDaemonSocketPaths,
            ["/var/run/thermalforge.sock", "/tmp/thermalforge.sock"]
        )

        let root = try temporaryDirectory(prefix: "tf")
        defer { try? FileManager.default.removeItem(at: root) }
        let socketRoot: URL
        if root.appendingPathComponent("v2.sock").path.utf8.count < 100 {
            socketRoot = root
        } else {
            let short = URL(fileURLWithPath: "/tmp/mtplx-tf-\(String(UUID().uuidString.prefix(8)))", isDirectory: true)
            try FileManager.default.createDirectory(at: short, withIntermediateDirectories: true)
            socketRoot = short
        }
        defer {
            if socketRoot != root {
                try? FileManager.default.removeItem(at: socketRoot)
            }
        }

        let env: [String: String] = [
            "HOME": root.path,
            "PATH": "",
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ]
        let v2Socket = socketRoot.appendingPathComponent("v2.sock").path
        let v1Socket = socketRoot.appendingPathComponent("v1.sock").path
        let regularFile = socketRoot.appendingPathComponent("fake.sock").path
        let symlinkSocket = socketRoot.appendingPathComponent("link.sock").path

        let noSockets = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false
        )
        XCTAssertFalse(noSockets.helperPresent())

        let probe = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [v2Socket],
            legacyDaemonSocketPaths: [v1Socket],
            requireRootOwnedSocket: false
        )
        XCTAssertFalse(probe.helperPresent())
        XCTAssertNil(probe.detectedDaemonSocket())

        // Regular file at socket path must be rejected.
        try "not a socket".write(toFile: regularFile, atomically: true, encoding: .utf8)
        let regularProbe = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [regularFile],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false
        )
        XCTAssertFalse(regularProbe.helperPresent(), "regular file must not be accepted as a daemon socket")

        // Bound-only (non-listening) socket must be rejected.
        let boundOnlyFD = try bindUnixSocket(at: v2Socket, listen: false)
        XCTAssertFalse(probe.helperPresent(), "bound-only non-listening socket must be rejected")
        Darwin.close(boundOnlyFD)
        // Stale unconnected socket file left on disk must also be rejected.
        XCTAssertFalse(probe.helperPresent(), "stale unconnected socket must be rejected")
        try? FileManager.default.removeItem(atPath: v2Socket)

        // Live listening v0.2 socket with framed_v1 responder: rejected under
        // production root-owner check when unprivileged, accepted when ownership
        // check is relaxed for tests.
        let v2FD = try bindUnixSocket(at: v2Socket, listen: true)
        var v2Server: MockThermalSocketServer? = MockThermalSocketServer(
            listenFD: v2FD,
            mode: .framedJSON { req in
                guard (req["v"] as? Int) == 1,
                      (req["oneshot"] as? Bool) == false,
                      (req["verb"] as? String) == "version"
                else {
                    return ["ok": false, "error": "unexpected request"]
                }
                return ["ok": true, "version": "0.2.0"]
            }
        )
        defer {
            v2Server?.stop()
        }
        if geteuid() != 0 {
            let prodRootCheck = FanControlInstaller(
                processEnvironment: env,
                daemonSocketPaths: [v2Socket],
                legacyDaemonSocketPaths: []
            )
            XCTAssertFalse(
                prodRootCheck.helperPresent(),
                "production ownership check must reject non-root daemon sockets"
            )
        }

        // Symlink pointing to a live listening socket must still be rejected by lstat.
        try FileManager.default.createSymbolicLink(atPath: symlinkSocket, withDestinationPath: v2Socket)
        let symlinkProbe = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [symlinkSocket],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false
        )
        XCTAssertFalse(symlinkProbe.helperPresent(), "symlink to socket must be rejected by lstat")

        XCTAssertEqual(probe.detectedDaemonSocket(), .v2(path: v2Socket))
        XCTAssertTrue(probe.helperPresent(), "live v0.2+ daemon socket should count as helperPresent")
        XCTAssertTrue(probe.helperPresent(requireMaxHold: true), "live v0.2+ socket supports max hold")

        v2Server?.stop()
        v2Server = nil
        // Stale v2 socket file left on disk must immediately report false.
        XCTAssertFalse(probe.helperPresent(), "closed v2 socket left on disk must not count as live")
        try? FileManager.default.removeItem(atPath: v2Socket)

        // Live listening legacy v0.1 socket: detected as .legacyV1, does NOT satisfy requireMaxHold.
        let v1FD = try bindUnixSocket(at: v1Socket, listen: true)
        defer { Darwin.close(v1FD) }
        XCTAssertEqual(probe.detectedDaemonSocket(), .legacyV1(path: v1Socket))
        XCTAssertTrue(probe.helperPresent(), "live legacy v0.1 daemon socket should count for general helperPresent")
        XCTAssertFalse(
            probe.helperPresent(requireMaxHold: true),
            "legacy v0.1 socket does not support plain max holds"
        )
    }

    func testFanControlInstallerEnsureReadyAcceptsSocketOnlyV2WithoutReinstall() throws {
        let root = try temporaryDirectory(prefix: "tf-setup")
        defer { try? FileManager.default.removeItem(at: root) }
        let socketRoot: URL
        if root.appendingPathComponent("v2.sock").path.utf8.count < 100 {
            socketRoot = root
        } else {
            let short = URL(fileURLWithPath: "/tmp/mtplx-tfs-\(String(UUID().uuidString.prefix(8)))", isDirectory: true)
            try FileManager.default.createDirectory(at: short, withIntermediateDirectories: true)
            socketRoot = short
        }
        defer {
            if socketRoot != root {
                try? FileManager.default.removeItem(at: socketRoot)
            }
        }

        let logFile = root.appendingPathComponent("invocations.log")
        let fakeCLI = root.appendingPathComponent("mtplx")
        try """
        #!/bin/sh
        echo "$@" >> "\(logFile.path)"
        if [ "$2" = "--status" ]; then
          echo '{"ok":true,"detection":{"available":false}}'
          exit 0
        fi
        echo '{"ok":false,"message":"redundant install attempted"}'
        exit 1
        """.write(to: fakeCLI, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeCLI.path)

        let env: [String: String] = [
            "HOME": root.path,
            "PATH": "",
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ]
        let v2Socket = socketRoot.appendingPathComponent("v2.sock").path
        let v1Socket = socketRoot.appendingPathComponent("v1.sock").path

        // 1. Live v0.2 framed socket with NO CLI binary on PATH: setup succeeds
        //    without failing or kicking off a redundant `max --install`.
        let v2FD = try bindUnixSocket(at: v2Socket, listen: true)
        let v2Server = MockThermalSocketServer(
            listenFD: v2FD,
            mode: .framedJSON { req in
                guard (req["v"] as? Int) == 1,
                      (req["verb"] as? String) == "version"
                else {
                    return ["ok": false]
                }
                return ["ok": true, "version": "0.2.1"]
            }
        )
        defer { v2Server.stop() }

        let v2Installer = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [v2Socket],
            legacyDaemonSocketPaths: [v1Socket],
            requireRootOwnedSocket: false
        )
        XCTAssertTrue(v2Installer.helperPresent(requireMaxHold: true))
        var v2Statuses: [String] = []
        let v2Result = v2Installer.ensureReady(
            executable: fakeCLI,
            subprocess: SubprocessInterruptBox(),
            status: { v2Statuses.append($0) }
        )
        XCTAssertTrue(v2Result.ok, "live socket-only v0.2 daemon must pass setup: \(v2Result.message)")
        XCTAssertEqual(v2Result.exitCode, 0)
        XCTAssertEqual(v2Statuses, ["Checking fan control", "Fan control ready"])
        let loggedAfterV2 = (try? String(contentsOf: logFile, encoding: .utf8)) ?? ""
        XCTAssertFalse(
            loggedAfterV2.contains("--install"),
            "socket-only v0.2 setup must not trigger a redundant max --install: \(loggedAfterV2)"
        )

        // 2. Legacy v0.1 socket ONLY (no v0.2 socket, no CLI binary): does NOT
        //    satisfy max-hold readiness, so setup falls through to status/install.
        let v1FD = try bindUnixSocket(at: v1Socket, listen: true)
        defer { Darwin.close(v1FD) }

        let v1OnlyInstaller = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [],
            legacyDaemonSocketPaths: [v1Socket],
            requireRootOwnedSocket: false
        )
        XCTAssertFalse(v1OnlyInstaller.helperPresent(requireMaxHold: true))
        var v1Statuses: [String] = []
        let v1Result = v1OnlyInstaller.ensureReady(
            executable: fakeCLI,
            subprocess: SubprocessInterruptBox(),
            status: { v1Statuses.append($0) }
        )
        XCTAssertFalse(v1Result.ok, "legacy v0.1 socket without CLI binary must not masquerade as max-hold ready")
        XCTAssertTrue(v1Statuses.contains("Installing fan control"))
        let loggedAfterV1 = (try? String(contentsOf: logFile, encoding: .utf8)) ?? ""
        XCTAssertTrue(loggedAfterV1.contains("max --install --json"))
    }

    func testFanControlInstallerRejectsSilentListenOnlyV2SocketAndSupportsStatusFallback() throws {
        let root = try temporaryDirectory(prefix: "tf-silent")
        defer { try? FileManager.default.removeItem(at: root) }
        let socketRoot: URL
        if root.appendingPathComponent("silent.sock").path.utf8.count < 100 {
            socketRoot = root
        } else {
            let short = URL(fileURLWithPath: "/tmp/mtplx-tfw-\(String(UUID().uuidString.prefix(8)))", isDirectory: true)
            try FileManager.default.createDirectory(at: short, withIntermediateDirectories: true)
            socketRoot = short
        }
        defer {
            if socketRoot != root {
                try? FileManager.default.removeItem(at: socketRoot)
            }
        }

        let fakeCLI = root.appendingPathComponent("mtplx")
        try """
        #!/bin/sh
        if [ "$2" = "--status" ]; then
          echo '{"ok":true,"detection":{"available":false}}'
          exit 0
        fi
        echo '{"ok":false,"message":"daemon wedged"}'
        exit 1
        """.write(to: fakeCLI, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fakeCLI.path)

        let env: [String: String] = [
            "HOME": root.path,
            "PATH": "",
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ]

        // 1. Silent listen-only socket (never accepts/replies): must fail readiness cleanly.
        let silentSocket = socketRoot.appendingPathComponent("silent.sock").path
        let silentFD = try bindUnixSocket(at: silentSocket, listen: true)
        defer { Darwin.close(silentFD) }

        let silentInstaller = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [silentSocket],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false,
            socketProbeTimeoutSeconds: 0.2
        )
        XCTAssertNil(silentInstaller.detectedDaemonSocket(), "wedged silent listen-only socket must fail handshake")
        XCTAssertFalse(silentInstaller.helperPresent(), "wedged listen-only v2 socket must not count as helperPresent")
        XCTAssertFalse(silentInstaller.helperPresent(requireMaxHold: true))
        var silentStatuses: [String] = []
        let silentResult = silentInstaller.ensureReady(
            executable: fakeCLI,
            subprocess: SubprocessInterruptBox(),
            status: { silentStatuses.append($0) }
        )
        XCTAssertFalse(silentResult.ok, "wedged listen-only v2 socket must not pass ensureReady")
        XCTAssertTrue(silentStatuses.contains("Installing fan control"))

        // 2. Non-framed legacy ASCII responder on v2 socket path: must be rejected.
        let legacyAsciiSocket = socketRoot.appendingPathComponent("ascii.sock").path
        let asciiFD = try bindUnixSocket(at: legacyAsciiSocket, listen: true)
        let asciiServer = MockThermalSocketServer(
            listenFD: asciiFD,
            mode: .rawBytes(Data("error: unknown command\n".utf8))
        )
        defer { asciiServer.stop() }
        let asciiInstaller = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [legacyAsciiSocket],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false,
            socketProbeTimeoutSeconds: 0.2
        )
        XCTAssertFalse(asciiInstaller.helperPresent(requireMaxHold: true))

        // 3. Framed v0.2 daemon rejecting `version` but answering `status` with `ok: true` succeeds.
        let statusFallbackSocket = socketRoot.appendingPathComponent("status.sock").path
        let statusFD = try bindUnixSocket(at: statusFallbackSocket, listen: true)
        let statusServer = MockThermalSocketServer(
            listenFD: statusFD,
            mode: .framedJSON { req in
                guard (req["v"] as? Int) == 1 else { return ["ok": false] }
                if (req["verb"] as? String) == "version" {
                    return ["ok": false, "error": "unsupported verb"]
                }
                if (req["verb"] as? String) == "status" {
                    return ["ok": true, "statusJSON": "{\"mode\":\"auto\"}"]
                }
                return ["ok": false]
            }
        )
        defer { statusServer.stop() }
        let statusInstaller = FanControlInstaller(
            processEnvironment: env,
            daemonSocketPaths: [statusFallbackSocket],
            legacyDaemonSocketPaths: [],
            requireRootOwnedSocket: false,
            socketProbeTimeoutSeconds: 0.5
        )
        XCTAssertEqual(statusInstaller.detectedDaemonSocket(), .v2(path: statusFallbackSocket))
        XCTAssertTrue(statusInstaller.helperPresent(requireMaxHold: true))
    }
}
