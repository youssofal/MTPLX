import XCTest

@testable import MTPLXAppCore

/// First-run setup on a Mac where the freshly installed engine cannot load
/// its MLX libraries. The install failed before it recorded which wheel it
/// came from, so Retry skipped the "rebuild from scratch" branch (which is
/// reached only for a venv with a recorded wheel), reinstalled MTPLX into
/// the same venv with `--no-deps`, and hit the same import error again,
/// every time. Retry must start that venv over, and the row must say what
/// the interpreter said instead of blaming Homebrew or the network.
final class RuntimeImportRebuildTests: XCTestCase {
    private final class Lines: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [String] = []

        func append(_ value: String) {
            lock.withLock { values.append(value) }
        }

        var snapshot: [String] {
            lock.withLock { values }
        }
    }

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-import-rebuild-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// A Mac with no runtime yet, a bundled wheel, and a stand-in Python.
    ///
    /// The stand-in builds a venv whose native libraries are broken (the
    /// `poisoned` marker) and stay broken for as long as that venv is
    /// reused: a plain `python -m venv` over it keeps them, exactly as pip
    /// keeps a dependency it reads as satisfied. Only `--clear` removes
    /// them. Nothing here reaches a real interpreter, pip or the network.
    private func makeFreshInstallFixture() throws -> (
        environment: [String: String], runtimeDir: URL, wheel: URL, installLog: URL
    ) {
        let home = temporaryDirectory()
        let runtimeDir = home
            .appendingPathComponent("Library")
            .appendingPathComponent("Application Support")
            .appendingPathComponent("MTPLX")
            .appendingPathComponent("runtime-venv")
        let wheel = home.appendingPathComponent("mtplx-1.0.0-py3-none-any.whl")
        try Data("wheel-A".utf8).write(to: wheel)
        let installLog = home.appendingPathComponent("install.log")
        let outerPython = home.appendingPathComponent("fake-python")
        try """
        #!/bin/sh
        echo "$*" >> '\(installLog.path)'
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "venv" ]; then
          venv="$3"
          if [ "$venv" = "--clear" ]; then
            venv="$4"
            rm -rf "$venv"
            mkdir -p "$venv/bin"
          elif [ ! -d "$venv/bin" ]; then
            mkdir -p "$venv/bin"
            : > "$venv/poisoned"
          fi
          cat > "$venv/bin/python" <<'PYTHON'
        #!/bin/sh
        here="$(dirname "$0")"
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-I" ]; then
          if [ -f "$here/../poisoned" ]; then
            echo "Traceback (most recent call last):" >&2
            echo "  File \\"<string>\\", line 1, in <module>" >&2
            echo "ImportError: dlopen(core.cpython-313-darwin.so, 0x0002): Symbol not found: _mlx_scaled_dot_product_attention" >&2
            exit 1
          fi
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
          case "$*" in
            *mtplx-1.0.0-py3-none-any.whl*)
              cat > "$here/mtplx" <<'MTPLX'
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 1.0.0 (1.0.0)"
          exit 0
        fi
        echo ok
        MTPLX
              chmod +x "$here/mtplx"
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
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: outerPython.path)
        let environment = [
            "HOME": home.path,
            "PATH": "/usr/bin:/bin",
            "MTPLX_BUNDLED_RUNTIME_WHEEL": wheel.path,
            "MTPLX_APP_PYTHON_PATH": outerPython.path,
        ]
        return (environment, runtimeDir, wheel, installLog)
    }

    func testRetryAfterABrokenImportRebuildsTheVenvInsteadOfLooping() throws {
        let fixture = try makeFreshInstallFixture()
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)

        // First run: the install finishes and the engine cannot import.
        let firstStatuses = Lines()
        XCTAssertThrowsError(try bootstrapper.installOrUpdate { firstStatuses.append($0) }) { error in
            let message = (error as? LocalizedError)?.errorDescription ?? ""
            XCTAssertTrue(message.contains("MLX libraries failed to load"), message)
            XCTAssertTrue(
                message.contains("ImportError: dlopen(core.cpython-313-darwin.so, 0x0002): Symbol not found"),
                "the row must say what the interpreter said: \(message)"
            )
            XCTAssertTrue(message.contains("Press Retry to rebuild the runtime from scratch"), message)
            XCTAssertFalse(message.contains("Homebrew"), "no Homebrew is involved in the bundled runtime: \(message)")
        }
        XCTAssertEqual(firstStatuses.snapshot, ["Checking MTPLX runtime", "Installing MTPLX runtime"])
        XCTAssertTrue(
            MTPLXRuntimeBootstrapper.runtimeImportRebuildRequested(environment: fixture.environment),
            "the failed install must ask the next one to start the venv over"
        )
        XCTAssertNil(MTPLXRuntimeBootstrapper.recordedWheelFingerprint(runtimeDir: fixture.runtimeDir))
        let firstCalls = try String(contentsOf: fixture.installLog, encoding: .utf8)
        XCTAssertFalse(firstCalls.contains("--clear"), firstCalls)

        // Retry: the same venv would fail the same way, so it is rebuilt.
        let retryStatuses = Lines()
        let executable = try bootstrapper.installOrUpdate { retryStatuses.append($0) }

        XCTAssertEqual(retryStatuses.snapshot, ["Checking MTPLX runtime", "Repairing MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        let calls = try String(contentsOf: fixture.installLog, encoding: .utf8)
        XCTAssertTrue(calls.contains("-m venv --clear \(fixture.runtimeDir.path)"), calls)
        XCTAssertFalse(
            MTPLXRuntimeBootstrapper.runtimeImportRebuildRequested(environment: fixture.environment),
            "a runtime that imports clears the request"
        )
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.recordedWheelFingerprint(runtimeDir: fixture.runtimeDir),
            try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        )

        // The healthy venv is then reused as it is: no rebuild on a relaunch.
        try FileManager.default.removeItem(at: fixture.installLog)
        let relaunch = Lines()
        _ = try bootstrapper.installOrUpdate { relaunch.append($0) }
        XCTAssertEqual(relaunch.snapshot, ["Checking MTPLX runtime"])
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.installLog.path), "a relaunch reinstalled the runtime")
    }

    func testAnOrdinaryFirstInstallNeverClearsTheVenv() throws {
        // No rebuild request: the install path is the plain one, so healthy
        // dependencies are never thrown away on a routine launch.
        let fixture = try makeFreshInstallFixture()
        XCTAssertFalse(MTPLXRuntimeBootstrapper.runtimeImportRebuildRequested(environment: fixture.environment))
        _ = try? MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        let calls = try String(contentsOf: fixture.installLog, encoding: .utf8)
        XCTAssertTrue(calls.contains("-m venv \(fixture.runtimeDir.path)"), calls)
        XCTAssertFalse(calls.contains("--clear"), calls)
    }

    func testImportErrorSummaryIsTheInterpretersLastLine() {
        let output = """
        Traceback (most recent call last):
          File "<string>", line 1, in <module>
        ImportError: dlopen(/Users/sam/Library/Application Support/MTPLX/runtime-venv/lib/python3.13/site-packages/mlx/core.so, 0x0002): Symbol not found

        """
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.importErrorSummary(output, home: "/Users/sam"),
            "ImportError: dlopen(~/Library/Application Support/MTPLX/runtime-venv/lib/python3.13/site-packages/mlx/core.so, 0x0002): Symbol not found"
        )
        XCTAssertNil(MTPLXRuntimeBootstrapper.importErrorSummary("\n  \n"))
        // A timeout note the runner appended is not the cause.
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.importErrorSummary("ModuleNotFoundError: No module named 'mlx'\n[timed out after 120s and was terminated]"),
            "ModuleNotFoundError: No module named 'mlx'"
        )
        let long = String(repeating: "x", count: 400)
        XCTAssertEqual(MTPLXRuntimeBootstrapper.importErrorSummary(long)?.count, 241)
    }

    func testUnsupportedMacOSIsNotSentAroundARebuildLoop() {
        let old = OperatingSystemVersion(majorVersion: 26, minorVersion: 1, patchVersion: 0)
        XCTAssertTrue(MTPLXRuntimeBootstrapper.importFailsOnThisMacOS(old))
        let detail = MTPLXRuntimeBootstrapper.importCheckFailureDetail(os: old, importError: "ImportError: x")
        XCTAssertTrue(detail.contains("macOS 26.2 or later"), detail)
        XCTAssertTrue(detail.contains("macOS 26.1"), detail)
        XCTAssertFalse(detail.contains("rebuild"), "no rebuild fixes a macOS that cannot load MLX: \(detail)")
        for (major, minor) in [(26, 2), (27, 0), (15, 6)] {
            XCTAssertFalse(MTPLXRuntimeBootstrapper.importFailsOnThisMacOS(
                OperatingSystemVersion(majorVersion: major, minorVersion: minor, patchVersion: 0)
            ))
        }
    }

    func testBundledRuntimeFailureReadsAsItsOwnSentence() {
        let error = MTPLXRuntimeBootstrapperError.bundledRuntimeUnusable(detail: "The engine installed, but it cannot run.")
        XCTAssertEqual(error.errorDescription, "The engine installed, but it cannot run.")
    }
}
