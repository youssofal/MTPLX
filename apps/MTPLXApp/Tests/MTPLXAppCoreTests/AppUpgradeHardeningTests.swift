import XCTest

@testable import MTPLXAppCore

/// What an existing user hits when the app updates itself under them: the
/// first launch reinstalls the runtime, the terminal's `mtplx` is still the
/// old one, and a transfer may be running when the update asks the app to
/// quit. Nothing here reaches a real interpreter, pip, the network, the
/// GPU or the fans: every child is a shell stand-in under a temporary home.
final class AppUpgradeHardeningTests: XCTestCase {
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

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var value = 0

        func increment() {
            lock.withLock { value += 1 }
        }

        var count: Int {
            lock.withLock { value }
        }
    }

    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-upgrade-tests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeExecutable(_ url: URL, _ script: String) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data(script.utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    private func lines(of url: URL) -> [String] {
        ((try? String(contentsOf: url, encoding: .utf8)) ?? "")
            .split(separator: "\n")
            .map(String.init)
    }

    // MARK: - Runtime fixture

    private struct RuntimeFixture {
        let environment: [String: String]
        let home: URL
        let runtimeDir: URL
        let wheel: URL
        /// Every invocation of the outer Python and of the venv's.
        let installLog: URL
        /// Written by a `pip` that starts while another one is running.
        let overlapLog: URL
        /// While this file exists the venv's engine refuses to load, in
        /// every venv, for the reason the file holds: a Mac whose GPU fails
        /// the engine's self check.
        let engineRefused: URL

        /// The same refusal for the current venv only, so a rebuild from
        /// scratch clears it: a foreign pip that moved a dependency.
        var engineBroken: URL { runtimeDir.appendingPathComponent("engine-broken") }

        /// While it exists, a package of the server does not load in the
        /// current venv; MLX, MTPLX and the engine do.
        var serverBroken: URL { runtimeDir.appendingPathComponent("server-broken") }

        /// Shell lines `pip` runs first, for a network that is slow, broken or not there.
        var pipRule: URL { home.appendingPathComponent("pip-rule") }
    }

    private static let engineRefusal = "module_unusable: built for mlx 0.32.2, running mlx 0.33.0"
    /// What a release bundle ships: a platform wheel with the engine in it.
    private static let nativeWheelName = "mtplx-1.0.0-cp313-cp313-macosx_14_0_arm64.whl"
    /// A development or rehearsal build: no compiled engine at all.
    private static let pureWheelName = "mtplx-1.0.0-py3-none-any.whl"

    /// A Mac with no runtime yet, a bundled wheel, and a stand-in Python.
    /// Its `pip` takes a fifth of a second and records any overlap with
    /// another `pip`, so two installs in one venv cannot pass unnoticed.
    private func makeRuntimeFixture(wheelName: String = AppUpgradeHardeningTests.nativeWheelName) throws -> RuntimeFixture {
        let home = temporaryDirectory()
        let runtimeDir = home
            .appendingPathComponent("Library")
            .appendingPathComponent("Application Support")
            .appendingPathComponent("MTPLX")
            .appendingPathComponent("runtime-venv")
        let wheel = home.appendingPathComponent(wheelName)
        try Data("wheel-A".utf8).write(to: wheel)
        let installLog = home.appendingPathComponent("install.log")
        let overlapLog = home.appendingPathComponent("overlap.log")
        let pipBusy = home.appendingPathComponent("pip-busy")
        let engineRefused = home.appendingPathComponent("engine-refused")
        let outerPython = home.appendingPathComponent("fake-python")
        try makeExecutable(outerPython, """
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
          fi
          mkdir -p "$venv/bin"
          cat > "$venv/bin/python" <<'PYTHON'
        #!/bin/sh
        here="$(dirname "$0")"
        echo "$*" >> '\(installLog.path)'
        if [ "$1" = "--version" ]; then
          echo "Python 3.13.0"
          exit 0
        fi
        if [ "$1" = "-I" ]; then
          reason=""
          if [ -f '\(engineRefused.path)' ]; then
            reason='\(engineRefused.path)'
          elif [ -f "$here/../engine-broken" ]; then
            reason="$here/../engine-broken"
          fi
          case "$*" in *uvicorn*) [ ! -f "$here/../server-broken" ]; exit;; esac
          if [ -n "$reason" ]; then
            echo "Traceback (most recent call last):" >&2
            last="\(MTPLXRuntimeBootstrapper.engineUnavailableMarker)$(cat "$reason")"
            if [ -f '\(home.path)/last-line-late' ]; then
              (sleep 0.3; echo "$last" >&2) &
            else
              echo "$last" >&2
            fi
            exit 1
          fi
          exit 0
        fi
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
          if ! mkdir '\(pipBusy.path)' 2>/dev/null; then
            echo "$*" >> '\(overlapLog.path)'
          fi
          sleep 0.2
          rmdir '\(pipBusy.path)' 2>/dev/null
          if [ -f '\(home.path)/pip-rule' ]; then . '\(home.path)/pip-rule'; fi
          case "$*" in
            *"--no-index pip") echo "Using pip 26.1 from $(dirname "$here")/lib/python3.13/site-packages/pip (python 3.13)";;
            *\(wheelName)*)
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
        """)
        let environment = [
            "HOME": home.path,
            "PATH": "/usr/bin:/bin",
            "MTPLX_BUNDLED_RUNTIME_WHEEL": wheel.path,
            "MTPLX_APP_PYTHON_PATH": outerPython.path,
        ]
        return RuntimeFixture(
            environment: environment,
            home: home,
            runtimeDir: runtimeDir,
            wheel: wheel,
            installLog: installLog,
            overlapLog: overlapLog,
            engineRefused: engineRefused
        )
    }

    /// The reason on record against the installed wheel's engine, nil when
    /// the engine loads.
    private func recordedEngineRefusal(_ fixture: RuntimeFixture) -> String? {
        guard let fingerprint = MTPLXRuntimeBootstrapper.recordedWheelFingerprint(
            runtimeDir: fixture.runtimeDir
        ) else { return nil }
        return MTPLXRuntimeBootstrapper.recordedEngineUnavailable(
            fingerprint: fingerprint,
            runtimeDir: fixture.runtimeDir
        )
    }

    private func pipInvocations(_ fixture: RuntimeFixture) -> [String] {
        lines(of: fixture.installLog).filter { $0.hasPrefix("-m pip ") }
    }

    private func clearRebuilds(_ fixture: RuntimeFixture) -> Int {
        lines(of: fixture.installLog).filter { $0.hasPrefix("-m venv --clear ") }.count
    }

    // MARK: - P1-1: one runtime install at a time

    func testConcurrentInstallOrUpdateCallsRunOnePipAtATime() throws {
        // First launch after an app update: Play starts the install, and
        // opening Settings or the model picker starts it again. Four
        // callers at once must run exactly one install, never two `pip`
        // in the same venv.
        let fixture = try makeRuntimeFixture()
        let callers = 4
        let statuses = (0..<callers).map { _ in Lines() }
        let results = Lines()
        let failures = Lines()
        let group = DispatchGroup()
        for index in 0..<callers {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                do {
                    let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
                        .installOrUpdate { statuses[index].append($0) }
                    results.append(executable.path)
                } catch {
                    failures.append(String(describing: error))
                }
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 60), .success, "an install never returned")

        XCTAssertEqual(failures.snapshot, [])
        XCTAssertEqual(results.snapshot.count, callers)
        XCTAssertEqual(Set(results.snapshot).count, 1, "every caller gets the same runtime")
        XCTAssertTrue(results.snapshot[0].hasSuffix("runtime-venv/bin/mtplx"))
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: fixture.overlapLog.path),
            "two pip runs overlapped in one venv: \(lines(of: fixture.overlapLog))"
        )
        // One install is three pip runs: pip itself, the wheel with its
        // dependencies, the wheel forced back to this bundle's bytes.
        XCTAssertEqual(pipInvocations(fixture).count, 3, "\(pipInvocations(fixture))")
        let installers = statuses.filter { $0.snapshot.contains("Installing MTPLX runtime") }
        XCTAssertEqual(installers.count, 1, "exactly one caller installs")
        let waiters = statuses.filter {
            $0.snapshot.contains("Waiting for the MTPLX runtime install to finish")
        }
        XCTAssertEqual(waiters.count, callers - 1, "every other caller says it is waiting")
        for waiter in waiters {
            XCTAssertFalse(
                waiter.snapshot.contains("Installing MTPLX runtime"),
                "a caller that waited reuses the venv the first one installed"
            )
        }
    }

    // MARK: - The dependency versions a release was tested with

    /// A Mac whose app brings a list of tested versions and whose `pip` obeys `rule`.
    private func makeFixtureWithTestedVersions(pipRule rule: String = ":") throws -> (RuntimeFixture, tested: URL) {
        let fixture = try makeRuntimeFixture()
        let tested = fixture.home.appendingPathComponent(MTPLXRuntimeBootstrapper.testedVersionsName)
        try Data("fastapi==0.168.5\n".utf8).write(to: tested)
        try Data("\(rule)\n".utf8).write(to: fixture.pipRule)
        return (fixture, tested)
    }

    private static let noNetwork = """
        case "$*" in *"[server]"*) echo "ERROR: No matching distribution found for truststore" >&2; exit 1;; esac
        """

    func testTheAppInstallsTheVersionsTheReleaseWasTestedWith() throws {
        let (fixture, tested) = try makeFixtureWithTestedVersions()

        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()

        let calls = pipInvocations(fixture)
        XCTAssertEqual(calls.count, 3, "\(calls)")
        XCTAssertTrue(calls[1].hasSuffix("[server] -c \(tested.path)"), calls[1])
        XCTAssertTrue(calls.allSatisfy { $0.contains(" --no-compile ") }, "\(calls)")
    }

    func testAMissingTestedVersionLeavesTheChoiceToPip() throws {
        let (fixture, _) = try makeFixtureWithTestedVersions(
            pipRule: #"case "$*" in *" -c "*) echo "Read timed out." >&2; exit 2;; esac"#
        )

        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()

        let calls = pipInvocations(fixture)
        XCTAssertEqual(calls.count, 4, "\(calls)")
        XCTAssertTrue(calls[1].contains(" -c "), calls[1])
        XCTAssertTrue(calls[2].hasSuffix("[server]"), calls[2])
    }

    func testAnUpdateWithoutANetworkKeepsThePackagesThatAreThere() throws {
        let (fixture, _) = try makeFixtureWithTestedVersions(pipRule: Self.noNetwork)

        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()

        let calls = pipInvocations(fixture)
        XCTAssertEqual(calls.count, 4, "the second start installs nothing: \(calls)")
        XCTAssertTrue(calls[3].contains("--no-deps"), calls[3])
    }

    func testAnInstallWithoutANetworkSaysWhatPipSaid() throws {
        let (fixture, _) = try makeFixtureWithTestedVersions(pipRule: Self.noNetwork)
        try Data("module_unusable: built for mlx 0.32.2, running mlx 0.31.1\n".utf8).write(to: fixture.engineRefused)

        XCTAssertThrowsError(try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()) {
            XCTAssertTrue($0.localizedDescription.contains("No matching distribution found"), $0.localizedDescription)
        }
    }

    // MARK: - An owner's environment is not thrown away, and not trusted blindly

    func testAFailingFirstStepLeavesAnEnvironmentWhosePipWorks() throws {
        let fixture = try makeRuntimeFixture()
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        _ = try bootstrapper.installOrUpdate()
        let python = URL(fileURLWithPath: try XCTUnwrap(fixture.environment["MTPLX_APP_PYTHON_PATH"]))
        let script = try String(contentsOf: python, encoding: .utf8).dropFirst("#!/bin/sh\n".count)
        let failing = #"case "$*" in "-m venv --clear"*) ;; "-m venv "*) echo "No space left on device" >&2; exit 1;; esac"#
        try makeExecutable(python, "#!/bin/sh\n\(failing)\n\(script)")

        try Data("wheel-B".utf8).write(to: fixture.wheel)
        _ = try bootstrapper.installOrUpdate()

        XCTAssertEqual(clearRebuilds(fixture), 0)
        XCTAssertEqual(pipInvocations(fixture).filter { $0.contains("--force-reinstall") }.count, 2)

        // With its pip broken too, only starting over helps.
        try Data(#"case "$*" in *"--no-index pip") exit 1;; esac"#.utf8).write(to: fixture.pipRule)
        try Data("wheel-C".utf8).write(to: fixture.wheel)
        _ = try bootstrapper.installOrUpdate()

        XCTAssertEqual(clearRebuilds(fixture), 1)
    }

    func testAnEngineThatDiedOfABrokenServerPackageIsRepaired() throws {
        let fixture = try makeRuntimeFixture()
        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        try Data().write(to: fixture.serverBroken)
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)

        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()

        XCTAssertEqual(clearRebuilds(fixture), 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.serverBroken.path))
    }

    // MARK: - A quit ends an install, whatever step it is in

    /// Installs, quits the app once `started` exists, and expects the install to end there.
    private func quit(during fixture: RuntimeFixture, once started: URL) async throws {
        let install = Task.detached {
            try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        }
        while !FileManager.default.fileExists(atPath: started.path) {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        await AppQuitChildren.shared.stopAll()
        let result = await install.result
        AppQuitChildren.shared.quitWasCalledOff()
        XCTAssertThrowsError(try result.get())
    }

    func testAnInstallStoppedByQuitIsNotStartedAgain() async throws {
        let (fixture, _) = try makeFixtureWithTestedVersions()
        let started = fixture.home.appendingPathComponent("started")
        try Data(#"case "$*" in *" -c "*) : > '\#(started.path)'; exec sleep 60;; esac"#.utf8).write(to: fixture.pipRule)

        try await quit(during: fixture, once: started)

        XCTAssertEqual(pipInvocations(fixture).count, 2, "\(pipInvocations(fixture))")
    }

    func testAQuitWhilePipRenewsItselfEndsTheInstall() async throws {
        let (fixture, _) = try makeFixtureWithTestedVersions()
        let started = fixture.home.appendingPathComponent("started")
        try Data(#"case "$*" in *" -U pip") : > '\#(started.path)'; exec sleep 60;; esac"#.utf8).write(to: fixture.pipRule)

        try await quit(during: fixture, once: started)

        XCTAssertEqual(pipInvocations(fixture).count, 1, "\(pipInvocations(fixture))")
    }

    func testAQuitInTheFirstStepLeavesTheOwnersEnvironment() async throws {
        let fixture = try makeRuntimeFixture()
        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        try Data("wheel-B".utf8).write(to: fixture.wheel)
        let started = fixture.home.appendingPathComponent("started")
        let python = URL(fileURLWithPath: try XCTUnwrap(fixture.environment["MTPLX_APP_PYTHON_PATH"]))
        let script = try String(contentsOf: python, encoding: .utf8).dropFirst("#!/bin/sh\n".count)
        let slow = #"case "$*" in "-m venv --clear"*) ;; "-m venv "*) : > '\#(started.path)'; exec sleep 60;; esac"#
        try makeExecutable(python, "#!/bin/sh\n\(slow)\n\(script)")

        try await quit(during: fixture, once: started)

        XCTAssertEqual(clearRebuilds(fixture), 0, "the quit emptied the owner's environment")
        XCTAssertFalse(MTPLXRuntimeBootstrapper.runtimeImportRebuildRequested(environment: fixture.environment))
    }

    func testTheInstallLockSitsBesideTheVenvAndIsReleasedOnReturn() throws {
        let fixture = try makeRuntimeFixture()
        let lock = MTPLXRuntimeBootstrapper.installLockURL(environment: fixture.environment)
        XCTAssertEqual(lock.deletingLastPathComponent(), fixture.runtimeDir.deletingLastPathComponent())
        XCTAssertEqual(lock.lastPathComponent, "runtime-install.lock")

        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        XCTAssertTrue(FileManager.default.fileExists(atPath: lock.path))
        // Released on return: a second copy of the app can take it at once.
        let descriptor = open(lock.path, O_RDWR)
        XCTAssertGreaterThanOrEqual(descriptor, 0)
        defer { close(descriptor) }
        XCTAssertEqual(flock(descriptor, LOCK_EX | LOCK_NB), 0, "the lock outlived the install")
        flock(descriptor, LOCK_UN)
    }

    func testASecondAppCopyHoldingTheLockMakesTheInstallWait() throws {
        // Two copies of the app share one venv. While the other copy holds
        // the lock file, this one's install must not start.
        let fixture = try makeRuntimeFixture()
        let lock = MTPLXRuntimeBootstrapper.installLockURL(environment: fixture.environment)
        try FileManager.default.createDirectory(
            at: lock.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let other = open(lock.path, O_CREAT | O_RDWR, 0o644)
        XCTAssertGreaterThanOrEqual(other, 0)
        XCTAssertEqual(flock(other, LOCK_EX), 0)

        let statuses = Lines()
        let finished = expectation(description: "install returns once the lock is free")
        DispatchQueue.global(qos: .userInitiated).async {
            _ = try? MTPLXRuntimeBootstrapper(environment: fixture.environment)
                .installOrUpdate { statuses.append($0) }
            finished.fulfill()
        }
        // The install announces the wait and runs nothing while it waits.
        let deadline = Date().addingTimeInterval(10)
        while !statuses.snapshot.contains("Waiting for the MTPLX runtime install to finish"),
              Date() < deadline {
            usleep(20_000)
        }
        XCTAssertTrue(statuses.snapshot.contains("Waiting for the MTPLX runtime install to finish"))
        usleep(300_000)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: fixture.installLog.path),
            "the install ran while another app copy held the lock"
        )

        flock(other, LOCK_UN)
        close(other)
        wait(for: [finished], timeout: 60)
        XCTAssertEqual(pipInvocations(fixture).count, 3)
    }

    // MARK: - P1-3: a venv whose engine cannot load

    func testTheHealthProbeLoadsTheEngineInOneLine() {
        let source = MTPLXRuntimeBootstrapper.importHealthProbeSource
        XCTAssertTrue(source.contains("import sys, mlx.core, mtplx"))
        XCTAssertTrue(source.contains("runtime.available()"), "the probe must run the engine's start check")
        XCTAssertTrue(source.contains("runtime.unavailable()"), "a failure carries the engine's own reason")
        XCTAssertTrue(source.contains(MTPLXRuntimeBootstrapper.engineUnavailableMarker))
        XCTAssertFalse(source.contains("\n"), "one line, so the launch log shows the whole probe")
    }

    func testProbeOutputSeparatesABrokenEngineFromBrokenImports() {
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.probeResult(
                failureOutput: "native engine unavailable: module_unusable: _engine.so: built for mlx 0.32.2, running mlx 0.33.0\n"
            ),
            .engineUnavailable(reason: "module_unusable: _engine.so: built for mlx 0.32.2, running mlx 0.33.0")
        )
        let importError = """
        Traceback (most recent call last):
          File "<string>", line 1, in <module>
        ImportError: dlopen(core.cpython-314-darwin.so, 0x0002): Symbol not found: _mlx_x
        """
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.probeResult(failureOutput: importError),
            .importFailed(output: importError)
        )
        // A package too old to have the engine module is an import failure.
        let missingModule = "ModuleNotFoundError: No module named 'mtplx.engine'"
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.probeResult(failureOutput: missingModule),
            .importFailed(output: missingModule)
        )
    }

    func testHealthProbeFailsWhenTheNativeEngineCannotLoad() throws {
        // A healthy runtime whose engine then stops loading (a foreign pip
        // moved mlx): imports stay green, so the old probe accepted it and
        // the server ran at Python speed. The probe must fail it into the
        // rebuild, and the rebuild must bring the engine back.
        let fixture = try makeRuntimeFixture()
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        _ = try bootstrapper.installOrUpdate()
        XCTAssertEqual(clearRebuilds(fixture), 0)
        XCTAssertNil(recordedEngineRefusal(fixture))

        // Broken in this venv only: a rebuild from scratch clears it.
        try Data(Self.engineRefusal.utf8).write(to: fixture.engineBroken)
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)

        let statuses = Lines()
        let executable = try bootstrapper.installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot, ["Checking MTPLX runtime", "Repairing MTPLX runtime"])
        XCTAssertTrue(executable.path.hasSuffix("runtime-venv/bin/mtplx"))
        XCTAssertEqual(clearRebuilds(fixture), 1, "a broken engine goes down the rebuild path")
        XCTAssertNil(
            recordedEngineRefusal(fixture),
            "the rebuilt engine loads, so nothing is recorded against it"
        )
        XCTAssertEqual(
            MTPLXRuntimeBootstrapper.recordedImportHealth(runtimeDir: fixture.runtimeDir),
            try MTPLXRuntimeBootstrapper.wheelFingerprint(of: fixture.wheel)
        )
    }

    func testAnEngineThatStillRefusesAfterTheRebuildIsKeptAndNeverRebuiltAgain() throws {
        // A Mac whose GPU fails the engine's self check: no reinstall fixes
        // it. The runtime must stay usable (slower, and said so), and the
        // app must not spend minutes and a download rebuilding on every
        // launch or after every daemon death.
        let fixture = try makeRuntimeFixture()
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        _ = try bootstrapper.installOrUpdate()

        try Data(Self.engineRefusal.utf8).write(to: fixture.engineRefused)
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)
        let first = Lines()
        let executable = try bootstrapper.installOrUpdate { first.append($0) }

        XCTAssertEqual(first.snapshot, ["Checking MTPLX runtime", "Repairing MTPLX runtime"])
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: executable.path))
        XCTAssertEqual(clearRebuilds(fixture), 1, "one rebuild is tried")
        XCTAssertEqual(
            recordedEngineRefusal(fixture),
            Self.engineRefusal,
            "the reason is kept with the venv it describes"
        )
        XCTAssertFalse(
            MTPLXRuntimeBootstrapper.runtimeImportRebuildRequested(environment: fixture.environment),
            "a runtime that imports is never queued for another rebuild"
        )

        // A plain relaunch reuses it without probing.
        let relaunch = Lines()
        _ = try bootstrapper.installOrUpdate { relaunch.append($0) }
        XCTAssertEqual(relaunch.snapshot, ["Checking MTPLX runtime"])

        // A daemon death asks for a recheck: the probe runs, finds the same
        // refusal already on record for this wheel, and keeps the venv.
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)
        let recheck = Lines()
        _ = try bootstrapper.installOrUpdate { recheck.append($0) }
        XCTAssertEqual(recheck.snapshot, ["Checking MTPLX runtime"])
        XCTAssertEqual(clearRebuilds(fixture), 1, "the same wheel on the same Mac is not rebuilt twice")
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: MTPLXRuntimeBootstrapper.importRecheckRequestURL(environment: fixture.environment).path
            )
        )
    }

    func testAFreshInstallWhoseEngineRefusesStillYieldsAUsableRuntime() throws {
        // The upgrade path itself: the wheel was just installed, so there
        // is nothing a second install would change.
        let fixture = try makeRuntimeFixture()
        try Data(Self.engineRefusal.utf8).write(to: fixture.engineRefused)
        let statuses = Lines()
        let executable = try MTPLXRuntimeBootstrapper(environment: fixture.environment)
            .installOrUpdate { statuses.append($0) }

        XCTAssertEqual(statuses.snapshot, ["Checking MTPLX runtime", "Installing MTPLX runtime"])
        XCTAssertTrue(FileManager.default.isExecutableFile(atPath: executable.path))
        XCTAssertEqual(clearRebuilds(fixture), 0)
        XCTAssertNotNil(recordedEngineRefusal(fixture))
    }

    /// The check's last line decides between keeping the runtime and a
    /// rebuild from the network, and it can reach the app after the program
    /// is gone: on a loaded Mac 39 of 1,440 programs were read without it.
    func testTheLastLineOfTheImportCheckIsWaitedFor() throws {
        let fixture = try makeRuntimeFixture()
        try Data(Self.engineRefusal.utf8).write(to: fixture.engineRefused)
        try Data().write(to: fixture.home.appendingPathComponent("last-line-late"))
        _ = try MTPLXRuntimeBootstrapper(environment: fixture.environment).installOrUpdate()
        XCTAssertNotNil(recordedEngineRefusal(fixture))
    }

    func testAReleaseWheelWhoseEngineFileIsGoneIsRebuilt() throws {
        // Every wheel a release ships carries the engine, so the engine
        // reporting itself missing means the install lost it.
        XCTAssertTrue(MTPLXRuntimeBootstrapper.wheelShipsEngine(URL(fileURLWithPath: "/r/\(Self.nativeWheelName)")))
        XCTAssertTrue(MTPLXRuntimeBootstrapper.wheelShipsEngine(
            URL(fileURLWithPath: "/r/mtplx-3.0.0-cp314-cp314-macosx_15_0_arm64.whl")
        ))
        XCTAssertFalse(MTPLXRuntimeBootstrapper.wheelShipsEngine(URL(fileURLWithPath: "/r/\(Self.pureWheelName)")))

        let fixture = try makeRuntimeFixture()
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)
        _ = try bootstrapper.installOrUpdate()
        try Data("module_missing".utf8).write(to: fixture.engineBroken)
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)

        let statuses = Lines()
        _ = try bootstrapper.installOrUpdate { statuses.append($0) }
        XCTAssertEqual(statuses.snapshot, ["Checking MTPLX runtime", "Repairing MTPLX runtime"])
        XCTAssertEqual(clearRebuilds(fixture), 1)
        XCTAssertNil(recordedEngineRefusal(fixture))
    }

    func testAPureWheelWithNoEngineIsHealthyAsBuilt() throws {
        // A development or rehearsal bundle ships a pure-Python wheel. Its
        // engine is missing by design: nothing to repair, nothing recorded,
        // and no rebuild on any launch.
        let fixture = try makeRuntimeFixture(wheelName: Self.pureWheelName)
        try Data("module_missing".utf8).write(to: fixture.engineRefused)
        let bootstrapper = MTPLXRuntimeBootstrapper(environment: fixture.environment)

        let install = Lines()
        _ = try bootstrapper.installOrUpdate { install.append($0) }
        XCTAssertEqual(install.snapshot, ["Checking MTPLX runtime", "Installing MTPLX runtime"])
        XCTAssertNil(recordedEngineRefusal(fixture))

        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)
        let recheck = Lines()
        _ = try bootstrapper.installOrUpdate { recheck.append($0) }
        XCTAssertEqual(recheck.snapshot, ["Checking MTPLX runtime"])
        XCTAssertEqual(clearRebuilds(fixture), 0)

        // The same wheel with an engine failure of any other kind is not
        // waved through.
        try Data(Self.engineRefusal.utf8).write(to: fixture.engineRefused)
        MTPLXRuntimeBootstrapper.requestRuntimeImportRecheck(environment: fixture.environment)
        _ = try bootstrapper.installOrUpdate()
        XCTAssertEqual(clearRebuilds(fixture), 1)
    }

    func testEngineFallbackNoticeReadsTheServersOwnStatus() throws {
        func health(_ fields: String) throws -> HealthPayload {
            let json = """
            {
              "ok": true, "model": "m", "model_path": "/m", "generation_mode": "mtp",
              "load_mtp": true, "mtp_enabled": true, "depth": 3, "profile": {},
              "context_window": 262144, "active_requests": 0, "reasoning_parser": "qwen3"\(fields)
            }
            """
            return try JSONDecoder().decode(HealthPayload.self, from: Data(json.utf8))
        }

        // The engine did not load: a notice with the engine's reason.
        let broken = try health(#", "native_engine_active": false, "native_engine_reason": "module_unusable: built for mlx 0.32.2, running mlx 0.33.0""#)
        let notice = try XCTUnwrap(NativeEngineFallbackNotice.from(broken))
        XCTAssertEqual(notice.reason, "module_unusable: built for mlx 0.32.2, running mlx 0.33.0")
        XCTAssertEqual(notice.title, "Running without the Metal engine")
        XCTAssertTrue(notice.message.contains("slower MLX path"), notice.message)
        XCTAssertTrue(notice.message.contains("Reason: module_unusable"), notice.message)
        XCTAssertFalse(notice.message.contains("\u{2014}"), "no em dash in user-facing copy")

        // No engine in the wheel at all is a fallback too.
        XCTAssertNotNil(NativeEngineFallbackNotice.from(
            try health(#", "native_engine_active": false, "native_engine_reason": "module_missing""#)
        ))
        // A reason is optional; the notice still stands.
        let silent = try XCTUnwrap(NativeEngineFallbackNotice.from(
            try health(#", "native_engine_active": false"#)
        ))
        XCTAssertFalse(silent.message.contains("Reason:"), silent.message)
        // A very long reason is bounded.
        let long = try XCTUnwrap(NativeEngineFallbackNotice.from(
            try health(", \"native_engine_active\": false, \"native_engine_reason\": \"\(String(repeating: "x", count: 900))\"")
        ))
        XCTAssertLessThan(long.message.count, 520)

        // Running natively, switched off by the user, the developer shadow
        // mode, and a server that predates the engine: nothing is shown.
        XCTAssertNil(NativeEngineFallbackNotice.from(try health(#", "native_engine_active": true"#)))
        XCTAssertNil(NativeEngineFallbackNotice.from(
            try health(#", "native_engine_active": false, "native_engine_reason": "switched off (MTPLX_NATIVE_ENGINE=0)""#)
        ))
        XCTAssertNil(NativeEngineFallbackNotice.from(
            try health(#", "native_engine_active": false, "native_engine_reason": "shadow mode compares, never serves""#)
        ))
        XCTAssertNil(NativeEngineFallbackNotice.from(try health("")))
        XCTAssertNil(NativeEngineFallbackNotice.from(nil))
    }

    // MARK: - P1-2: a Mac without fans

    private func serveArguments(fanMode: String, environment extra: [String: String]) throws -> [String] {
        let home = temporaryDirectory()
        let fake = home.appendingPathComponent("bin/mtplx")
        try makeExecutable(fake, "#!/bin/sh\necho ok\n")
        var environment = ["PATH": fake.deletingLastPathComponent().path, "HOME": home.path]
        environment.merge(extra) { _, new in new }
        return try MTPLXCommandBuilder(environment: environment).buildServeCommand(
            configuration: MTPLXAppConfiguration(
                executablePath: fake.path,
                model: "/models/qwen",
                profile: "sustained",
                fanMode: fanMode
            )
        ).arguments
    }

    private func fanModeArgument(_ arguments: [String]) -> String? {
        arguments.firstIndex(of: "--fan-mode").map { arguments[$0 + 1] }
    }

    func testFanlessMacNeverSendsRequireMaxFans() throws {
        // A fanless MacBook Air with Max or Overdrive saved (from the
        // picker, or carried over from an older settings file) starts on
        // Default: there is no ramp to ask for.
        let fanless = [MTPLXFanHardware.testFanCountKey: "0"]
        for saved in ["max", "overdrive"] {
            let arguments = try serveArguments(fanMode: saved, environment: fanless)
            XCTAssertFalse(arguments.contains("--require-max-fans"), "\(saved): \(arguments)")
            XCTAssertEqual(fanModeArgument(arguments), "default", saved)
        }
        // The tiers that pin nothing are sent as saved.
        for saved in ["default", "smart"] {
            let arguments = try serveArguments(fanMode: saved, environment: fanless)
            XCTAssertFalse(arguments.contains("--require-max-fans"))
            XCTAssertEqual(fanModeArgument(arguments), saved)
        }
    }

    func testAMacWithFansOrAnUnreadableCountKeepsThePinnedTiers() throws {
        // Fans present, and the count the Mac did not report (never read
        // as fanless): both launch exactly as before.
        for environment in [[MTPLXFanHardware.testFanCountKey: "2"], [:]] {
            for saved in ["max", "overdrive"] {
                let arguments = try serveArguments(fanMode: saved, environment: environment)
                // Max is asked for, never required: with the fan helper
                // missing the engine starts and leaves the fans to macOS.
                XCTAssertFalse(arguments.contains("--require-max-fans"), "\(saved) \(environment)")
                XCTAssertEqual(fanModeArgument(arguments), "max", "\(saved) migrates to max fans")
                XCTAssertFalse(arguments.contains("--overdrive"), "\(saved) never launches --overdrive")
            }
        }
    }

    func testFanlessIsTheMacsOwnFanCountNotAListOfChips() throws {
        XCTAssertEqual(MTPLXFanHardware.fanCount(environment: [MTPLXFanHardware.testFanCountKey: "0"]), 0)
        XCTAssertTrue(MTPLXFanHardware.isFanless(environment: [MTPLXFanHardware.testFanCountKey: "0"]))
        XCTAssertFalse(MTPLXFanHardware.isFanless(environment: [MTPLXFanHardware.testFanCountKey: "1"]))
        XCTAssertFalse(MTPLXFanHardware.isFanless(environment: [MTPLXFanHardware.testFanCountKey: "2"]))
        // A test run never reads the host's SMC, so the answer without the
        // override is "not known", on a MacBook Air and a MacBook Pro alike.
        XCTAssertNil(MTPLXFanHardware.fanCount(environment: [:]))
        XCTAssertFalse(MTPLXFanHardware.isFanless(environment: [:]))
        XCTAssertNil(MTPLXFanHardware.fanCount(environment: [MTPLXFanHardware.testFanCountKey: "-1"]))

        // The rule holds for a chip that ships after this build: no source
        // file decides fanless from a chip generation or a model name.
        let source = try String(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .appendingPathComponent("Sources/MTPLXAppCore/Services/MTPLXFanHardware.swift"),
            encoding: .utf8
        )
        let code = source
            .split(separator: "\n")
            .filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }
            .joined(separator: "\n")
        for forbidden in ["MacBookAir", "Mac14,", "Mac15,", "Mac16,", "Mac17,", "\"m1\"", "\"m4\"", "generation"] {
            XCTAssertFalse(code.contains(forbidden), "fan detection must not name \(forbidden)")
        }
        XCTAssertTrue(code.contains("FNum"), "the count is the SMC's own")
    }

    func testFanTiersOfferedAndLaunchedOnAFanlessMac() {
        XCTAssertEqual(MTPLXFanMode.offered(fanless: false), [.default, .smart, .max])
        XCTAssertFalse(MTPLXFanMode.offered(fanless: false).contains(.overdrive))
        XCTAssertEqual(MTPLXFanMode.offered(fanless: true), [.default, .smart])
        XCTAssertEqual(MTPLXFanMode.max.launchable(fanless: true), .default)
        XCTAssertEqual(MTPLXFanMode.overdrive.launchable(fanless: true), .default)
        XCTAssertEqual(MTPLXFanMode.overdrive.launchable(fanless: false), .max)
        XCTAssertEqual(MTPLXFanMode.smart.launchable(fanless: true), .smart)
        XCTAssertEqual(MTPLXFanMode.default.launchable(fanless: true), .default)
        for mode in MTPLXFanMode.offered(fanless: false) {
            XCTAssertEqual(mode.launchable(fanless: false), mode)
        }
    }

    // MARK: - P1-4: the terminal command after an app update

    private func makeFakeCLI(in directory: URL, version: String) throws -> URL {
        let url = directory.appendingPathComponent("mtplx")
        try makeExecutable(url, """
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx \(version) (\(version))"
          exit 0
        fi
        echo ok
        """)
        return url
    }

    private func isolatedEnvironment(home: URL, pathDir: URL) -> [String: String] {
        [
            "HOME": home.path,
            "PATH": pathDir.path,
            "MTPLX_APP_DISABLE_STANDARD_PATHS": "1",
        ]
    }

    func testAppUpdateResyncsAStaleTerminalCLIOnce() throws {
        // An existing user took the in-app update from 2.13.3 to 3.0.0.
        // They never see onboarding again, so nothing else moves a pip
        // `mtplx` forward: `mtplx serve` in Terminal would start a 2.13.3
        // engine under a 3.0.0 app.
        let home = temporaryDirectory()
        let engine = try makeFakeCLI(in: home.appendingPathComponent("engine"), version: "3.0.0")
        let globalDir = home.appendingPathComponent("global-bin", isDirectory: true)
        let stale = try makeFakeCLI(in: globalDir, version: "2.13.3")
        var environment = isolatedEnvironment(home: home, pathDir: globalDir)
        environment["MTPLX_APP_FAKE_INSTALL_KIND"] = "pipLike"
        let installs = Counter()
        let service = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in
                installs.increment()
                return engine
            }
        )

        let row = try XCTUnwrap(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(row.id, .globalCLI)
        XCTAssertEqual(row.state, .done)
        XCTAssertTrue(row.detail.contains("3.0.0"), row.detail)
        XCTAssertTrue(row.detail.contains("2.13.3"), row.detail)
        XCTAssertEqual(installs.count, 1, "the app's own runtime is brought to this version first")
        let wrapper = try String(
            contentsOf: home.appendingPathComponent(".mtplx/bin/mtplx"),
            encoding: .utf8
        )
        XCTAssertTrue(wrapper.contains("exec '\(engine.path)' \"$@\""), wrapper)
        XCTAssertTrue(
            FileManager.default.isExecutableFile(atPath: stale.path),
            "the user's old command is shadowed, never deleted"
        )
        let marker = RuntimeSetupService.terminalCLISyncMarkerURL(environment: environment)
        XCTAssertEqual(
            try String(contentsOf: marker, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines),
            "3.0.0"
        )

        // Every later launch of 3.0.0: nothing runs.
        XCTAssertNil(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertNil(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(installs.count, 1, "the sync is one shot per app version")

        // The next update runs it once more.
        let next = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.1",
            engineInstaller: { _ in
                installs.increment()
                return engine
            }
        )
        XCTAssertNotNil(next.syncTerminalCLIAfterAppUpdate())
        XCTAssertNil(next.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(installs.count, 2)
        // And going back to an older app never re-runs it.
        XCTAssertNil(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(installs.count, 2)
    }

    func testPostUpdateSyncUpgradesAStaleHomebrewCLIThroughBrew() throws {
        let home = temporaryDirectory()
        let engine = try makeFakeCLI(in: home.appendingPathComponent("engine"), version: "3.0.0")
        let globalDir = home.appendingPathComponent("global-bin", isDirectory: true)
        _ = try makeFakeCLI(in: globalDir, version: "2.13.3")
        var environment = isolatedEnvironment(home: home, pathDir: globalDir)
        environment["MTPLX_APP_FAKE_INSTALL_KIND"] = "homebrew"
        let upgrades = Counter()
        let service = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in engine },
            homebrewUpgrader: {
                upgrades.increment()
                return engine
            }
        )

        let row = try XCTUnwrap(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(row.state, .done)
        XCTAssertEqual(upgrades.count, 1)
        XCTAssertNil(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(upgrades.count, 1, "brew is asked once per app version")
    }

    func testPostUpdateSyncIsRetriedWhenTheEngineCouldNotBeInstalled() throws {
        struct Offline: Error {}
        let home = temporaryDirectory()
        let engine = try makeFakeCLI(in: home.appendingPathComponent("engine"), version: "3.0.0")
        let globalDir = home.appendingPathComponent("global-bin", isDirectory: true)
        _ = try makeFakeCLI(in: globalDir, version: "2.13.3")
        var environment = isolatedEnvironment(home: home, pathDir: globalDir)
        environment["MTPLX_APP_FAKE_INSTALL_KIND"] = "pipLike"
        let marker = RuntimeSetupService.terminalCLISyncMarkerURL(environment: environment)

        let failing = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in throw Offline() }
        )
        XCTAssertNil(failing.syncTerminalCLIAfterAppUpdate())
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: marker.path),
            "a failed attempt records nothing, so the next launch tries again"
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: home.appendingPathComponent(".mtplx/bin/mtplx").path))

        let working = RuntimeSetupService(
            processEnvironment: environment,
            appVersion: "3.0.0",
            engineInstaller: { _ in engine }
        )
        XCTAssertNotNil(working.syncTerminalCLIAfterAppUpdate())
        XCTAssertTrue(FileManager.default.fileExists(atPath: marker.path))
    }

    func testADevelopmentRunWithNoVersionNeverSyncs() throws {
        let home = temporaryDirectory()
        let globalDir = home.appendingPathComponent("global-bin", isDirectory: true)
        try FileManager.default.createDirectory(at: globalDir, withIntermediateDirectories: true)
        let installs = Counter()
        let service = RuntimeSetupService(
            processEnvironment: isolatedEnvironment(home: home, pathDir: globalDir),
            appVersion: "not-a-version",
            engineInstaller: { _ in
                installs.increment()
                return home
            }
        )
        XCTAssertNil(service.syncTerminalCLIAfterAppUpdate())
        XCTAssertEqual(installs.count, 0)
    }

    // MARK: - P1-4: an attached server of another version

    func testAttachedServerOlderThanTheAppIsLabelled() {
        let label = AttachedServerVersion.notice(serverVersion: "2.13.3", appVersion: "3.0.0")
        XCTAssertEqual(
            label,
            "That server runs MTPLX 2.13.3 and this app is 3.0.0. To use the app's own engine, stop that server where it was started, then press Play."
        )
        // Newer than the app is labelled too: it is still not the app's engine.
        XCTAssertNotNil(AttachedServerVersion.notice(serverVersion: "3.1.0", appVersion: "3.0.0"))
        // The same version, or a version nobody could read: nothing is added.
        XCTAssertNil(AttachedServerVersion.notice(serverVersion: "3.0.0", appVersion: "3.0.0"))
        XCTAssertNil(AttachedServerVersion.notice(serverVersion: nil, appVersion: "3.0.0"))
        XCTAssertNil(AttachedServerVersion.notice(serverVersion: "2.13.3", appVersion: nil))
        XCTAssertNil(AttachedServerVersion.notice(serverVersion: "unknown", appVersion: "3.0.0"))
    }

    func testAttachedServerCommandIsFoundFromItsCommandLine() throws {
        let home = temporaryDirectory()
        let bin = home.appendingPathComponent("venv/bin", isDirectory: true)
        let command = try makeFakeCLI(in: bin, version: "2.13.3")
        let python = bin.appendingPathComponent("python3.14")
        try makeExecutable(python, "#!/bin/sh\nexit 0\n")

        // `mtplx serve` typed in a terminal: the interpreter runs the script.
        XCTAssertEqual(
            AttachedServerVersion.executable(forArguments: [python.path, command.path, "serve", "--port", "8080"])?.path,
            command.path
        )
        // A server child started as a module: the command beside its interpreter.
        XCTAssertEqual(
            AttachedServerVersion.executable(forArguments: [python.path, "-m", "mtplx.server", "--port", "8080"])?.path,
            command.path
        )
        // No command beside the interpreter, a relative name, nothing at all.
        XCTAssertNil(AttachedServerVersion.executable(forArguments: ["/usr/bin/python3", "-m", "http.server"]))
        XCTAssertNil(AttachedServerVersion.executable(forArguments: ["python3", "mtplx", "serve"]))
        XCTAssertNil(AttachedServerVersion.executable(forArguments: []))
    }

    func testAttachedServerVersionIsReadFromTheRunningProcess() throws {
        // A stand-in for an old `mtplx serve` in a terminal: a process whose
        // command line names its own `mtplx`, which answers `--version`.
        let home = temporaryDirectory()
        let command = home.appendingPathComponent("old/bin/mtplx")
        try makeExecutable(command, """
        #!/bin/sh
        if [ "$1" = "--version" ]; then
          echo "mtplx 2.13.3 (2.13.3)"
          exit 0
        fi
        read _
        """)
        let server = Process()
        server.executableURL = URL(fileURLWithPath: "/bin/sh")
        server.arguments = [command.path, "serve", "--port", "8080"]
        let stdin = Pipe()
        server.standardInput = stdin
        server.standardOutput = FileHandle.nullDevice
        server.standardError = FileHandle.nullDevice
        try server.run()
        defer {
            try? stdin.fileHandleForWriting.close()
            server.terminate()
            server.waitUntilExit()
        }

        XCTAssertEqual(
            AttachedServerVersion.arguments(ofProcess: server.processIdentifier),
            ["/bin/sh", command.path, "serve", "--port", "8080"]
        )
        let version = AttachedServerVersion.version(
            ofProcess: server.processIdentifier,
            environment: ["HOME": home.path, "PATH": "/usr/bin:/bin"]
        )
        XCTAssertEqual(version, "2.13.3")
        XCTAssertNotNil(AttachedServerVersion.notice(serverVersion: version, appVersion: "3.0.0"))
        // A pid that is gone answers nothing.
        XCTAssertNil(AttachedServerVersion.arguments(ofProcess: 0x7FFF_FFF0))
    }

    func testTheAppVersionComesFromTheRuntimeFloorNeverTheTestHost() {
        XCTAssertEqual(
            AttachedServerVersion.appVersion(environment: ["MTPLX_APP_REQUIRED_RUNTIME_VERSION": "3.0.0"]),
            "3.0.0"
        )
        // The test runner is not an app bundle: no version, so no label.
        XCTAssertNil(AttachedServerVersion.appVersion(environment: [:]))
    }

    // MARK: - P2-2: quit stops a running transfer

    private func spawn(_ arguments: [String]) throws -> (process: Process, stdin: Pipe) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = arguments
        let stdin = Pipe()
        process.standardInput = stdin
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        return (process, stdin)
    }

    func testQuitStopsARunningPackTransfer() async throws {
        // A pack download running when the app quits (the quit an app
        // update asks for included) must not live on as an orphan writing
        // under the new app.
        let children = AppQuitChildren()
        let transfer = try spawn(["-c", "read _"])
        let tune = try spawn(["-c", "read _"])
        children.track(transfer.process)
        children.track(tune.process)
        XCTAssertTrue(transfer.process.isRunning)

        await children.stopAll()

        XCTAssertFalse(transfer.process.isRunning)
        XCTAssertFalse(tune.process.isRunning)
        XCTAssertEqual(transfer.process.terminationReason, .uncaughtSignal)
        XCTAssertEqual(transfer.process.terminationStatus, SIGINT, "a transfer is interrupted first, so it can close its files")
    }

    func testQuitEscalatesPastAChildThatIgnoresTheInterrupt() async throws {
        let children = AppQuitChildren()
        let stubborn = try spawn(["-c", "trap '' INT; read _"])
        children.track(stubborn.process)
        // Let the shell install its trap before the interrupt arrives.
        try await Task.sleep(nanoseconds: 300_000_000)

        let started = Date()
        await children.stopAll(interruptGrace: 0.3, terminateGrace: 2)

        XCTAssertFalse(stubborn.process.isRunning)
        XCTAssertEqual(stubborn.process.terminationStatus, SIGTERM)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5, "quit must not hang on a stuck child")
    }

    func testQuitWithNothingRunningReturnsAtOnce() async throws {
        let children = AppQuitChildren()
        let finished = try spawn(["-c", "exit 0"])
        finished.process.waitUntilExit()
        children.track(finished.process)
        let started = Date()
        await children.stopAll()
        XCTAssertLessThan(Date().timeIntervalSince(started), 1)
    }

    // MARK: - P2-3: the first Play after an update says what it is doing

    func testLaunchRuntimePreparationReportsTheInstall() async throws {
        let fixture = try makeRuntimeFixture()
        let manifest = fixture.home.appendingPathComponent("manifest.json")
        try Data("{}".utf8).write(to: manifest)
        let service = MTPLXRuntimeUpdateService(manifestURL: manifest, environment: fixture.environment)

        // First Play after an update: the install is named.
        let first = Lines()
        _ = try await service.prepareRuntimeForLaunch { first.append($0) }
        XCTAssertEqual(first.snapshot, ["Checking MTPLX runtime", "Installing MTPLX runtime"])

        // Every later Play: only the routine check, which stays "Launching".
        let later = Lines()
        _ = try await service.prepareRuntimeForLaunch { later.append($0) }
        XCTAssertEqual(later.snapshot, ["Checking MTPLX runtime"])
    }
}
