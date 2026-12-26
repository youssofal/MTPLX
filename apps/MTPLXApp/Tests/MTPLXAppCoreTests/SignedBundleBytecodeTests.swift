import XCTest

@testable import MTPLXAppCore

/// The runtime venv is built on the interpreter inside the signed app, so
/// its standard library lives in the bundle. Any app-spawned Python that
/// writes bytecode beside its sources breaks the app's signature.
final class SignedBundleBytecodeTests: XCTestCase {
    /// `-I` ignores every PYTHON* variable, PYTHONPYCACHEPREFIX included.
    /// Only an option on the command line reaches an isolated check.
    func testIsolatedChecksKeepTheirBytecodeOutsideTheBundle() {
        let options = MTPLXRuntimeBootstrapper.isolatedPythonOptions(environment: [
            "HOME": "/Users/tester",
            "PYTHONPYCACHEPREFIX": "/Applications/MTPLX.app/Contents/Resources/PythonRuntime/cache",
        ])
        XCTAssertEqual(options, ["-I", "-X", "pycache_prefix=/Users/tester/Library/Caches/MTPLX/PythonBytecode"])
    }

    /// The same with a real interpreter: a check run twice writes beside
    /// none of its sources and finds its bytecode the second time.
    func testAnIsolatedCheckWritesNothingBesideItsSources() throws {
        let python = URL(fileURLWithPath: "/usr/bin/python3")
        try XCTSkipUnless(FileManager.default.isExecutableFile(atPath: python.path), "no Python on this Mac")
        let home = FileManager.default.temporaryDirectory.appendingPathComponent("isolated-check-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: home) }
        let library = home.appendingPathComponent("MTPLX.app/library")
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)
        try "value = 1\n".write(to: library.appendingPathComponent("part.py"), atomically: true, encoding: .utf8)

        let check = Process()
        check.executableURL = python
        check.arguments = MTPLXRuntimeBootstrapper.isolatedPythonOptions(environment: ["HOME": home.path])
            + ["-c", "import sys; sys.path.insert(0, sys.argv[1]); import part", library.path]
        try check.run()
        check.waitUntilExit()

        XCTAssertEqual(check.terminationStatus, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: library.path), ["part.py"])
        let kept = FileManager.default.enumerator(atPath: home.appendingPathComponent("Library/Caches/MTPLX/PythonBytecode").path)?
            .compactMap { $0 as? String }.filter { $0.contains("part.") && $0.hasSuffix(".pyc") }
        XCTAssertEqual(kept?.count, 1)
    }

    func testEveryOtherAppPythonCachesBytecodeOutsideTheBundle() throws {
        let environment = MTPLXCommandBuilder.appSubprocessEnvironment(environment: [
            "HOME": "/Users/tester",
            "PYTHONPYCACHEPREFIX": "/Applications/MTPLX.app/Contents/Resources/PythonRuntime/cache",
        ])
        let prefix = try XCTUnwrap(environment["PYTHONPYCACHEPREFIX"])
        XCTAssertEqual(prefix, "/Users/tester/Library/Caches/MTPLX/PythonBytecode")
        XCTAssertFalse(prefix.contains(".app/"))
    }
}
