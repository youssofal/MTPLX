import XCTest

@testable import MTPLXAppCore

/// The runtime venv is built on the interpreter inside the signed app, so
/// its standard library lives in the bundle. Any app-spawned Python that
/// writes bytecode beside its sources breaks the app's signature.
final class SignedBundleBytecodeTests: XCTestCase {
    func testIsolatedImportProbeNeverWritesBytecode() {
        // `-I` ignores every PYTHON* variable, PYTHONPYCACHEPREFIX and
        // PYTHONDONTWRITEBYTECODE included. Only the flag reaches it.
        let arguments = MTPLXRuntimeBootstrapper.importHealthProbeArguments
        XCTAssertEqual(arguments, ["-I", "-B", "-c", MTPLXRuntimeBootstrapper.importHealthProbeSource])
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
