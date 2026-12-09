import Darwin
import Foundation

// MARK: - AttachedServerVersion
//
// The MTPLX version of a server this app did not start (`mtplx serve` in a
// terminal, a server another copy of the app runs). The app shows such a
// server instead of loading the model twice, and `/health` carries no
// MTPLX version, so an old engine under a new app looked exactly like the
// app's own. The version is read from the server's own command line: the
// `mtplx` it was started from answers `--version` without loading a model.

enum AttachedServerVersion {
    /// The command line of a process of this user, nil when it is gone or
    /// belongs to someone else.
    static func arguments(ofProcess pid: Int32) -> [String]? {
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = 0
        guard sysctl(&mib, 3, nil, &size, nil, 0) == 0, size > MemoryLayout<Int32>.size else {
            return nil
        }
        var buffer = [UInt8](repeating: 0, count: size)
        guard sysctl(&mib, 3, &buffer, &size, nil, 0) == 0 else { return nil }
        // The buffer is the argument count, the executable's path, NUL
        // padding, then each argument NUL-terminated (the environment
        // follows and is never read here).
        let count = Int(buffer.withUnsafeBytes { $0.loadUnaligned(as: Int32.self) })
        var index = MemoryLayout<Int32>.size
        while index < size, buffer[index] != 0 { index += 1 }
        while index < size, buffer[index] == 0 { index += 1 }
        var arguments: [String] = []
        while arguments.count < count, index < size {
            let start = index
            while index < size, buffer[index] != 0 { index += 1 }
            arguments.append(String(decoding: buffer[start..<index], as: UTF8.self))
            index += 1
        }
        return arguments.isEmpty ? nil : arguments
    }

    /// The `mtplx` command a server's command line came from: the script
    /// the interpreter runs (`python /path/bin/mtplx serve`), else the one
    /// beside the interpreter (`/path/bin/python -m ...`). Nil when neither
    /// is an executable file.
    static func executable(forArguments arguments: [String]) -> URL? {
        var candidates = arguments.prefix(2)
            .filter { $0.hasPrefix("/") && URL(fileURLWithPath: $0).lastPathComponent.lowercased() == "mtplx" }
        if let interpreter = arguments.first, interpreter.hasPrefix("/") {
            candidates.append(
                URL(fileURLWithPath: interpreter)
                    .deletingLastPathComponent()
                    .appendingPathComponent("mtplx").path
            )
        }
        return candidates
            .first { FileManager.default.isExecutableFile(atPath: $0) }
            .map { URL(fileURLWithPath: $0) }
    }

    /// The version of the MTPLX that process `pid` runs, nil when it cannot
    /// be told. Runs `mtplx --version`, so call it off the main thread.
    static func version(ofProcess pid: Int32, environment: [String: String]) -> String? {
        guard let arguments = arguments(ofProcess: pid),
              let executable = executable(forArguments: arguments) else { return nil }
        return MTPLXRuntimeUpdateService.runtimeVersion(
            executableURL: executable,
            environment: environment
        )
    }

    /// This app's version, as the runtime floor reads it: nil in a
    /// development run, which has no version to compare against.
    static func appVersion(environment: [String: String]) -> String? {
        if let raw = environment["MTPLX_APP_REQUIRED_RUNTIME_VERSION"], !raw.isEmpty {
            return raw
        }
        guard Bundle.main.bundleURL.pathExtension == "app" else { return nil }
        return Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String
    }

    /// One sentence for the notice about a server started outside the app,
    /// nil when its version is unknown or is the app's own.
    static func notice(serverVersion: String?, appVersion: String?) -> String? {
        guard let server = serverVersion.flatMap(MTPLXSemanticVersion.init),
              let app = appVersion.flatMap(MTPLXSemanticVersion.init),
              server != app
        else { return nil }
        return tr(
            "That server runs MTPLX %@ and this app is %@. To use the app's own engine, stop that server where it was started, then press Play.",
            String(describing: server),
            String(describing: app)
        )
    }
}
