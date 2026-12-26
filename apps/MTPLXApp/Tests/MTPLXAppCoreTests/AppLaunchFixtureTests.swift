import Foundation
import XCTest

@testable import MTPLXAppCore

/// The app's real launches, for the comparison with the command line.
///
/// `tests/test_app_cli_parity.py` starts MTPLX the way the app does, with `mtplx start` and with bare `mtplx serve`,
/// each up to the moment the server would run, and compares what the server is given. The app's part comes from here:
/// `MTPLXCommandBuilder` builds the launch of every main pack for every launch target, on a Mac whose settings nobody
/// has touched, and the result has to be the one in `tests/fixtures/app_launches.json`. After a change of the builder
/// write it again (`MTPLX_WRITE_APP_LAUNCH_FIXTURE=1 swift test --filter AppLaunchFixtureTests`) and run the Python test.
final class AppLaunchFixtureTests: XCTestCase {
    private struct Launch: Codable, Equatable {
        let target: String
        let argv: String
        let environment: [String: String]
        var packs: [String]
    }

    private let fixtures: URL = {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<5 { root.deleteLastPathComponent() }
        return root.appendingPathComponent("tests/fixtures")
    }()

    private var home: URL!

    override func setUpWithError() throws {
        home = FileManager.default.temporaryDirectory.appendingPathComponent("mtplx-app-launches-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: home)
    }

    /// The main packs as a download leaves them: their JSON files as published, less what repeats per layer.
    private func layDownPacks() throws -> [String: URL] {
        let data = try Data(contentsOf: fixtures.appendingPathComponent("main_packs.json"))
        let packs = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: [String: Any]])
        var folders: [String: URL] = [:]
        for (name, files) in packs {
            let folder = home.appendingPathComponent(".mtplx/models/Youssofal--\(name)", isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for (file, content) in files where file.hasSuffix(".json") {
                try JSONSerialization.data(withJSONObject: content).write(to: folder.appendingPathComponent(file))
            }
            for file in ["model.safetensors", "mtp.safetensors", "tokenizer.json"] {
                try Data([1]).write(to: folder.appendingPathComponent(file))
            }
            folders[name] = folder
        }
        return folders
    }

    private func builder(memoryGiB: UInt64) throws -> MTPLXCommandBuilder {
        let bin = home.appendingPathComponent("bin", isDirectory: true)
        let mtplx = bin.appendingPathComponent("mtplx")
        if !FileManager.default.fileExists(atPath: mtplx.path) {
            try FileManager.default.createDirectory(at: bin, withIntermediateDirectories: true)
            try "#!/bin/sh\nexit 0\n".write(to: mtplx, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: mtplx.path)
        }
        return MTPLXCommandBuilder(
            environment: [
                "PATH": bin.path,
                "HOME": home.path,
                "MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES": String(memoryGiB << 30),
            ],
            arguments: ["MTPLX"]
        )
    }

    private func launches(memoryGiB: UInt64, packs: [String: URL]) throws -> [Launch] {
        let builder = try builder(memoryGiB: memoryGiB)
        var found: [Launch] = []
        for target in LaunchTarget.allCases {
            for (name, folder) in packs.sorted(by: { $0.key < $1.key }) {
                let command = try builder.buildServeCommand(
                    configuration: MTPLXAppConfiguration(model: folder.path), target: target, launchID: "a-launch"
                )
                func stable(_ word: String) -> String {
                    word.replacingOccurrences(of: folder.path, with: "$PACK").replacingOccurrences(of: home.path, with: "$HOME")
                }
                let argv = command.arguments.map(stable).joined(separator: " ")
                // Less what belongs to this Mac: folders and process numbers.
                let ofThisMac: Set = ["HOME", "PATH", "PYTHONPYCACHEPREFIX", "MTPLX_APP_PARENT_PID"]
                let environment = command.environment
                    .filter { !ofThisMac.contains($0.key) && !$0.key.hasPrefix("MTPLX_APP_TEST_") }
                    .mapValues(stable)
                if let same = found.firstIndex(where: {
                    $0.target == target.rawValue && $0.argv == argv && $0.environment == environment
                }) {
                    found[same].packs.append(name)
                } else {
                    found.append(Launch(target: target.rawValue, argv: argv, environment: environment, packs: [name]))
                }
            }
        }
        return found
    }

    func testTheAppsLaunchesAreTheOnesTheEngineTestReads() throws {
        let packs = try layDownPacks()
        let built = try launches(memoryGiB: 128, packs: packs)
        for launch in built {
            XCTAssertFalse(launch.argv.contains("--unsafe-force-unverified"), "\(launch.packs) are official packs")
        }
        // The app leaves what depends on this Mac's memory to the engine: the launch is the same on a small one.
        for memory: UInt64 in [16, 36, 64] {
            XCTAssertEqual(try launches(memoryGiB: memory, packs: packs), built, "\(memory) GB")
        }
        let fixture = fixtures.appendingPathComponent("app_launches.json")
        if ProcessInfo.processInfo.environment["MTPLX_WRITE_APP_LAUNCH_FIXTURE"] == "1" {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            try (encoder.encode(built) + Data("\n".utf8)).write(to: fixture)
            return
        }
        let stored = try JSONDecoder().decode([Launch].self, from: Data(contentsOf: fixture))
        XCTAssertEqual(stored, built, "write the fixture again with MTPLX_WRITE_APP_LAUNCH_FIXTURE=1, then run tests/test_app_cli_parity.py")
    }

    /// Pi and Hermes ask for a depth policy. A model measured at a fixed depth takes none from them; these are the packs
    /// of such models that the fixture leaves out.
    func testClientsBringNoDepthPolicyToAModelWithAFixedDepth() throws {
        let builder = try builder(memoryGiB: 64)
        func policy(_ model: String, _ target: LaunchTarget) throws -> String? {
            MTPLXCommandBuilder.flagValue("--adaptive-policy", in: try builder.buildServeCommand(
                configuration: MTPLXAppConfiguration(model: "/models/\(model)"), target: target, launchID: "a-launch"
            ).arguments)
        }
        for target: LaunchTarget in [.pi, .hermes] {
            for model in [
                "Qwen3.6-35B-A3B-MTPLX-Optimized-Speed-FP16",
                "Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
                "Qwen3.6-35B-A3B-MTPLX-Optimized-Balance-FP16",
                "Mistral-5-Nano-MTPLX-Optimized-Speed",
            ] {
                XCTAssertNil(try policy(model, target), "\(model) from \(target)")
            }
            XCTAssertEqual(try policy("Qwen3.6-27B-MTPLX-Optimized-Speed", target), "expected_value")
        }
    }
}
