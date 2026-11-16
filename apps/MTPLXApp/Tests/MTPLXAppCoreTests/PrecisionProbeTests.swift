import Foundation
import XCTest

@testable import MTPLXAppCore

/// The Settings dial offers a position only where `mtplx precision` says it
/// does something for the model on this Mac, and shows a saved position the
/// model does not offer as the one it runs as.
final class PrecisionProbeTests: XCTestCase {
    // `mtplx precision --model ... --json` for the 27B and for Flash-Next
    // on a Mac without tensor units (tests/test_precision_surfaces.py).
    static let dense27B = """
    {"default": "quality", "family": "qwen3_8", "model": "Qwen3.8-27B-MTPLX-Optimized-Speed",
     "tensor_units": false, "positions": [
      {"precision": "quality", "precision_effective": "quality", "history_bits": 16,
       "operand_bits": 16, "lossless": true, "does_something": true},
      {"precision": "balanced", "precision_effective": "balanced", "history_bits": 8,
       "operand_bits": 16, "lossless": false, "does_something": true},
      {"precision": "speed", "precision_effective": "balanced", "history_bits": 8,
       "operand_bits": 16, "lossless": false, "does_something": false}]}
    """
    static let flashNext = """
    {"default": "quality", "family": "qwen4_exp", "model": "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
     "tensor_units": false, "positions": [
      {"precision": "quality", "precision_effective": "quality", "history_bits": 16,
       "operand_bits": 16, "lossless": true, "does_something": true},
      {"precision": "balanced", "precision_effective": "quality", "history_bits": 16,
       "operand_bits": 16, "lossless": true, "does_something": false},
      {"precision": "speed", "precision_effective": "quality", "history_bits": 16,
       "operand_bits": 16, "lossless": true, "does_something": false}]}
    """

    func testOffersOnlyThePositionsThatDoSomethingHere() throws {
        let dense = try XCTUnwrap(PrecisionPositions.decode(Data(Self.dense27B.utf8)))
        XCTAssertEqual(dense.offered.map(\.position), [.quality, .balanced])
        XCTAssertEqual(dense.shown(for: .balanced)?.historyBits, 8)
        // Speed runs as Balanced on the 27B, so a saved Speed shows as Balanced.
        XCTAssertEqual(dense.shown(for: .speed)?.position, .balanced)

        let flash = try XCTUnwrap(PrecisionPositions.decode(Data(Self.flashNext.utf8)))
        XCTAssertEqual(flash.offered.map(\.position), [.quality])
        XCTAssertEqual(flash.shown(for: .balanced)?.position, .quality)

        XCTAssertNil(PrecisionPositions.decode(Data("usage: mtplx ...".utf8)))
        XCTAssertNil(PrecisionPositions.decode(Data(#"{"positions": []}"#.utf8)))
    }

    func testProbeAsksTheRuntimeAboutTheSelectedModel() async throws {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("precision-probe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let executable = folder.appendingPathComponent("mtplx")
        try Data("#!/bin/sh\nexit 0\n".utf8).write(to: executable)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: executable.path)

        let asked = LockedArguments()
        let probe = PrecisionProbe(
            processEnvironment: ["PATH": folder.path, "MTPLX_APP_DISABLE_STANDARD_PATHS": "1"],
            runner: { _, arguments in
                asked.set(arguments)
                return (0, Data(Self.dense27B.utf8), Data())
            }
        )
        let positions = await probe.positions(model: "/models/qwen27b")
        XCTAssertEqual(asked.get(), ["precision", "--model", "/models/qwen27b", "--json"])
        XCTAssertEqual(positions?.offered.count, 2)

        let failing = PrecisionProbe(
            processEnvironment: ["PATH": folder.path, "MTPLX_APP_DISABLE_STANDARD_PATHS": "1"],
            runner: { _, _ in (2, Data(), Data("unknown command".utf8)) }
        )
        let none = await failing.positions(model: "/models/qwen27b")
        XCTAssertNil(none)
    }
}

private final class LockedArguments: @unchecked Sendable {
    private let lock = NSLock()
    private var value: [String] = []
    func set(_ arguments: [String]) { lock.lock(); value = arguments; lock.unlock() }
    func get() -> [String] { lock.lock(); defer { lock.unlock() }; return value }
}
