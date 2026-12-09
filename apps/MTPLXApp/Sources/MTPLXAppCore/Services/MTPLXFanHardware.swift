import Foundation
import IOKit

// MARK: - MTPLXFanHardware
//
// How many fans this Mac has, asked of the Mac itself. A fanless Mac (every
// MacBook Air on Apple silicon so far) has nothing for Max or Overdrive to
// pin, and a launch that requires the pinned fans never starts there. The
// answer is the SMC's own fan count, the figure the engine reads too, so no
// list of chips or model names has to be kept current: a fanless Mac that
// ships after this build is recognized the day it ships.

public enum MTPLXFanHardware {
    /// Test override, like `MTPLX_APP_TEST_PHYSICAL_MEMORY_BYTES`.
    static let testFanCountKey = "MTPLX_APP_TEST_FAN_COUNT"

    /// The number of fans, or nil when the Mac does not say. Nil is never
    /// read as fanless: an unreadable count keeps every cooling tier.
    public static func fanCount(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int? {
        if let raw = environment[testFanCountKey]?.trimmingCharacters(in: .whitespacesAndNewlines),
           let count = Int(raw), count >= 0 {
            return count
        }
        return hostFanCount
    }

    /// True only when the Mac reports zero fans.
    public static func isFanless(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        fanCount(environment: environment) == 0
    }

    /// This process's answer, for views that ask on every redraw.
    public static let hostIsFanless: Bool = isFanless()

    /// Read once: the count cannot change while the app runs. A test run
    /// never touches AppleSMC and never depends on its host.
    private static let hostFanCount: Int? =
        MTPLXBackendStore.isRunningUnderXCTest ? nil : readSMCFanCount()

    // The AppleSMC user client takes one 80-byte request and answers with
    // one of the same shape. The fields used here sit at these offsets.
    private static let requestSize = 80
    private static let keyOffset = 0
    private static let dataSizeOffset = 28
    private static let resultOffset = 40
    private static let commandOffset = 42
    private static let bytesOffset = 48
    private static let handleRequestSelector: UInt32 = 2
    private static let commandReadKeyInfo: UInt8 = 9
    private static let commandReadBytes: UInt8 = 5

    /// The SMC's `FNum` key: a single byte holding the fan count.
    private static func readSMCFanCount() -> Int? {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        var connection: io_connect_t = 0
        guard IOServiceOpen(service, mach_task_self_, 0, &connection) == kIOReturnSuccess else {
            return nil
        }
        defer { IOServiceClose(connection) }

        let key = "FNum".utf8.reduce(UInt32(0)) { ($0 << 8) | UInt32($1) }
        guard let info = call(connection, key: key, command: commandReadKeyInfo, dataSize: 0) else {
            return nil
        }
        let dataSize = info.withUnsafeBytes {
            $0.loadUnaligned(fromByteOffset: dataSizeOffset, as: UInt32.self)
        }
        guard dataSize == 1,
              let value = call(connection, key: key, command: commandReadBytes, dataSize: dataSize)
        else { return nil }
        return Int(value[bytesOffset])
    }

    /// One request to the SMC. Nil when the call fails or the SMC reports
    /// an error for the key.
    private static func call(
        _ connection: io_connect_t,
        key: UInt32,
        command: UInt8,
        dataSize: UInt32
    ) -> [UInt8]? {
        var input = [UInt8](repeating: 0, count: requestSize)
        input.withUnsafeMutableBytes {
            $0.storeBytes(of: key, toByteOffset: keyOffset, as: UInt32.self)
            $0.storeBytes(of: dataSize, toByteOffset: dataSizeOffset, as: UInt32.self)
        }
        input[commandOffset] = command
        var output = [UInt8](repeating: 0, count: requestSize)
        var outputSize = requestSize
        let status = IOConnectCallStructMethod(
            connection, handleRequestSelector, input, requestSize, &output, &outputSize
        )
        guard status == kIOReturnSuccess, output[resultOffset] == 0 else { return nil }
        return output
    }
}
