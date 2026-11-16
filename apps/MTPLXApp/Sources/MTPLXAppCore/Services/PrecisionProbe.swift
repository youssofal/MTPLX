import Foundation

// MARK: - PrecisionProbe
//
// What each speed and quality position does for one model on this Mac, read
// from `mtplx precision --model M --json`: the same resolution the server
// runs when it starts (mtplx/precision.py), without loading the model. The
// Settings dial offers a position only where it does something here, so a
// card cannot promise a trade the engine would not make.

/// The dial's positions for one model on this Mac.
public struct PrecisionPositions: Equatable, Sendable {
    public struct Position: Equatable, Sendable {
        /// The position as asked for.
        public var position: MTPLXPrecision
        /// What it runs as here: Speed runs as Balanced until a family has
        /// an 8-bit operand kernel, and a model without an 8-bit attention
        /// history runs Balanced as Quality.
        public var effective: MTPLXPrecision
        public var doesSomething: Bool
        /// Attention history (the KV cache) width in bits.
        public var historyBits: Int
        /// Wide matrix operand width in bits.
        public var operandBits: Int
        /// The model's full output, the same tokens as Quality.
        public var lossless: Bool

        public init(
            position: MTPLXPrecision,
            effective: MTPLXPrecision,
            doesSomething: Bool,
            historyBits: Int,
            operandBits: Int,
            lossless: Bool
        ) {
            self.position = position
            self.effective = effective
            self.doesSomething = doesSomething
            self.historyBits = historyBits
            self.operandBits = operandBits
            self.lossless = lossless
        }
    }

    public var model: String
    public var positions: [Position]

    public init(model: String, positions: [Position]) {
        self.model = model
        self.positions = positions
    }

    /// Quality, then each other position that does something on this model.
    public var offered: [Position] {
        positions.filter { $0.position == .quality || $0.doesSomething }
    }

    /// The position a saved choice runs as here, for the control to show.
    public func shown(for saved: MTPLXPrecision) -> Position? {
        guard let asked = positions.first(where: { $0.position == saved }) else {
            return positions.first { $0.position == .quality }
        }
        if offered.contains(asked) { return asked }
        return offered.first { $0.position == asked.effective } ?? offered.first
    }

    /// Reads `mtplx precision --json`. Nil for anything else.
    public static func decode(_ data: Data) -> PrecisionPositions? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = object["positions"] as? [[String: Any]]
        else { return nil }
        let positions = rows.compactMap { row -> Position? in
            guard let asked = (row["precision"] as? String).flatMap(MTPLXPrecision.init(rawValue:)),
                  let historyBits = row["history_bits"] as? Int,
                  let operandBits = row["operand_bits"] as? Int
            else { return nil }
            return Position(
                position: asked,
                effective: MTPLXPrecision(rawValue: row["precision_effective"] as? String ?? "") ?? asked,
                doesSomething: row["does_something"] as? Bool ?? false,
                historyBits: historyBits,
                operandBits: operandBits,
                lossless: row["lossless"] as? Bool ?? false
            )
        }
        guard !positions.isEmpty else { return nil }
        return PrecisionPositions(model: object["model"] as? String ?? "", positions: positions)
    }
}

public struct PrecisionProbe: Sendable {
    private let processEnvironment: [String: String]
    private let runner: @Sendable (URL, [String]) async throws -> (Int32, Data, Data)

    public init(
        processEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        runner: (@Sendable (URL, [String]) async throws -> (Int32, Data, Data))? = nil
    ) {
        self.processEnvironment = processEnvironment
        self.runner = runner ?? { executable, arguments in
            try await HardwareInspector.defaultRunner(executable: executable, arguments: arguments)
        }
    }

    /// Nil when the runtime is missing or predates the dial (no `mtplx
    /// precision`): the Settings row then says it cannot tell yet.
    public func positions(model: String) async -> PrecisionPositions? {
        guard !model.isEmpty,
              let executable = try? MTPLXCommandBuilder.resolveInstalledExecutable(
                  environment: processEnvironment
              ),
              let (status, stdout, _) = try? await runner(
                  executable, ["precision", "--model", model, "--json"]
              ),
              status == 0
        else { return nil }
        return PrecisionPositions.decode(stdout)
    }
}
