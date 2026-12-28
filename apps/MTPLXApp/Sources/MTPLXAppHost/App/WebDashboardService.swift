import Combine
import Foundation
import MTPLXAppCore

/// The web listener belongs to the app, not to any one model launch.
@MainActor
final class WebDashboardService {
    private let backend: MTPLXBackendStore
    private var changes: AnyCancellable?
    private var task: Task<Void, Never>?
    private var child: Process?

    init(backend: MTPLXBackendStore) {
        self.backend = backend
        changes = backend.$configuration.removeDuplicates {
            $0.keepWebDashboardRunning == $1.keepWebDashboardRunning &&
                $0.webDashboardPort == $1.webDashboardPort &&
                $0.webDashboardLan == $1.webDashboardLan &&
                $0.port == $1.port && $0.apiKey == $1.apiKey && $0.host == $1.host
        }.sink { [weak self] config in
            self?.configure(config)
        }
    }

    func stop() {
        changes = nil
        cancelListener()
    }

    private func cancelListener() {
        task?.cancel()
        task = nil
        if let child, child.isRunning { child.terminate() }
        child = nil
    }

    private func configure(_ config: MTPLXAppConfiguration) {
        cancelListener()
        guard config.keepWebDashboardRunning else { return }
        task = Task { [weak self] in
            while !Task.isCancelled {
                do {
                    try await self?.listen(config)
                } catch {
                    if !Task.isCancelled { NSLog("MTPLX web listener: %@", error.localizedDescription) }
                }
                // During a port change the previous daemon may still be draining.
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private struct Command: Decodable {
        let action: String
        let model: String?
    }

    private func listen(_ config: MTPLXAppConfiguration) async throws {
        let process = Process()
        let output = Pipe()
        let input = Pipe()
        let bin = MTPLXCommandBuilder.appRuntimeBinDirectory()
        process.executableURL = URL(fileURLWithPath: bin).appendingPathComponent("python")
        var arguments = ["-P", "-m", "mtplx.dashboard",
                         "--port", String(MTPLXAppConfiguration.normalizedWebDashboardPort(config.webDashboardPort)),
                         "--engine-port", String(config.port)]
        if config.webDashboardLan {
            arguments += ["--host", "0.0.0.0"]
        }
        if let key = config.apiKey?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty {
            let url = MTPLXCommandBuilder.daemonAPIKeyFileURL().deletingLastPathComponent()
                .appendingPathComponent("web-api-key")
            try MTPLXCommandBuilder.writeDaemonAPIKeyFile(key, to: url)
            arguments += ["--api-key-file", url.path]
        }
        process.environment = MTPLXCommandBuilder.appSubprocessEnvironment(
            environment: ProcessInfo.processInfo.environment
        )
        process.arguments = arguments
        process.standardOutput = output
        process.standardInput = input
        try process.run()
        child = process
        defer {
            if process.isRunning { process.terminate() }
            if child === process { child = nil }
        }
        for try await line in output.fileHandleForReading.bytes.lines {
            try Task.checkCancellation()
            guard let command = try? JSONDecoder().decode(Command.self, from: Data(line.utf8)) else { continue }
            let ok = await perform(command)
            let reply = try JSONSerialization.data(withJSONObject: [
                "ok": ok, "model": backend.configuration.model,
                "state": backend.daemonState.kind.rawValue, "busy": !backend.inFlight.isEmpty
            ])
            try input.fileHandleForWriting.write(contentsOf: reply + Data([10]))
        }
    }

    private func perform(_ command: Command) async -> Bool {
        if command.action == "status" { return true }
        guard !backend.attachedToOutsideServer, backend.inFlight.isEmpty else { return false }
        switch command.action {
        case "stop":
            await backend.stopDaemon()
            await backend.awaitDaemonTeardown()
            return true
        case "start", "restart":
            if let model = command.model, model != backend.configuration.model {
                guard backend.cachedModelReference(forInstalledPath: model) != nil else { return false }
                var next = backend.configuration
                let previous = next.model
                next.model = model
                ModelPickerOverlay.normalizeModelScopedDefaults(&next, previousModel: previous)
                do { try await backend.applyConfiguration(next) } catch { return false }
            } else if command.action == "restart" {
                await backend.stopDaemon()
                await backend.awaitDaemonTeardown()
            }
            if backend.daemonState.kind != .running { await backend.startDaemon(target: nil) }
            return backend.daemonState.kind == .running
        default:
            return false
        }
    }
}
