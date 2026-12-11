import Foundation

public enum MetricsConnectionState: Equatable, Sendable {
    case idle
    case connecting
    case open
    case reconnecting(Int)
    case failed(String)
}

public enum MetricsStreamEvent: Equatable, Sendable {
    case snapshot(DashboardSnapshot)
    case progress(DynamicObject)
    case completed(DynamicObject)
    case newMaxTPS(DynamicObject)
    case thermal(DynamicObject)
    case prefill(DynamicObject)
    case raw(name: String, payload: DynamicObject)
}

public struct SSEMessage: Equatable, Sendable {
    public var event: String
    public var data: String

    public init(event: String, data: String) {
        self.event = event
        self.data = data
    }
}

/// Incremental SSE framing: feed bytes, get complete messages. Two
/// compares and an array append per byte - replaces the per-byte
/// Data.append + delimiter rescan + whole-event Foundation re-split
/// that burned ~15% of a core at the 10 Hz snapshot rate (2026-08-17
/// field regression). NOT built on `AsyncLineSequence`: that SKIPS
/// blank lines (verified 2026-08-17), and the blank line IS the SSE
/// message boundary. CR is dropped, matching the historical
/// "\r\n" -> "\n" normalization.
public struct SSELineAccumulator: Sendable {
    private var line: [UInt8] = []
    private var event = "message"
    private var dataLines: [String] = []

    public init() {
        line.reserveCapacity(1024)
    }

    public mutating func consume(_ byte: UInt8) -> SSEMessage? {
        if byte == 0x0D { return nil }
        if byte != 0x0A {
            line.append(byte)
            return nil
        }
        if line.isEmpty {
            // Blank line: one complete SSE message.
            defer {
                event = "message"
                dataLines.removeAll(keepingCapacity: true)
            }
            guard !dataLines.isEmpty else { return nil }
            return SSEMessage(event: event, data: dataLines.joined(separator: "\n"))
        }
        let text = String(decoding: line, as: UTF8.self)
        line.removeAll(keepingCapacity: true)
        if text.hasPrefix(":") { return nil }
        if text.hasPrefix("event:") {
            event = String(text.dropFirst("event:".count))
                .trimmingCharacters(in: .whitespaces)
        } else if text.hasPrefix("data:") {
            dataLines.append(
                String(text.dropFirst("data:".count))
                    .trimmingCharacters(in: .whitespaces)
            )
        }
        return nil
    }
}

public struct SSEParser: Sendable {
    public init() {}

    public func parse(_ text: String) -> [SSEMessage] {
        text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .components(separatedBy: "\n\n")
            .compactMap(parseBlock)
    }

    private func parseBlock(_ block: String) -> SSEMessage? {
        var event = "message"
        var dataLines: [String] = []
        for line in block.split(separator: "\n", omittingEmptySubsequences: false) {
            if line.hasPrefix(":") { continue }
            if line.hasPrefix("event:") {
                event = String(line.dropFirst("event:".count)).trimmingCharacters(in: .whitespaces)
            } else if line.hasPrefix("data:") {
                dataLines.append(String(line.dropFirst("data:".count)).trimmingCharacters(in: .whitespaces))
            }
        }
        guard !dataLines.isEmpty else { return nil }
        return SSEMessage(event: event, data: dataLines.joined(separator: "\n"))
    }
}

public final class MetricsStreamClient: Sendable {
    private let apiClient: MTPLXAPIClient
    private let decoder = JSONDecoder()
    private let parser = SSEParser()
    private let reconnectDelayNanoseconds: @Sendable (Int) -> UInt64

    public convenience init(apiClient: MTPLXAPIClient) {
        self.init(
            apiClient: apiClient,
            reconnectDelayNanoseconds: { attempt in
                UInt64(Self.reconnectDelaySeconds(forAttempt: attempt) * 1_000_000_000)
            }
        )
    }

    init(
        apiClient: MTPLXAPIClient,
        reconnectDelayNanoseconds: @escaping @Sendable (Int) -> UInt64
    ) {
        self.apiClient = apiClient
        self.reconnectDelayNanoseconds = reconnectDelayNanoseconds
    }

    static func reconnectDelaySeconds(forAttempt attempt: Int) -> TimeInterval {
        let clampedAttempt = max(1, min(attempt, 5))
        return min(30, Double(1 << clampedAttempt))
    }

    public func decode(message: SSEMessage) throws -> MetricsStreamEvent {
        let data = Data(message.data.utf8)
        if message.event == "snapshot" {
            return .snapshot(try decoder.decode(DashboardSnapshot.self, from: data))
        }
        let payload = try decoder.decode(DynamicObject.self, from: data)
        switch message.event {
        case "progress":
            return .progress(payload)
        case "completed":
            return .completed(payload)
        case "new_max_tps":
            return .newMaxTPS(payload)
        case "thermal":
            return .thermal(payload)
        case "prefill":
            return .prefill(payload)
        default:
            return .raw(name: message.event, payload: payload)
        }
    }

    public func connect(
        snapshotIntervalMs: Int,
        onState: @escaping @Sendable (MetricsConnectionState) async -> Void,
        onEvent: @escaping @Sendable (MetricsStreamEvent) async -> Void
    ) async {
        await onState(.connecting)
        var attempt = 0
        while !Task.isCancelled {
            do {
                let request = makeRequest(snapshotIntervalMs: snapshotIntervalMs)
                let delegate = URLSessionChunkStreamDelegate()
                let (response, chunks) = try await delegate.start(
                    session: apiClient.session,
                    request: request
                )
                guard let http = response as? HTTPURLResponse else {
                    throw MTPLXAPIClientError.invalidResponse
                }
                guard (200..<300).contains(http.statusCode) else {
                    if http.statusCode == 401 || http.statusCode == 403 {
                        await onState(.failed("Metrics stream rejected the app API key. Update Settings or restart MTPLX with the same key."))
                        return
                    }
                    throw MTPLXAPIClientError.httpStatus(http.statusCode, "")
                }
                var openedStream = false
                var accumulator = SSELineAccumulator()
                for try await chunk in chunks {
                    if Task.isCancelled { return }
                    var decoded: [MetricsStreamEvent] = []
                    for byte in chunk {
                        if let message = accumulator.consume(byte) {
                            decoded.append(try decode(message: message))
                        }
                    }
                    if !decoded.isEmpty && !openedStream {
                        // Only promote the stream to .open and reset backoff
                        // after the first SSE frame decodes cleanly; a 200
                        // followed by an undecodable payload must keep
                        // exponential backoff instead of spinning a reconnect
                        // storm (#753).
                        openedStream = true
                        attempt = 0
                        await onState(.open)
                    }
                    for event in decoded {
                        if Task.isCancelled { return }
                        await onEvent(event)
                    }
                }
                // The server ended the stream. If at least one event decoded,
                // report the drop and reconnect promptly so the app can verify
                // who answers when the stream returns (#528). If the server
                // closed HTTP 200 without a single decoded event, back off.
                if Task.isCancelled { return }
                if openedStream {
                    await onState(.reconnecting(attempt + 1))
                } else {
                    attempt += 1
                    await onState(.reconnecting(attempt))
                    try? await Task.sleep(nanoseconds: reconnectDelayNanoseconds(attempt))
                }
            } catch {
                if Task.isCancelled { return }
                attempt += 1
                await onState(.reconnecting(attempt))
                try? await Task.sleep(nanoseconds: reconnectDelayNanoseconds(attempt))
            }
        }
    }

    func makeRequest(snapshotIntervalMs: Int) -> URLRequest {
        var request = URLRequest(
            url: apiClient.metricsStreamURL(snapshotIntervalMs: snapshotIntervalMs)
        )
        request.httpMethod = "GET"
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("no-cache", forHTTPHeaderField: "Cache-Control")
        if let auth = apiClient.authorizationHeader {
            request.setValue(auth, forHTTPHeaderField: "Authorization")
        }
        return request
    }
}

// Internal so sibling SSE clients in MTPLXAppCore (e.g.
// BenchmarkStreamClient) can share the trailing-delimiter trick. The
// implementation never traps because we range-check `count` first.
extension Data {
    var hasSSEDelimiterSuffix: Bool {
        (count >= 2 && self[count - 2] == 0x0A && self[count - 1] == 0x0A)
            || (count >= 4
                && self[count - 4] == 0x0D
                && self[count - 3] == 0x0A
                && self[count - 2] == 0x0D
                && self[count - 1] == 0x0A)
    }
}

/// Chunked `URLSessionDataDelegate` stream that delivers whole OS socket `Data`
/// chunks instead of per-byte `URLSession.AsyncBytes` iteration, avoiding
/// ~100k async `.next()` suspensions/sec at 400+ tok/s while remaining 100%
/// compatible with `URLProtocol` test configurations on `session`.
final class URLSessionChunkStreamDelegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var responseContinuation: CheckedContinuation<URLResponse, Error>?
    private var receivedResponse: URLResponse?
    private var finishedError: Error?
    private var didComplete = false
    private var chunkContinuation: AsyncThrowingStream<Data, Error>.Continuation?
    private var bufferedChunks: [Data] = []
    private var task: URLSessionDataTask?

    func start(
        session: URLSession,
        request: URLRequest
    ) async throws -> (URLResponse, AsyncThrowingStream<Data, Error>) {
        let dataTask = session.dataTask(with: request)
        dataTask.delegate = self
        lock.withLock {
            task = dataTask
        }

        let stream = AsyncThrowingStream<Data, Error> { continuation in
            let (pending, done, err) = self.lock.withLock { () -> ([Data], Bool, Error?) in
                self.chunkContinuation = continuation
                let buffered = self.bufferedChunks
                self.bufferedChunks.removeAll(keepingCapacity: false)
                return (buffered, self.didComplete, self.finishedError)
            }
            for chunk in pending {
                continuation.yield(chunk)
            }
            if done {
                if let err { continuation.finish(throwing: err) }
                else { continuation.finish() }
            }
            continuation.onTermination = { [weak self] _ in
                self?.cancelTask()
            }
        }

        let response = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (cont: CheckedContinuation<URLResponse, Error>) in
                let immediateResult: Result<URLResponse, Error>? = lock.withLock {
                    if let existing = receivedResponse {
                        return .success(existing)
                    }
                    if didComplete {
                        return .failure(finishedError ?? URLError(.cancelled))
                    }
                    responseContinuation = cont
                    return nil
                }
                if let immediateResult {
                    cont.resume(with: immediateResult)
                } else {
                    dataTask.resume()
                }
            }
        } onCancel: {
            self.cancelTask()
        }
        return (response, stream)
    }

    private func cancelTask() {
        lock.lock()
        let active = task
        task = nil
        lock.unlock()
        active?.cancel()
    }

    func urlSession(
        _ session: URLSession,
        dataTask: URLSessionDataTask,
        didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        lock.lock()
        receivedResponse = response
        let cont = responseContinuation
        responseContinuation = nil
        lock.unlock()
        cont?.resume(returning: response)
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard !data.isEmpty else { return }
        lock.lock()
        let cont = chunkContinuation
        if cont == nil {
            bufferedChunks.append(data)
        }
        lock.unlock()
        cont?.yield(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        didComplete = true
        finishedError = error
        let respCont = responseContinuation
        responseContinuation = nil
        let chunkCont = chunkContinuation
        chunkContinuation = nil
        self.task = nil
        lock.unlock()
        if let respCont {
            respCont.resume(throwing: error ?? URLError(.unknown))
        }
        if let chunkCont {
            if let error {
                chunkCont.finish(throwing: error)
            } else {
                chunkCont.finish()
            }
        }
    }
}
