import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// Five agents wrote 158 tok/s together on 25 December, and the dial, its
/// caption and the menu bar showed one of them: 30. The engine says what they
/// write together (`together_tok_s`) and which of them write now (`writing`).
@MainActor
final class SeveralAgentsTests: XCTestCase {
    private var store: MTPLXBackendStore!

    override func setUp() async throws {
        L10n.activate(.english)
        let settings = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).json")
        store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(),
            settingsStore: MTPLXSettingsStore(settingsURL: settings),
            localFanRestorer: { true }, localFanAutoVerifier: { true }
        )
    }

    private func request(_ id: String, writing: Bool?, tokens: Int = 0, read: Int? = nil) throws -> InFlightRequest {
        let said = writing.map { #","writing":\#($0)"# } ?? ""
        let prompt = read.map { #"{"phase":"chunk","tokens_done":\#($0),"tokens_total":10000}"# } ?? "null"
        return try JSONDecoder().decode(InFlightRequest.self, from: Data("""
        {"request_id":"\(id)","started_s":1,"age_s":1,"prompt_preview":"","cancelled":false,
         "last_progress":{"completion_tokens":\(tokens),"together_tok_s":158},"prefill_state":\(prompt)\(said)}
        """.utf8))
    }

    private func atWork(_ requests: [InFlightRequest]) throws {
        var snapshot = try JSONDecoder().decode(DashboardSnapshot.self, from: Data("""
        {"ts":1,"model_id":"m","profile":{},"context_window":1048576,"active_requests":0,"in_flight":[],"recent":[],
         "rolling":{"window_s":300,"count":0,"history":[],"live_history":[],"sticky_all_time_max":0},
         "lifetime":{"started_at_s":0,"uptime_s":1,"prompt_tokens_total":0,"completion_tokens_total":0,
                     "cached_tokens_total":0,"tokens_total":0,"requests_total":0,"cancelled_total":0},
         "sessions":{"sessions":[],"count":0},"session_bank":{},"mem":{"ok":true},"machine":{},"uptime_s":1,"settings":{}}
        """.utf8))
        snapshot.inFlight = requests
        snapshot.activeRequests = requests.count
        store.applyMetricsEventForTesting(.snapshot(snapshot))
    }

    private func writes(_ id: String, own: Double, together: Double?, cached: Double = 0) {
        store.applyMetricsEventForTesting(.progress(DynamicObject(values: ["progress": .object([
            "request_id": .string(id), "completion_tokens": .number(200), "cached_tokens": .number(cached),
            "decode_tok_s": .number(own), "decode_phase": .string("answer"), "phase_tok_s": .number(own),
            "together_tok_s": together.map(JSONValue.number) ?? .null,
        ])])))
    }

    private func ends(_ id: String, own: Double, together: Double?) {
        var row: [String: JSONValue] = [
            "request_id": .string(id), "decode_tok_s": .number(own), "completion_tokens": .number(400), "finish_reason": .string("stop"),
        ]
        row["together_tok_s"] = together.map(JSONValue.number)
        store.applyMetricsEventForTesting(.completed(DynamicObject(values: ["envelope": .object(row)])))
    }

    func testTheDialShowsWhatTheyWriteTogether() throws {
        try atWork([request("a", writing: true, tokens: 200), request("b", writing: true, tokens: 200)])
        writes("a", own: 31, together: 158)
        XCTAssertEqual(store.headlineDecode, .live(158))
        writes("b", own: 30, together: 157)
        XCTAssertEqual(store.headlineDecode, .live(157))
        // One is done and the other goes on: the dial is not a finished turn's.
        ends("a", own: 31, together: 150)
        XCTAssertEqual(store.headlineDecode, .live(157))
        // Alone, it shows its own speed again.
        try atWork([request("b", writing: true, tokens: 300)])
        writes("b", own: 92, together: nil)
        XCTAssertEqual(store.headlineDecode, .live(92))
        ends("b", own: 60, together: 120)
        XCTAssertEqual(store.headlineDecode.value, 120)
        XCTAssertTrue(store.headlineDecode.isHeld)
    }

    func testTheTilesStayWithOneRequestUntilItEnds() throws {
        try atWork([request("a", writing: true, tokens: 200), request("b", writing: true, tokens: 200)])
        writes("a", own: 31, together: 158, cached: 1_000)
        let generation = store.metricsRequestGeneration
        writes("b", own: 30, together: 158, cached: 90_000)
        writes("a", own: 31, together: 158, cached: 1_000)
        XCTAssertEqual(store.latest?.values["request_id"]?.stringValue, "a")
        XCTAssertEqual(store.smoothedMetrics.cachedTokens, 1_000)
        XCTAssertEqual(store.metricsRequestGeneration, generation)
        ends("a", own: 31, together: 158)
        writes("b", own: 30, together: 158, cached: 90_000)
        XCTAssertEqual(store.latest?.values["request_id"]?.stringValue, "b")
        XCTAssertEqual(store.smoothedMetrics.cachedTokens, 90_000)
    }

    func testTheDialsSayHowManyWrite() throws {
        let reading = try request("e", writing: false, read: 4_000)
        let four = try ["a", "b", "c", "d"].map { try request($0, writing: true, tokens: 200) }
        func caption(_ inFlight: [InFlightRequest]) -> String? {
            HeroDecodeCaption(
                headlineDecode: .live(158), isLiveDecode: true, hasRealRequest: false, rolling: nil, inFlight: inFlight
            ).statusSubtitle
        }
        XCTAssertEqual(caption(four + [reading]), "4 of 5 writing")
        XCTAssertEqual(caption([four[0]]), "live decode")
        XCTAssertEqual((four + [reading]).togetherTokS, 158)

        let menuBar = MenuBarReadout.reading(decode: .live(158), state: .running, inFlight: four + [reading])
        XCTAssertEqual(menuBar.decodeTokS, 158)
        XCTAssertNil(menuBar.prefillPercent)
    }

    /// The record climbs with the dial while they write. One toast at the end, not one a second.
    func testARecordTheySetTogetherIsAnnouncedOnce() throws {
        let rolling = try JSONDecoder().decode(RollingMetrics.self, from: Data(
            #"{"window_s":300,"count":1,"max":165,"history":[],"live_history":[],"sticky_all_time_max":191}"#.utf8
        ))
        let two = try ["a", "b"].map { try request($0, writing: true, tokens: 200) }
        XCTAssertNil(NewMaxToast.record(rolling, inFlight: two))
        XCTAssertEqual(NewMaxToast.record(rolling, inFlight: [two[0], try request("b", writing: false, tokens: 200)]), 191)
        XCTAssertEqual(NewMaxToast.record(rolling, inFlight: []), 191)
        XCTAssertEqual(DecodeChartSummary(rolling: rolling).allTimeMax, 191)
    }

    /// Five prompts read at once: the dial went 18%, 41%, 24%, 46%, 35%.
    func testTheDialFollowsOnePromptUntilItIsRead() throws {
        func reads(_ id: String, _ done: Double, phase: String = "chunk") {
            store.applyMetricsEventForTesting(.prefill(DynamicObject(values: [
                "request_id": .string(id), "phase": .string(phase), "tokens_done": .number(done), "tokens_total": .number(10_000),
            ])))
        }
        func shown() -> String? { store.prefillStatus?.values["request_id"]?.stringValue }
        reads("a", 100, phase: "started")
        XCTAssertEqual(shown(), "a")
        try atWork([request("a", writing: false, read: 1_800), request("b", writing: false, read: 4_100)])
        reads("b", 4_600)
        XCTAssertEqual(shown(), "a")
        reads("a", 2_400)
        reads("b", 10_000, phase: "completed")
        XCTAssertEqual(store.prefillStatus?.values["tokens_done"]?.doubleValue, 2_400)
        reads("a", 10_000, phase: "completed")
        XCTAssertNil(store.prefillStatus)
    }

    /// While one prompt is read in one piece the others wait: their last speed is over.
    func testAPromptShowsOnlyWhileNobodyWrites() throws {
        let reader = try request("e", writing: false, read: 4_000)
        let waiting = try request("a", writing: false, tokens: 200)
        let menuBar = MenuBarReadout.reading(decode: .live(158), state: .running, inFlight: [waiting, reader])
        XCTAssertNil(menuBar.decodeTokS)
        XCTAssertEqual(menuBar.prefillPercent, 40)

        let prompt = try XCTUnwrap(reader.prefillState)
        XCTAssertTrue(HeroPrefillGate.showsPrefill(prefill: prompt, promptTokens: nil, sessionPrefixLen: nil, writing: 0))
        XCTAssertFalse(HeroPrefillGate.showsPrefill(prefill: prompt, promptTokens: nil, sessionPrefixLen: nil, writing: 1))

        // An engine that does not say who writes: whoever has words out does.
        XCTAssertTrue(try request("old", writing: nil, tokens: 5).isWriting)
        XCTAssertFalse(try request("old", writing: nil, read: 100).isWriting)
    }
}
