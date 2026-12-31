import AppKit
import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The three readouts that misled on 12 November, pinned on the numbers
/// from that session's request log and snapshot.
final class ReadoutsTests: XCTestCase {
    func testActivityShowsDistinctChatCompletionIDs() {
        XCTAssertEqual(Format.shortId("chatcmpl-87ad91c23e"), "#87ad91c2")
        XCTAssertEqual(Format.shortId("chatcmpl-40fb312a68"), "#40fb312a")
        XCTAssertEqual(Format.shortId("req_abcd"), "#abcd")
        XCTAssertEqual(Format.shortId("demo"), "#demo")
    }

    private func row(_ values: [String: JSONValue]) -> MetricsLatest {
        MetricsLatest(values: values)
    }

    private func prefillRow(new: Int, rate: Double, cached: Int = 0) -> MetricsLatest {
        row([
            "new_prefill_tokens": .number(Double(new)),
            "prefill_tok_s": .number(rate),
            "cached_tokens": .number(Double(cached)),
        ])
    }

    // MARK: Prefill

    func testACachedTurnThatReadNineteenTokensHasNoPrefillRate() {
        // The founder's last Pi turn: 19 new tokens, 155,893 cached, "153 tok/s".
        let cached = prefillRow(new: 19, rate: 153, cached: 155_893)
        XCTAssertNil(cached.readablePrefillTokS)
        let long = prefillRow(new: 4_096, rate: 2_500)
        XCTAssertEqual(long.readablePrefillTokS, 2_500)
        XCTAssertNil(prefillRow(new: 2_047, rate: 1_800).readablePrefillTokS)
        XCTAssertEqual(prefillRow(new: 2_048, rate: 1_800).readablePrefillTokS, 1_800)
    }

    func testAveragePrefillCountsOnlyTurnsThatReadARealAmount() throws {
        let rows = [
            prefillRow(new: 19, rate: 153, cached: 155_893),
            prefillRow(new: 4_096, rate: 2_500),
            prefillRow(new: 8_192, rate: 2_400),
            prefillRow(new: 600, rate: 900, cached: 120_000),
        ]
        let summary = try XCTUnwrap(PrefillSpeedSummary(recent: rows))
        XCTAssertEqual(summary.turns, 2)
        XCTAssertEqual(summary.peakTokS, 2_500)
        // All new tokens over all reading time: weighted by what each cost.
        let expected = (4_096.0 + 8_192.0) / (4_096.0 / 2_500 + 8_192.0 / 2_400)
        XCTAssertEqual(summary.averageTokS, expected, accuracy: 0.001)
        XCTAssertGreaterThan(summary.averageTokS, 2_400)
    }

    func testNoAverageWhenEveryTurnWasCachedOrShort() {
        XCTAssertNil(PrefillSpeedSummary(recent: [
            prefillRow(new: 19, rate: 153, cached: 155_893),
            prefillRow(new: 512, rate: 700),
        ]))
        XCTAssertNil(PrefillSpeedSummary(recent: []))
    }

    private func throttledRow(new: Int, rate: Double, pressure: String) -> MetricsLatest {
        var values = prefillRow(new: new, rate: rate).values
        values["thermal_pressure_prefill_max"] = .string(pressure)
        return row(values)
    }

    func testAReadOnAThrottledChipSaysSo() {
        // 12 November: 6,843 new tokens at 91K read at 868 tok/s, heavy pressure.
        XCTAssertTrue(throttledRow(new: 6_843, rate: 868, pressure: "heavy").prefillThrottled)
        XCTAssertTrue(throttledRow(new: 6_843, rate: 868, pressure: "trapping").prefillThrottled)
        XCTAssertFalse(throttledRow(new: 6_843, rate: 1_684, pressure: "moderate").prefillThrottled)
        XCTAssertFalse(throttledRow(new: 6_843, rate: 1_684, pressure: "nominal").prefillThrottled)
        // An older server reports no prefill level: no claim either way.
        XCTAssertFalse(prefillRow(new: 6_843, rate: 868).prefillThrottled)
    }

    func testRecentRowsCountTheReadsHeatSlowed() throws {
        let summary = try XCTUnwrap(PrefillSpeedSummary(recent: [
            prefillRow(new: 50_000, rate: 2_200),
            throttledRow(new: 6_843, rate: 868, pressure: "heavy"),
            throttledRow(new: 19, rate: 153, pressure: "heavy"),  // cached, not a read
        ]))
        XCTAssertEqual(summary.turns, 2)
        XCTAssertEqual(summary.throttledTurns, 1)
        XCTAssertEqual(summary.caption, "1/2 throttled")
    }

    func testTheSessionFigureComesFromTheServersOwnTotals() throws {
        let json = """
        {"started_at_s": 1, "uptime_s": 3600, "prompt_tokens_total": 900000,
         "completion_tokens_total": 59420, "cached_tokens_total": 840000, "tokens_total": 959420,
         "requests_total": 43, "cancelled_total": 0,
         "prefill_reads_total": 2, "prefill_read_tokens_total": 56843,
         "prefill_read_seconds_total": 30.611, "prefill_read_peak_tok_s": 2200,
         "prefill_throttled_reads_total": 0, "joules_per_token": 0.2847}
        """
        let lifetime = try JSONDecoder().decode(LifetimeSnapshot.self, from: Data(json.utf8))
        XCTAssertEqual(lifetime.joulesPerToken, 0.2847)
        let summary = try XCTUnwrap(PrefillSpeedSummary(lifetime: lifetime))
        XCTAssertEqual(summary.averageTokS, 56_843 / 30.611, accuracy: 0.001)
        XCTAssertEqual(summary.turns, 2)
        XCTAssertEqual(summary.caption, "peak \(Format.integer(2200))")
        // An older server sends no totals: the tile falls back to recent rows.
        let old = try JSONDecoder().decode(LifetimeSnapshot.self, from: Data("""
        {"started_at_s": 1, "uptime_s": 1, "prompt_tokens_total": 0, "completion_tokens_total": 0,
         "cached_tokens_total": 0, "tokens_total": 0, "requests_total": 0, "cancelled_total": 0}
        """.utf8))
        XCTAssertNil(PrefillSpeedSummary(lifetime: old))
        XCTAssertNil(old.joulesPerToken)
    }

    // MARK: Engine memory

    private func mem(active: Int, cache: Int) throws -> MemSnapshot {
        let json = """
        {"ok": true, "active_memory_bytes": \(active), "cache_memory_bytes": \(cache),
         "phys_footprint_bytes": 107374182400, "host_overhang_bytes": 16384}
        """
        return try JSONDecoder().decode(MemSnapshot.self, from: Data(json.utf8))
    }

    func testMemoryReadsAgainstTheGuardLimitNotTheMacsRAM() throws {
        // System tab at 01:59: MLX active 84.72 GB, pool 16 KB, limit
        // 96.64 GB, while the guard was trimming. 128 GB of RAM showed 33.8%
        // headroom; against the limit the guard's line was over it.
        let limit = 96_636_764_160
        let snapshot = try mem(active: 84_720_000_000, cache: 16_384)
        XCTAssertEqual(snapshot.physFootprintBytes, 107_374_182_400)
        let reading = try XCTUnwrap(EngineMemoryReading(
            mem: snapshot,
            allocatorFraction: 1.034,
            limitBytes: limit
        ))
        XCTAssertEqual(reading.usedBytes, Int((1.034 * Double(limit)).rounded()))
        XCTAssertLessThan(reading.roomBytes, 0, "over the limit, not 43 GB free")
        XCTAssertGreaterThan(reading.fraction, 1.0)
        XCTAssertEqual(reading.chargedOutsideMLXBytes, reading.usedBytes - reading.mlxBytes)
    }

    func testWithoutAGuardReadingMLXsOwnAccountCounts() throws {
        let snapshot = try mem(active: 40_000_000_000, cache: 2_000_000_000)
        let reading = try XCTUnwrap(EngineMemoryReading(
            mem: snapshot, allocatorFraction: 0, limitBytes: 96_636_764_160
        ))
        XCTAssertNil(reading.guardBytes)
        XCTAssertEqual(reading.usedBytes, 42_000_000_000)
        XCTAssertEqual(reading.chargedOutsideMLXBytes, 0)
        // A guard tick older than the last growth never reads below MLX's account.
        let stale = try XCTUnwrap(EngineMemoryReading(
            mem: snapshot, allocatorFraction: 0.30, limitBytes: 96_636_764_160
        ))
        XCTAssertEqual(stale.usedBytes, 42_000_000_000)
        XCTAssertNil(EngineMemoryReading(mem: snapshot, allocatorFraction: 0.5, limitBytes: nil))
    }

    /// While a model runs partly from the SSD, `/health` says what is in
    /// memory; what is on the SSD alone follows from it. A server that sends
    /// something else there is still a server that answers.
    func testHealthSaysWhatOfTheModelIsOnTheSSD() throws {
        func health(_ stream: String) throws -> HealthPayload {
            try JSONDecoder().decode(HealthPayload.self, from: Data("""
            {"ok":true,"model":"m","model_path":"/m","generation_mode":"mtp","load_mtp":true,"mtp_enabled":true,"depth":3,"profile":{},
             "context_window":200000,"active_requests":0,"reasoning_parser":"none"\(stream)}
            """.utf8))
        }
        let stream = try health(#","expert_stream":{"resident_gb":20.25,"slots_per_layer":230,"experts_per_layer":512,"turns":7}"#)
        XCTAssertEqual(Double(stream.expertStream?.value?.bytesOnSSD ?? 0) / 1_073_741_824, 24.83, accuracy: 0.01)
        XCTAssertNil(try health("").expertStream?.value)
        XCTAssertNil(try health(#","expert_stream":null"#).expertStream?.value)
        XCTAssertNil(try health(#","expert_stream":"off""#).expertStream?.value)
    }

    /// The first start called a model 57 GB and the next page called the same
    /// download 52.66 GB: one counted as Finder does, the other as memory.
    func testADownloadIsCountedAsFinderCountsIt() {
        XCTAssertEqual(Format.fileSize(56_544_465_010, fractionDigits: 2), "56.54 GB")
        XCTAssertEqual(Format.fileSize(106_336_815_505), "106.3 GB")
        XCTAssertEqual(Format.fileSize(990_000_000), "990 MB")
        XCTAssertEqual(Format.fileSize(400_000), "<1 MB")
        XCTAssertEqual(Format.fileSize(0, fractionDigits: 2), "0 MB")
        XCTAssertEqual(Format.transferRate(52_400_000), "52.4 MB/s")
        XCTAssertEqual(Format.transferRate(0), "--")
    }

    /// "Zero KB" stood between figures on the System and Cache pages until
    /// the first chat ("Null KB" on a German Mac).
    func testNoMemoryIsAFigureToo() {
        XCTAssertTrue(Format.bytes(0).hasPrefix("0"), Format.bytes(0))
        XCTAssertEqual(Format.bytes(nil), "--")
    }

    // MARK: Thinking before the answer

    private func thinkingRow(tokens: Int?, seconds: Double?, firstAnswer: Double?) -> MetricsLatest {
        var values: [String: JSONValue] = ["decode_tok_s": .number(70)]
        if let tokens { values["reasoning_tokens"] = .number(Double(tokens)) }
        if let seconds { values["reasoning_s"] = .number(seconds) }
        values["first_visible_s"] = firstAnswer.map { .number($0) } ?? .null
        return row(values)
    }

    private func tenths(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(1)))
    }

    func testATurnThatThoughtSaysForHowLongAndWhenItAnswered() throws {
        L10n.activate(.english)
        let thinking = try XCTUnwrap(TurnThinking(thinkingRow(tokens: 1850, seconds: 34.2, firstAnswer: 35.0)))
        XCTAssertEqual(
            thinking.summary,
            "thought for 34 s, \(Format.integer(1850)) tokens · first answer at 35 s"
        )
    }

    /// #823: an answer that broke off read "thought for 39 s" and nothing else.
    func testAnAnswerTheEngineBrokeSaysWhy() {
        XCTAssertEqual(row(["stream_error": .bool(true), "error_detail": .string("non-finite logits")]).failure, "non-finite logits")
        XCTAssertEqual(row(["stream_error": .bool(true)]).failure, "")
        XCTAssertNil(row(["error_detail": .string("left over")]).failure)
        XCTAssertNil(thinkingRow(tokens: 1850, seconds: 34.2, firstAnswer: 35).failure)
    }

    @MainActor
    func testSpeedKeepsThinkingRowWhenReasoningIsMissing() {
        let activity = ActivityTab()
        let turns: [MetricsLatest?] = [
            nil,
            thinkingRow(tokens: 0, seconds: 0, firstAnswer: 0.7),
            thinkingRow(tokens: 1850, seconds: 34.2, firstAnswer: 35),
            thinkingRow(tokens: 14200, seconds: 372, firstAnswer: 373),
            row(["decode_tok_s": .number(70)]),
        ]
        for width: CGFloat in [348, 688] {
            let heights = turns.map {
                NSHostingView(rootView: activity.thinkingRow(for: $0).frame(width: width)).fittingSize.height
            }
            XCTAssertGreaterThan(heights[0], 0)
            XCTAssertEqual(Set(heights).count, 1, "\(heights)")
        }
    }

    func testATurnThatDidNotThinkHasNoSummary() {
        XCTAssertNil(TurnThinking(thinkingRow(tokens: nil, seconds: nil, firstAnswer: 0.7)))
        XCTAssertNil(TurnThinking(thinkingRow(tokens: 0, seconds: nil, firstAnswer: 0.7)))
        XCTAssertNil(TurnThinking(thinkingRow(tokens: 0, seconds: 0.4, firstAnswer: 0.7)))
        XCTAssertNil(TurnThinking(row(["decode_tok_s": .number(70)])), "an engine that does not report it")
    }

    func testShortThinkingKeepsATenthAndLongThinkingReadsInMinutes() throws {
        L10n.activate(.english)
        let short = try XCTUnwrap(TurnThinking(thinkingRow(tokens: 300, seconds: 5.46, firstAnswer: 5.52)))
        XCTAssertEqual(short.summary, "thought for \(tenths(5.5)) s, 300 tokens · first answer at \(tenths(5.5)) s")
        let long = try XCTUnwrap(TurnThinking(thinkingRow(tokens: 9000, seconds: 125, firstAnswer: nil)))
        XCTAssertEqual(long.summary, "thought for \(Format.duration(125)), \(Format.integer(9000)) tokens")
    }

    /// A cold prompt read before the first token is TTFT, not thinking.
    func testThinkingStartsAtTheFirstTokenNotAtArrival() throws {
        L10n.activate(.english)
        var values = thinkingRow(tokens: 1850, seconds: 95.0, firstAnswer: 95.1).values
        values["ttft_s"] = .number(60.0)
        let thinking = try XCTUnwrap(TurnThinking(row(values)))
        XCTAssertEqual(thinking.summary, "thought for 35 s, \(Format.integer(1850)) tokens · first answer at \(Format.duration(95.1))")
    }

    func testAThinkingTurnWithoutATokenCountStillSaysHowLong() throws {
        L10n.activate(.english)
        let thinking = try XCTUnwrap(TurnThinking(thinkingRow(tokens: nil, seconds: 12.4, firstAnswer: 12.9)))
        XCTAssertEqual(thinking.summary, "thought for 12 s · first answer at 13 s")
    }

    func testAThinkingTurnWhoseFirstVisibleOutputIsAToolCallSaysToolCall() throws {
        L10n.activate(.english)
        var values = thinkingRow(tokens: 14_200, seconds: 372.0, firstAnswer: 373.0).values
        values["first_visible_kind"] = .string("tool_call")
        let toolThinking = try XCTUnwrap(TurnThinking(row(values)))
        XCTAssertEqual(toolThinking.firstVisibleKind, "tool_call")
        XCTAssertEqual(
            toolThinking.summary,
            "thought for \(Format.duration(372.0)), \(Format.integer(14_200)) tokens · first tool call at \(Format.duration(373.0))"
        )

        values["first_visible_kind"] = .string("text")
        let textThinking = try XCTUnwrap(TurnThinking(row(values)))
        XCTAssertEqual(
            textThinking.summary,
            "thought for \(Format.duration(372.0)), \(Format.integer(14_200)) tokens · first answer at \(Format.duration(373.0))"
        )
    }

    // MARK: Live drafter lane truth, observed depth, same-lane bars & session badges

    func testSessionFingerprintDistinguishesCollidingPrefixesAndPreservesPrivacy() {
        let hex = CharacterSet(charactersIn: "0123456789abcdef")
        let ids = [
            "pi-2026-12-13-workspace-alpha", "pi-2026-12-13-workspace-beta",
            "019b1234-aaaa-7000-8000-000000000001", "019b1234-bbbb-7000-8000-000000000002",
            "proj/secret-alice/session", "proj/secret-bob/session",
        ]
        let badges = ids.map { Format.sessionFingerprint($0) }
        XCTAssertEqual(Set(badges).count, ids.count)
        for badge in badges {
            XCTAssertEqual(badge.count, 8, badge)
            XCTAssertTrue(badge.unicodeScalars.allSatisfy { hex.contains($0) }, badge)
        }
        XCTAssertEqual(Format.sessionFingerprint(ids[0]), Format.sessionFingerprint("  \(ids[0])\n"))
        XCTAssertFalse(Format.sessionFingerprint("proj/secret-alice/session").contains("alice"))
        XCTAssertEqual(Format.sessionFingerprint(nil), "--")
        XCTAssertEqual(Format.sessionFingerprint("   "), "--")
    }

    private func blockDrafterHealth() throws -> HealthPayload {
        try JSONDecoder().decode(HealthPayload.self, from: Data("""
        {
          "ok": true, "model": "qwen4", "model_path": "/m", "generation_mode": "block-drafter",
          "load_mtp": true, "mtp_enabled": true, "depth": 2, "profile": {}, "context_window": 1048576,
          "active_requests": 0, "reasoning_parser": "qwen4",
          "smode_runtime": {
            "mode": "smode_std", "speculation_active": "block-drafter",
            "block_size": 4, "depth_candidates": [4, 8],
            "active_block_width": 6, "last_verify_width_counts": {"4": 33, "8": 20}
          }
        }
        """.utf8))
    }

    private func snapshotWith(
        inFlight: [InFlightRequest] = [],
        slots: [[String: JSONValue]]? = nil,
        recent: [MetricsLatest] = [],
        rowsUnchanged: Bool? = nil
    ) throws -> DashboardSnapshot {
        var snap = try JSONDecoder().decode(DashboardSnapshot.self, from: Data("""
        {
          "ts":1,"model_id":"qwen4","profile":{},"context_window":1048576,"active_requests":0,"in_flight":[],"recent":[],
          "rolling":{"window_s":1,"count":0,"history":[],"live_history":[],"sticky_all_time_max":0},
          "lifetime":{"started_at_s":0,"uptime_s":1,"prompt_tokens_total":0,"completion_tokens_total":0,
                      "cached_tokens_total":0,"tokens_total":0,"requests_total":0,"cancelled_total":0},
          "sessions":{"sessions":[],"count":0},"session_bank":{},"mem":{"ok":true},"machine":{},"uptime_s":1,"settings":{}
        }
        """.utf8))
        snap.inFlight = inFlight
        snap.activeRequests = inFlight.count
        snap.recent = recent
        snap.latest = recent.last
        snap.rowsUnchanged = rowsUnchanged
        if let slots {
            snap.scheduler = DynamicObject(values: [
                "v3_scheduler": .object(["active_slots": .array(slots.map(JSONValue.object))])
            ])
        }
        return snap
    }

    private func flight(_ id: String, mode: String? = nil) -> InFlightRequest {
        InFlightRequest(
            requestId: id, startedS: 0, ageS: 1, promptPreview: "",
            lastProgress: DynamicObject(), cancelled: false,
            executedSpeculationMode: mode
        )
    }

    func testDrafterLaneShowsActiveV3MTPAndNeverGuessesBlockOnUnstampedRequests() throws {
        L10n.activate(.english)
        let health = try blockDrafterHealth()
        // Pre-first-turn idle keeps configured capability readout.
        XCTAssertEqual(
            DrafterLaneReadout.forLive(
                inFlight: [], snapshot: nil, health: health, settings: nil,
                lastCompleted: nil, observedCompletionCount: 0
            )?.label,
            "Block Drafter \u{00B7} M=4-8"
        )
        // Four overlapping Qwen4 V3 MTP requests read as plain MTP, never global Block Drafter.
        let ids = ["r1", "r2", "r3", "r4"]
        let fourInFlight = ids.map { flight($0) }
        let mtpSlots = ids.map { [
            "request_id": JSONValue.string($0), "phase": .string("decode_ready"),
            "executed_speculation_mode": .string("mtp"),
        ] }
        XCTAssertEqual(
            DrafterLaneReadout.forLive(
                inFlight: fourInFlight + [flight("queued-5")], snapshot: try snapshotWith(slots: mtpSlots),
                health: health, settings: nil, observedCompletionCount: 1
            ),
            .mtp(depth: nil)
        )
        // Prefill V3 slots, neutral/mixed decode slots, and mixed MTP+AR cohorts show Batching.
        let prefillSlots = ids.map { ["request_id": JSONValue.string($0), "phase": .string("prefill")] }
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: fourInFlight, snapshot: try snapshotWith(slots: prefillSlots)), .batching)
        let neutralDecode: [[String: JSONValue]] = [
            ["request_id": .string("r1"), "phase": .string("decode_ready"), "executed_speculation_mode": .string("mtp")],
            ["request_id": .string("r2"), "phase": .string("decode_ready")],
        ]
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: [flight("r1"), flight("r2")], snapshot: try snapshotWith(slots: neutralDecode)), .batching)
        let mixedMode: [[String: JSONValue]] = [
            ["request_id": .string("r1"), "executed_speculation_mode": .string("mtp")],
            ["request_id": .string("r2"), "executed_speculation_mode": .string("off")],
        ]
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: [flight("r1"), flight("r2")], snapshot: try snapshotWith(slots: mixedMode)), .batching)
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: [flight("r1", mode: "off")], snapshot: nil), .baseline)
        // Known solo block shows plain Block Drafter (no stale width); unstamped non-V3 stays nil.
        XCTAssertEqual(
            DrafterLaneReadout.forLive(
                inFlight: [flight("solo", mode: "block-drafter")],
                snapshot: try snapshotWith(slots: mtpSlots),
                health: health, settings: nil, observedCompletionCount: 1
            )?.label,
            "Block Drafter"
        )
        XCTAssertNil(DrafterLaneReadout.forLive(
            inFlight: [flight("ink-live")], snapshot: try snapshotWith(slots: []),
            health: health, settings: nil, observedCompletionCount: 1
        ))
        let decoded = try JSONDecoder().decode(InFlightRequest.self, from: Data("""
        {"request_id":"r9","started_s":1,"age_s":0.5,"prompt_preview":"","last_progress":{},"cancelled":false,
         "executed_speculation_mode":"mtp"}
        """.utf8))
        XCTAssertEqual(decoded.executedSpeculationMode, "mtp")
    }

    func testDrafterLaneExcludesMatchedInklingWaitersOnly() throws {
        L10n.activate(.english)
        let health = try blockDrafterHealth()
        let activeIDs = (0..<8).map { "act-\($0)" }
        let waiterIDs = (0..<8).map { "wait-\($0)" }

        func makeInkSnapshot(
            inFlight: [InFlightRequest],
            active: [String]?,
            pending: [String]?
        ) throws -> DashboardSnapshot {
            var snap = try snapshotWith(inFlight: inFlight)
            snap.modelId = "mtplx-inkling-2-mini-optimized-quality"
            var batch: [String: JSONValue] = [
                "backend": .string("inkling2_loop"),
                "active": .number(Double(active?.count ?? 8)),
                "pending": .number(Double(pending?.count ?? 8)),
            ]
            if let active { batch["active_request_ids"] = .array(active.map { .string($0) }) }
            if let pending { batch["pending_request_ids"] = .array(pending.map { .string($0) }) }
            snap.scheduler = DynamicObject(values: [
                "active_requests": .number(Double(inFlight.count)),
                "mtp_batch": .object(batch),
            ])
            return snap
        }

        // 8 active block-drafter + 8 unstamped waiters -> Block Drafter (both Activity and Live).
        let peak16 = activeIDs.map { flight($0, mode: "block-drafter") } + waiterIDs.map { flight($0) }
        let peakSnap = try makeInkSnapshot(inFlight: peak16, active: activeIDs, pending: waiterIDs)
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: peak16, snapshot: peakSnap, now: 1.1, maxAge: 1)?.label, "Block Drafter")
        XCTAssertEqual(
            DrafterLaneReadout.forLive(
                inFlight: peak16, snapshot: peakSnap, health: health, settings: nil,
                observedCompletionCount: 1, now: 1.1, maxAge: 1
            )?.label,
            "Block Drafter"
        )

        // Observed 8 active + 3 waiting shift still keeps Block Drafter visible.
        let shiftWaiters = Array(waiterIDs.prefix(3))
        let shift11 = activeIDs.map { flight($0, mode: "block-drafter") } + shiftWaiters.map { flight($0) }
        let shiftSnap = try makeInkSnapshot(inFlight: shift11, active: activeIDs, pending: shiftWaiters)
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: shift11, snapshot: shiftSnap, now: 1.1, maxAge: 1)?.label, "Block Drafter")

        // Stale snapshot or missing IDs cannot prove waiters -> stays nil (never guesses).
        XCTAssertNil(DrafterLaneReadout.active(inFlight: peak16, snapshot: peakSnap, now: 3.0, maxAge: 1))
        let noIDsSnap = try makeInkSnapshot(inFlight: peak16, active: nil, pending: nil)
        XCTAssertNil(DrafterLaneReadout.active(inFlight: peak16, snapshot: noIDsSnap, now: 1.1, maxAge: 1))

        // Unknown active row stays nil; mixed active rows show Batching; all waiting stays nil.
        var unknownActive = peak16
        unknownActive[7].executedSpeculationMode = nil
        let unknownSnap = try makeInkSnapshot(inFlight: unknownActive, active: activeIDs, pending: waiterIDs)
        XCTAssertNil(DrafterLaneReadout.active(inFlight: unknownActive, snapshot: unknownSnap, now: 1.1, maxAge: 1))

        var mixedActive = peak16
        mixedActive[7].executedSpeculationMode = "off"
        let mixedSnap = try makeInkSnapshot(inFlight: mixedActive, active: activeIDs, pending: waiterIDs)
        XCTAssertEqual(DrafterLaneReadout.active(inFlight: mixedActive, snapshot: mixedSnap, now: 1.1, maxAge: 1), .batching)

        let allWaiting = (activeIDs + waiterIDs).map { flight($0) }
        let waitingSnap = try makeInkSnapshot(inFlight: allWaiting, active: [], pending: activeIDs + waiterIDs)
        XCTAssertNil(DrafterLaneReadout.active(inFlight: allWaiting, snapshot: waitingSnap, now: 1.1, maxAge: 1))
    }

    func testCompletedTurnObservedDepthInklingHonestyAndLegacyFallback() {
        L10n.activate(.english)
        // Qwen4 V3 sole observed depth_1 beats ceiling depth 2; mixed or incomplete stays plain MTP.
        let qwenD1 = row([
            "request_client_hint": .string("pi"), "executed_speculation_mode": .string("mtp"),
            "request_effective_mtp_depth": .number(2), "mtp_depth": .number(2),
            "v3_decode_rounds": .number(120), "verify_calls": .number(120),
            "qwen4_mtp_receipt": .object(["depth_1": .number(120), "rounds": .number(120)]),
        ])
        let d1Lane = DrafterLaneReadout.fromTurn(qwenD1)
        XCTAssertEqual(d1Lane, .mtp(depth: 1))
        let d1Agent = AgentLaneReadout.text(latest: qwenD1, drafterLane: d1Lane)
        XCTAssertTrue(d1Agent.contains("MTP") && d1Agent.contains("depth 1") && !d1Agent.contains("depth 2"), d1Agent)

        let qwenMixed = row([
            "executed_speculation_mode": .string("mtp"), "mtp_depth": .number(2), "verify_calls": .number(732),
            "qwen4_mtp_receipt": .object(["depth_1": .number(722), "depth_2": .number(10), "rounds": .number(732)]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(qwenMixed), .mtp(depth: nil))

        let qwenIncomplete = row([
            "executed_speculation_mode": .string("mtp"), "mtp_depth": .number(2), "v3_decode_rounds": .number(80),
            "qwen4_mtp_receipt": .object(["depth_1": .number(50), "rounds": .number(50)]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(qwenIncomplete), .mtp(depth: nil))

        // Counted Inkling batched MTP turn with copy rounds and no histogram must stay plain MTP (never D3 or Block Drafter).
        let inklingCountedNoHist = row([
            "generation_mode": .string("mtp"), "request_generation_mode": .string("mtp"),
            "mtp_depth": .number(3), "request_effective_mtp_depth": .number(3), "speculative_depth": .number(3),
            "verify_calls": .number(1711), "drafted_tokens": .number(5837), "context_copy_rounds": .number(140),
            "accepted_by_depth": .array([]), "drafted_by_depth": .array([]),
            "inkling_draft_sampling": .object(["history": .object(["requested": .string("dflash2"), "actual": .string("dflash2")])]),
            "smode_runtime": .object(["speculation_active": .string("block-drafter"), "active_block_width": .number(6)]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(inklingCountedNoHist), .mtp(depth: nil))
        XCTAssertFalse(AgentLaneReadout.text(latest: inklingCountedNoHist).contains("depth 3"))

        // Inkling batched DFlash2 keeps plain Block Drafter (no stale widths); solo DFlash2 keeps its own widths.
        let inklingBatchDFlash2 = row([
            "generation_mode": .string("mtp"), "verify_width_counts": .object([:]), "block_draft_width": .null,
            "inkling_target_draw": .string("dflash2_tree_verify"),
            "inkling_draft_sampling": .object(["drafter": .string("dflash2")]),
            "smode_runtime": .object(["speculation_active": .string("block-drafter"), "last_verify_width_counts": .object(["6": .number(2)])]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(inklingBatchDFlash2)?.label, "Block Drafter")
        let inklingSoloDFlash2 = row([
            "generation_mode": .string("block-drafter"),
            "verify_width_counts": .object(["4": .number(10), "8": .number(5)]),
            "inkling_target_draw": .string("dflash2_tree_verify"),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(inklingSoloDFlash2)?.label, "Block Drafter \u{00B7} M=4-8")

        // Inkling depth_choices distinguishes mixed vs sole covered; narrow label-only legacy still reads depth.
        let inklingMixedChoices = row([
            "executed_speculation_mode": .string("mtp"), "verify_calls": .number(15), "inkling_target_draw": .string("device_ratio"),
            "inkling_draft_sampling": .object(["depth_choices": .object(["2": .number(10), "3": .number(5)])]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(inklingMixedChoices), .mtp(depth: nil))
        let inklingSoleChoices = row([
            "inkling_target_draw": .string("device_ratio"), "verify_calls": .number(20),
            "inkling_draft_sampling": .object(["depth_choices": .object(["3": .number(20)])]),
        ])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(inklingSoleChoices), .mtp(depth: 3))
        let legacyLabelOnly = row(["request_generation_mode": .string("mtp"), "mtp_depth": .number(2)])
        XCTAssertEqual(DrafterLaneReadout.fromTurn(legacyLabelOnly), .mtp(depth: 2))
        XCTAssertEqual(DrafterLaneReadout.fromTurn(row(["executed_speculation_mode": .string("off"), "request_generation_mode": .string("mtp")])), .baseline)
    }

    @MainActor
    func testLivePanelsKeepTheirHeightAsCountersAndHistoryChange() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(),
            settingsStore: MTPLXSettingsStore(settingsURL: dir.appendingPathComponent("settings.json")),
            localFanRestorer: { true }, localFanAutoVerifier: { true }
        )
        store.setDaemonStateForTesting(.running)
        let theme = ThemeStore()
        func height(_ panel: some View) -> CGFloat {
            NSHostingView(rootView: panel.environmentObject(theme).frame(width: 420)).fittingSize.height
        }
        let heroHeight = height(LiveHero(backend: store, availableWidth: 420))
        let acceptanceHeight = height(AcceptanceSection(backend: store))
        let chartHeight = height(DecodeChart(backend: store))
        for count in [1, 2, 3, 8, 0] {
            let turn = row([
                "request_id": .string("turn-\(count)"), "generation_mode": .string("mtp"),
                "accepted_by_depth": .array(Array(repeating: .number(5), count: count)),
                "drafted_by_depth": .array(Array(repeating: .number(10), count: count)),
                "mean_accept_probability_by_depth": .array(Array(repeating: .number(0.5), count: count)),
                "completion_tokens": .number(64), "finish_reason": .string("stop"), "decode_tok_s": .number(50),
            ])
            var snapshot = try snapshotWith(recent: [turn])
            snapshot.rolling.history = (0..<count).map { RollingTPSPoint(t: Double($0), tokS: 50, sessionId: nil) }
            snapshot.rolling.count = count
            snapshot.rolling.stickyAllTimeMax = Double(count * 75)
            store.applyMetricsEventForTesting(.snapshot(snapshot))
            XCTAssertGreaterThan(store.observedCompletionCount, 0)
            XCTAssertEqual(store.lastCompleted?.acceptanceCounterRows().count, count)
            XCTAssertEqual(store.rolling?.history.count, count)
            XCTAssertEqual(height(LiveHero(backend: store, availableWidth: 420)), heroHeight, "max = \(count * 75)")
            XCTAssertEqual(height(AcceptanceSection(backend: store)), acceptanceHeight, "rows = \(count)")
            XCTAssertEqual(height(DecodeChart(backend: store)), chartHeight, "samples = \(count)")
            var request = flight("next-\(count)")
            request.prefillState = PrefillState(
                phase: "chunk", tokensDone: 2048, tokensTotal: 16000,
                cachedTokens: 1024, newPrefillTokens: 14976, prefillTokS: 460, ssdRestoreS: 1.5,
                reread: count == 0 ? nil : PrefillReread(
                    recomputeTokens: 14976, cause: "switched_conversation",
                    resumeLimit: "saved_state", resumeLimitAtToken: 1024, etaS: 32.1
                )
            )
            snapshot.inFlight = [request]
            snapshot.activeRequests = 1
            store.applyMetricsEventForTesting(.snapshot(snapshot))
            XCTAssertTrue(store.inFlight.first?.prefillState?.isActive == true)
            XCTAssertEqual(height(LiveHero(backend: store, availableWidth: 420)), heroHeight, "prefill")
            XCTAssertEqual(height(AcceptanceSection(backend: store)), acceptanceHeight, "prefill")
        }
    }

    @MainActor
    func testAcceptanceSectionClearsCrossLaneBarsAndSuppressesStaleMeans() {
        L10n.activate(.english)
        let blockTurn = row([
            "request_id": .string("blk-1"), "generation_mode": .string("block-drafter"),
            "accepted_by_depth": .array([.number(40), .number(30)]),
            "drafted_by_depth": .array([.number(50), .number(50)]),
            "verify_width_counts": .object(["4": .number(50)]), "finish_reason": .string("stop"),
        ])
        let step1 = AcceptanceSection.resolveRows(
            latest: blockTurn, inFlight: [], drafterLane: .blockDrafter(BlockDrafterReadout(width: "4")),
            smoothed: SmoothedMetrics(), held: AcceptanceSection.HeldAcceptance()
        )
        XCTAssertEqual(step1.rows.map(\.label), ["B1", "B2"])

        // Same-lane empty progress frame retains B1/B2; cross-lane switches clear immediately.
        let emptyProgress = row(["request_id": .string("blk-2"), "dashboard_progress_published": .bool(true)])
        XCTAssertEqual(
            AcceptanceSection.resolveRows(
                latest: emptyProgress, inFlight: [flight("blk-2", mode: "block-drafter")],
                drafterLane: .blockDrafter(BlockDrafterReadout(width: nil)),
                smoothed: SmoothedMetrics(), held: step1.held
            ).rows.map(\.label),
            ["B1", "B2"]
        )
        let nextLanes: [DrafterLaneReadout?] = [.mtp(depth: nil), .batching, .baseline, nil]
        for nextLane in nextLanes {
            let cleared = AcceptanceSection.resolveRows(
                latest: blockTurn, inFlight: [flight("next-1")], drafterLane: nextLane,
                smoothed: SmoothedMetrics(), held: step1.held
            )
            XCTAssertTrue(cleared.rows.isEmpty)
            XCTAssertNil(cleared.meanAcceptance)
        }

        // Aggregate-only ALL sample must not inherit stale per-depth means or mismatched bar rates.
        let staleSmoothed = SmoothedMetrics(
            acceptanceRateByDepth: [0.75, 0.50, 0.50],
            meanAcceptByDepth: [0.74, 0.49, 0.49]
        )
        let aggregateTurn = row([
            "request_id": .string("v3-39"), "executed_speculation_mode": .string("mtp"),
            "accepted_drafts": .number(445), "drafted_tokens": .number(576),
            "accepted_by_depth": .array([]), "drafted_by_depth": .array([]),
            "mean_accept_probability_by_depth": .array([]), "finish_reason": .string("stop"),
        ])
        let agg = AcceptanceSection.resolveRows(
            latest: aggregateTurn, inFlight: [], drafterLane: .mtp(depth: nil),
            smoothed: staleSmoothed, held: AcceptanceSection.HeldAcceptance()
        )
        XCTAssertEqual(agg.rows.map(\.label), ["ALL"])
        XCTAssertEqual(agg.rows[0].rate, 445.0 / 576.0, accuracy: 0.0001)
        XCTAssertNil(agg.rows[0].meanProbability)
        XCTAssertNil(agg.meanAcceptance)
    }

    @MainActor
    func testBackendStoreLastCompletedAndStaleMeanTransitionSequence() throws {
        L10n.activate(.english)
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("mtplx-readouts-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(),
            settingsStore: MTPLXSettingsStore(settingsURL: dir.appendingPathComponent("settings.json")),
            localFanRestorer: { true }, localFanAutoVerifier: { true }
        )

        let turnA = row([
            "request_id": .string("req-A"), "generation_mode": .string("block-drafter"),
            "verify_width_counts": .object(["4": .number(10), "8": .number(12)]),
            "accepted_by_depth": .array([.number(9), .number(6)]), "drafted_by_depth": .array([.number(12), .number(12)]),
            "mean_accept_probability_by_depth": .array([.number(0.75), .number(0.50)]),
            "completion_tokens": .number(80), "finish_reason": .string("stop"),
        ])
        let turnB = row([
            "request_id": .string("req-B"), "executed_speculation_mode": .string("mtp"),
            "mtp_depth": .number(2), "v3_decode_rounds": .number(60), "verify_calls": .number(60),
            "qwen4_mtp_receipt": .object(["depth_1": .number(60), "rounds": .number(60)]),
            "accepted_drafts": .number(44), "drafted_tokens": .number(60),
            "mean_accept_probability_by_depth": .array([]),
            "completion_tokens": .number(95), "finish_reason": .string("stop"),
        ])
        let cancelledD = row([
            "request_id": .string("req-D"), "generation_mode": .string("block-drafter"),
            "request_cancelled": .bool(true), "completion_tokens": .number(5),
        ])
        let errorE = row([
            "request_id": .string("req-E"), "generation_mode": .string("block-drafter"),
            "stream_error": .bool(true), "completion_tokens": .number(0),
        ])

        store.applyMetricsEventForTesting(.snapshot(try snapshotWith(recent: [turnA])))
        XCTAssertEqual(store.lastCompleted?.values["request_id"]?.stringValue, "req-A")
        XCTAssertEqual(store.smoothedMetrics.meanAcceptByDepth.count, 2)

        // Completion B advances lastCompleted to D1 and clears stale per-depth means.
        store.applyMetricsEventForTesting(.completed(DynamicObject(values: ["envelope": .object(turnB.values)])))
        XCTAssertEqual(store.lastCompleted?.values["request_id"]?.stringValue, "req-B")
        XCTAssertEqual(DrafterLaneReadout.fromTurn(store.lastCompleted), .mtp(depth: 1))
        XCTAssertTrue(store.smoothedMetrics.meanAcceptByDepth.isEmpty)

        // Progress C and rows_unchanged snapshot do not regress lastCompleted back to A.
        store.applyMetricsEventForTesting(.progress(DynamicObject(values: [
            "progress": .object(["request_id": .string("req-C"), "completion_tokens": .number(12), "decode_tok_s": .number(90)]),
        ])))
        store.applyMetricsEventForTesting(.snapshot(try snapshotWith(inFlight: [flight("req-C")], recent: [], rowsUnchanged: true)))
        XCTAssertEqual(store.lastCompleted?.values["request_id"]?.stringValue, "req-B")

        // Cancelled and errored rows stay in recent without overwriting lastCompleted.
        store.applyMetricsEventForTesting(.snapshot(try snapshotWith(recent: [turnA, turnB, cancelledD, errorE])))
        XCTAssertEqual(store.lastCompleted?.values["request_id"]?.stringValue, "req-B")
        XCTAssertEqual(store.snapshot?.recent.last?.values["request_id"]?.stringValue, "req-E")

        store.clearLiveMetricsState()
        XCTAssertNil(store.lastCompleted)
    }
}
