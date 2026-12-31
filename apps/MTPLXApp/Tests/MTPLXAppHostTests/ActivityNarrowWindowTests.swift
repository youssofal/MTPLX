import SwiftUI
import XCTest

@testable import MTPLXAppCore
@testable import MTPLXAppHost

/// The app's narrowest window has 420 points. One finished answer made the
/// Activity page 592 wide, and the logo, the stop button and the outer tabs
/// slid out of the window.
@MainActor
final class ActivityNarrowWindowTests: XCTestCase {
    func testThePageFitsWithAnswersAndLongValues() throws {
        let previous = L10n.language
        defer { L10n.activate(previous) }
        for language in AppLanguage.allCases {
            L10n.activate(language)
            let host = NSHostingController(rootView: ActivityTab().environmentObject(try Self.filledStore()))
            // 405: a window whose scroll bars always show. Texts round up to
            // half a point.
            for width: CGFloat in [405, 420, 731] {
                XCTAssertLessThan(host.sizeThatFits(in: CGSize(width: width, height: 700)).width, width + 1, language.code)
            }
        }
    }

    /// Every card that appears after an answer, with long names and numbers.
    static func filledStore() throws -> MTPLXBackendStore {
        let settings = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).json")
        let store = MTPLXBackendStore(
            configuration: MTPLXAppConfiguration(), settingsStore: MTPLXSettingsStore(settingsURL: settings),
            localFanRestorer: { true }, localFanAutoVerifier: { true }
        )
        let model = "a-long-name-of-a-model-somebody-made-at-home-35B-A3B-Optimized-Quality"
        let earlier = Date().timeIntervalSince1970 - 9_000
        func turn(_ id: String, _ more: String = "") -> String {
            #"{"request_id":"chatcmpl-\#(id)","session_id":"session-\#(id)","model":"\#(model)","decode_tok_s":1139.4,"prefill_tok_s":12345.6,"new_prefill_tokens":123456,"cached_tokens":1234567,"cache_hit":true,"cache_source":"reference_lease","ttft_s":723.4,"completion_tokens":123456,"prompt_tokens":1358023,"reasoning_tokens":14200,"reasoning_s":372,"first_visible_s":373,"request_client_hint":"mtplx_app","request_tool_names":["mcp__a_long_name_of_a_server__and_of_its_tool"],"request_session_keep_live_ref":true,"transcript_raw_message_chars":4524800,"finish_reason":"stop"\#(more)}"#
        }
        func atWork(_ id: String, _ prefill: String) -> String {
            #"{"request_id":"chatcmpl-\#(id)","started_s":1,"age_s":4321.5,"session_id":"session-\#(id)","model":"\#(model)","prompt_preview":"Compare the report with the table, please, and say where the two do not agree.","prompt_tokens":1234567,"cancelled":false,"last_progress":{"completion_tokens":123456,"decode_tok_s":1139.4},"prefill_state":\#(prefill)}"#
        }
        func session(_ id: String) -> String {
            #"{"session_id":"session-\#(id)","prefix_len":1234567,"bytes":123456789012,"hits":1234,"last_access_s":\#(earlier)}"#
        }
        func prefix(_ id: String) -> String {
            #"{"session_id":"session-\#(id)","prefix_len":1234567,"hits":1234,"nbytes":123456789012,"created_at_s":\#(earlier),"last_access_s":\#(earlier),"has_live_ref":true}"#
        }
        let snapshot = try JSONDecoder().decode(DashboardSnapshot.self, from: Data(#"""
        {"ts":1,"model_id":"\#(model)","profile":{},"context_window":1048576,"active_requests":2,
         "in_flight":[\#(atWork("40fb312a68", #"{"phase":"chunk","tokens_done":617283,"tokens_total":1234567}"#)),\#(atWork("51ac423b79", "null"))],
         "recent":[\#(turn("87ad91c23e")),\#(turn("98be02d34f", #","stream_error":true,"error_detail":"the engine could not finish this answer, a longer reason stands here""#))],
         "rolling":{"window_s":300,"count":0,"history":[],"live_history":[],"sticky_all_time_max":0},
         "lifetime":{"started_at_s":0,"uptime_s":1,"prompt_tokens_total":0,"completion_tokens_total":0,
                     "cached_tokens_total":0,"tokens_total":0,"requests_total":0,"cancelled_total":0},
         "sessions":{"sessions":[\#(session("a")),\#(session("b"))],"count":2},
         "session_bank":{"entries":1234,"total_nbytes":123456789012,"hits":1234,"prefixes":[\#(prefix("a")),\#(prefix("b"))],
                         "eviction_log":[{"reason":"per_session_byte_limit_reached","bytes":123456789012,"session_id":"a"}]},
         "mem":{"ok":true},"machine":{},"uptime_s":1,"settings":{}}
        """#.utf8))
        store.setDaemonStateForTesting(.running)
        store.applyMetricsEventForTesting(.snapshot(snapshot))
        return store
    }
}
