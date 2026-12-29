import XCTest

@testable import MTPLXAppCore

/// The "use a different model from Hugging Face" check must describe the
/// repo that is in the field, and must not claim what it could not read:
///
/// - Inkling 2 Mini declares its draft head under `mtp_config`. The check
///   read three other fields, found none, and told the user the pack runs
///   autoregressive "2-3x slower", about a pack the engine serves with MTP.
/// - A file list that did not load (offline, rate limit) was reported as
///   "mtp.safetensors isn't published".
/// - The check takes seconds. An answer for a repo the user had already
///   typed over was recorded anyway, and Next accepted it.
final class HuggingFaceProbeVerdictTests: XCTestCase {
    override func setUp() {
        super.setUp()
        L10n.activate(.english)
    }

    /// The fields the published Inkling 2 Mini packs carry.
    private static let inklingConfig = #"""
    {"model_type": "inkling2_loop", "architectures": ["Inkling2LoopForCausalLM"],
     "num_hidden_layers": 36, "mtp_config": {"num_hidden_layers": 3, "block_size": 8}}
    """#

    private func probe(
        config: String,
        tree: (status: Int, body: String)?,
        index: String? = nil
    ) -> HuggingFaceProbe {
        HuggingFaceProbe { url, _ in
            let address = url.absoluteString
            if address.hasSuffix("/resolve/main/config.json") {
                return (200, Data(config.utf8))
            }
            if address.hasSuffix("/tree/main") {
                guard let tree else { throw URLError(.notConnectedToInternet) }
                return (tree.status, Data(tree.body.utf8))
            }
            if address.hasSuffix("/resolve/main/model.safetensors.index.json"), let index {
                return (200, Data(index.utf8))
            }
            return (404, Data())
        }
    }

    // MARK: Inkling `mtp_config`

    func testInklingDraftHeadIsRecognisedAsMTP() async {
        XCTAssertTrue(
            HuggingFaceProbe.configDeclaresMTP(["mtp_config": ["num_hidden_layers": 3]]),
            "Inkling 2 Mini declares its draft head under mtp_config"
        )
        let result = await probe(
            config: Self.inklingConfig,
            tree: (200, #"[{"path":"config.json"},{"path":"mtp.safetensors"},{"path":"model-00001-of-00004.safetensors"}]"#)
        ).probe(repo: "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed")

        XCTAssertEqual(result.verdict, .ready)
        XCTAssertFalse(result.message.contains("autoregressive"), result.message)
        XCTAssertEqual(result.hfRepo, "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Speed")
    }

    /// Mistral 5 Nano's config names its draft heads its own way: a person who
    /// pasted its address read "runs autoregressive, 2-3x slower". What our own
    /// packs are is known, so nothing is asked, and what this Mac gets is said
    /// before the download.
    func testOurOwnPackIsKnownAndSaysWhatThisMacGets() async {
        let repo = "Youssofal/Mistral-5-Nano-MTPLX-Bare-Speed"
        func check(_ typed: String, onMacWith gib: Double) async -> OtherModelProbe {
            await HuggingFaceProbe(macGiB: gib) { url, _ in
                XCTFail("asked for \(url)")
                return (404, Data())
            }.probe(repo: typed)
        }
        for typed in [repo, "https://huggingface.co/\(repo)"] {
            let small = await check(typed, onMacWith: 36)
            XCTAssertEqual(small.verdict, .ready)
            XCTAssertEqual(
                small.message,
                "MTP heads detected. Ready to download. Runs partly from the SSD on this Mac, at about 45% of full speed."
            )
            let large = await check(typed, onMacWith: 96)
            XCTAssertEqual(large.message, "MTP heads detected. Ready to download.")
            for gib in [24.0, 32] {
                let refused = await check(typed, onMacWith: gib)
                XCTAssertEqual(refused.verdict, .tooLarge)
                XCTAssertEqual(refused.message, "Needs a Mac with 36 GB of memory or more.")
            }
        }
    }

    func testAConfigWithNoMTPFieldsIsStillAutoregressive() async {
        XCTAssertFalse(HuggingFaceProbe.configDeclaresMTP(["model_type": "qwen3"]))
        XCTAssertFalse(HuggingFaceProbe.configDeclaresMTP(["mtp_config": ["num_hidden_layers": 0]]))
        let result = await probe(config: #"{"model_type":"qwen3"}"#, tree: (200, "[]"))
            .probe(repo: "Qwen/Qwen3-0.6B")
        XCTAssertEqual(result.verdict, .noMTP)
    }

    // MARK: A file list that did not load

    func testUnreadableFileListIsNotReportedAsAMissingSidecar() async {
        let outcomes: [(status: Int, body: String)?] = [
            nil, // the request itself failed: offline
            (429, ""), // rate limited
            (503, ""), // the Hub is having a moment
            (200, "not json"),
        ]
        for tree in outcomes {
            let result = await probe(config: Self.inklingConfig, tree: tree)
                .probe(repo: "Someone/Inkling-2-Mini-Own-Build")

            XCTAssertEqual(result.verdict, .unverified, "\(String(describing: tree))")
            XCTAssertTrue(result.message.hasPrefix("Couldn't verify yet"), result.message)
            XCTAssertFalse(result.message.contains("isn't published"), result.message)
            XCTAssertEqual(result.diagnostic, "tree_unavailable")
        }
    }

    func testAFileListWithoutTheSidecarIsStillReported() async {
        let result = await probe(
            config: Self.inklingConfig,
            tree: (200, #"[{"path":"config.json"},{"path":"model.safetensors"}]"#)
        ).probe(repo: "Someone/Trunk-Only")
        XCTAssertEqual(result.verdict, .missingSidecar)
    }

    func testWeightsInsideTheMainShardsCountAsPublished() async {
        // No sidecar file: the MTP tensors ride in the main shards, as the
        // safetensors index lists them.
        let config = #"{"text_config":{"mtp_num_hidden_layers":1,"num_hidden_layers":2}}"#
        let tree = #"[{"path":"model.safetensors.index.json"},{"path":"model-00001-of-00001.safetensors"}]"#
        let embedded = await probe(
            config: config,
            tree: (200, tree),
            index: #"{"weight_map":{"mtp.layers.0.weight":"model-00001-of-00001.safetensors"}}"#
        ).probe(repo: "Someone/Embedded")
        XCTAssertEqual(embedded.verdict, .ready)

        let trunkOnly = await probe(
            config: config,
            tree: (200, tree),
            index: #"{"weight_map":{"model.layers.0.weight":"model-00001-of-00001.safetensors"}}"#
        ).probe(repo: "Someone/TrunkOnly")
        XCTAssertEqual(trunkOnly.verdict, .missingSidecar)

        // The index is listed but did not load: unknown, never "missing".
        let unreadIndex = await probe(config: config, tree: (200, tree)).probe(repo: "Someone/Unread")
        XCTAssertEqual(unreadIndex.verdict, .unverified)
    }

    // MARK: A verdict belongs to one repo

    func testAVerdictOnlyAnswersForItsOwnRepo() {
        let verdict = OtherModelProbe(verdict: .ready, hfRepo: "Foo/Bar", message: "OK")
        XCTAssertTrue(verdict.answers("Foo/Bar"))
        XCTAssertTrue(verdict.answers("  https://huggingface.co/Foo/Bar/tree/main "))
        XCTAssertFalse(verdict.answers("Foo/Baz"))
        XCTAssertFalse(verdict.answers("not a repo"))

        var state = OnboardingFeatureState(step: .modelPick, pick: .other(hfRepo: "Foo/Baz"), otherProbe: verdict)
        XCTAssertFalse(state.canAdvance, "a verdict for Foo/Bar must not pass Foo/Baz")
        state.pick = .other(hfRepo: "https://huggingface.co/Foo/Bar")
        XCTAssertTrue(state.canAdvance)
    }

    func testUnverifiedAdvancesLikeTheOtherInformationalVerdicts() {
        let state = OnboardingFeatureState(
            step: .modelPick,
            pick: .other(hfRepo: "Foo/Bar"),
            otherProbe: OtherModelProbe(verdict: .unverified, hfRepo: "Foo/Bar", message: "Couldn't verify yet.")
        )
        XCTAssertTrue(state.canAdvance, "an unread file list is not a reason to block the download")
    }

    // MARK: The race

    /// Holds a probe's network call until the test lets it go.
    private final class Gate: @unchecked Sendable {
        private let lock = NSLock()
        private var parked: CheckedContinuation<Void, Never>?
        private var open = false
        private var arrived = false

        var hasArrival: Bool {
            lock.withLock { arrived }
        }

        func pass() async {
            await withCheckedContinuation { continuation in
                lock.lock()
                arrived = true
                if open {
                    lock.unlock()
                    continuation.resume()
                } else {
                    parked = continuation
                    lock.unlock()
                }
            }
        }

        func release() {
            lock.lock()
            open = true
            let waiting = parked
            parked = nil
            lock.unlock()
            waiting?.resume()
        }
    }

    private func racingProbe(slowRepo: String, gate: Gate) -> HuggingFaceProbe {
        HuggingFaceProbe { url, _ in
            let address = url.absoluteString
            if address.contains(slowRepo), address.hasSuffix("/config.json") {
                await gate.pass()
            }
            if address.hasSuffix("/resolve/main/config.json") {
                return (200, Data(#"{"text_config":{"mtp_num_hidden_layers":1}}"#.utf8))
            }
            if address.hasSuffix("/tree/main") {
                return (200, Data(#"[{"path":"mtp.safetensors"}]"#.utf8))
            }
            return (404, Data())
        }
    }

    @MainActor
    private func wait(for condition: @MainActor () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(10)
        while !condition(), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(condition(), "timed out")
    }

    @MainActor
    func testACheckForARepoThatWasTypedOverIsDropped() async throws {
        let gate = Gate()
        let orchestrator = OnboardingOrchestrator(
            huggingFaceProbe: racingProbe(slowRepo: "Slow/Repo", gate: gate),
            initialState: OnboardingFeatureState(step: .modelPick, pick: .other(hfRepo: "Slow/Repo"))
        )

        orchestrator.probeOther(repo: "Slow/Repo")
        XCTAssertTrue(orchestrator.isProbingOther)
        try await wait { gate.hasArrival }

        // The user types over the field while the check is still out.
        orchestrator.select(.other(hfRepo: "Fast/Repo"))
        XCTAssertFalse(orchestrator.isProbingOther, "the spinner belongs to the check that was dropped")

        gate.release()
        try await Task.sleep(for: .milliseconds(200))

        XCTAssertNil(orchestrator.state.otherProbe, "the late answer for Slow/Repo was recorded")
        XCTAssertFalse(orchestrator.state.canAdvance)
        XCTAssertEqual(orchestrator.state.resolvedRepoID, "Fast/Repo")

        // The repo now in the field gets its own answer.
        orchestrator.probeOther(repo: "Fast/Repo")
        try await wait { orchestrator.state.otherProbe != nil }
        XCTAssertEqual(orchestrator.state.otherProbe?.hfRepo, "Fast/Repo")
        XCTAssertEqual(orchestrator.state.otherProbe?.verdict, .ready)
        XCTAssertFalse(orchestrator.isProbingOther)
        XCTAssertTrue(orchestrator.state.canAdvance)
    }

    @MainActor
    func testANewerCheckReplacesTheOneInFlight() async throws {
        let gate = Gate()
        let orchestrator = OnboardingOrchestrator(
            huggingFaceProbe: racingProbe(slowRepo: "Slow/Repo", gate: gate),
            initialState: OnboardingFeatureState(step: .modelPick, pick: .other(hfRepo: "Slow/Repo"))
        )
        orchestrator.probeOther(repo: "Slow/Repo")
        try await wait { gate.hasArrival }

        // Return is pressed again on a new repo before the first answers.
        orchestrator.select(.other(hfRepo: "Fast/Repo"))
        orchestrator.probeOther(repo: "Fast/Repo")
        try await wait { orchestrator.state.otherProbe != nil }
        XCTAssertEqual(orchestrator.state.otherProbe?.hfRepo, "Fast/Repo")

        gate.release()
        try await Task.sleep(for: .milliseconds(200))
        XCTAssertEqual(orchestrator.state.otherProbe?.hfRepo, "Fast/Repo", "the older answer overwrote the newer one")
        XCTAssertFalse(orchestrator.isProbingOther)
    }

    @MainActor
    func testAnInvalidRepoStillGetsItsExplanation() async throws {
        let orchestrator = OnboardingOrchestrator(
            huggingFaceProbe: HuggingFaceProbe { _, _ in (404, Data()) },
            initialState: OnboardingFeatureState(step: .modelPick, pick: .other(hfRepo: "not a repo"))
        )
        orchestrator.probeOther(repo: "not a repo")
        try await wait { orchestrator.state.otherProbe != nil }
        XCTAssertEqual(orchestrator.state.otherProbe?.verdict, .probeFailed)
        XCTAssertEqual(orchestrator.state.otherProbe?.diagnostic, "invalid_repo_id")
        XCTAssertFalse(orchestrator.isProbingOther)
        XCTAssertFalse(orchestrator.state.canAdvance)
    }
}
