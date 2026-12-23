import CryptoKit
import XCTest
@testable import MTPLXAppCore

final class ModelLibraryTests: XCTestCase {
    func testMalformedLibrarySettingsPreserveValidRootsAndOtherSettings() throws {
        let root = temporaryDirectory()
        let settingsURL = root.appendingPathComponent("settings.json")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let first = root.appendingPathComponent("first").path
        let second = root.appendingPathComponent("second").path
        let data = try JSONSerialization.data(withJSONObject: [
            "primary_model_directory": 42,
            "additional_model_directories": [first, 42, second, first],
            "port": 8765,
            "onboarding_completed_at": 800_000_000,
        ])
        try data.write(to: settingsURL)

        let result = MTPLXSettingsStore(settingsURL: settingsURL).loadWithRecovery()

        XCTAssertNil(result.recovery)
        XCTAssertEqual(result.configuration.primaryModelDirectory, ModelLibrary.default.primaryDirectory.path)
        XCTAssertEqual(result.configuration.additionalModelDirectories, [first, second])
        XCTAssertEqual(result.configuration.port, 8765)
        XCTAssertNotNil(result.configuration.onboardingCompletedAt)
        XCTAssertEqual(result.degradedFields.map(\.path).sorted(), [
            "additional_model_directories[1]", "primary_model_directory",
        ])
    }

    func testLegacyConfigurationDecodesDefaultLibrary() throws {
        let config = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: Data("{}".utf8)
        )

        XCTAssertEqual(config.primaryModelDirectory, ModelLibrary.default.primaryDirectory.path)
        XCTAssertEqual(config.additionalModelDirectories, [])
    }

    func testConfigurationRoundTripsOrderedCanonicalDirectories() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let secondary = root.appendingPathComponent("secondary", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secondary, withIntermediateDirectories: true)
        let alias = root.appendingPathComponent("primary-alias", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: primary)

        let config = MTPLXAppConfiguration(
            primaryModelDirectory: primary.path,
            additionalModelDirectories: [secondary.path, alias.path, secondary.path]
        )
        let decoded = try JSONDecoder().decode(
            MTPLXAppConfiguration.self,
            from: JSONEncoder().encode(config)
        )

        XCTAssertEqual(decoded.primaryModelDirectory, primary.path)
        XCTAssertEqual(decoded.additionalModelDirectories, [secondary.path])
    }

    func testUnavailableAdditionalDirectoryIsPreserved() {
        let root = temporaryDirectory()
        let missing = root.appendingPathComponent("offline-volume/models").path
        var config = MTPLXAppConfiguration(
            primaryModelDirectory: root.path,
            additionalModelDirectories: [missing]
        )

        config.normalizeModelDirectories()

        XCTAssertEqual(config.additionalModelDirectories, [missing])
        XCTAssertFalse(ModelLibrary.isAvailable(URL(fileURLWithPath: missing)))
    }

    func testChangingPrimaryPreservesPreviousRootWithoutAliases() throws {
        let root = temporaryDirectory()
        let old = root.appendingPathComponent("old", isDirectory: true)
        let new = root.appendingPathComponent("new", isDirectory: true)
        try FileManager.default.createDirectory(at: old, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: new, withIntermediateDirectories: true)
        var config = MTPLXAppConfiguration(primaryModelDirectory: old.path)

        config.setPrimaryModelDirectory(new.path)

        XCTAssertEqual(config.primaryModelDirectory, new.path)
        XCTAssertEqual(config.additionalModelDirectories, [old.path])
    }

    func testDiscoveryUsesRootOrderAndPathStableIdentity() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let secondary = root.appendingPathComponent("secondary", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secondary, withIntermediateDirectories: true)
        let first = try makeCompleteModel(
            under: primary,
            directoryName: "Acme--First",
            publicModelID: "Acme/First"
        )
        let second = try makeCompleteModel(
            under: secondary,
            directoryName: "Acme--Second",
            publicModelID: "Acme/Second"
        )
        let library = ModelLibrary(
            primaryDirectory: primary.path,
            additionalDirectories: [secondary.path]
        )

        XCTAssertEqual(library.discoverCompleteModels().map(\.path), [first.path, second.path])
        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: [],
            modelLibrary: library
        )
        XCTAssertEqual(catalog.first(where: { $0.hfModelID == "Acme/First" })?.id, "local:\(first.path)")
        XCTAssertEqual(catalog.first(where: { $0.hfModelID == "Acme/Second" })?.resolvedReference, second.path)
    }

    func testKnownPickerModelPrefersConfiguredLibraryCandidate() throws {
        let root = temporaryDirectory()
        let repo = "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"
        let model = try makeCompleteModel(
            under: root,
            directoryName: repo.replacingOccurrences(of: "/", with: "--"),
            publicModelID: repo
        )
        let library = ModelLibrary(primaryDirectory: root.path)

        let catalog = MTPLXModelOption.pickerCatalog(
            customModels: [],
            currentModel: repo,
            modelLibrary: library
        )
        let option = try XCTUnwrap(catalog.first(where: { $0.matches(repo) }))

        XCTAssertEqual(option.localCandidates.first, model.path)
        XCTAssertEqual(option.installedLocalPath(in: library), model.path)
    }

    func testDuplicateRepositoryUsesFirstCompleteLibraryCopy() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let secondary = root.appendingPathComponent("secondary", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secondary, withIntermediateDirectories: true)
        let repo = "Acme/Duplicate"
        let first = try makeCompleteModel(
            under: primary,
            directoryName: "Acme--Duplicate",
            publicModelID: repo
        )
        _ = try makeCompleteModel(
            under: secondary,
            directoryName: "Acme--Duplicate",
            publicModelID: repo
        )
        let library = ModelLibrary(
            primaryDirectory: primary.path,
            additionalDirectories: [secondary.path]
        )

        let option = try XCTUnwrap(
            MTPLXModelOption.pickerCatalog(
                customModels: [],
                modelLibrary: library
            ).first(where: { $0.hfModelID == repo })
        )

        XCTAssertEqual(option.localCandidates.first, first.path)
        XCTAssertEqual(option.installedLocalPath(in: library), first.path)
    }

    func testDownloaderArgumentsCarrySnapshottedPrimaryRoot() {
        let root = URL(fileURLWithPath: "/Volumes/Models A", isDirectory: true)

        XCTAssertEqual(
            ModelDownloader.streamArguments(
                repo: "owner/pack",
                update: false,
                cacheRoot: root
            ),
            ["pull", "owner/pack", "--progress-json", "--cache-dir", root.path]
        )
        XCTAssertEqual(
            ModelDownloader.streamArguments(
                repo: "owner/pack",
                update: true,
                destinationPath: "/legacy/pack",
                cacheRoot: root
            ),
            [
                "models", "--update", "owner/pack", "--progress-json",
                "--installed-path", "/legacy/pack", "--cache-dir", root.path,
            ]
        )
    }

    func testForgeIndexDedupesSymlinkedRootAliases() throws {
        let outer = temporaryDirectory()
        let root = outer.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = root.appendingPathComponent("Local-Forge", isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{\"public_model_id\":\"Local Forge\"}".write(
            to: model.appendingPathComponent("mtplx_runtime.json"),
            atomically: true,
            encoding: .utf8
        )
        let alias = outer.appendingPathComponent("models-alias", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: root)
        let registered = try XCTUnwrap(
            MTPLXModelOption.forgedModel(brandedName: "Local Forge", localPath: model.path)
        )

        let entries = ForgeLocalIndex(roots: [root, alias])
            .scan(includingRegistered: [registered])

        XCTAssertEqual(entries.map(\.localPath), [model.path])
    }

    @MainActor
    func testOnboardingUsesConfiguredLibraryForInstalledModels() throws {
        let root = temporaryDirectory()
        let repo = "Acme/Onboarding"
        let model = try makeCompleteModel(
            under: root,
            directoryName: "Acme--Onboarding",
            publicModelID: repo
        )
        let option = try XCTUnwrap(MTPLXModelOption.customHuggingFaceModel(repoID: repo))
        let orchestrator = OnboardingOrchestrator(
            modelLibrary: ModelLibrary(primaryDirectory: root.path)
        )

        XCTAssertTrue(orchestrator.isModelInstalled(option))
        XCTAssertEqual(orchestrator.installedLocalPath(for: option), model.path)
    }

    // The model folder holds a link to a build stored elsewhere, and settings
    // save the folder the link points to. The switcher listed that folder a
    // second time, as the running model, beside the pack's own unmarked row.
    func testALinkedCatalogPackThatIsRunningHasOneRowUnderItsOwnName() throws {
        let root = temporaryDirectory()
        let build = try makeCompleteModel(under: root, directoryName: "Bare-v6-BF16", publicModelID: "mtplx-b4-dn8")
        let models = root.appendingPathComponent("models", isDirectory: true)
        try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(
            at: models.appendingPathComponent("Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality"),
            withDestinationURL: build
        )
        let library = ModelLibrary(primaryDirectory: models.path)
        let running = ModelLibrary.canonicalURL(for: build.path).path

        let rows = MTPLXModelOption.pickerCatalog(customModels: [], currentModel: running, modelLibrary: library)
            .filter { $0.matches(running, resolvedReference: $0.installedLocalPath(in: library) ?? "") }

        XCTAssertEqual(rows.map(\.id), ["optimized-quality"])
        XCTAssertEqual(rows.first?.displayName, "Qwen 3.6 27B Optimized Quality")
    }

    // Two Forge builds of one source (a 4-bit and a 6-bit) both record that
    // source as forge_provenance.source_repo. Each is its own model: it is
    // listed under its folder name, in its own row, and selecting the row
    // launches that folder.
    func testBuildsOfOneSourceKeepTheirFolderNamesAndTheirOwnRows() throws {
        let root = temporaryDirectory()
        let tag = String(UUID().uuidString.prefix(8))
        for source in [root.appendingPathComponent("_src-Qwen3.5-9B-V26-Distill-graft").path, "Qwen/Qwen3.5-9B"] {
            let runtime: [String: Any] = ["forge_provenance": forgeProvenance(source: source)]
            let variant = source.hasPrefix("/") ? "local" : "hub"
            let fourBit = try makeCompleteModel(
                under: root,
                directoryName: "MiMo-9B-namecheck-\(variant)-\(tag)",
                runtime: runtime
            )
            let sixBit = try makeCompleteModel(
                under: root,
                directoryName: "MiMo-9B-6bit-\(variant)-\(tag)",
                runtime: runtime
            )
            let library = ModelLibrary(primaryDirectory: root.path)
            XCTAssertEqual(recordedSource(of: sixBit), source, "the fixture must parse as Forge provenance")

            let names = Dictionary(
                uniqueKeysWithValues: library.discoverCompleteModels().map { ($0.path, $0.displayName) }
            )
            XCTAssertEqual(names[fourBit.path], fourBit.lastPathComponent)
            XCTAssertEqual(names[sixBit.path], sixBit.lastPathComponent)

            let rows = MTPLXModelOption.pickerCatalog(customModels: [], modelLibrary: library)
            for folder in [fourBit, sixBit] {
                let listing = rows.filter { $0.localCandidates.contains(folder.path) }
                XCTAssertEqual(listing.count, 1, folder.lastPathComponent)
                XCTAssertEqual(listing.first?.displayName, folder.lastPathComponent)
                XCTAssertEqual(listing.first?.localCandidates, [folder.path])
                XCTAssertEqual(listing.first?.resolvedReference(in: library), folder.path)
                XCTAssertEqual(listing.first?.installedLocalPath, folder.path)
            }
            XCTAssertFalse(rows.contains { $0.displayName.hasPrefix("_src-") || $0.matches(source) })
        }
    }

    // Official packs record the base model they were built from. A download of
    // one belongs to its catalog row only, not to a second row named after the
    // base model.
    func testOfficialDownloadIsNotListedAgainUnderItsBaseModel() throws {
        let root = temporaryDirectory()
        let repo = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        let official = try makeCompleteModel(
            under: root,
            directoryName: repo.replacingOccurrences(of: "/", with: "--"),
            runtime: ["forge_provenance": forgeProvenance(source: "Qwen/Qwen3.8-27B")]
        )
        let library = ModelLibrary(primaryDirectory: root.path)
        XCTAssertEqual(recordedSource(of: official), "Qwen/Qwen3.8-27B")

        let rows = MTPLXModelOption.pickerCatalog(
            customModels: [],
            currentModel: repo,
            modelLibrary: library
        )

        XCTAssertEqual(rows.filter { $0.localCandidates.contains(official.path) }.map(\.hfModelID), [repo])
        XCTAssertFalse(rows.contains { $0.id.hasPrefix("local:") })
        XCTAssertFalse(rows.contains { $0.matches("Qwen/Qwen3.8-27B") })
    }

    // Only a name the pack declares for itself replaces the folder name.
    func testOnlyADeclaredPublicNameReplacesTheFolderName() throws {
        let root = temporaryDirectory()
        let tag = String(UUID().uuidString.prefix(8))
        let provenance = forgeProvenance(source: "Acme/Base")
        let publicName = try makeCompleteModel(
            under: root,
            directoryName: "build-a-\(tag)",
            runtime: ["public_model_id": "acme-coder-a-\(tag)", "forge_provenance": provenance]
        )
        let servedName = try makeCompleteModel(
            under: root,
            directoryName: "build-b-\(tag)",
            runtime: ["served_model_id": "acme-coder-b-\(tag)", "forge_provenance": provenance]
        )
        let undeclared = try makeCompleteModel(
            under: root,
            directoryName: "build-c-\(tag)",
            runtime: ["model_id": "Acme/Base", "forge_provenance": provenance]
        )
        let library = ModelLibrary(primaryDirectory: root.path)
        XCTAssertEqual(recordedSource(of: undeclared), "Acme/Base")

        let names = Dictionary(
            uniqueKeysWithValues: library.discoverCompleteModels().map { ($0.path, $0.displayName) }
        )

        XCTAssertEqual(names[publicName.path], "acme-coder-a-\(tag)")
        XCTAssertEqual(names[servedName.path], "acme-coder-b-\(tag)")
        XCTAssertEqual(names[undeclared.path], "build-c-\(tag)")
    }

    // The same install under two roots (same folder name) is one model with an
    // ordered fallback, as for a duplicated repository. Two different folders
    // stay two rows even when they declare the same name.
    func testOnlyTheSameInstallUnderTwoRootsSharesARow() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let secondary = root.appendingPathComponent("secondary", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: secondary, withIntermediateDirectories: true)
        let tag = String(UUID().uuidString.prefix(8))
        let first = try makeCompleteModel(under: primary, directoryName: "Local-Build-\(tag)", runtime: nil)
        let copy = try makeCompleteModel(under: secondary, directoryName: "Local-Build-\(tag)", runtime: nil)
        let shared = ["public_model_id": "shared-name-\(tag)"]
        let variantA = try makeCompleteModel(under: primary, directoryName: "Variant-A-\(tag)", runtime: shared)
        let variantB = try makeCompleteModel(under: secondary, directoryName: "Variant-B-\(tag)", runtime: shared)
        let library = ModelLibrary(
            primaryDirectory: primary.path,
            additionalDirectories: [secondary.path]
        )

        let rows = MTPLXModelOption.pickerCatalog(customModels: [], modelLibrary: library)

        let install = rows.filter { $0.localCandidates.contains(first.path) }
        XCTAssertEqual(install.map(\.localCandidates), [[first.path, copy.path]])
        XCTAssertEqual(install.first?.resolvedReference(in: library), first.path)
        for variant in [variantA, variantB] {
            let listing = rows.filter { $0.localCandidates.contains(variant.path) }
            XCTAssertEqual(listing.map(\.localCandidates), [[variant.path]])
            XCTAssertEqual(listing.first?.resolvedReference(in: library), variant.path)
        }
    }

    // The folder settings.json points at already has its row; discovering it
    // under a declared name that differs from the folder name adds no second.
    func testCurrentFolderWithItsOwnDeclaredNameHasOneRow() throws {
        let root = temporaryDirectory()
        let tag = String(UUID().uuidString.prefix(8))
        let folder = try makeCompleteModel(
            under: root,
            directoryName: "Acme--Current-\(tag)",
            runtime: ["public_model_id": "acme-current-build-\(tag)"]
        )
        let library = ModelLibrary(primaryDirectory: root.path)

        let rows = MTPLXModelOption.pickerCatalog(
            customModels: [],
            currentModel: folder.path,
            modelLibrary: library
        )

        XCTAssertEqual(rows.filter { $0.localCandidates.contains(folder.path) }.count, 1)
    }

    func testHFHomeAndHFHubCacheLayoutsReuseExistingCompleteSnapshots() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf-home", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        let repo = "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed"
        let sha = "112233445566"
        let snap = hfHome
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(sha, isDirectory: true)
        let refs = hfHome
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--Youssofal--Inkling-2-Mini-MTPLX-Bare-Speed", isDirectory: true)
            .appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try sha.write(to: refs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))
        try Data([0]).write(to: snap.appendingPathComponent("mtp.safetensors"))
        try JSONSerialization.data(withJSONObject: [
            "source": "thinkingmachines/Inkling-2-Mini",
            "recipe": "bare-speed",
            "display_name": "Inkling 2 Mini Bare Speed",
        ]).write(to: snap.appendingPathComponent("mtplx-pack.json"))

        let customRepo = "Vendor/HFReuseTestModel"
        let customSnap = hfHome
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--Vendor--HFReuseTestModel", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent(sha, isDirectory: true)
        let customRefs = hfHome
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--Vendor--HFReuseTestModel", isDirectory: true)
            .appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: customSnap, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: customRefs, withIntermediateDirectories: true)
        try sha.write(to: customRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try "{}".write(to: customSnap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: customSnap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: customSnap.appendingPathComponent("model.safetensors"))

        let library = ModelLibrary(
            primaryDirectory: primary.path,
            environment: ["HF_HOME": hfHome.path],
            includeHuggingFaceCache: true
        )
        let resolvedSnap = ModelLibrary.canonicalURL(for: snap.path).path
        XCTAssertTrue(library.candidatePaths(for: repo).contains(resolvedSnap))

        let resolvedCustomSnap = ModelLibrary.canonicalURL(for: customSnap.path).path
        let option = MTPLXModelOption(
            id: "custom-hf-reuse",
            displayName: "HF Reuse Model",
            shortName: "HF Reuse",
            localizedDetailKey: "Custom",
            hfModelID: customRepo,
            localCandidates: []
        )
        XCTAssertEqual(option.installedLocalPath(in: library), resolvedCustomSnap)

        let discovered = library.discoverCompleteModels()
        XCTAssertTrue(discovered.contains { $0.reference == repo && $0.path == resolvedSnap })

        // Incomplete HF snapshots must never count as installed.
        try FileManager.default.removeItem(at: customSnap.appendingPathComponent("model.safetensors"))
        XCTAssertNil(option.installedLocalPath(in: library))
    }

    func testHFLayoutInsideAddedModelDirIsDiscoveredAndCounted() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let sharedHF = root.appendingPathComponent("shared-hf", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)
        let snap = sharedHF
            .appendingPathComponent("models--Vendor--SampleModel", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("mainsha", isDirectory: true)
        try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
        try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))

        XCTAssertEqual(SharedModelFolders.packCount(in: sharedHF.path), 1)
        let library = ModelLibrary(
            primaryDirectory: primary.path,
            additionalDirectories: [sharedHF.path]
        )
        let discovered = library.discoverCompleteModels()
        XCTAssertEqual(discovered.map(\.reference), ["Vendor/SampleModel"])
    }

    func testResolveAnyHFSnapshotSkipsPartialMainToFindOlderCompleteSnapshot() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf_home", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        let partialHub = root.appendingPathComponent("partial-only-hub", isDirectory: true)
        let partialOnlySnap = partialHub
            .appendingPathComponent("models--Vendor--PartialOnly", isDirectory: true)
            .appendingPathComponent("snapshots", isDirectory: true)
            .appendingPathComponent("partialsha", isDirectory: true)
        try FileManager.default.createDirectory(at: partialOnlySnap, withIntermediateDirectories: true)
        try "{}".write(to: partialOnlySnap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        XCTAssertEqual(SharedModelFolders.packCount(in: partialHub.path), 0)

        let repoDir = hfHome
            .appendingPathComponent("hub", isDirectory: true)
            .appendingPathComponent("models--Vendor--MixedSnapshots", isDirectory: true)
        let oldComplete = repoDir.appendingPathComponent("snapshots/oldcomplete", isDirectory: true)
        let newPartial = repoDir.appendingPathComponent("snapshots/newpartial", isDirectory: true)
        let refs = repoDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: oldComplete, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: newPartial, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try "newpartial".write(to: refs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try "{}".write(to: newPartial.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: oldComplete.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: oldComplete.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: oldComplete.appendingPathComponent("model.safetensors"))

        let library = ModelLibrary(
            primaryDirectory: primary.path,
            environment: ["HF_HOME": hfHome.path],
            includeHuggingFaceCache: true
        )
        let discovered = library.discoverCompleteModels()
        let canonicalOld = ModelLibrary.canonicalURL(for: oldComplete.path).path
        XCTAssertTrue(discovered.contains { $0.reference == "Vendor/MixedSnapshots" && $0.path == canonicalOld })
    }

    func testNewerIncompleteOrMismatchedHFSnapshotFallsBackToOlderValidSnapshot() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf_home", isDirectory: true)
        let hub = hfHome.appendingPathComponent("hub", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        // 1. Inkling pack: newer `main` snapshot has wrong mtplx-pack.json (research recipe),
        //    older snapshot is valid official quality build with MTP sidecar.
        let inklingRepo = "Youssofal/Inkling-2-Mini-MTPLX-Optimized-Quality"
        let inklingDir = hub.appendingPathComponent("models--Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality", isDirectory: true)
        let inklingOld = inklingDir.appendingPathComponent("snapshots/oldvalid", isDirectory: true)
        let inklingNew = inklingDir.appendingPathComponent("snapshots/newbadstamp", isDirectory: true)
        let inklingRefs = inklingDir.appendingPathComponent("refs", isDirectory: true)
        for dir in [inklingOld, inklingNew, inklingRefs] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try "newbadstamp".write(to: inklingRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        for snap in [inklingOld, inklingNew] {
            try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))
            try Data([0]).write(to: snap.appendingPathComponent("mtp.safetensors"))
        }
        try JSONSerialization.data(withJSONObject: [
            "source": "thinkingmachines/Inkling-2-Mini",
            "recipe": "research-all-q8",
            "display_name": "Inkling 2 Mini Research Q8 Experts",
        ]).write(to: inklingNew.appendingPathComponent("mtplx-pack.json"))
        try JSONSerialization.data(withJSONObject: [
            "source": "thinkingmachines/Inkling-2-Mini",
            "recipe": "quality",
            "display_name": "Inkling 2 Mini Optimized Quality",
        ]).write(to: inklingOld.appendingPathComponent("mtplx-pack.json"))

        // 2. MiMo / Bonsai / Flash-Next MTPLX packs: newer `main` snapshot missing MTP sidecar
        //    must fall back to older valid snapshot with `mtp.safetensors`.
        let mtpRepos = [
            ("Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed", "mimo-v26-qwen-9b-optimized-speed"),
            ("Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed", "bonsai-2-27b-optimized-speed"),
            ("Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed", "flash-next-bare-speed"),
        ]
        var expectedOldPaths: [String: String] = [:]
        for (repo, optionID) in mtpRepos {
            let repoDir = hub.appendingPathComponent(
                "models--\(repo.replacingOccurrences(of: "/", with: "--"))",
                isDirectory: true
            )
            let oldSnap = repoDir.appendingPathComponent("snapshots/oldcomplete", isDirectory: true)
            let newSnap = repoDir.appendingPathComponent("snapshots/newmissingmtp", isDirectory: true)
            let refs = repoDir.appendingPathComponent("refs", isDirectory: true)
            for dir in [oldSnap, newSnap, refs] {
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            }
            try "newmissingmtp".write(to: refs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
            for snap in [oldSnap, newSnap] {
                try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
                try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
                try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))
                if repo.lowercased().hasPrefix("youssofal/qwen3.") {
                    try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
                        .write(to: snap.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
                    try "{}".write(to: snap.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
                }
            }
            // Only the older snapshot carries the required MTP sidecar.
            try Data([0]).write(to: oldSnap.appendingPathComponent("mtp.safetensors"))
            expectedOldPaths[optionID] = ModelLibrary.canonicalURL(for: oldSnap.path).path
        }

        // 3. Gemma 4 pair pack: newer `main` snapshot missing `assistant/model.safetensors`
        //    must fall back to older complete pair snapshot.
        let gemmaDir = hub.appendingPathComponent("models--Youssofal--Gemma4-MTPLX-Optimized-Speed", isDirectory: true)
        let gemmaOld = gemmaDir.appendingPathComponent("snapshots/oldpair", isDirectory: true)
        let gemmaNew = gemmaDir.appendingPathComponent("snapshots/newpartialpair", isDirectory: true)
        let gemmaRefs = gemmaDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: gemmaRefs, withIntermediateDirectories: true)
        try "newpartialpair".write(to: gemmaRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        for snap in [gemmaOld, gemmaNew] {
            for half in ["target", "assistant"] {
                let halfDir = snap.appendingPathComponent(half, isDirectory: true)
                try FileManager.default.createDirectory(at: halfDir, withIntermediateDirectories: true)
                try "{}".write(to: halfDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
                try "{}".write(to: halfDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            }
            try "{}".write(to: snap.appendingPathComponent("mtplx_pair.json"), atomically: true, encoding: .utf8)
            try Data([0]).write(to: snap.appendingPathComponent("target/model.safetensors"))
        }
        try Data([0]).write(to: gemmaOld.appendingPathComponent("assistant/model.safetensors"))

        // 4. Pack declaring MTP in config.json with 0-byte MTP sidecar in newer snapshot falls back to older.
        let customMTPDir = hub.appendingPathComponent("models--Vendor--CustomMTP", isDirectory: true)
        let customOld = customMTPDir.appendingPathComponent("snapshots/oldgood", isDirectory: true)
        let customNew = customMTPDir.appendingPathComponent("snapshots/newempty", isDirectory: true)
        let customRefs = customMTPDir.appendingPathComponent("refs", isDirectory: true)
        for dir in [customOld, customNew, customRefs] {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        try "newempty".write(to: customRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        for snap in [customOld, customNew] {
            try #"{"mlx_lm_extra_tensors": {"mtp_file": "mtp.safetensors"}}"#
                .write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))
        }
        try Data().write(to: customNew.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: customOld.appendingPathComponent("mtp.safetensors"))

        let library = ModelLibrary(
            primaryDirectory: primary.path,
            environment: ["HF_HOME": hfHome.path],
            includeHuggingFaceCache: true
        )

        let inklingOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "inkling2-mini-optimized-quality" })
        let expectedInklingOld = ModelLibrary.canonicalURL(for: inklingOld.path).path
        XCTAssertEqual(inklingOption.installedLocalPath(in: library), expectedInklingOld)
        XCTAssertEqual(
            ModelLibrary.resolveHFSnapshot(repoID: inklingRepo, in: hub)?.path,
            inklingOld.standardizedFileURL.path
        )

        for (_, optionID) in mtpRepos {
            let option = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == optionID })
            XCTAssertEqual(option.installedLocalPath(in: library), expectedOldPaths[optionID], optionID)
        }

        let gemmaOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "gemma4-optimized-speed" })
        XCTAssertEqual(
            gemmaOption.installedLocalPath(in: library),
            ModelLibrary.canonicalURL(for: gemmaOld.path).path
        )

        let discovered = library.discoverCompleteModels()
        XCTAssertTrue(discovered.contains { $0.reference == inklingRepo && $0.path == expectedInklingOld })
        XCTAssertTrue(discovered.contains {
            $0.reference == "Vendor/CustomMTP"
                && $0.path == ModelLibrary.canonicalURL(for: customOld.path).path
        })
        XCTAssertEqual(SharedModelFolders.packCount(in: hub.path), 6)
    }

    func testPartialFlashNextMissingRuntimeOrShardIndexFallsBackToOlderValidSnapshot() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf_home", isDirectory: true)
        let hub = hfHome.appendingPathComponent("hub", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        func writeFullFlashNext(at snap: URL) throws {
            try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
            try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try #"{"arch_id":"qwen4-next"}"#
                .write(to: snap.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
            try #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
                .write(to: snap.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
            try Data([1]).write(to: snap.appendingPathComponent("model-00001-of-00002.safetensors"))
            try Data([2]).write(to: snap.appendingPathComponent("model-00002-of-00002.safetensors"))
            try Data([3]).write(to: snap.appendingPathComponent("mtp.safetensors"))
        }

        // Case 1: Flash-Next Bare Speed - newer `main` snapshot has shard index, shards,
        // and MTP sidecar, but is missing `mtplx_runtime.json`. Must fall back to older valid snapshot.
        let bareRepo = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
        let bareDir = hub.appendingPathComponent("models--Youssofal--Qwen3.8-Flash-Next-MTPLX-Bare-Speed", isDirectory: true)
        let bareOld = bareDir.appendingPathComponent("snapshots/oldvalid", isDirectory: true)
        let bareNew = bareDir.appendingPathComponent("snapshots/newmissingruntime", isDirectory: true)
        let bareRefs = bareDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: bareRefs, withIntermediateDirectories: true)
        try "newmissingruntime".write(to: bareRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try writeFullFlashNext(at: bareOld)
        try writeFullFlashNext(at: bareNew)
        try FileManager.default.removeItem(at: bareNew.appendingPathComponent("mtplx_runtime.json"))

        // Case 2: Flash-Next Optimized Speed - newer `main` snapshot has partial
        // sharded weights (`model-00001-of-00002.safetensors`), `mtplx_runtime.json`,
        // and `mtp.safetensors`, but is missing `model.safetensors.index.json`.
        // Must fall back to older valid indexed snapshot.
        let speedRepo = "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"
        let speedDir = hub.appendingPathComponent("models--Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Speed", isDirectory: true)
        let speedOld = speedDir.appendingPathComponent("snapshots/oldindexed", isDirectory: true)
        let speedNew = speedDir.appendingPathComponent("snapshots/newmissingindex", isDirectory: true)
        let speedRefs = speedDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: speedRefs, withIntermediateDirectories: true)
        try "newmissingindex".write(to: speedRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try writeFullFlashNext(at: speedOld)
        try FileManager.default.createDirectory(at: speedNew, withIntermediateDirectories: true)
        try "{}".write(to: speedNew.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: speedNew.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: speedNew.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: speedNew.appendingPathComponent("model-00001-of-00002.safetensors"))
        try Data([2]).write(to: speedNew.appendingPathComponent("mtp.safetensors"))

        // Case 4: Valid single-file official 4B Qwen3 MTPLX checkpoint (`model.safetensors`
        // without a shard index) must be accepted rather than falsely rejected.
        let singleFile4BRepo = "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed"
        let singleFile4BDir = hub.appendingPathComponent("models--Youssofal--Qwen3.5-4B-MTPLX-Optimized-Speed/snapshots/singlefile", isDirectory: true)
        try FileManager.default.createDirectory(at: singleFile4BDir, withIntermediateDirectories: true)
        try "{}".write(to: singleFile4BDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: singleFile4BDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try #"{"arch_id":"qwen3-next-mtp"}"#
            .write(to: singleFile4BDir.appendingPathComponent("mtplx_runtime.json"), atomically: true, encoding: .utf8)
        try Data([1]).write(to: singleFile4BDir.appendingPathComponent("model.safetensors"))
        try Data([2]).write(to: singleFile4BDir.appendingPathComponent("mtp.safetensors"))
        XCTAssertTrue(
            MTPLXModelOption.hasCompleteInstall(at: singleFile4BDir.path, expectedRepoID: singleFile4BRepo),
            "valid single-file Qwen3 MTPLX checkpoint must be accepted"
        )

        // Case 3: Flash-Next Optimized Quality - newer `main` snapshot has `model.safetensors.index.json`
        // + `mtplx_runtime.json` + `mtp.safetensors`, but shard 2 is missing. Must fall back.
        let qualityDir = hub.appendingPathComponent("models--Youssofal--Qwen3.8-Flash-Next-MTPLX-Optimized-Quality", isDirectory: true)
        let qualityOld = qualityDir.appendingPathComponent("snapshots/oldcomplete", isDirectory: true)
        let qualityNew = qualityDir.appendingPathComponent("snapshots/newmissingshard", isDirectory: true)
        let qualityRefs = qualityDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: qualityRefs, withIntermediateDirectories: true)
        try "newmissingshard".write(to: qualityRefs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try writeFullFlashNext(at: qualityOld)
        try writeFullFlashNext(at: qualityNew)
        try FileManager.default.removeItem(at: qualityNew.appendingPathComponent("model-00002-of-00002.safetensors"))

        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: bareNew.path, expectedRepoID: bareRepo))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: bareOld.path, expectedRepoID: bareRepo))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: speedNew.path, expectedRepoID: speedRepo))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: speedOld.path, expectedRepoID: speedRepo))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: qualityNew.path))
        XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: qualityOld.path))

        let library = ModelLibrary(
            primaryDirectory: primary.path,
            environment: ["HF_HOME": hfHome.path],
            includeHuggingFaceCache: true
        )
        let bareOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "flash-next-bare-speed" })
        let speedOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "flash-next-optimized-speed" })
        let qualityOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "flash-next-optimized-quality" })
        XCTAssertEqual(bareOption.installedLocalPath(in: library), ModelLibrary.canonicalURL(for: bareOld.path).path)
        XCTAssertEqual(speedOption.installedLocalPath(in: library), ModelLibrary.canonicalURL(for: speedOld.path).path)
        XCTAssertEqual(qualityOption.installedLocalPath(in: library), ModelLibrary.canonicalURL(for: qualityOld.path).path)
    }

    func testIncompleteOrUnpinnedLagunaSnapshotIsRejectedAndFallsBackToOlderPinnedSnapshot() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf_home", isDirectory: true)
        let hub = hfHome.appendingPathComponent("hub", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        let lagunaRepo = "mlx-community/Laguna-S-2.1-oQ4e"
        let pinnedRevision = MTPLXModelOption.LagunaPinnedSpec.production.revision
        XCTAssertEqual(pinnedRevision, "8e3f5cad513746264940c1c4195de48d7ea345a5")
        XCTAssertEqual(MTPLXModelOption.LagunaPinnedSpec.production.shardSizes.count, 13)
        XCTAssertEqual(MTPLXModelOption.LagunaPinnedSpec.production.sidecarSHA256.count, 7)

        let lagunaDir = hub.appendingPathComponent("models--mlx-community--Laguna-S-2.1-oQ4e", isDirectory: true)
        let unpinnedSnap = lagunaDir.appendingPathComponent("snapshots/unpinned", isDirectory: true)
        let wrongRevSnap = lagunaDir.appendingPathComponent("snapshots/wrongrev", isDirectory: true)
        try FileManager.default.createDirectory(at: unpinnedSnap, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: wrongRevSnap, withIntermediateDirectories: true)
        for snap in [unpinnedSnap, wrongRevSnap] {
            try "{}".write(to: snap.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
            try "{}".write(to: snap.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
            try Data([0]).write(to: snap.appendingPathComponent("model.safetensors"))
        }
        try JSONSerialization.data(withJSONObject: [
            "repo_id": lagunaRepo,
            "revision": "0000000000000000000000000000000000000000",
        ]).write(to: wrongRevSnap.appendingPathComponent(".mtplx-source.json"))

        // Production pinned spec rejects unpinned and wrong-revision Laguna snapshots.
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: unpinnedSnap.path, expectedRepoID: lagunaRepo))
        XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: wrongRevSnap.path, expectedRepoID: lagunaRepo))
        XCTAssertNil(ModelLibrary.resolveHFSnapshot(repoID: lagunaRepo, in: hub))

        // Full end-to-end Laguna fallback exercising exact `.mtplx-source.json` revision pin,
        // exact shard byte sizes, and exact SHA-256 sidecar verification.
        let sidecarContents: [String: Data] = [
            "config.json": Data(#"{"model_type":"laguna"}"#.utf8),
            "generation_config.json": Data(#"{"eos_token_id":[2,24]}"#.utf8),
            "chat_template.jinja": Data("{{ messages }}".utf8),
            "model.safetensors.index.json": Data(#"{"weight_map":{"language_model.embed":"model-00001-of-00001.safetensors"}}"#.utf8),
            "tokenizer.json": Data(#"{"version":"1.0"}"#.utf8),
            "tokenizer_config.json": Data(#"{"bos_token":"<s>"}"#.utf8),
            "special_tokens_map.json": Data(#"{}"#.utf8),
        ]
        let shardData = Data(repeating: 0xAB, count: 64)
        let testSpec = MTPLXModelOption.LagunaPinnedSpec(
            repoID: lagunaRepo,
            revision: pinnedRevision,
            shardSizes: ["model-00001-of-00001.safetensors": Int64(shardData.count)],
            sidecarSHA256: Dictionary(uniqueKeysWithValues: sidecarContents.map { name, data in
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                return (name, digest)
            })
        )

        func writePinnedLaguna(at snap: URL) throws {
            try FileManager.default.createDirectory(at: snap, withIntermediateDirectories: true)
            for (name, data) in sidecarContents {
                try data.write(to: snap.appendingPathComponent(name))
            }
            try shardData.write(to: snap.appendingPathComponent("model-00001-of-00001.safetensors"))
            try JSONSerialization.data(withJSONObject: [
                "repo_id": lagunaRepo,
                "revision": pinnedRevision,
                "resolved_sha": pinnedRevision,
            ]).write(to: snap.appendingPathComponent(".mtplx-source.json"))
        }

        let validOld = lagunaDir.appendingPathComponent("snapshots/\(pinnedRevision)", isDirectory: true)
        let badSidecarNew = lagunaDir.appendingPathComponent("snapshots/newtamperedsidecar", isDirectory: true)
        let refs = lagunaDir.appendingPathComponent("refs", isDirectory: true)
        try FileManager.default.createDirectory(at: refs, withIntermediateDirectories: true)
        try "newtamperedsidecar".write(to: refs.appendingPathComponent("main"), atomically: true, encoding: .utf8)
        try writePinnedLaguna(at: validOld)
        try writePinnedLaguna(at: badSidecarNew)
        // Tamper one sidecar byte so SHA-256 integrity fails on the newer `main` snapshot.
        try Data(#"{"model_type":"laguna","tampered":true}"#.utf8)
            .write(to: badSidecarNew.appendingPathComponent("config.json"))

        try MTPLXModelOption.withLagunaPinnedSpec(testSpec) {
            XCTAssertFalse(MTPLXModelOption.hasCompleteInstall(at: badSidecarNew.path, expectedRepoID: lagunaRepo))
            XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: validOld.path, expectedRepoID: lagunaRepo))

            let library = ModelLibrary(
                primaryDirectory: primary.path,
                environment: ["HF_HOME": hfHome.path],
                includeHuggingFaceCache: true
            )
            let lagunaOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "laguna-s21-oq4e" })
            let expectedOld = ModelLibrary.canonicalURL(for: validOld.path).path
            XCTAssertEqual(lagunaOption.installedLocalPath(in: library), expectedOld)
            XCTAssertEqual(
                ModelLibrary.resolveHFSnapshot(repoID: lagunaRepo, in: hub)?.path,
                validOld.standardizedFileURL.path
            )
            let discovered = library.discoverCompleteModels()
            XCTAssertTrue(discovered.contains { $0.reference == lagunaRepo && $0.path == expectedOld })
        }
    }

    func testLagunaInstallWorksWithoutSourceMarkerAndCachesSidecarHashes() throws {
        let root = temporaryDirectory()
        let primary = root.appendingPathComponent("primary", isDirectory: true)
        let hfHome = root.appendingPathComponent("hf_home", isDirectory: true)
        let hub = hfHome.appendingPathComponent("hub", isDirectory: true)
        try FileManager.default.createDirectory(at: primary, withIntermediateDirectories: true)

        let lagunaRepo = "mlx-community/Laguna-S-2.1-oQ4e"
        let pinnedRevision = MTPLXModelOption.LagunaPinnedSpec.production.revision
        let sidecarContents: [String: Data] = [
            "config.json": Data(#"{"model_type":"laguna"}"#.utf8),
            "generation_config.json": Data(#"{"eos_token_id":[2,24]}"#.utf8),
            "chat_template.jinja": Data("{{ messages }}".utf8),
            "model.safetensors.index.json": Data(#"{"weight_map":{"language_model.embed":"model-00001-of-00001.safetensors"}}"#.utf8),
            "tokenizer.json": Data(#"{"version":"1.0"}"#.utf8),
            "tokenizer_config.json": Data(#"{"bos_token":"<s>"}"#.utf8),
            "special_tokens_map.json": Data(#"{}"#.utf8),
        ]
        let shardData = Data(repeating: 0xCD, count: 64)
        let testSpec = MTPLXModelOption.LagunaPinnedSpec(
            repoID: lagunaRepo,
            revision: pinnedRevision,
            shardSizes: ["model-00001-of-00001.safetensors": Int64(shardData.count)],
            sidecarSHA256: Dictionary(uniqueKeysWithValues: sidecarContents.map { name, data in
                let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                return (name, digest)
            })
        )

        // Simulates `hf download mlx-community/Laguna-S-2.1-oQ4e` (no `.mtplx-source.json`).
        let lagunaDir = hub.appendingPathComponent("models--mlx-community--Laguna-S-2.1-oQ4e", isDirectory: true)
        let hfSnap = lagunaDir.appendingPathComponent("snapshots/\(pinnedRevision)", isDirectory: true)
        try FileManager.default.createDirectory(at: hfSnap, withIntermediateDirectories: true)
        for (name, data) in sidecarContents {
            try data.write(to: hfSnap.appendingPathComponent(name))
        }
        try shardData.write(to: hfSnap.appendingPathComponent("model-00001-of-00001.safetensors"))

        // Explicit wrong-revision `.mtplx-source.json` must still fail even when files match.
        let wrongMarkerSnap = lagunaDir.appendingPathComponent("snapshots/explicitwrongrev", isDirectory: true)
        try FileManager.default.createDirectory(at: wrongMarkerSnap, withIntermediateDirectories: true)
        for (name, data) in sidecarContents {
            try data.write(to: wrongMarkerSnap.appendingPathComponent(name))
        }
        try shardData.write(to: wrongMarkerSnap.appendingPathComponent("model-00001-of-00001.safetensors"))
        try JSONSerialization.data(withJSONObject: [
            "repo_id": lagunaRepo,
            "revision": "1111111111111111111111111111111111111111",
        ]).write(to: wrongMarkerSnap.appendingPathComponent(".mtplx-source.json"))

        try MTPLXModelOption.withLagunaPinnedSpec(testSpec) {
            MTPLXModelOption.resetFileSHA256CacheForTesting()

            XCTAssertFalse(
                MTPLXModelOption.hasCompleteInstall(at: wrongMarkerSnap.path, expectedRepoID: lagunaRepo),
                "explicit wrong revision in .mtplx-source.json must still be rejected"
            )
            XCTAssertEqual(
                MTPLXModelOption.fileSHA256ComputeCountForTesting,
                0,
                "revision mismatch must fail before reading/hashing any sidecar files"
            )

            // First scan hashes the 7 sidecars once.
            XCTAssertTrue(
                MTPLXModelOption.hasCompleteInstall(at: hfSnap.path, expectedRepoID: lagunaRepo),
                "hf download Laguna snapshot without .mtplx-source.json must be accepted"
            )
            let countAfterFirstScan = MTPLXModelOption.fileSHA256ComputeCountForTesting
            XCTAssertEqual(countAfterFirstScan, sidecarContents.count)

            // Repeated scans and library discovery must reuse the stat-keyed cache (zero re-hashing).
            for _ in 0..<5 {
                XCTAssertTrue(MTPLXModelOption.hasCompleteInstall(at: hfSnap.path, expectedRepoID: lagunaRepo))
            }
            let library = ModelLibrary(
                primaryDirectory: primary.path,
                environment: ["HF_HOME": hfHome.path],
                includeHuggingFaceCache: true
            )
            let lagunaOption = try XCTUnwrap(MTPLXModelOption.officialCatalog.first { $0.id == "laguna-s21-oq4e" })
            XCTAssertEqual(
                lagunaOption.installedLocalPath(in: library),
                ModelLibrary.canonicalURL(for: hfSnap.path).path
            )
            XCTAssertEqual(
                MTPLXModelOption.fileSHA256ComputeCountForTesting,
                countAfterFirstScan,
                "repeated scans of an unchanged Laguna snapshot must not re-hash sidecars"
            )

            // Modifying a sidecar invalidates the stat-keyed cache entry immediately.
            try Data(#"{"model_type":"laguna","edited":true}"#.utf8)
                .write(to: hfSnap.appendingPathComponent("config.json"), options: .atomic)
            XCTAssertFalse(
                MTPLXModelOption.hasCompleteInstall(at: hfSnap.path, expectedRepoID: lagunaRepo),
                "tampering a sidecar must invalidate the stat-keyed cache"
            )
            XCTAssertGreaterThan(MTPLXModelOption.fileSHA256ComputeCountForTesting, countAfterFirstScan)
        }
    }

    /// The provenance block Forge writes into mtplx_runtime.json, complete
    /// enough for MTPLXRuntimeMetadata to decode (a partial block decodes to
    /// nil and would hide the naming path under test).
    private func forgeProvenance(source: String) -> [String: Any] {
        [
            "source_repo": source,
            "source_format": "bf16_native",
            "forge_recipe": [
                "body_bits": 4,
                "body_group_size": 64,
                "body_mode": "affine",
                "mtp_policy": "keep_bf16",
            ],
            "forge_inputs": [String: String](),
            "forged_at": "2026-09-22T15:03:46-07:00",
            "mtplx_version": "2.12.0",
            "forged_locally": true,
        ]
    }

    private func recordedSource(of model: URL) -> String? {
        MTPLXRuntimeMetadata.read(
            at: model.appendingPathComponent("mtplx_runtime.json").path
        )?.forgeProvenance?.sourceRepo
    }

    private func makeCompleteModel(
        under root: URL,
        directoryName: String,
        publicModelID: String
    ) throws -> URL {
        try makeCompleteModel(
            under: root,
            directoryName: directoryName,
            runtime: ["public_model_id": publicModelID]
        )
    }

    private func makeCompleteModel(
        under root: URL,
        directoryName: String,
        runtime: [String: Any]?
    ) throws -> URL {
        let model = root.appendingPathComponent(directoryName, isDirectory: true)
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try "{}".write(to: model.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: model.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        if let runtime {
            try JSONSerialization.data(withJSONObject: runtime)
                .write(to: model.appendingPathComponent("mtplx_runtime.json"))
        }
        try #"{"weight_map":{"model.embed_tokens.weight":"model.safetensors"}}"#
            .write(to: model.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([0]).write(to: model.appendingPathComponent("mtp.safetensors"))
        try Data([0]).write(to: model.appendingPathComponent("model.safetensors"))
        return model
    }

    private func temporaryDirectory() -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("ModelLibraryTests-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }
}
