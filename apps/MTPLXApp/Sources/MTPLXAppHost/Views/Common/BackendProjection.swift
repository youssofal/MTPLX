import Combine
import SwiftUI
import MTPLXAppCore

// MARK: - BackendProjection
//
// `MTPLXBackendStore` is one observable object with dozens of published
// fields, and the engine's stream writes several of them many times a
// second. A view that observes the store directly is re-evaluated on every
// one of those writes, whether or not anything it shows changed: a log line
// redraws a chart, an idle tick redraws a gauge.
//
// A projection reads the store down to one Equatable value and publishes
// only when that value changes. The view holds the store as a plain
// reference (read when it draws, never observed) and observes the
// projection instead, so it is redrawn exactly when what it shows is
// different. Writes inside one run-loop turn are folded into one read.

@MainActor
final class BackendProjection<Value: Equatable>: ObservableObject {
    @Published private(set) var value: Value

    private weak var backend: MTPLXBackendStore?
    private let read: @MainActor (MTPLXBackendStore) -> Value
    private var cancellable: AnyCancellable?
    private var refreshPending = false

    init(backend: MTPLXBackendStore, _ read: @escaping @MainActor (MTPLXBackendStore) -> Value) {
        self.backend = backend
        self.read = read
        value = read(backend)
        cancellable = backend.objectWillChange.sink { [weak self] _ in
            self?.scheduleRefresh()
        }
    }

    private func scheduleRefresh() {
        guard !refreshPending else { return }
        refreshPending = true
        Task { @MainActor [weak self] in
            // `objectWillChange` fires before the write lands.
            await Task.yield()
            guard let self else { return }
            refreshPending = false
            guard let backend else { return }
            let next = read(backend)
            if next != value {
                value = next
            }
        }
    }
}
