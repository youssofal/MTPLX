import Foundation

/// The model menu's rows as the user arranged them: which are listed, which
/// are hidden, and in what order.
///
/// Built from the catalog's rows (in catalog order) and the two stored
/// lists, `model_order` and `hidden_models`. It holds names only and reads
/// nothing from disk, so the menu can rebuild it on every render.
///
/// The app writes a row's stored name into the lists: its own id
/// (`MTPLXModelOption.id`), or for a folder found in a model library the
/// folder's path. `mtplx models hide` shares the same lists and writes the
/// name it knows the model by: the catalog id, or the Hugging Face repo or
/// folder name of a model that is not in the catalog. A stored entry
/// therefore names a row by its id, its stored name, or any of the row's
/// other names (`Row.aliases`).
///
/// Three rules hold everywhere:
/// - The model in use is always listed. Hiding it is refused, and a stored
///   `hidden_models` entry for it (a hand edit, a model picked some other
///   way) keeps it listed until another model is in use.
/// - A row neither list names (a model added later) follows the ordered
///   rows in catalog order.
/// - A stored entry that names no row right now (a model on a drive that is
///   not connected) is kept in both lists, so it returns where it was,
///   hidden or not.
public struct ModelPickerArrangement: Equatable, Sendable {
    /// One row the menu can show: its id, the other names a stored entry
    /// may know it by (its Hugging Face repo, its folder), and the name the
    /// app writes for it.
    public struct Row: Equatable, Sendable {
        public let id: String
        public let aliases: [String]
        /// What the app writes into the lists for this row: the id, unless
        /// the row is better known to `mtplx models` by another name.
        public let storedName: String

        public init(id: String, aliases: [String] = [], storedName: String? = nil) {
            self.id = id
            self.aliases = aliases
            let name = storedName?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            self.storedName = name.isEmpty ? id : name
        }
    }

    /// Row ids in the normal menu, in display order.
    public let visible: [String]
    /// Row ids kept out of the normal menu, in display order. Manage mode
    /// lists them under their own heading so they can be shown again.
    public let hidden: [String]

    private let catalog: Set<String>
    private let active: Set<String>
    private let flaggedHidden: Set<String>
    /// Every name a stored entry may use, folded, to the row id it names.
    private let names: [String: String]
    /// Row id to the name the app writes, for the rows where they differ.
    private let storedNames: [String: String]

    /// - Parameters:
    ///   - rows: every row the menu can show, in catalog order.
    ///   - active: the row ids of the model in use (the selected row).
    ///   - modelOrder: the stored `model_order`.
    ///   - hiddenModels: the stored `hidden_models`.
    public init(
        rows: [Row],
        active: Set<String> = [],
        modelOrder: [String] = [],
        hiddenModels: [String] = []
    ) {
        var seen = Set<String>()
        let rows = rows.filter { seen.insert($0.id).inserted }
        let ids = rows.map(\.id)
        let known = Set(ids)

        // A row's own id always wins over another row's alias, and the
        // first row to claim an alias keeps it.
        var names: [String: String] = [:]
        for row in rows {
            for key in Self.keys(row.id) where names[key] == nil {
                names[key] = row.id
            }
        }
        var storedNames: [String: String] = [:]
        for row in rows {
            if row.storedName != row.id {
                storedNames[row.id] = row.storedName
            }
            for alias in [row.storedName] + row.aliases {
                for key in Self.keys(alias) where names[key] == nil {
                    names[key] = row.id
                }
            }
        }
        func rowID(_ entry: String) -> String? {
            Self.keys(entry).lazy.compactMap { names[$0] }.first
        }

        var placed = Set<String>()
        var ordered: [String] = []
        ordered.reserveCapacity(ids.count)
        for entry in modelOrder {
            guard let id = rowID(entry), placed.insert(id).inserted else { continue }
            ordered.append(id)
        }
        for id in ids where placed.insert(id).inserted {
            ordered.append(id)
        }
        let flagged = Set(hiddenModels.compactMap(rowID))

        self.catalog = known
        self.active = active
        self.flaggedHidden = flagged
        self.names = names
        self.storedNames = storedNames
        self.hidden = ordered.filter { flagged.contains($0) && !active.contains($0) }
        let hiddenNow = Set(self.hidden)
        self.visible = ordered.filter { !hiddenNow.contains($0) }
    }

    /// Rows known by their ids alone.
    public init(
        catalog: [String],
        active: Set<String> = [],
        modelOrder: [String] = [],
        hiddenModels: [String] = []
    ) {
        self.init(
            rows: catalog.map { Row(id: $0) },
            active: active,
            modelOrder: modelOrder,
            hiddenModels: hiddenModels
        )
    }

    /// The forms a name is compared in: as written apart from case, and with
    /// the separators folded the way `mtplx models` folds them, so
    /// `Org--Name` and `org/name` are one name.
    private static func keys(_ name: String) -> [String] {
        let exact = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !exact.isEmpty else { return [] }
        let folded = exact
            .replacingOccurrences(of: "\\", with: "/")
            .replacingOccurrences(of: "--", with: "/")
        return folded == exact ? [exact] : [exact, folded]
    }

    /// The row a stored entry names, or nil when no row answers to it.
    public func rowID(for entry: String) -> String? {
        Self.keys(entry).lazy.compactMap { names[$0] }.first
    }

    /// The name the app writes into the lists for the row `id`.
    public func storedName(for id: String) -> String {
        storedNames[id] ?? id
    }

    /// Whether `id` is out of the normal menu right now.
    public func isHidden(_ id: String) -> Bool {
        hidden.contains(id)
    }

    /// Whether `id` is the model in use.
    public func isActive(_ id: String) -> Bool {
        active.contains(id)
    }

    /// Whether `hidden_models` names `id`. True for a hidden row, and for
    /// the model in use when it stays listed in spite of a stored entry.
    public func isFlaggedHidden(_ id: String) -> Bool {
        flaggedHidden.contains(id)
    }

    /// Whether `id` may be hidden: any listed row but the model in use.
    public func canHide(_ id: String) -> Bool {
        catalog.contains(id) && !active.contains(id) && !isHidden(id)
    }

    /// Whether `id` can move `offset` places among the listed rows.
    public func canMove(_ id: String, by offset: Int) -> Bool {
        guard offset != 0, let index = visible.firstIndex(of: id) else { return false }
        return visible.indices.contains(index + offset)
    }

    // MARK: Reordering

    /// `model_order` after moving `id` `offset` places among the listed
    /// rows (the up and down arrows), or nil when it cannot move that far.
    public func modelOrder(moving id: String, by offset: Int, stored: [String]) -> [String]? {
        guard canMove(id, by: offset), let index = visible.firstIndex(of: id) else { return nil }
        var rows = visible
        rows.remove(at: index)
        rows.insert(id, at: index + offset)
        return storedOrder(visible: rows, stored: stored)
    }

    /// `model_order` after dropping `id` on `target` (drag and drop): `id`
    /// takes the place `target` holds, and the rows between shift by one.
    /// Nil when either is not a listed row or they are the same row.
    public func modelOrder(moving id: String, onto target: String, stored: [String]) -> [String]? {
        guard id != target,
              let from = visible.firstIndex(of: id),
              let to = visible.firstIndex(of: target)
        else { return nil }
        var rows = visible
        rows.remove(at: from)
        rows.insert(id, at: to)
        return storedOrder(visible: rows, stored: stored)
    }

    /// The list to store: the listed rows in their new order, the hidden
    /// rows after them (so a row shown again rejoins at the end of the
    /// list), then every stored entry that names no row right now. Rows
    /// are written by their stored names, whatever name the old list knew
    /// them by.
    private func storedOrder(visible rows: [String], stored: [String]) -> [String] {
        let absent = stored.filter { rowID(for: $0) == nil }
        return MTPLXAppConfiguration.normalizedModelIDList(
            (rows + hidden).map(storedName(for:)) + absent
        )
    }

    // MARK: Hiding

    /// `hidden_models` after hiding `id`, or nil when it may not be hidden
    /// (the model in use, a row that is already hidden, an unknown id).
    public func hiddenModels(hiding id: String, stored: [String]) -> [String]? {
        guard canHide(id) else { return nil }
        return MTPLXAppConfiguration.normalizedModelIDList(stored + [storedName(for: id)])
    }

    /// `hidden_models` after showing `id` again: every stored entry that
    /// names the row is taken out, whichever of its names it used. Entries
    /// for other rows, and entries that name no row right now, stay.
    /// Showing a row that was never hidden returns the list unchanged.
    public func hiddenModels(showing id: String, stored: [String]) -> [String] {
        MTPLXAppConfiguration.normalizedModelIDList(
            stored.filter { $0 != id && rowID(for: $0) != id }
        )
    }
}
