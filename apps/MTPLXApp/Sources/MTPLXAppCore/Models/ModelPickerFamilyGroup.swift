import Foundation

/// The family a model is listed under in the model menu.
///
/// Worked out from what a row already holds (its name and its Hugging Face
/// repo), so grouping the menu never reads a file. A name the app does not
/// know lands under Other.
public enum ModelPickerFamilyGroup: String, CaseIterable, Equatable, Sendable {
    case qwen4
    case flashNext
    case mistral
    case qwen38
    case qwen36
    case qwen35
    case inkling
    case bonsai
    case gemma
    case other

    /// The section header. Product names read the same in every language;
    /// only the catch-all is translated.
    public var title: String {
        switch self {
        case .qwen4: return "Qwen 4"
        case .flashNext: return "Flash-Next"
        case .mistral: return "Mistral"
        case .qwen38: return "Qwen 3.8"
        case .qwen36: return "Qwen 3.6"
        case .qwen35: return "Qwen 3.5"
        case .inkling: return "Inkling"
        case .bonsai: return "Bonsai"
        case .gemma: return "Gemma"
        case .other: return tr("Other models")
        }
    }

    public static func group(displayName: String, reference: String) -> ModelPickerFamilyGroup {
        let text = (displayName + " " + reference)
            .lowercased()
            .replacingOccurrences(of: "_", with: "-")
        func names(_ pattern: String) -> Bool {
            text.range(of: pattern, options: .regularExpression) != nil
        }
        // Flash-Next before the Qwen version tokens: its packs are named
        // "Qwen3.8-Flash-Next" and are a family of their own.
        if names("flash[ .-]?next") { return .flashNext }
        if names("mistral|nemochonk") { return .mistral }
        if names("bonsai") { return .bonsai }
        if names("inkling") { return .inkling }
        if names("gemma") { return .gemma }
        // A model that is built on Qwen but sold under its own name is not
        // listed as Qwen.
        if names("mimo|laguna|step|deepseek|glm") { return .other }
        if names("qwen[ .-]?4") { return .qwen4 }
        if names("qwen[ .-]?3[ .-]?8(?![0-9]*b)") { return .qwen38 }
        if names("qwen[ .-]?3[ .-]?6") { return .qwen36 }
        if names("qwen[ .-]?3[ .-]?5") { return .qwen35 }
        return .other
    }

    /// `items` as menu sections: each family once, in the order its first
    /// model is listed, with its models in their listed order. The user's
    /// own order decides which family leads.
    public static func sections<Item>(
        _ items: [Item],
        group: (Item) -> ModelPickerFamilyGroup
    ) -> [(group: ModelPickerFamilyGroup, items: [Item])] {
        var order: [ModelPickerFamilyGroup] = []
        var members: [ModelPickerFamilyGroup: [Item]] = [:]
        for item in items {
            let family = group(item)
            if members[family] == nil { order.append(family) }
            members[family, default: []].append(item)
        }
        return order.map { (group: $0, items: members[$0] ?? []) }
    }
}
