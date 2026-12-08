import Foundation

public struct PromptSet: Codable, Hashable, Identifiable, Sendable {
    public static let restLabel = "rest"

    public let id: String
    public let title: String
    /// All labels including `rest`.
    public let labels: [String]

    public init(id: String, title: String, labels: [String]) {
        self.id = id
        self.title = title
        self.labels = labels
    }

    public static let yesno = PromptSet(id: "yesno", title: "Yes / No", labels: ["yes", "no", restLabel])

    public static let nato = PromptSet(id: "nato", title: "NATO alphabet", labels: [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
        "sierra", "tango", "uniform", "victor", "whiskey", "xray", "yankee", "zulu", restLabel,
    ])

    public static let commands = PromptSet(id: "commands", title: "Commands", labels: [
        "space", "delete", "enter", "send", "cancel", restLabel,
    ])

    public static let builtIn: [PromptSet] = [.yesno, .nato, .commands]

    public static func named(_ id: String) -> PromptSet? { builtIn.first { $0.id == id } }
}

public enum SessionMode: String, Codable, CaseIterable, Sendable {
    case voiced, whisper, mouthed, mixed
}
