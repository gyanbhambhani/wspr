import Foundation

/// Silent-mode vocabulary v1. Mirrors ml/wspr/vocab.py.
public enum Vocabulary {
    public static let nato = PromptSet.nato.labels.filter { $0 != PromptSet.restLabel }
    public static let commands = PromptSet.commands.labels.filter { $0 != PromptSet.restLabel }
    public static let rest = PromptSet.restLabel
    public static let v1 = nato + commands + [rest]

    static let aliases: [String: String] = [
        "alfa": "alpha", "juliett": "juliet", "x-ray": "xray", "x ray": "xray", "whisky": "whiskey",
        "charly": "charlie", "kilogram": "kilo", "mic": "mike", "back space": "delete", "backspace": "delete",
        "return": "enter",
    ]

    /// Maps an ASR word to a vocabulary label (excluding rest), or nil.
    public static func normalize(_ word: String) -> String? {
        var w = word.lowercased().trimmingCharacters(in: .whitespaces)
        w = String(w.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) || $0 == " " || $0 == "-" || $0 == "_" })
            .trimmingCharacters(in: .whitespaces)
        w = aliases[w] ?? w
        w = w.replacingOccurrences(of: "-", with: "")
        return (v1.contains(w) && w != rest) ? w : nil
    }

    public static func letter(for label: String) -> Character? {
        nato.contains(label) ? label.first : nil
    }

    public enum Command: String, CaseIterable, Sendable { case space, delete, enter, send, cancel }

    public static func command(for label: String) -> Command? { Command(rawValue: label) }
}
