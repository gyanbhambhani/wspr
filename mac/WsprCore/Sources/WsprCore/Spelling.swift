import Foundation

/// Silent-mode output logic: NATO words → letters, commands → actions, and prefix
/// autocomplete. Pure state machine; the app supplies the effects and the completion
/// source (NSSpellChecker), so this is unit-testable.
public struct SpellingState: Sendable {
    public enum Effect: Equatable, Sendable {
        case type(String)
        case backspace(Int)
        case returnKey
        case commandReturn
    }

    public private(set) var currentWord = ""
    public private(set) var suggestions: [String] = []

    public init() {}

    public mutating func reset() { currentWord = ""; suggestions = [] }

    /// Applies one recognized label. Returns the effects to perform and a short description.
    public mutating func apply(_ label: String, completions: (String) -> [String]) -> (effects: [Effect], description: String) {
        if let ch = Vocabulary.letter(for: label) {
            currentWord.append(ch)
            suggestions = currentWord.count >= 2 ? Array(completions(currentWord).prefix(3)) : []
            return ([.type(String(ch))], "\(label) → \(ch)")
        }
        switch Vocabulary.command(for: label) {
        case .space:
            reset(); return ([.type(" ")], "space")
        case .delete:
            if !currentWord.isEmpty { currentWord.removeLast() }
            suggestions = currentWord.count >= 2 ? Array(completions(currentWord).prefix(3)) : []
            return ([.backspace(1)], "delete")
        case .enter:
            if currentWord.count >= 2, let s = suggestions.first, s.lowercased().hasPrefix(currentWord), s.count > currentWord.count {
                let rest = String(s.dropFirst(currentWord.count))
                reset()
                return ([.type(rest + " ")], "completed “\(s)”")
            }
            reset(); return ([.returnKey], "enter")
        case .send:
            reset(); return ([.commandReturn], "send")
        case .cancel:
            let n = currentWord.count
            reset(); return (n > 0 ? [.backspace(n)] : [], "cancel")
        case nil:
            return ([], label)
        }
    }
}

public enum SpeechGate {
    /// Seconds of audio whose 20 ms frame RMS exceeds `thresholdDb` (dBFS).
    public static func activeSeconds(_ audio: [Float], sampleRate: Double, thresholdDb: Double) -> Double {
        let n = max(1, Int(sampleRate * 0.02))
        var active = 0
        var i = 0
        while i + n <= audio.count {
            var e: Float = 0
            for j in i..<(i + n) { e += audio[j] * audio[j] }
            if 10 * log10(Double(e / Float(n)) + 1e-12) > thresholdDb { active += 1 }
            i += n
        }
        return Double(active) * 0.02
    }

    /// Whisper models sometimes emit these on near-silence.
    public static func isHallucination(_ text: String) -> Bool {
        let raw = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.hasPrefix("[") && raw.hasSuffix("]") || raw.hasPrefix("(") && raw.hasSuffix(")") { return true }
        let s = raw.lowercased().trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        return ["", "you", "thank you", "thanks for watching", "bye"].contains(s)
    }
}
