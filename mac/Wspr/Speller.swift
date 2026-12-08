import AppKit
import WsprCore

/// Applies silent-mode labels to the focused app using `SpellingState`, with system
/// spell-checker completions for autocomplete.
@MainActor
final class Speller: ObservableObject {
    @Published private(set) var suggestions: [String] = []
    private var state = SpellingState()
    private var lastInput = Date.distantPast

    func apply(_ label: String) -> String {
        if Date().timeIntervalSince(lastInput) > 30 { state.reset() }
        lastInput = Date()
        let (effects, desc) = state.apply(label) { prefix in
            NSSpellChecker.shared.completions(forPartialWordRange: NSRange(location: 0, length: prefix.utf16.count),
                                              in: prefix, language: "en", inSpellDocumentWithTag: 0) ?? []
        }
        for e in effects {
            switch e {
            case .type(let s): Typer.type(s)
            case .backspace(let n): Typer.backspace(n)
            case .returnKey: Typer.returnKey()
            case .commandReturn: Typer.returnKey(flags: .maskCommand)
            }
        }
        suggestions = state.suggestions
        return desc
    }

    func reset() { state.reset(); suggestions = [] }
}
