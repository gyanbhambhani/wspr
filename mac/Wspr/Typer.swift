import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics

/// Types into the focused app with synthetic keyboard events (needs Accessibility).
enum Typer {
    static var isTrusted: Bool { AXIsProcessTrusted() }

    static func promptForTrust() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        _ = AXIsProcessTrustedWithOptions([key: true] as CFDictionary)
    }

    private static let source = CGEventSource(stateID: .hidSystemState)

    /// Types arbitrary Unicode text. Flags are cleared so a still-held hotkey modifier
    /// doesn't turn letters into shortcuts.
    static func type(_ text: String) {
        let units = Array(text.utf16)
        var i = 0
        while i < units.count {
            let chunk = Array(units[i..<min(i + 16, units.count)])
            for down in [true, false] {
                guard let e = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: down) else { continue }
                e.flags = []
                chunk.withUnsafeBufferPointer { e.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: $0.baseAddress) }
                e.post(tap: .cghidEventTap)
            }
            i += 16
        }
    }

    static func key(_ code: Int, flags: CGEventFlags = []) {
        for down in [true, false] {
            guard let e = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(code), keyDown: down) else { continue }
            e.flags = flags
            e.post(tap: .cghidEventTap)
        }
    }

    static func backspace(_ n: Int = 1) { for _ in 0..<max(0, n) { key(kVK_Delete) } }
    static func returnKey(flags: CGEventFlags = []) { key(kVK_Return, flags: flags) }
}
