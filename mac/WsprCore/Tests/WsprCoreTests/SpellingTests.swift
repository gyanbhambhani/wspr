import XCTest
@testable import WsprCore

final class SpellingTests: XCTestCase {
    let dict = ["hello", "help", "helmet"]
    func comp(_ p: String) -> [String] { dict.filter { $0.hasPrefix(p) } }

    func testLettersAndAutocomplete() {
        var s = SpellingState()
        XCTAssertEqual(s.apply("hotel", completions: comp).effects, [.type("h")])
        XCTAssertEqual(s.suggestions, [])
        _ = s.apply("echo", completions: comp)
        XCTAssertEqual(s.suggestions, ["hello", "help", "helmet"])
        _ = s.apply("lima", completions: comp)
        XCTAssertEqual(s.currentWord, "hel")
        XCTAssertEqual(s.apply("enter", completions: comp).effects, [.type("lo ")])
        XCTAssertEqual(s.currentWord, "")
    }

    func testCommands() {
        var s = SpellingState()
        _ = s.apply("alpha", completions: comp)
        _ = s.apply("bravo", completions: comp)
        XCTAssertEqual(s.apply("delete", completions: comp).effects, [.backspace(1)])
        XCTAssertEqual(s.currentWord, "a")
        XCTAssertEqual(s.apply("cancel", completions: comp).effects, [.backspace(1)])
        XCTAssertEqual(s.apply("cancel", completions: comp).effects, [])
        XCTAssertEqual(s.apply("enter", completions: comp).effects, [.returnKey])
        XCTAssertEqual(s.apply("send", completions: comp).effects, [.commandReturn])
        XCTAssertEqual(s.apply("space", completions: comp).effects, [.type(" ")])
        XCTAssertEqual(s.apply("rest", completions: comp).effects, [])
    }

    func testSpeechGate() {
        let rate = 16_000.0
        let silence = [Float](repeating: 0.0001, count: 16_000)
        let tone = (0..<8_000).map { Float(0.05 * sin(Double($0) * 0.1)) }
        XCTAssertEqual(SpeechGate.activeSeconds(silence, sampleRate: rate, thresholdDb: -50), 0)
        XCTAssertEqual(SpeechGate.activeSeconds(silence + tone, sampleRate: rate, thresholdDb: -50), 0.5, accuracy: 0.03)
        XCTAssertTrue(SpeechGate.isHallucination(" Thank you. "))
        XCTAssertTrue(SpeechGate.isHallucination("[BLANK_AUDIO]"))
        XCTAssertFalse(SpeechGate.isHallucination("Thank you for the notes"))
    }
}
