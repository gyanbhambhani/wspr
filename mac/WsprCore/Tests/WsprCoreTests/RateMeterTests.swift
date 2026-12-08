import XCTest
@testable import WsprCore

final class RateMeterTests: XCTestCase {
    func testUniform25Hz() {
        var m = RateMeter(capacity: 50)
        for i in 0..<100 { m.add(1000 + Double(i) * 0.04) }
        let s = m.stats!
        XCTAssertEqual(s.rateHz, 25, accuracy: 1e-6)
        XCTAssertEqual(s.medianIntervalMs, 40, accuracy: 1e-6)
        XCTAssertEqual(s.jitterMs, 0, accuracy: 1e-6)
        XCTAssertEqual(s.count, 50)
    }

    func testJitterAndGap() {
        var m = RateMeter(capacity: 10)
        for t in [0.0, 0.01, 0.02, 0.03, 0.13] { m.add(t) }
        let s = m.stats!
        XCTAssertEqual(s.maxIntervalMs, 100, accuracy: 1e-9)
        XCTAssertEqual(s.medianIntervalMs, 10, accuracy: 1e-9)
        XCTAssertGreaterThan(s.jitterMs, 30)
    }

    func testTooFewSamples() {
        var m = RateMeter()
        m.add(1); m.add(2)
        XCTAssertNil(m.stats)
    }
}
