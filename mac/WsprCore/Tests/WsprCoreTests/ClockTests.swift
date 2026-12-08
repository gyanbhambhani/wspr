import Darwin
import XCTest
@testable import WsprCore

final class ClockTests: XCTestCase {
    // Known values shared with ml/tests/test_align.py — keep in sync.
    func testAppleSiliconTimebase() {
        let tb = MachTimebase(numer: 125, denom: 3)  // 24 MHz
        XCTAssertEqual(tb.seconds(fromHostTicks: 24_000_000), 1.0, accuracy: 1e-12)
        XCTAssertEqual(tb.seconds(fromHostTicks: 0), 0.0)
        XCTAssertEqual(tb.seconds(fromHostTicks: 1), 125.0 / 3.0 / 1e9, accuracy: 1e-15)
        // ~11.6 days of uptime: integer part must stay exact.
        XCTAssertEqual(tb.seconds(fromHostTicks: 24_000_000_000_001), 1_000_000.0 + 125.0 / 3.0 / 1e9, accuracy: 1e-9)
    }

    func testIdentityTimebase() {
        let tb = MachTimebase(numer: 1, denom: 1)  // Intel
        XCTAssertEqual(tb.seconds(fromHostTicks: 1_500_000_000), 1.5, accuracy: 1e-12)
    }

    func testRoundTrip() {
        let tb = MachTimebase(numer: 125, denom: 3)
        for s in [0.0, 0.001, 12.345678, 98_765.4321] {
            XCTAssertEqual(tb.seconds(fromHostTicks: tb.hostTicks(fromSeconds: s)), s, accuracy: 1e-7)
        }
    }

    func testHostClockMatchesSystemUptime() {
        // The core clock assumption: mach_absolute_time and systemUptime share a base.
        let a = Clock.now()
        let host = MachTimebase.current.seconds(fromHostTicks: mach_absolute_time())
        let b = Clock.now()
        XCTAssertGreaterThanOrEqual(host, a - 0.001)
        XCTAssertLessThanOrEqual(host, b + 0.001)
    }
}
