import Darwin
import Foundation

/// The single clock used everywhere in wspr: seconds since boot, the same base as
/// `ProcessInfo.systemUptime` and `CMDeviceMotion.timestamp`.
public enum Clock {
    /// Current time in seconds since boot.
    public static func now() -> Double { ProcessInfo.processInfo.systemUptime }
}

/// Mach timebase used to convert `AVAudioTime.hostTime` ticks to seconds.
public struct MachTimebase: Codable, Equatable, Sendable {
    public let numer: UInt32
    public let denom: UInt32

    public init(numer: UInt32, denom: UInt32) {
        precondition(denom != 0, "mach timebase denom must be non-zero")
        self.numer = numer
        self.denom = denom
    }

    public static let current: MachTimebase = {
        var info = mach_timebase_info_data_t()
        mach_timebase_info(&info)
        return MachTimebase(numer: info.numer, denom: info.denom)
    }()

    /// Converts mach absolute-time ticks to seconds since boot.
    ///
    /// Splits ticks into quotient and remainder by `denom` so the integer part is
    /// exact and only the sub-tick remainder goes through floating point.
    public func seconds(fromHostTicks ticks: UInt64) -> Double {
        let d = UInt64(denom)
        let n = UInt64(numer)
        let whole = ticks / d
        let rem = ticks % d
        let (wholeNanos, overflow) = whole.multipliedReportingOverflow(by: n)
        let nanos: Double
        if overflow {
            nanos = Double(whole) * Double(n) + Double(rem * n) / Double(d)
        } else {
            nanos = Double(wholeNanos) + Double(rem * n) / Double(d)
        }
        return nanos / 1_000_000_000.0
    }

    /// Inverse of `seconds(fromHostTicks:)`, rounded to the nearest tick.
    public func hostTicks(fromSeconds seconds: Double) -> UInt64 {
        UInt64((seconds * 1_000_000_000.0 * Double(denom) / Double(numer)).rounded())
    }
}
