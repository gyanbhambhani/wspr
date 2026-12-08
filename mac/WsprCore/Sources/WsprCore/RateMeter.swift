import Foundation

/// Rolling estimate of sample rate and timing jitter from sample timestamps.
public struct RateMeter: Sendable {
    public let capacity: Int
    private var times: [Double] = []
    private var head = 0

    public init(capacity: Int = 256) {
        precondition(capacity >= 3)
        self.capacity = capacity
        times.reserveCapacity(capacity)
    }

    public mutating func add(_ t: Double) {
        if times.count < capacity {
            times.append(t)
        } else {
            times[head] = t
            head = (head + 1) % capacity
        }
    }

    public mutating func reset() { times.removeAll(keepingCapacity: true); head = 0 }

    private var ordered: [Double] {
        times.count < capacity ? times : Array(times[head...] + times[..<head])
    }

    public struct Stats: Equatable, Sendable {
        public let rateHz: Double
        public let medianIntervalMs: Double
        public let jitterMs: Double  // std of intervals
        public let maxIntervalMs: Double
        public let count: Int
    }

    public var stats: Stats? {
        let t = ordered
        guard t.count >= 3, let first = t.first, let last = t.last, last > first else { return nil }
        let dts = zip(t.dropFirst(), t).map { $0 - $1 }
        let mean = dts.reduce(0, +) / Double(dts.count)
        let variance = dts.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(dts.count)
        let sorted = dts.sorted()
        let median = sorted.count % 2 == 1
            ? sorted[sorted.count / 2]
            : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        return Stats(
            rateHz: Double(t.count - 1) / (last - first),
            medianIntervalMs: median * 1000,
            jitterMs: variance.squareRoot() * 1000,
            maxIntervalMs: (sorted.last ?? 0) * 1000,
            count: t.count
        )
    }
}
