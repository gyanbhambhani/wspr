import Foundation

/// Deterministic 64-bit PRNG so schedules are reproducible from a stored seed.
public struct SplitMix64: RandomNumberGenerator, Sendable {
    private var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

public struct TrialPlan: Equatable, Sendable {
    public let label: String
    /// Blank interval after the response window, in seconds.
    public let blankAfter: Double
}

public struct ProtocolTiming: Codable, Equatable, Sendable {
    public var fixation: Double = 1.0
    public var responseWindow: Double = 2.0
    public var blankMin: Double = 0.8
    public var blankMax: Double = 1.5
    public var calibrationStill: Double = 5.0
    public var nodWindow: Double = 3.0
    public init() {}
}

public enum TrialScheduler {
    /// Block-randomized schedule: each block contains every label exactly once in random
    /// order, so labels stay balanced across the whole session (controls for fatigue and
    /// drift). Avoids repeating a label across a block boundary when there are ≥2 labels.
    public static func blockRandomized(
        labels: [String], reps: Int, seed: UInt64, timing: ProtocolTiming = ProtocolTiming()
    ) -> [TrialPlan] {
        precondition(!labels.isEmpty && reps >= 0)
        precondition(timing.blankMin <= timing.blankMax)
        var rng = SplitMix64(seed: seed)
        var order: [String] = []
        order.reserveCapacity(labels.count * reps)
        for _ in 0..<reps {
            var block = labels.shuffled(using: &rng)
            if labels.count > 1, let last = order.last, block.first == last {
                block.swapAt(0, Int.random(in: 1..<block.count, using: &rng))
            }
            order.append(contentsOf: block)
        }
        return order.map { label in
            let blank = timing.blankMin == timing.blankMax
                ? timing.blankMin
                : Double.random(in: timing.blankMin...timing.blankMax, using: &rng)
            return TrialPlan(label: label, blankAfter: blank)
        }
    }
}
