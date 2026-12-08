import AVFoundation
import Foundation
import WsprCore

/// Keeps the last `seconds` of headphone motion so silent mode has the pre-press baseline.
final class MotionRing: @unchecked Sendable {
    private var buf: [MotionSample] = []
    private let lock = NSLock()
    let seconds: Double
    init(seconds: Double = 30) { self.seconds = seconds }

    func append(_ s: MotionSample) {
        lock.lock(); defer { lock.unlock() }
        buf.append(s)
        if let last = buf.last, let first = buf.first, last.t - first.t > seconds + 5 {
            let cutoff = last.t - seconds
            buf.removeFirst(buf.firstIndex { $0.t >= cutoff } ?? 0)
        }
    }

    func samples(from a: Double, to b: Double) -> [MotionSample] {
        lock.lock(); defer { lock.unlock() }
        return buf.filter { $0.t >= a && $0.t <= b }
    }

    var latestT: Double? { lock.lock(); defer { lock.unlock() }; return buf.last?.t }
    var count: Int { lock.lock(); defer { lock.unlock() }; return buf.count }
}

/// One push-to-talk capture: audio blocks with host times, plus press/release times.
struct Utterance {
    var pressT: Double
    var releaseT: Double
    var audio: [Float]
    var sampleRate: Double
    var blocks: [AudioInputSource.Block]
    var motion: [MotionSample]
}

/// Mic capture for push-to-talk. Optionally kept running ("warm") because opening the
/// AirPods mic switches Bluetooth profiles, which takes time.
final class PTTAudio: @unchecked Sendable {
    private var source: AudioInputSource?
    private var collecting = false
    private var blocks: [AudioInputSource.Block] = []
    /// Last ~0.6 s of audio while the mic is warm, so speech that starts right as the key
    /// goes down isn't clipped.
    private var preRoll: [AudioInputSource.Block] = []
    private let preRollSeconds = 0.6
    private let lock = NSLock()
    private(set) var sampleRate: Double = 0
    var onLevel: ((Float) -> Void)?
    /// Called once per collection, on the audio thread, when the first block arrives
    /// (the AirPods mic can take a second to come up from cold).
    var onFirstBlock: (() -> Void)?
    private var awaitingFirst = false

    var isRunning: Bool { source?.isRunning ?? false }

    func start(deviceID: AudioDeviceID?) throws {
        if let s = source, s.isRunning { return }
        let s = AudioInputSource()
        sampleRate = s.inputFormat.sampleRate
        s.onBlock = { [weak self] b in
            guard let self else { return }
            self.lock.lock()
            if self.collecting { self.blocks.append(b) }
            self.preRoll.append(b)
            if let first = self.preRoll.first, b.receivedAt - first.receivedAt > self.preRollSeconds {
                self.preRoll.removeFirst()
            }
            let notify = self.awaitingFirst && self.collecting
            if notify { self.awaitingFirst = false }
            self.lock.unlock()
            if notify { self.onFirstBlock?() }
            var e: Float = 0
            for x in b.samples { e += x * x }
            self.onLevel?((e / Float(max(1, b.samples.count))).squareRoot())
        }
        try s.start(deviceID: deviceID)
        source = s
    }

    func stop() {
        source?.stop(); source = nil
        lock.lock(); preRoll = []; lock.unlock()
    }

    /// Starts an utterance. If the mic was already running, the last `preRoll` seconds
    /// before the key press are included. Returns whether audio is already flowing.
    @discardableResult
    func beginCollecting(preRoll seconds: Double = 0.3) -> Bool {
        lock.lock(); defer { lock.unlock() }
        let now = Clock.now()
        blocks = preRoll.filter { $0.receivedAt >= now - seconds }
        collecting = true
        let flowing = preRoll.last.map { now - $0.receivedAt < 0.25 } ?? false
        awaitingFirst = !flowing
        return flowing
    }

    func endCollecting() -> [AudioInputSource.Block] {
        lock.lock(); defer { lock.unlock() }
        collecting = false
        let b = blocks
        blocks = []
        return b
    }
}
