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
    private let lock = NSLock()
    private(set) var sampleRate: Double = 0
    var onLevel: ((Float) -> Void)?

    var isRunning: Bool { source?.isRunning ?? false }

    func start(deviceID: AudioDeviceID?) throws {
        if let s = source, s.isRunning { return }
        let s = AudioInputSource()
        sampleRate = s.inputFormat.sampleRate
        s.onBlock = { [weak self] b in
            guard let self else { return }
            self.lock.lock()
            if self.collecting { self.blocks.append(b) }
            self.lock.unlock()
            var e: Float = 0
            for x in b.samples { e += x * x }
            self.onLevel?((e / Float(max(1, b.samples.count))).squareRoot())
        }
        try s.start(deviceID: deviceID)
        source = s
    }

    func stop() { source?.stop(); source = nil }

    func beginCollecting() {
        lock.lock(); blocks = []; collecting = true; lock.unlock()
    }

    func endCollecting() -> [AudioInputSource.Block] {
        lock.lock(); defer { lock.unlock() }
        collecting = false
        let b = blocks
        blocks = []
        return b
    }
}
