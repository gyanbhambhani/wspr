import Foundation

/// Writes one session directory incrementally. Thread-safe: all file work happens on a
/// private serial queue, and buffered data is flushed at least every `flushInterval`
/// seconds so a crash loses at most that much.
public final class SessionWriter: @unchecked Sendable {
    public let directory: URL
    public private(set) var meta: SessionMeta

    private let queue = DispatchQueue(label: "wspr.session-writer", qos: .userInitiated)
    private let motionHandle: FileHandle
    private let eventsHandle: FileHandle
    private let audioBlocksHandle: FileHandle
    private var motionBuffer = Data()
    private var audioBlocksBuffer = Data()
    private var wav: WavWriter?
    private var audioTiming: AudioTiming?
    private var timer: DispatchSourceTimer?
    private var closed = false
    private let timebase: MachTimebase
    public private(set) var lastError: Error?

    public init(root: URL, meta: SessionMeta, timebase: MachTimebase = .current,
                flushInterval: Double = 1.0) throws {
        self.meta = meta
        self.timebase = timebase
        directory = root.appendingPathComponent(meta.sessionId, isDirectory: true)
        let fm = FileManager.default
        if fm.fileExists(atPath: directory.path) {
            throw CocoaError(.fileWriteFileExists, userInfo: [NSFilePathErrorKey: directory.path])
        }
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)
        try Self.writeJSON(meta, to: directory.appendingPathComponent("meta.json"))

        let dir = directory
        func open(_ name: String, header: String?) throws -> FileHandle {
            let url = dir.appendingPathComponent(name)
            fm.createFile(atPath: url.path, contents: header.map { Data(($0 + "\n").utf8) } ?? Data())
            let h = try FileHandle(forWritingTo: url)
            try h.seekToEnd()
            return h
        }
        motionHandle = try open("motion.csv", header: MotionSample.csvHeader)
        eventsHandle = try open("events.jsonl", header: nil)
        audioBlocksHandle = try open("audio_blocks.csv", header: "sample_index,frames,engine_sample_time,host_time")

        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + flushInterval, repeating: flushInterval)
        t.setEventHandler { [weak self] in self?.flushLocked() }
        t.resume()
        timer = t
    }

    static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try enc.encode(value).write(to: url, options: .atomic)
    }

    public func appendMotion(_ s: MotionSample) {
        let line = s.csvRow + "\n"
        queue.async { [self] in
            guard !closed else { return }
            motionBuffer.append(contentsOf: line.utf8)
        }
    }

    /// Events are rare and important, so they are written through immediately.
    public func appendEvent(_ e: SessionEvent) {
        queue.async { [self] in
            guard !closed else { return }
            do {
                try eventsHandle.write(contentsOf: Data((try e.jsonLine() + "\n").utf8))
                try eventsHandle.synchronize()
            } catch { lastError = error }
        }
    }

    /// Appends a block of mono audio. `hostTime` is the mach host time of the block's
    /// first sample; `engineSampleTime` is the engine's running sample counter, used
    /// offline to detect dropped audio.
    public func appendAudio(_ samples: [Float], hostTime: UInt64, engineSampleTime: Int64) {
        queue.async { [self] in
            guard !closed else { return }
            do {
                if wav == nil {
                    wav = try WavWriter(url: directory.appendingPathComponent("audio.wav"),
                                        sampleRate: Int(meta.audioSampleRate.rounded()))
                    let timing = AudioTiming(firstSampleHostTime: hostTime, timebase: timebase,
                                             sampleRate: meta.audioSampleRate)
                    audioTiming = timing
                    try Self.writeJSON(timing, to: directory.appendingPathComponent("audio_timing.json"))
                }
                guard let wav else { return }
                audioBlocksBuffer.append(contentsOf:
                    "\(wav.samplesWritten),\(samples.count),\(engineSampleTime),\(hostTime)\n".utf8)
                samples.withUnsafeBufferPointer { wav.append($0) }
            } catch { lastError = error }
        }
    }

    private func flushLocked() {
        do {
            if !motionBuffer.isEmpty {
                try motionHandle.write(contentsOf: motionBuffer)
                motionBuffer.removeAll(keepingCapacity: true)
            }
            if !audioBlocksBuffer.isEmpty {
                try audioBlocksHandle.write(contentsOf: audioBlocksBuffer)
                audioBlocksBuffer.removeAll(keepingCapacity: true)
            }
            try wav?.flush()
        } catch { lastError = error }
    }

    public func flush() { queue.sync { flushLocked() } }

    /// Flushes everything, rewrites `meta.json` with end info, and closes all files.
    public func close(endReason: String) {
        queue.sync {
            guard !closed else { return }
            timer?.cancel()
            flushLocked()
            closed = true
            do {
                try wav?.close()
                for h in [motionHandle, eventsHandle, audioBlocksHandle] {
                    try h.synchronize()
                    try h.close()
                }
                meta.endedAt = ISO8601DateFormatter().string(from: Date())
                meta.endReason = endReason
                try Self.writeJSON(meta, to: directory.appendingPathComponent("meta.json"))
            } catch { lastError = error }
        }
    }

    public var audioSamplesWritten: Int64 { queue.sync { wav?.samplesWritten ?? 0 } }
}
