import Foundation

/// Streaming 16-bit PCM mono WAV writer. The RIFF header sizes are rewritten on every
/// `flush()`, so after a crash the file is valid up to the last flush (and the raw
/// samples after it are still on disk).
public final class WavWriter {
    public let sampleRate: Int
    public private(set) var samplesWritten: Int64 = 0
    private let handle: FileHandle
    private var pending = Data()

    public init(url: URL, sampleRate: Int) throws {
        precondition(sampleRate > 0)
        self.sampleRate = sampleRate
        FileManager.default.createFile(atPath: url.path, contents: nil)
        handle = try FileHandle(forWritingTo: url)
        try handle.write(contentsOf: Self.header(sampleRate: sampleRate, dataBytes: 0))
    }

    static func header(sampleRate: Int, dataBytes: UInt32) -> Data {
        var d = Data()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        d.append(contentsOf: Array("RIFF".utf8)); u32(36 &+ dataBytes)
        d.append(contentsOf: Array("WAVE".utf8))
        d.append(contentsOf: Array("fmt ".utf8)); u32(16)
        u16(1)                          // PCM
        u16(1)                          // mono
        u32(UInt32(sampleRate))
        u32(UInt32(sampleRate * 2))     // byte rate
        u16(2)                          // block align
        u16(16)                         // bits per sample
        d.append(contentsOf: Array("data".utf8)); u32(dataBytes)
        return d
    }

    /// Appends float samples in [-1, 1]; values outside are clipped.
    public func append(_ samples: UnsafeBufferPointer<Float>) {
        pending.reserveCapacity(pending.count + samples.count * 2)
        for s in samples {
            let clipped = max(-1, min(1, s.isFinite ? s : 0))
            let v = Int16((clipped * 32767).rounded())
            withUnsafeBytes(of: v.littleEndian) { pending.append(contentsOf: $0) }
        }
        samplesWritten += Int64(samples.count)
    }

    public func flush() throws {
        if !pending.isEmpty {
            try handle.seekToEnd()
            try handle.write(contentsOf: pending)
            pending.removeAll(keepingCapacity: true)
        }
        let dataBytes = UInt32(clamping: samplesWritten * 2)
        try handle.seek(toOffset: 4)
        try handle.write(contentsOf: withUnsafeBytes(of: (36 &+ dataBytes).littleEndian) { Data($0) })
        try handle.seek(toOffset: 40)
        try handle.write(contentsOf: withUnsafeBytes(of: dataBytes.littleEndian) { Data($0) })
        try handle.seekToEnd()
    }

    public func close() throws {
        try flush()
        try handle.synchronize()
        try handle.close()
    }
}
