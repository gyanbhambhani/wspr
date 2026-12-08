import AVFoundation
import Foundation
import WhisperKit
import WsprCore

public struct Word: Codable, Equatable, Sendable {
    public var word: String
    /// Seconds from the start of the transcribed audio.
    public var start: Double
    public var end: Double
    public var probability: Double

    public init(word: String, start: Double, end: Double, probability: Double) {
        self.word = word; self.start = start; self.end = end; self.probability = probability
    }
}

public struct Transcript: Codable, Equatable, Sendable {
    public var text: String
    public var words: [Word]
    /// Wall-clock seconds spent in transcription (excludes model load).
    public var latency: Double
    public var audioDuration: Double

    public init(text: String, words: [Word], latency: Double, audioDuration: Double) {
        self.text = text; self.words = words; self.latency = latency; self.audioDuration = audioDuration
    }
}

/// On-device Whisper via WhisperKit. Loads a verified model folder from `ModelStore`;
/// never downloads on its own.
public final class Transcriber: @unchecked Sendable {
    public static let sampleRate: Double = 16_000
    public let modelID: String
    public let loadSeconds: Double
    private let kit: WhisperKit

    public init(modelFolder: URL, modelID: String) async throws {
        let t0 = Clock.now()
        let config = WhisperKitConfig(
            modelFolder: modelFolder.path, tokenizerFolder: modelFolder,
            verbose: false, logLevel: .error, prewarm: true, load: true, download: false)
        kit = try await WhisperKit(config)
        self.modelID = modelID
        loadSeconds = Clock.now() - t0
    }

    public convenience init(store: ModelStore, modelID: String) async throws {
        try await self.init(modelFolder: store.folder(for: modelID), modelID: modelID)
    }

    static func options() -> DecodingOptions {
        DecodingOptions(verbose: false, task: .transcribe, language: "en", temperature: 0,
                        usePrefillPrompt: true, skipSpecialTokens: true, withoutTimestamps: false,
                        wordTimestamps: true)
    }

    /// Transcribes 16 kHz mono float samples.
    public func transcribe(samples16k: [Float]) async throws -> Transcript {
        let t0 = Clock.now()
        let results = try await kit.transcribe(audioArray: samples16k, decodeOptions: Self.options())
        let latency = Clock.now() - t0
        let words = results.flatMap { $0.segments }.flatMap { $0.words ?? [] }.map {
            Word(word: $0.word.trimmingCharacters(in: .whitespaces), start: Double($0.start),
                 end: Double($0.end), probability: Double($0.probability))
        }
        let text = results.map(\.text).joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return Transcript(text: text, words: words, latency: latency,
                          audioDuration: Double(samples16k.count) / Self.sampleRate)
    }

    /// Transcribes mono samples at any rate: resampled to 16 kHz, then (by default)
    /// trimmed and gain-normalised with `AudioPrep`, matching how the whisper fine-tune
    /// was trained. Whispers through the AirPods mic arrive far below Whisper's usual level.
    public func transcribe(samples: [Float], sampleRate: Double, prepare: Bool = true) async throws -> Transcript {
        let x = try Resampler.resample(samples, from: sampleRate, to: Self.sampleRate)
        return try await transcribe(samples16k: prepare ? AudioPrep.prepare(x, sampleRate: Self.sampleRate) : x)
    }
}

public enum Resampler {
    /// Mono float resampling with AVAudioConverter. Only used for model input; recordings
    /// are always stored at the native device rate.
    public static func resample(_ x: [Float], from inRate: Double, to outRate: Double) throws -> [Float] {
        if inRate == outRate || x.isEmpty { return x }
        guard let inFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: inRate, channels: 1, interleaved: false),
              let outFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: outRate, channels: 1, interleaved: false),
              let conv = AVAudioConverter(from: inFmt, to: outFmt),
              let inBuf = AVAudioPCMBuffer(pcmFormat: inFmt, frameCapacity: AVAudioFrameCount(x.count)) else {
            throw NSError(domain: "wspr", code: 2, userInfo: [NSLocalizedDescriptionKey: "Resampler setup failed"])
        }
        conv.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        inBuf.frameLength = AVAudioFrameCount(x.count)
        x.withUnsafeBufferPointer { inBuf.floatChannelData![0].update(from: $0.baseAddress!, count: x.count) }
        let cap = AVAudioFrameCount(Double(x.count) * outRate / inRate) + 1024
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: cap) else { return [] }
        var fed = false
        var err: NSError?
        let status = conv.convert(to: outBuf, error: &err) { _, outStatus in
            if fed { outStatus.pointee = .endOfStream; return nil }
            fed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if status == .error { throw err ?? NSError(domain: "wspr", code: 3) }
        return Array(UnsafeBufferPointer(start: outBuf.floatChannelData![0], count: Int(outBuf.frameLength)))
    }

    /// Reads any audio file as mono float at its native rate (channel 0).
    public static func readMono(url: URL) throws -> (samples: [Float], sampleRate: Double) {
        let file = try AVAudioFile(forReading: url)
        let fmt = file.processingFormat
        guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: AVAudioFrameCount(file.length)) else {
            return ([], fmt.sampleRate)
        }
        try file.read(into: buf)
        let n = Int(buf.frameLength)
        return (Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: n)), fmt.sampleRate)
    }
}
