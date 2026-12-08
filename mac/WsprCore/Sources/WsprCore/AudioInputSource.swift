import AVFoundation
import AudioToolbox
import CoreAudio
import Foundation

/// Captures mono audio from the default input device at its native rate (no resampling).
public final class AudioInputSource: @unchecked Sendable {
    public struct Block: Sendable {
        public let samples: [Float]
        public let hostTime: UInt64
        public let engineSampleTime: Int64
        public let receivedAt: Double
    }

    private let engine = AVAudioEngine()
    private var configObserver: NSObjectProtocol?
    public var onBlock: (@Sendable (Block) -> Void)?
    public var onConfigurationChange: (@Sendable () -> Void)?

    public init() {}

    /// Native format of the current input device.
    public var inputFormat: AVAudioFormat { engine.inputNode.outputFormat(forBus: 0) }

    public static func requestMicrophoneAccess() async -> Bool {
        await AVCaptureDevice.requestAccess(for: .audio)
    }

    /// Starts capture. `deviceID` selects a specific input device; nil uses the system default.
    public func start(deviceID: AudioDeviceID? = nil) throws {
        let input = engine.inputNode
        if var id = deviceID, let unit = input.audioUnit {
            let status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                              &id, UInt32(MemoryLayout<AudioDeviceID>.size))
            if status != noErr {
                throw NSError(domain: "wspr", code: Int(status), userInfo: [
                    NSLocalizedDescriptionKey: "Could not select the audio input device (\(status))."])
            }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(domain: "wspr", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "No audio input device available."])
        }
        input.removeTap(onBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, when in
            guard let self, let ch = buffer.floatChannelData else { return }
            let received = Clock.now()
            let n = Int(buffer.frameLength)
            // Mono: take channel 0. Never resample here.
            let samples = Array(UnsafeBufferPointer(start: ch[0], count: n))
            let host = when.isHostTimeValid ? when.hostTime : 0
            let st = when.isSampleTimeValid ? when.sampleTime : -1
            self.onBlock?(Block(samples: samples, hostTime: host, engineSampleTime: st, receivedAt: received))
        }
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in self?.onConfigurationChange?() }
        engine.prepare()
        try engine.start()
    }

    public var isRunning: Bool { engine.isRunning }

    public func stop() {
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        if let o = configObserver { NotificationCenter.default.removeObserver(o) }
        configObserver = nil
    }
}
