import AVFoundation
import Foundation

/// Plays digital silence to the default output device.
///
/// On macOS, AirPods only stream head-motion data while there is an active
/// audio output session to them; with nothing playing, `CMHeadphoneMotionManager`
/// reports the headphones as disconnected and delivers no samples. Running this
/// alongside motion updates keeps the sensors streaming. The output is all zeros,
/// so it is inaudible.
public final class SilentOutput: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private var observer: NSObjectProtocol?
    private var wanted = false

    public init() {
        let format = engine.outputNode.inputFormat(forBus: 0)
        let source = AVAudioSourceNode { _, _, frameCount, bufferList -> OSStatus in
            for buffer in UnsafeMutableAudioBufferListPointer(bufferList) {
                if let data = buffer.mData { memset(data, 0, Int(buffer.mDataByteSize)) }
            }
            _ = frameCount
            return noErr
        }
        engine.attach(source)
        engine.connect(source, to: engine.mainMixerNode,
                       format: AVAudioFormat(standardFormatWithSampleRate: format.sampleRate > 0 ? format.sampleRate : 48_000,
                                             channels: 1))
        // Restart after output route changes (e.g. AirPods reconnect).
        observer = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            guard let self, self.wanted else { return }
            motionLog.notice("output configuration changed; restarting silent output")
            self.engine.stop()
            self.startEngine()
        }
    }

    public func start() {
        wanted = true
        startEngine()
    }

    public func stop() {
        wanted = false
        engine.stop()
    }

    private func startEngine() {
        guard !engine.isRunning else { return }
        do {
            try engine.start()
            motionLog.notice("silent output started")
        } catch {
            motionLog.error("silent output failed: \(error.localizedDescription, privacy: .public)")
        }
    }

    deinit {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        engine.stop()
    }
}
