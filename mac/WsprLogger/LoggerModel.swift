import AppKit
import Foundation
import SwiftUI
import WsprCore

/// Small lock-protected box for state touched from capture queues.
final class Locked<T>: @unchecked Sendable {
    private var value: T
    private let lock = NSLock()
    init(_ v: T) { value = v }
    func with<R>(_ body: (inout T) -> R) -> R { lock.lock(); defer { lock.unlock() }; return body(&value) }
}

struct CaptureStats {
    var all = RateMeter(capacity: 256)
    var perBud: [SensorLocation: RateMeter] = [:]
    var lastLocation: SensorLocation?
    var latencySum = 0.0
    var latencyCount = 0
    var motionSamplesRecorded = 0
    var audioLatency: Double?
    var audioRMS: Float = 0
    var audioBlocksReceived = 0
}

@MainActor
final class LoggerModel: ObservableObject {
    // Live status
    @Published var motionAvailable = false
    @Published var motionConnected = false
    @Published var motionAuth = HeadphoneMotionSource.authorizationDescription
    @Published var motionStats: RateMeter.Stats?
    @Published var budStats: [(SensorLocation, RateMeter.Stats)] = []
    @Published var sensorLocation: SensorLocation?
    @Published var motionLatencyMs: Double?
    @Published var audioDeviceName = AudioDevices.defaultInputName() ?? "none"
    @Published var audioFormat = ""
    @Published var audioLatencyMs: Double?
    @Published var audioLevelDb: Double = -120
    @Published var warnings: [String] = []

    // Setup (persisted)
    @AppStorage("userId") var userId = ""
    @AppStorage("mode") var modeRaw = SessionMode.mouthed.rawValue
    @AppStorage("airpodsModel") var airpodsModel = "AirPods Pro 3"
    @AppStorage("promptSet") var promptSetId = PromptSet.yesno.id
    @AppStorage("reps") var reps = 40
    @AppStorage("responseWindow") var responseWindow = 2.0
    @AppStorage("dataDir") var dataDir = LoggerModel.defaultDataDir
    @Published var notes = ""

    // Session
    @Published var isRecording = false
    @Published var sessionDir: URL?
    @Published var sessionStart: Double?
    @Published var motionSamplesRecorded = 0
    @Published var audioSecondsRecorded = 0.0
    @Published var lastError: String?
    let runner: PromptRunner

    private let motion = HeadphoneMotionSource()
    private var audio: AudioInputSource?
    private let stats = Locked(CaptureStats())
    private let writerBox = Locked<SessionWriter?>(nil)
    private var timer: Timer?

    static var defaultDataDir: String {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("wspr/sessions").path
    }

    var mode: SessionMode { SessionMode(rawValue: modeRaw) ?? .mouthed }
    var promptSet: PromptSet { PromptSet.named(promptSetId) ?? .yesno }

    init() {
        let writerBox = self.writerBox
        runner = PromptRunner { event in writerBox.with { $0 }?.appendEvent(event) }
        startMotion()
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refresh() }
        }
    }

    deinit {
        timer?.invalidate()
        motion.stop()
    }

    // MARK: Motion

    private func startMotion() {
        let stats = stats, writerBox = writerBox
        motion.onSample = { sample, received in
            stats.with { s in
                s.all.add(sample.t)
                s.perBud[sample.sensorLocation, default: RateMeter(capacity: 256)].add(sample.t)
                s.lastLocation = sample.sensorLocation
                s.latencySum += received - sample.t
                s.latencyCount += 1
            }
            if let w = writerBox.with({ $0 }) {
                w.appendMotion(sample)
                stats.with { $0.motionSamplesRecorded += 1 }
            }
        }
        motion.onConnectionChange = { [weak self] connected in
            writerBox.with { $0 }?.appendEvent(SessionEvent(
                kind: .marker, label: connected ? "motion_connect" : "motion_disconnect", t: Clock.now()))
            Task { @MainActor in
                self?.motionConnected = connected
                if !connected { self?.stats.with { $0.all.reset(); $0.perBud = [:] } }
            }
        }
        motion.onError = { [weak self] error in
            Task { @MainActor in self?.lastError = "Motion: \(error.localizedDescription)" }
        }
        motionAvailable = motion.isDeviceMotionAvailable
        motion.start()
    }

    private func refresh() {
        motionAuth = HeadphoneMotionSource.authorizationDescription
        motionAvailable = motion.isDeviceMotionAvailable
        audioDeviceName = AudioDevices.defaultInputName() ?? "none"
        let snap = stats.with { s -> CaptureStats in
            let copy = s
            s.latencySum = 0; s.latencyCount = 0
            return copy
        }
        motionStats = snap.all.stats
        budStats = snap.perBud.compactMap { k, v in v.stats.map { (k, $0) } }.sorted { $0.0.rawValue < $1.0.rawValue }
        sensorLocation = snap.lastLocation
        if snap.latencyCount > 0 { motionLatencyMs = snap.latencySum / Double(snap.latencyCount) * 1000 }
        // Motion is "connected" if samples are flowing, even if the delegate never fired.
        if let st = motionStats, st.count > 10 { motionConnected = true }
        audioLatencyMs = snap.audioLatency.map { $0 * 1000 }
        audioLevelDb = snap.audioRMS > 0 ? 20 * log10(Double(snap.audioRMS)) : -120
        if isRecording {
            motionSamplesRecorded = snap.motionSamplesRecorded
            if let w = writerBox.with({ $0 }) {
                audioSecondsRecorded = Double(w.audioSamplesWritten) / max(1, w.meta.audioSampleRate)
                if let e = w.lastError { lastError = "Write error: \(e.localizedDescription)" }
            }
        }
        var w: [String] = []
        if !audioDeviceName.localizedCaseInsensitiveContains("airpods") {
            w.append("Audio input is “\(audioDeviceName)”, not AirPods. Set the AirPods as input in System Settings → Sound.")
        }
        if motionAuth == "denied" || motionAuth == "restricted" {
            w.append("Motion access is \(motionAuth). Enable it in System Settings → Privacy & Security → Motion & Fitness.")
        }
        if !motionAvailable { w.append("Headphone motion is not available on this Mac.") }
        warnings = w
    }

    // MARK: Session

    func startSession() async {
        lastError = nil
        guard !isRecording else { return }
        guard await AudioInputSource.requestMicrophoneAccess() else {
            lastError = "Microphone access denied. Enable it in System Settings → Privacy & Security → Microphone."
            return
        }
        guard motionStats != nil else {
            lastError = "No headphone motion samples yet. Put the AirPods in your ears and wait for a live rate."
            return
        }

        let audio = AudioInputSource()
        let fmt = audio.inputFormat
        guard fmt.sampleRate > 0 else { lastError = "No audio input device."; return }
        audioFormat = "\(Int(fmt.sampleRate)) Hz, \(fmt.channelCount) ch (saved: mono)"

        let set = promptSet
        var timing = ProtocolTiming()
        timing.responseWindow = responseWindow
        let seed = UInt64.random(in: 1...UInt64.max)
        let meta = SessionMeta(
            sessionId: SessionMeta.makeSessionId(date: Date(), userId: userId, mode: mode),
            userId: userId.isEmpty ? "anon" : userId, mode: mode, airpodsModel: airpodsModel,
            macosVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            audioSampleRate: fmt.sampleRate, audioChannels: 1, audioDeviceName: audioDeviceName,
            promptSet: set.id, promptLabels: set.labels, repsPerLabel: reps, scheduleSeed: seed,
            timing: timing,
            appVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev",
            notes: notes, createdAt: ISO8601DateFormatter().string(from: Date()))

        let writer: SessionWriter
        do {
            writer = try SessionWriter(root: URL(fileURLWithPath: dataDir, isDirectory: true), meta: meta)
        } catch {
            lastError = "Could not create session: \(error.localizedDescription)"
            return
        }

        let stats = stats, writerBox = writerBox
        audio.onBlock = { block in
            var sumSq: Float = 0
            for s in block.samples { sumSq += s * s }
            let rms = block.samples.isEmpty ? 0 : (sumSq / Float(block.samples.count)).squareRoot()
            let hostSec = MachTimebase.current.seconds(fromHostTicks: block.hostTime)
            stats.with { s in
                s.audioRMS = rms
                s.audioLatency = block.hostTime > 0 ? block.receivedAt - hostSec : nil
                s.audioBlocksReceived += 1
            }
            writerBox.with { $0 }?.appendAudio(block.samples, hostTime: block.hostTime,
                                               engineSampleTime: block.engineSampleTime)
        }
        audio.onConfigurationChange = { [weak self] in
            writerBox.with { $0 }?.appendEvent(SessionEvent(kind: .marker, label: "audio_config_change", t: Clock.now()))
            Task { @MainActor in self?.handleAudioConfigChange() }
        }

        stats.with { $0.motionSamplesRecorded = 0; $0.audioBlocksReceived = 0 }
        writerBox.with { $0 = writer }
        writer.appendEvent(SessionEvent(kind: .marker, label: "session_start", t: Clock.now()))
        do { try audio.start() } catch {
            lastError = "Audio failed to start: \(error.localizedDescription)"
            writerBox.with { $0 = nil }
            writer.close(endReason: "audio_start_failed")
            return
        }
        self.audio = audio
        isRecording = true
        sessionDir = writer.directory
        sessionStart = Clock.now()
        runner.pauseRequested = false

        // Opening the AirPods mic switches Bluetooth profiles; wait for audio to flow.
        let deadline = Clock.now() + 8
        while stats.with({ $0.audioBlocksReceived }) < 5 && Clock.now() < deadline {
            try? await Task.sleep(nanoseconds: 100_000_000)
        }
        if stats.with({ $0.audioBlocksReceived }) < 5 {
            lastError = "No audio arrived within 8 s."
            stopSession(reason: "no_audio")
            return
        }
        try? await Task.sleep(nanoseconds: 1_000_000_000)

        let plan = TrialScheduler.blockRandomized(labels: set.labels, reps: reps, seed: seed, timing: timing)
        runner.run(plan: plan, mode: mode, timing: timing) { [weak self] in
            self?.stopSession(reason: "completed")
        }
    }

    private func handleAudioConfigChange() {
        guard isRecording, let audio else { return }
        audioDeviceName = AudioDevices.defaultInputName() ?? "none"
        let rate = writerBox.with { $0 }?.meta.audioSampleRate ?? 0
        if audio.inputFormat.sampleRate != rate {
            lastError = "Audio input changed sample rate (\(Int(rate)) → \(Int(audio.inputFormat.sampleRate)) Hz). Session stopped."
            runner.cancel()
            stopSession(reason: "audio_format_changed")
            return
        }
        do { try audio.start() } catch {
            lastError = "Audio restart failed: \(error.localizedDescription)"
        }
    }

    func stopSession(reason: String = "stopped_by_user") {
        guard isRecording else { return }
        runner.cancel()
        audio?.stop()
        audio = nil
        if let w = writerBox.with({ w -> SessionWriter? in let x = w; w = nil; return x }) {
            w.appendEvent(SessionEvent(kind: .marker, label: "session_end", t: Clock.now()))
            w.close(endReason: reason)
            if let e = w.lastError { lastError = "Write error: \(e.localizedDescription)" }
        }
        isRecording = false
    }

    func chooseDataDir() {
        let p = NSOpenPanel()
        p.canChooseDirectories = true
        p.canChooseFiles = false
        p.canCreateDirectories = true
        if p.runModal() == .OK, let url = p.url { dataDir = url.path }
    }

    func openDataDir() {
        let url = URL(fileURLWithPath: dataDir, isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }
}
