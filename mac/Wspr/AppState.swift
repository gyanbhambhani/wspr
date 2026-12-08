import AppKit
import AVFoundation
import CoreMotion
import ServiceManagement
import SwiftUI
import WsprASR
import WsprCore

enum ModeOverride: String, CaseIterable, Identifiable {
    case auto, whisper, silent
    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto (whisper if there's sound)"
        case .whisper: return "Whisper only"
        case .silent: return "Silent only"
        }
    }
}

@MainActor
final class AppState: ObservableObject {
    static let shared = AppState()

    // Settings
    @AppStorage("hotkey") var hotkeyData = (try? JSONEncoder().encode(HotKey.Combo.default)) ?? Data()
    @AppStorage("modeOverride") var modeOverrideRaw = ModeOverride.auto.rawValue
    @AppStorage("inputDeviceUID") var inputDeviceUID = ""
    @AppStorage("asrModelID") var asrModelID = ModelManifest.defaultModelID
    @AppStorage("keepMicWarm") var keepMicWarm = false
    @AppStorage("saveSessions") var saveSessions = false
    @AppStorage("researchMode") var researchMode = false
    @AppStorage("onboarded") var onboarded = false
    @AppStorage("speechThresholdDb") var speechThresholdDb = -50.0
    @AppStorage("silentMinProbability") var silentMinProbability = 0.4

    // Status
    @Published var motionSamplesFlowing = false
    @Published var motionAuth = HeadphoneMotionSource.authorizationDescription
    @Published var micAuth = AVCaptureDevice.authorizationStatus(for: .audio)
    @Published var axTrusted = Typer.isTrusted
    @Published var asrInstalled = false
    @Published var asrDownloadProgress: Double?
    @Published var asrReady = false
    @Published var asrError: String?
    @Published var motionModelName: String?
    @Published var hasPrototypes = false
    @Published var isListening = false
    @Published var isProcessing = false
    @Published var lastResult = ""
    @Published var lastLatencyMs: Double?
    @Published var launchAtLogin = SMAppService.mainApp.status == .enabled
    @Published var enrolling = false

    let hotkey = HotKey()
    let hud = HUD()
    let speller = Speller()
    let ring = MotionRing(seconds: 150)
    private let motion = HeadphoneMotionSource()
    private let audio = PTTAudio()
    private let store = ModelStore()
    private var transcriber: Transcriber?
    private(set) var classifier: MotionClassifier?
    private(set) var prototypes: Prototypes?
    private var pressT: Double = 0
    private var timer: Timer?
    private var motionPaused = false
    private let latencyLog = AppState.supportDir.appendingPathComponent("latency.csv")

    static var supportDir: URL {
        let u = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("wspr", isDirectory: true)
        try? FileManager.default.createDirectory(at: u, withIntermediateDirectories: true)
        return u
    }
    static var sessionsDir: URL { supportDir.appendingPathComponent("sessions", isDirectory: true) }
    static var prototypesURL: URL { supportDir.appendingPathComponent("prototypes.json") }
    static var userMotionModelDir: URL { supportDir.appendingPathComponent("motion", isDirectory: true) }

    var modeOverride: ModeOverride { ModeOverride(rawValue: modeOverrideRaw) ?? .auto }
    var combo: HotKey.Combo {
        get { (try? JSONDecoder().decode(HotKey.Combo.self, from: hotkeyData)) ?? .default }
        set { hotkeyData = (try? JSONEncoder().encode(newValue)) ?? hotkeyData; hotkey.register(newValue) }
    }
    var inputDeviceID: AudioDeviceID? { inputDeviceUID.isEmpty ? nil : AudioDevices.device(uid: inputDeviceUID)?.id }
    var ready: Bool { asrReady || classifier != nil }

    // MARK: Lifecycle

    func start() {
        hotkey.onPress = { [weak self] in Task { @MainActor in self?.press() } }
        hotkey.onRelease = { [weak self] in Task { @MainActor in self?.release() } }
        hotkey.register(combo)

        let ring = ring
        motion.onSample = { s, _ in ring.append(s) }
        motion.start()
        audio.onLevel = { [weak self] lvl in Task { @MainActor in self?.hud.level = lvl } }
        if keepMicWarm { try? audio.start(deviceID: inputDeviceID) }

        timer = Timer.scheduledTimer(withTimeInterval: 1.0, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshStatus() }
        }
        refreshStatus()
        Task { await loadModels() }
        if !onboarded {
            DispatchQueue.main.async { WindowManager.shared.show(.onboarding) }
        }
    }

    func refreshStatus() {
        motionAuth = HeadphoneMotionSource.authorizationDescription
        micAuth = AVCaptureDevice.authorizationStatus(for: .audio)
        axTrusted = Typer.isTrusted
        if let t = ring.latestT { motionSamplesFlowing = Clock.now() - t < 1.0 } else { motionSamplesFlowing = false }
        asrInstalled = store.isInstalled(asrModelID)
        launchAtLogin = SMAppService.mainApp.status == .enabled
    }

    func loadModels() async {
        asrInstalled = store.isInstalled(asrModelID)
        if asrInstalled && transcriber?.modelID != asrModelID {
            asrReady = false
            do {
                transcriber = try await Transcriber(store: store, modelID: asrModelID)
                asrReady = true
                asrError = nil
            } catch { asrError = error.localizedDescription }
        }
        for dir in [Self.userMotionModelDir, Bundle.main.resourceURL?.appendingPathComponent("Models")].compactMap({ $0 })
        where MotionClassifier.isAvailable(in: dir) {
            if let c = try? await MotionClassifier(directory: dir) {
                classifier = c
                motionModelName = c.config.name
                break
            }
        }
        loadPrototypes()
    }

    func loadPrototypes() {
        guard let c = classifier, let data = try? Data(contentsOf: Self.prototypesURL),
              let p = try? JSONDecoder().decode(Prototypes.self, from: data), p.modelId == c.config.name else {
            prototypes = nil; hasPrototypes = false; return
        }
        prototypes = p
        hasPrototypes = true
    }

    func downloadASR() async {
        asrError = nil
        asrDownloadProgress = 0
        do {
            try await store.install(asrModelID) { done, total in
                Task { @MainActor in AppState.shared.asrDownloadProgress = Double(done) / Double(max(total, 1)) }
            }
            asrDownloadProgress = nil
            await loadModels()
        } catch {
            asrDownloadProgress = nil
            asrError = error.localizedDescription
        }
    }

    func setKeepMicWarm(_ on: Bool) {
        keepMicWarm = on
        if on { try? audio.start(deviceID: inputDeviceID) } else if !isListening { audio.stop() }
    }

    func setLaunchAtLogin(_ on: Bool) {
        do { if on { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() } } catch {
            lastResult = "Launch at login: \(error.localizedDescription)"
        }
        launchAtLogin = SMAppService.mainApp.status == .enabled
    }

    /// The research logger runs its own motion manager; pause ours meanwhile.
    func pauseMotion(_ pause: Bool) {
        guard pause != motionPaused else { return }
        motionPaused = pause
        if pause { motion.stop() } else { motion.start() }
    }

    // MARK: Push to talk

    func press() {
        guard !isListening, !isProcessing, !enrolling, ready else {
            if !ready { hud.show(.error("wspr isn't ready: finish setup from the menu bar."), autoHide: 2.5) }
            return
        }
        pressT = Clock.now()
        if modeOverride != .silent {
            do { try audio.start(deviceID: inputDeviceID) } catch {
                hud.show(.error("Microphone: \(error.localizedDescription)"), autoHide: 3)
                return
            }
            audio.onFirstBlock = { [weak self] in
                Task { @MainActor in
                    guard let self, self.isListening else { return }
                    self.hud.show(.listening("Listening…"))
                }
            }
            let flowing = audio.beginCollecting()
            isListening = true
            // From cold, the AirPods mic takes a moment to switch on; say so, so the user
            // waits instead of losing their first words.
            hud.show(.listening(flowing ? "Listening…" : "Starting mic…"))
            return
        }
        isListening = true
        hud.show(.listening("Mouth a word…"))
    }

    func release() {
        guard isListening else { return }
        isListening = false
        isProcessing = true
        let releaseT = Clock.now()
        let pressT = pressT
        Task {
            try? await Task.sleep(nanoseconds: 250_000_000)  // audio tail
            let blocks = modeOverride == .silent ? [] : audio.endCollecting()
            if !keepMicWarm { audio.stop() }
            let u = Utterance(pressT: pressT, releaseT: releaseT, audio: blocks.flatMap(\.samples),
                              sampleRate: audio.sampleRate, blocks: blocks, motion: [])
            await process(u)
            isProcessing = false
        }
    }

    private func process(_ u: Utterance) async {
        hud.show(.working("Thinking…"))
        let speech = SpeechGate.activeSeconds(u.audio, sampleRate: u.sampleRate, thresholdDb: speechThresholdDb)
        var resultText = ""
        var mode = "silent"
        let wantWhisper = modeOverride == .whisper || (modeOverride == .auto && speech >= 0.15)
        if wantWhisper, let asr = transcriber, !u.audio.isEmpty {
            mode = "whisper"
            do {
                let t = try await asr.transcribe(samples: u.audio, sampleRate: u.sampleRate)
                let text = t.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !text.isEmpty && !SpeechGate.isHallucination(text) {
                    speller.reset()
                    Typer.type(text + " ")
                    resultText = text
                }
            } catch { hud.show(.error("ASR failed: \(error.localizedDescription)"), autoHide: 3) }
        }
        if resultText.isEmpty && modeOverride != .whisper {
            mode = "silent"
            resultText = await silent(u) ?? ""
        }
        let latency = (Clock.now() - u.releaseT) * 1000
        lastLatencyMs = latency
        if resultText.isEmpty {
            hud.show(.error(modeOverride == .whisper || classifier == nil ? "Didn't catch that." : "No word recognized."), autoHide: 1.8)
        } else {
            lastResult = resultText
            hud.suggestions = mode == "silent" ? speller.suggestions : []
            hud.show(.result(resultText), autoHide: 1.6)
        }
        logLatency(mode: mode, ms: latency, holdS: u.releaseT - u.pressT)
        if saveSessions { save(u, mode: mode, label: resultText.isEmpty ? "unrecognized" : resultText) }
    }

    private func silent(_ u: Utterance) async -> String? {
        guard let clf = classifier else { return nil }
        let spec = clf.config.spec
        let end = u.pressT + spec.duration
        let deadline = Clock.now() + max(0, end - Clock.now()) + 1.0
        while (ring.latestT ?? 0) < end && Clock.now() < deadline {
            try? await Task.sleep(nanoseconds: 30_000_000)
        }
        let samples = ring.samples(from: u.pressT - spec.pre - 1, to: end + 1)
        guard let pred = try? clf.classify(samples: samples, anchor: u.pressT, prototypes: prototypes) else { return nil }
        guard pred.label != Vocabulary.rest, pred.probability >= silentMinProbability else { return nil }
        return speller.apply(pred.label)
    }

    private func logLatency(mode: String, ms: Double, holdS: Double) {
        let line = "\(ISO8601DateFormatter().string(from: Date())),\(mode),\(String(format: "%.1f", ms)),\(String(format: "%.2f", holdS))\n"
        if !FileManager.default.fileExists(atPath: latencyLog.path) {
            try? "time,mode,release_to_typed_ms,hold_s\n".write(to: latencyLog, atomically: true, encoding: .utf8)
        }
        if let h = try? FileHandle(forWritingTo: latencyLog) {
            _ = try? h.seekToEnd(); try? h.write(contentsOf: Data(line.utf8)); try? h.close()
        }
    }

    /// Saves the push-to-talk capture in the standard session format (local only), so
    /// whisper utterances can later self-label motion data.
    private func save(_ u: Utterance, mode: String, label: String) {
        guard !u.blocks.isEmpty, u.sampleRate > 0 else { return }
        let meta = SessionMeta(
            sessionId: SessionMeta.makeSessionId(date: Date(), userId: NSUserName(), mode: .mixed) + "-\(Int(u.pressT * 1000) % 100000)",
            userId: NSUserName(), mode: .mixed, airpodsModel: "unknown",
            macosVersion: ProcessInfo.processInfo.operatingSystemVersionString, audioSampleRate: u.sampleRate,
            audioChannels: 1, audioDeviceName: AudioDevices.defaultInputName() ?? "unknown", promptSet: "ptt",
            promptLabels: [], repsPerLabel: 0, scheduleSeed: 0, timing: ProtocolTiming(),
            appVersion: Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "dev",
            notes: "push-to-talk capture (\(mode))", createdAt: ISO8601DateFormatter().string(from: Date()))
        guard let w = try? SessionWriter(root: Self.sessionsDir, meta: meta) else { return }
        for s in ring.samples(from: u.pressT - 1.5, to: u.releaseT + 3) { w.appendMotion(s) }
        for b in u.blocks { w.appendAudio(b.samples, hostTime: b.hostTime, engineSampleTime: b.engineSampleTime) }
        w.appendEvent(SessionEvent(kind: .trial, trialIdx: 0, label: label, mode: .mixed,
                                   tFixation: u.pressT, tCue: u.pressT, tStart: u.pressT, tEnd: u.releaseT))
        w.close(endReason: "completed")
    }

    // MARK: Enrollment

    /// Builds prototypes from enrollment trials recorded while the motion ring was running.
    func finishEnrollment(events: [SessionEvent]) -> String {
        guard let clf = classifier else { return "No motion model installed." }
        var embeddings: [[Double]] = []
        var labels: [String] = []
        for e in events where e.kind == .trial {
            guard let cue = e.tCue else { continue }
            let samples = ring.samples(from: cue - clf.config.spec.pre - 1, to: cue + clf.config.spec.duration + 1)
            guard let w = MotionPreprocessor.window(samples: samples, anchor: cue, spec: clf.config.spec),
                  let emb = try? clf.embed(window: w) else { continue }
            embeddings.append(emb)
            labels.append(e.label)
        }
        guard !embeddings.isEmpty else { return "No usable motion windows. Are your AirPods connected?" }
        let p = Prototypes.build(embeddings: embeddings, labels: labels, vocab: clf.config.classes,
                                 modelId: clf.config.name, alpha: clf.config.blendAlpha, tau: clf.config.blendTau)
        do {
            let enc = JSONEncoder(); enc.outputFormatting = [.sortedKeys]
            try enc.encode(p).write(to: Self.prototypesURL, options: .atomic)
        } catch { return "Could not save: \(error.localizedDescription)" }
        loadPrototypes()
        return "Saved \(p.prototypes.count) word prototypes from \(embeddings.count) windows."
    }
}
