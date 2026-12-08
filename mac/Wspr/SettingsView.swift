import AppKit
import Carbon.HIToolbox
import SwiftUI
import WsprASR
import WsprCore

struct SettingsView: View {
    @EnvironmentObject var state: AppState
    @State private var recording = false
    @State private var monitor: Any?
    @State private var devices = AudioDevices.inputDevices()

    var body: some View {
        Form {
            Section("Input") {
                Picker("Microphone", selection: $state.inputDeviceUID) {
                    Text("System default (\(AudioDevices.defaultInputName() ?? "none"))").tag("")
                    ForEach(devices) { Text($0.name).tag($0.uid) }
                }
                Toggle("Keep microphone open (starts faster, but AirPods audio quality drops while wspr runs)",
                       isOn: Binding(get: { state.keepMicWarm }, set: { state.setKeepMicWarm($0) }))
            }
            Section("Push to talk") {
                HStack {
                    Text("Hotkey")
                    Spacer()
                    Button(recording ? "Press a key combination…" : state.combo.display) { toggleRecording() }
                }
                Picker("Mode", selection: $state.modeOverrideRaw) {
                    ForEach(ModeOverride.allCases) { Text($0.title).tag($0.rawValue) }
                }
                Slider(value: $state.speechThresholdDb, in: -70...(-30), step: 1) {
                    Text("Speech threshold \(Int(state.speechThresholdDb)) dBFS")
                }
            }
            Section("Whisper mode") {
                Picker("Speech model", selection: $state.asrModelID) {
                    ForEach(ModelManifest.bundled.models) { m in
                        Text("\(m.name) (\(m.sizeBytes / 1_000_000) MB)").tag(m.id)
                    }
                    ForEach(ModelStore().localModels()) { m in
                        Text("\(m.name) (local)").tag(m.id)
                    }
                }
                .onChange(of: state.asrModelID) { _, _ in Task { await state.loadModels() } }
                if !state.asrInstalled {
                    if let p = state.asrDownloadProgress { ProgressView(value: p) } else {
                        Button("Download selected model") { Task { await state.downloadASR() } }
                    }
                }
            }
            Section("Silent mode") {
                LabeledContent("Model", value: state.motionModelName ?? "none installed")
                if state.motionModelName != nil {
                    Button(state.hasPrototypes ? "Redo personal setup…" : "Run personal setup…") { WindowManager.shared.show(.enrollment) }
                }
            }
            Section("Data") {
                Toggle("Save my sessions on this Mac to improve my model", isOn: $state.saveSessions)
                Button("Open data folder") {
                    try? FileManager.default.createDirectory(at: AppState.sessionsDir, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(AppState.supportDir)
                }
            }
            Section("General") {
                Toggle("Launch at login", isOn: Binding(get: { state.launchAtLogin }, set: { state.setLaunchAtLogin($0) }))
                Toggle("Research mode (shows the session logger in the menu)", isOn: $state.researchMode)
            }
        }
        .formStyle(.grouped)
        .onDisappear { stopRecording() }
    }

    func toggleRecording() { recording ? stopRecording() : startRecording() }

    func startRecording() {
        recording = true
        state.hotkey.unregister()
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { e in
            let mods = HotKey.Combo.carbonModifiers(e.modifierFlags)
            let isF = (kVK_F1...kVK_F20).contains(Int(e.keyCode))
            if Int(e.keyCode) == kVK_Escape { stopRecording(); return nil }
            if mods != 0 || isF {
                state.combo = HotKey.Combo(keyCode: UInt32(e.keyCode), modifiers: mods)
                stopRecording()
            }
            return nil
        }
    }

    func stopRecording() {
        if let m = monitor { NSEvent.removeMonitor(m) }
        monitor = nil
        recording = false
        state.hotkey.register(state.combo)
    }
}
