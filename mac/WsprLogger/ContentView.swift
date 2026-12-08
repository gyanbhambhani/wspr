import SwiftUI
import WsprCore

struct ContentView: View {
    @EnvironmentObject var model: LoggerModel

    var body: some View {
        HStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    StatusPanel()
                    Divider()
                    SetupPanel().disabled(model.isRecording)
                }
                .padding()
            }
            .frame(width: 340)
            Divider()
            SessionPanel()
        }
    }
}

private func fmt(_ v: Double?, _ digits: Int = 1, _ unit: String = "") -> String {
    guard let v else { return "—" }
    return String(format: "%.\(digits)f", v) + unit
}

struct StatusPanel: View {
    @EnvironmentObject var model: LoggerModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Live status").font(.headline)
            row("AirPods motion", model.motionConnected ? "connected" : "not connected",
                ok: model.motionConnected)
            row("Motion permission", model.motionAuth, ok: model.motionAuth == "authorized")
            row("Sensor (bud)", model.sensorLocation?.rawValue ?? "—")
            row("Motion rate", fmt(model.motionStats?.rateHz, 1, " Hz"))
            row("Median interval", fmt(model.motionStats?.medianIntervalMs, 2, " ms"))
            row("Jitter (σ)", fmt(model.motionStats?.jitterMs, 2, " ms"))
            row("Max gap", fmt(model.motionStats?.maxIntervalMs, 1, " ms"))
            row("Delivery latency", fmt(model.motionLatencyMs, 1, " ms"))
            ForEach(model.budStats, id: \.0) { loc, s in
                row("  \(loc.rawValue) bud", fmt(s.rateHz, 1, " Hz"))
            }
            Divider()
            row("Audio input", model.audioDeviceName,
                ok: model.audioDeviceName.localizedCaseInsensitiveContains("airpods"))
            if !model.audioFormat.isEmpty { row("Audio format", model.audioFormat) }
            if model.isRecording {
                row("Audio latency", fmt(model.audioLatencyMs, 1, " ms"))
                row("Audio level", fmt(model.audioLevelDb, 0, " dBFS"))
            }
            ForEach(model.warnings, id: \.self) { w in
                Label(w, systemImage: "exclamationmark.triangle").foregroundStyle(.orange).font(.caption)
            }
        }
    }

    func row(_ k: String, _ v: String, ok: Bool? = nil) -> some View {
        HStack {
            Text(k).foregroundStyle(.secondary)
            Spacer()
            Text(v).monospacedDigit()
                .foregroundStyle(ok == nil ? .primary : (ok! ? Color.green : Color.red))
        }.font(.callout)
    }
}

struct SetupPanel: View {
    @EnvironmentObject var model: LoggerModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Session").font(.headline)
            TextField("User id", text: $model.userId)
            Picker("Mode", selection: $model.modeRaw) {
                ForEach(SessionMode.allCases, id: \.rawValue) { Text($0.rawValue).tag($0.rawValue) }
            }
            TextField("AirPods model", text: $model.airpodsModel)
            Picker("Prompt set", selection: $model.promptSetId) {
                ForEach(PromptSet.builtIn) { Text($0.title).tag($0.id) }
            }
            .onChange(of: model.promptSetId) { _, _ in
                model.responseWindow = model.promptSet.responseWindow
            }
            Stepper("Reps per label: \(model.reps)", value: $model.reps, in: 1...200)
            Stepper("Response window: \(String(format: "%.1f", model.responseWindow)) s",
                    value: $model.responseWindow, in: 1...8, step: 0.5)
            let n = model.promptSet.labels.count * model.reps
            let mins = Double(n) * (1.0 + model.responseWindow + 1.15) / 60 + 0.2
            Text("\(n) trials, about \(String(format: "%.0f", mins)) min")
                .font(.caption).foregroundStyle(.secondary)
            TextField("Notes", text: $model.notes, axis: .vertical).lineLimit(2...4)
            Text("Save to").font(.caption).foregroundStyle(.secondary)
            Text(model.dataDir).font(.caption.monospaced()).lineLimit(2).truncationMode(.middle)
            HStack {
                Button("Choose…") { model.chooseDataDir() }
                Button("Open folder") { model.openDataDir() }
            }
        }
        .textFieldStyle(.roundedBorder)
    }
}

struct SessionPanel: View {
    @EnvironmentObject var model: LoggerModel
    var body: some View { RunnerView(runner: model.runner) }
}

struct RunnerView: View {
    @EnvironmentObject var model: LoggerModel
    @ObservedObject var runner: PromptRunner

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Color(nsColor: .textBackgroundColor)
                stimulus
            }
            Divider()
            controls.padding()
        }
    }

    @ViewBuilder var stimulus: some View {
        switch runner.display {
        case .idle:
            VStack(spacing: 8) {
                Text("Ready").font(.largeTitle)
                Text("Sit comfortably, keep your head still, and look at this window.")
                    .foregroundStyle(.secondary)
            }
        case .instruction(let s): Text(s).font(.system(size: 48, weight: .semibold))
        case .fixation: Circle().frame(width: 18, height: 18)
        case .word(let w):
            Text(w).font(.system(size: 96, weight: .bold))
                .foregroundStyle(w == PromptSet.restLabel ? Color.secondary : Color.primary)
        case .blank: EmptyView()
        case .paused: Text("Paused").font(.largeTitle).foregroundStyle(.secondary)
        case .done: Text(model.isRecording ? "Finishing…" : "Session saved").font(.largeTitle)
        }
    }

    var controls: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let e = model.lastError {
                Label(e, systemImage: "xmark.octagon").foregroundStyle(.red)
            }
            HStack {
                if model.isRecording {
                    Button(runner.pauseRequested ? "Resume" : "Pause") { runner.pauseRequested.toggle() }
                        .keyboardShortcut("p", modifiers: [])
                    Button("Discard last trial") { runner.discardLast() }
                        .keyboardShortcut(.delete, modifiers: [])
                    Button("Stop", role: .destructive) { model.stopSession() }
                        .keyboardShortcut(.escape, modifiers: [])
                } else {
                    Button("Start session") { Task { await model.startSession() } }
                        .keyboardShortcut(.return, modifiers: [.command])
                        .buttonStyle(.borderedProminent)
                }
                Spacer()
                if model.isRecording {
                    Text("Trial \(runner.completedTrials)/\(runner.totalTrials) · discarded \(runner.discardedTrials) · motion \(model.motionSamplesRecorded) · audio \(String(format: "%.0f", model.audioSecondsRecorded)) s")
                        .monospacedDigit().foregroundStyle(.secondary)
                }
            }
            if model.isRecording && runner.pauseRequested {
                Text("Pausing after the current trial.").font(.caption).foregroundStyle(.secondary)
            }
            if let d = model.sessionDir, !model.isRecording {
                HStack {
                    Text("Last session: \(d.lastPathComponent)").font(.caption.monospaced())
                    Button("Reveal") { NSWorkspace.shared.activateFileViewerSelecting([d]) }.controlSize(.small)
                }
            }
        }
    }
}
