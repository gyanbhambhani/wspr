import AVFoundation
import SwiftUI
import WsprASR
import WsprCore

struct OnboardingView: View {
    @EnvironmentObject var state: AppState
    @State private var step = 0
    private let steps = ["AirPods", "Microphone", "Motion", "Accessibility", "Speech model", "Silent mode"]

    var body: some View {
        HStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 10) {
                ForEach(steps.indices, id: \.self) { i in
                    HStack(spacing: 8) {
                        Image(systemName: done(i) ? "checkmark.circle.fill" : (i == step ? "circle.inset.filled" : "circle"))
                            .foregroundStyle(done(i) ? .green : (i == step ? .accentColor : .secondary))
                        Text(steps[i]).fontWeight(i == step ? .semibold : .regular)
                    }
                    .contentShape(Rectangle())
                    .onTapGesture { step = i }
                }
                Spacer()
            }
            .padding(24)
            .frame(width: 190, alignment: .leading)
            .background(Color(nsColor: .underPageBackgroundColor))
            VStack(alignment: .leading, spacing: 16) {
                content
                Spacer()
                HStack {
                    if step > 0 { Button("Back") { step -= 1 } }
                    Spacer()
                    if step < steps.count - 1 {
                        Button("Continue") { step += 1 }.keyboardShortcut(.defaultAction)
                    } else {
                        Button("Done") {
                            state.onboarded = true
                            WindowManager.shared.close(.onboarding)
                        }.keyboardShortcut(.defaultAction)
                    }
                }
            }
            .padding(28)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    func done(_ i: Int) -> Bool {
        switch i {
        case 0: return state.motionSamplesFlowing
        case 1: return state.micAuth == .authorized
        case 2: return state.motionAuth == "authorized"
        case 3: return state.axTrusted
        case 4: return state.asrReady
        case 5: return state.hasPrototypes || state.motionModelName == nil
        default: return false
        }
    }

    @ViewBuilder var content: some View {
        switch step {
        case 0:
            header("Connect your AirPods", "Put them in your ears. wspr uses their microphone and motion sensors.")
            status(state.motionSamplesFlowing, ok: "AirPods motion is streaming", bad: "Waiting for AirPods motion…")
            Text("Input device: \(AudioDevices.defaultInputName() ?? "none")").foregroundStyle(.secondary)
            Text("Needs AirPods with head tracking (AirPods Pro, AirPods 3/4, AirPods Max). Whisper mode works with any microphone.")
                .font(.callout).foregroundStyle(.secondary)
        case 1:
            header("Microphone", "Used only while you hold the hotkey. Audio is processed on this Mac and never uploaded.")
            status(state.micAuth == .authorized, ok: "Microphone access granted", bad: "Microphone access not granted")
            if state.micAuth == .notDetermined {
                Button("Allow microphone") { Task { _ = await AudioInputSource.requestMicrophoneAccess(); state.refreshStatus() } }
            } else if state.micAuth != .authorized {
                Button("Open Privacy Settings") { openPane("Privacy_Microphone") }
            }
        case 2:
            header("Motion", "Silent mode reads jaw movement from the AirPods' motion sensors.")
            status(state.motionAuth == "authorized", ok: "Motion access granted", bad: "Motion access: \(state.motionAuth)")
            if state.motionAuth == "denied" || state.motionAuth == "restricted" {
                Button("Open Privacy Settings") { openPane("Privacy_Motion") }
            } else if state.motionAuth != "authorized" {
                Text("macOS asks the first time AirPods motion starts. Keep the AirPods in your ears.").foregroundStyle(.secondary)
            }
        case 3:
            header("Accessibility", "wspr types the recognized text into whatever app you're using. macOS requires Accessibility permission for that.")
            status(state.axTrusted, ok: "Accessibility granted", bad: "Not granted yet")
            if !state.axTrusted {
                HStack {
                    Button("Grant access…") { Typer.promptForTrust() }
                    Button("Open Accessibility Settings") { openPane("Privacy_Accessibility") }
                }
                Text("Turn on wspr in the list. This screen updates on its own once it's on.").font(.callout).foregroundStyle(.secondary)
            }
        case 4:
            header("Speech model", "Whisper mode uses an on-device Whisper model. It's downloaded once and checked against a pinned checksum.")
            let m = ModelManifest.bundled.model(state.asrModelID)
            Text("\(m?.name ?? state.asrModelID), \(Int((m?.sizeBytes ?? 0) / 1_000_000)) MB").foregroundStyle(.secondary)
            if state.asrReady {
                status(true, ok: "Ready", bad: "")
            } else if let p = state.asrDownloadProgress {
                ProgressView(value: p) { Text("Downloading… \(Int(p * 100))%") }
            } else if state.asrInstalled {
                ProgressView { Text("Preparing the model for this Mac… The first time can take a couple of minutes.") }
            } else {
                Button("Download") { Task { await state.downloadASR() } }
            }
            if let e = state.asrError { Text(e).foregroundStyle(.red) }
        default:
            header("Silent mode (optional)", "About 90 seconds of mouthing the NATO alphabet and a few commands personalizes silent mode to you.")
            if state.motionModelName == nil {
                Label("No silent-mode model is installed in this build yet. It's still being researched, so whisper mode is all you need for now.",
                      systemImage: "info.circle").foregroundStyle(.secondary)
            } else {
                status(state.hasPrototypes, ok: "Personalized", bad: "Not set up")
                Button(state.hasPrototypes ? "Redo setup…" : "Start setup…") { WindowManager.shared.show(.enrollment) }
            }
            Divider()
            Text("Hold **\(state.combo.display)**, whisper, and release. You can change the key in Settings.")
        }
    }

    func header(_ title: String, _ sub: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.title2.weight(.semibold))
            Text(sub).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    func status(_ ok: Bool, ok okText: String, bad: String) -> some View {
        Label(ok ? okText : bad, systemImage: ok ? "checkmark.circle.fill" : "circle.dashed")
            .foregroundStyle(ok ? .green : .orange)
    }
}

func openPane(_ anchor: String) {
    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
        NSWorkspace.shared.open(url)
    }
}
