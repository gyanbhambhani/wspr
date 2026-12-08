import AppKit
import SwiftUI
import WsprCore

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        // Single instance: if wspr is already running (e.g. another build), hand over to it.
        let me = ProcessInfo.processInfo.processIdentifier
        if let other = NSRunningApplication.runningApplications(withBundleIdentifier: Bundle.main.bundleIdentifier ?? "")
            .first(where: { $0.processIdentifier != me }) {
            other.activate()
            NSApp.terminate(nil)
            return
        }
        MainActor.assumeIsolated { AppState.shared.start() }
    }

    /// Opening wspr again (Finder, Spotlight, Dock) shows a window instead of doing nothing.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        MainActor.assumeIsolated {
            WindowManager.shared.show(AppState.shared.onboarded && AppState.shared.ready ? .settings : .onboarding)
        }
        return true
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        MainActor.assumeIsolated { WindowManager.shared.showMainIfNoneVisible() }
    }
}

@main
struct WsprApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var delegate
    @StateObject private var state = AppState.shared

    var body: some Scene {
        MenuBarExtra {
            MenuContent().environmentObject(state)
        } label: {
            Image(systemName: state.isListening ? "waveform.circle.fill" : "waveform")
        }
    }
}

struct MenuContent: View {
    @EnvironmentObject var state: AppState

    var body: some View {
        Text(statusLine)
        Text("Hold \(state.combo.display) to talk").foregroundStyle(.secondary)
        if let ms = state.lastLatencyMs {
            Text("Last: “\(state.lastResult.prefix(40))” in \(Int(ms)) ms")
        }
        Divider()
        Picker("Mode", selection: $state.modeOverrideRaw) {
            ForEach(ModeOverride.allCases) { Text($0.title).tag($0.rawValue) }
        }
        Divider()
        if !state.onboarded || !state.ready {
            Button("Finish setup…") { WindowManager.shared.show(.onboarding) }
        }
        if state.motionModelName != nil {
            Button(state.hasPrototypes ? "Redo silent-mode setup…" : "Set up silent mode…") {
                WindowManager.shared.show(.enrollment)
            }
        }
        if state.researchMode {
            Button("Research Logger…") { WindowManager.shared.show(.research) }
        }
        Button("Settings…") { WindowManager.shared.show(.settings) }.keyboardShortcut(",")
        Divider()
        Button("Quit wspr") { NSApp.terminate(nil) }.keyboardShortcut("q")
    }

    var statusLine: String {
        if state.isListening { return "● Listening" }
        if let p = state.asrDownloadProgress { return "Downloading speech model… \(Int(p * 100))%" }
        if !state.axTrusted { return "Needs Accessibility permission" }
        if !state.ready { return "Not ready: finish setup" }
        var parts: [String] = []
        if state.asrReady { parts.append("whisper") }
        if state.motionModelName != nil { parts.append(state.hasPrototypes ? "silent (personalized)" : "silent") }
        return "Ready: " + parts.joined(separator: " + ")
    }
}
