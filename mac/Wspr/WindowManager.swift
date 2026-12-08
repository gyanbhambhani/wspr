import AppKit
import SwiftUI

/// Manual window management (works reliably from a menu-bar-only app).
@MainActor
final class WindowManager: NSObject, NSWindowDelegate {
    static let shared = WindowManager()
    enum Kind: String { case onboarding, settings, enrollment, research }
    private var windows: [Kind: NSWindow] = [:]

    func show(_ kind: Kind) {
        if let w = windows[kind] {
            w.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let state = AppState.shared
        let (title, view, size): (String, AnyView, NSSize) = {
            switch kind {
            case .onboarding: return ("Welcome to wspr", AnyView(OnboardingView().environmentObject(state)), NSSize(width: 640, height: 500))
            case .settings: return ("wspr Settings", AnyView(SettingsView().environmentObject(state)), NSSize(width: 560, height: 560))
            case .enrollment: return ("Silent-mode setup", AnyView(EnrollmentView().environmentObject(state)), NSSize(width: 720, height: 480))
            case .research: return ("wspr Research Logger", AnyView(ResearchView()), NSSize(width: 1000, height: 640))
            }
        }()
        let w = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                         styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        w.title = title
        w.contentView = NSHostingView(rootView: view)
        w.center()
        w.isReleasedWhenClosed = false
        w.delegate = self
        windows[kind] = w
        if kind == .research { state.pauseMotion(true) }
        w.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func close(_ kind: Kind) { windows[kind]?.close() }

    func windowWillClose(_ notification: Notification) {
        guard let w = notification.object as? NSWindow, let kind = windows.first(where: { $0.value === w })?.key else { return }
        windows[kind] = nil
        if kind == .research { AppState.shared.pauseMotion(false) }
    }
}
