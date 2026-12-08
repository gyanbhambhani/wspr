import AppKit
import SwiftUI

/// Manual window management (works reliably from a menu-bar-only app).
@MainActor
final class WindowManager: NSObject, NSWindowDelegate {
    static let shared = WindowManager()
    enum Kind: String { case onboarding, settings, enrollment, research }
    private var windows: [Kind: NSWindow] = [:]

    private var lastAutoShow = Date.distantPast

    /// When the user activates wspr (e.g. double-clicks it while running) and nothing is on
    /// screen, show a window so the app never looks like it didn't open.
    func showMainIfNoneVisible() {
        guard windows.values.allSatisfy({ !$0.isVisible }), Date().timeIntervalSince(lastAutoShow) > 1 else { return }
        lastAutoShow = Date()
        show(AppState.shared.onboarded && AppState.shared.ready ? .settings : .onboarding)
    }

    func show(_ kind: Kind) {
        // Menu-bar apps have no Dock icon; give wspr one while any of its windows is open.
        NSApp.setActivationPolicy(.regular)
        if let w = windows[kind] {
            bringToFront(w)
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
        let host = NSHostingView(rootView: view.frame(minWidth: size.width, minHeight: size.height))
        host.sizingOptions = []  // don't let SwiftUI's ideal size resize the window
        w.contentView = host
        w.setContentSize(size)
        w.contentMinSize = size
        w.isReleasedWhenClosed = false
        w.delegate = self
        windows[kind] = w
        if kind == .research { state.pauseMotion(true) }
        w.center()
        bringToFront(w)
    }

    private func bringToFront(_ w: NSWindow) {
        if let screen = NSScreen.main, !screen.visibleFrame.intersects(w.frame) { w.center() }
        NSApp.activate(ignoringOtherApps: true)
        w.makeKeyAndOrderFront(nil)
        w.orderFrontRegardless()
    }

    func close(_ kind: Kind) { windows[kind]?.close() }

    func windowWillClose(_ notification: Notification) {
        guard let w = notification.object as? NSWindow, let kind = windows.first(where: { $0.value === w })?.key else { return }
        windows[kind] = nil
        if kind == .research { AppState.shared.pauseMotion(false) }
        if windows.isEmpty { NSApp.setActivationPolicy(.accessory) }
    }
}
