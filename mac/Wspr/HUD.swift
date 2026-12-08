import AppKit
import SwiftUI

/// Small floating, non-activating overlay showing listening state and results.
@MainActor
final class HUD: ObservableObject {
    enum State: Equatable { case hidden, listening(String), working(String), result(String), error(String) }
    @Published var state: State = .hidden
    @Published var level: Float = 0
    @Published var suggestions: [String] = []
    private var panel: NSPanel?
    private var hideTask: Task<Void, Never>?

    func show(_ s: State, autoHide: Double? = nil) {
        state = s
        hideTask?.cancel()
        if panel == nil { makePanel() }
        position()
        panel?.orderFrontRegardless()
        if let d = autoHide {
            hideTask = Task { [weak self] in
                try? await Task.sleep(nanoseconds: UInt64(d * 1e9))
                guard !Task.isCancelled else { return }
                self?.hide()
            }
        }
    }

    func hide() { state = .hidden; panel?.orderOut(nil) }

    private func makePanel() {
        let p = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 420, height: 64),
                        styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: true)
        p.isFloatingPanel = true
        p.level = .statusBar
        p.backgroundColor = .clear
        p.isOpaque = false
        p.hasShadow = true
        p.ignoresMouseEvents = true
        p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        p.contentView = NSHostingView(rootView: HUDView(hud: self))
        panel = p
    }

    private func position() {
        guard let p = panel, let screen = NSScreen.main else { return }
        let f = screen.visibleFrame
        p.setFrameOrigin(NSPoint(x: f.midX - p.frame.width / 2, y: f.maxY - p.frame.height - 24))
    }
}

struct HUDView: View {
    @ObservedObject var hud: HUD

    var body: some View {
        HStack(spacing: 12) {
            icon.frame(width: 22)
            VStack(alignment: .leading, spacing: 2) {
                Text(text).font(.system(size: 14, weight: .medium)).lineLimit(2)
                if !hud.suggestions.isEmpty {
                    Text("↩ " + hud.suggestions.joined(separator: " · ")).font(.system(size: 12)).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 16)
        .frame(width: 420, height: 64)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18, style: .continuous))
    }

    var text: String {
        switch hud.state {
        case .hidden: return ""
        case .listening(let s), .working(let s), .result(let s), .error(let s): return s
        }
    }

    @ViewBuilder var icon: some View {
        switch hud.state {
        case .listening:
            Capsule().fill(Color.red).frame(width: 6, height: CGFloat(8 + min(1, Double(hud.level) * 20) * 14))
                .animation(.easeOut(duration: 0.08), value: hud.level)
        case .working: ProgressView().controlSize(.small)
        case .result: Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .error: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
        case .hidden: EmptyView()
        }
    }
}
