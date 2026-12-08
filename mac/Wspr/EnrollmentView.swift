import SwiftUI
import WsprCore

/// ~90 s of prompted mouthing (NATO + commands) → per-user prototypes, computed on-device.
struct EnrollmentView: View {
    @EnvironmentObject var state: AppState
    @StateObject private var runner: PromptRunner
    @State private var events: [SessionEvent] = []
    @State private var message: String?
    private let collector: EventCollector

    init() {
        let c = EventCollector()
        collector = c
        _runner = StateObject(wrappedValue: PromptRunner { c.events.append($0) })
    }

    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                Color(nsColor: .textBackgroundColor)
                switch runner.display {
                case .idle:
                    VStack(spacing: 10) {
                        Text("Mouth each word, silently").font(.largeTitle.weight(.semibold))
                        Text("Move your mouth as if speaking, with no sound. Keep your head still.\nWhen “rest” appears, do nothing.")
                            .multilineTextAlignment(.center).foregroundStyle(.secondary)
                    }
                case .instruction(let s): Text(s).font(.system(size: 40, weight: .semibold))
                case .fixation: Circle().frame(width: 16, height: 16)
                case .word(let w): Text(w).font(.system(size: 88, weight: .bold))
                case .blank, .paused: EmptyView()
                case .done: Text(message ?? "Done").font(.title2).multilineTextAlignment(.center).padding()
                }
            }
            Divider()
            HStack {
                if runner.isRunning {
                    Text("\(runner.completedTrials) / \(runner.totalTrials)").monospacedDigit().foregroundStyle(.secondary)
                    Spacer()
                    Button("Cancel") { runner.cancel(); state.enrolling = false }
                } else {
                    if !state.motionSamplesFlowing {
                        Label("AirPods motion isn't streaming", systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
                    }
                    Spacer()
                    Button(runner.display == .done ? "Close" : "Start") {
                        if runner.display == .done { WindowManager.shared.close(.enrollment) } else { start() }
                    }
                    .keyboardShortcut(.defaultAction)
                    .disabled(!state.motionSamplesFlowing && runner.display != .done)
                }
            }
            .padding()
        }
    }

    func start() {
        collector.events = []
        state.enrolling = true
        var timing = ProtocolTiming()
        timing.fixation = 0.5
        timing.responseWindow = 2.0
        timing.blankMin = 0.3
        timing.blankMax = 0.3
        timing.calibrationStill = 3.0
        let labels = Vocabulary.nato + Vocabulary.commands + [Vocabulary.rest]
        let plan = TrialScheduler.blockRandomized(labels: labels, reps: 1, seed: UInt64.random(in: 1...UInt64.max), timing: timing)
        runner.run(plan: plan, mode: .mouthed, timing: timing, calibrate: true) {
            // Let the last window's motion arrive before cutting windows.
            Task { @MainActor in
                try? await Task.sleep(nanoseconds: 1_500_000_000)
                message = state.finishEnrollment(events: collector.events)
                state.enrolling = false
            }
        }
    }
}

final class EventCollector { var events: [SessionEvent] = [] }

/// The Milestone 1 logger, available from the menu when Research mode is on.
struct ResearchView: View {
    @StateObject private var model = LoggerModel()
    var body: some View {
        ContentView().environmentObject(model).frame(minWidth: 900, minHeight: 600)
    }
}
