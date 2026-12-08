import Foundation

/// Drives the prompt protocol (calibration → randomized trials) and logs events.
/// Shared between the research logger and, later, in-app enrollment.
@MainActor
public final class PromptRunner: ObservableObject {
    public enum Display: Equatable {
        case idle
        case instruction(String)
        case fixation
        case word(String)
        case blank
        case paused
        case done
    }

    @Published public private(set) var display: Display = .idle
    @Published public private(set) var completedTrials = 0
    @Published public private(set) var totalTrials = 0
    @Published public private(set) var discardedTrials = 0
    @Published public var pauseRequested = false
    @Published public private(set) var isRunning = false

    private var task: Task<Void, Never>?
    private var lastTrialIdx: Int?
    private var discarded = Set<Int>()
    private let log: (SessionEvent) -> Void

    public init(log: @escaping (SessionEvent) -> Void) { self.log = log }

    public func run(plan: [TrialPlan], mode: SessionMode, timing: ProtocolTiming,
                    calibrate: Bool = true, onFinish: @escaping () -> Void) {
        guard task == nil else { return }
        totalTrials = plan.count
        isRunning = true
        task = Task { [weak self] in
            guard let self else { return }
            await self.execute(plan: plan, mode: mode, timing: timing, calibrate: calibrate)
            self.isRunning = false
            self.task = nil
            onFinish()
        }
    }

    public func cancel() { task?.cancel() }

    /// Marks the most recently completed trial as discarded (append-only).
    public func discardLast() {
        guard let idx = lastTrialIdx, !discarded.contains(idx) else { return }
        discarded.insert(idx)
        discardedTrials = discarded.count
        log(SessionEvent(kind: .discard, trialIdx: idx, label: "discard", t: Clock.now()))
    }

    private func sleep(_ seconds: Double) async -> Bool {
        do { try await Task.sleep(nanoseconds: UInt64(max(0, seconds) * 1e9)) } catch { return false }
        return !Task.isCancelled
    }

    private func execute(plan: [TrialPlan], mode: SessionMode, timing: ProtocolTiming, calibrate: Bool) async {
        if calibrate {
            display = .instruction("Sit still, look ahead")
            let s0 = Clock.now()
            guard await sleep(timing.calibrationStill) else { return finish() }
            log(SessionEvent(kind: .calibration, label: "still", mode: mode, tCue: s0, tStart: s0, tEnd: Clock.now()))

            display = .instruction("Nod once now")
            let n0 = Clock.now()
            guard await sleep(timing.nodWindow) else { return finish() }
            log(SessionEvent(kind: .calibration, label: "nod", mode: mode, tCue: n0, tStart: n0, tEnd: Clock.now()))
            display = .blank
            guard await sleep(1.5) else { return finish() }
        }

        for (idx, trial) in plan.enumerated() {
            if pauseRequested {
                display = .paused
                log(SessionEvent(kind: .marker, label: "pause", t: Clock.now()))
                while pauseRequested {
                    guard await sleep(0.1) else { return finish() }
                }
                log(SessionEvent(kind: .marker, label: "resume", t: Clock.now()))
                display = .blank
                guard await sleep(1.0) else { return finish() }
            }

            display = .fixation
            let tFix = Clock.now()
            guard await sleep(timing.fixation) else { return finish() }

            // The word stays visible for the whole response window: t_start == t_cue.
            display = .word(trial.label)
            let tCue = Clock.now()
            guard await sleep(timing.responseWindow) else { return finish() }
            let tEnd = Clock.now()
            display = .blank
            log(SessionEvent(kind: .trial, trialIdx: idx, label: trial.label, mode: mode,
                             tFixation: tFix, tCue: tCue, tStart: tCue, tEnd: tEnd))
            lastTrialIdx = idx
            completedTrials = idx + 1
            guard await sleep(trial.blankAfter) else { return finish() }
        }
        finish()
    }

    private func finish() { display = .done }
}
