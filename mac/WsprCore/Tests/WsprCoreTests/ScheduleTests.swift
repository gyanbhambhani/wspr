import XCTest
@testable import WsprCore

final class ScheduleTests: XCTestCase {
    func testBalancedAndDeterministic() {
        let labels = PromptSet.yesno.labels
        let a = TrialScheduler.blockRandomized(labels: labels, reps: 40, seed: 42)
        let b = TrialScheduler.blockRandomized(labels: labels, reps: 40, seed: 42)
        XCTAssertEqual(a, b)
        XCTAssertEqual(a.count, 120)
        for l in labels { XCTAssertEqual(a.filter { $0.label == l }.count, 40) }
        // Each consecutive block of |labels| contains each label once.
        for blk in stride(from: 0, to: a.count, by: labels.count) {
            XCTAssertEqual(Set(a[blk..<blk + labels.count].map(\.label)), Set(labels))
        }
        XCTAssertNotEqual(a, TrialScheduler.blockRandomized(labels: labels, reps: 40, seed: 43))
    }

    func testNoRepeatAcrossBlockBoundaryAndBlankRange() {
        let t = ProtocolTiming()
        let plan = TrialScheduler.blockRandomized(labels: PromptSet.yesno.labels, reps: 200, seed: 7, timing: t)
        for i in stride(from: 3, to: plan.count, by: 3) {
            XCTAssertNotEqual(plan[i].label, plan[i - 1].label)
        }
        XCTAssertTrue(plan.allSatisfy { $0.blankAfter >= t.blankMin && $0.blankAfter <= t.blankMax })
    }
}

final class PromptSetTests: XCTestCase {
    func testBuiltInSets() {
        XCTAssertEqual(PromptSet.nato.labels.count, 27)
        XCTAssertEqual(PromptSet.sentences.labels.count, 50)
        XCTAssertEqual(Set(PromptSet.sentences.labels).count, 50)
        XCTAssertFalse(PromptSet.sentences.labels.contains(PromptSet.restLabel))
        XCTAssertFalse(PromptSet.sentences.labels.joined().contains { $0.isNumber })
        XCTAssertEqual(PromptSet.sentences.responseWindow, 5.0)
        for set in [PromptSet.yesno, .nato, .commands] { XCTAssertEqual(set.labels.last, PromptSet.restLabel) }
    }
}
