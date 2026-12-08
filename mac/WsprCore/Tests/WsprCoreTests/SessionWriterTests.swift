import XCTest
@testable import WsprCore

final class SessionWriterTests: XCTestCase {
    var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: root) }

    func makeMeta() -> SessionMeta {
        SessionMeta(sessionId: "20260101-120000_test_mouthed", userId: "test", mode: .mouthed,
                    airpodsModel: "AirPods Pro 3", macosVersion: "27.2", audioSampleRate: 16000,
                    audioChannels: 1, audioDeviceName: "Test", promptSet: "yesno",
                    promptLabels: PromptSet.yesno.labels, repsPerLabel: 1, scheduleSeed: 1,
                    timing: ProtocolTiming(), appVersion: "0.1", notes: "", createdAt: "x")
    }

    func testSessionIdFormat() {
        var c = DateComponents(); c.year = 2026; c.month = 3; c.day = 4; c.hour = 5; c.minute = 6; c.second = 7
        let d = Calendar(identifier: .gregorian).date(from: c)!
        XCTAssertEqual(SessionMeta.makeSessionId(date: d, userId: "Gy An!", mode: .whisper), "20260304-050607_gyan_whisper")
    }

    func testWritesAllFiles() throws {
        let tb = MachTimebase(numer: 125, denom: 3)
        let w = try SessionWriter(root: root, meta: makeMeta(), timebase: tb)
        let s = MotionSample(t: 12345.678901, sensorLocation: .left, q: (1, 0, 0, 0),
                             rot: (0.1, -0.2, 0.3), uacc: (0, 0, 0.01), grav: (0, 0, -1))
        w.appendMotion(s)
        w.appendEvent(SessionEvent(kind: .trial, trialIdx: 0, label: "yes", mode: .mouthed,
                                   tFixation: 1, tCue: 2, tStart: 2, tEnd: 4))
        w.appendAudio([0, 0.5, -0.5, 1.5], hostTime: 24_000_000 * 100, engineSampleTime: 0)
        w.appendAudio([0.25], hostTime: 24_000_000 * 100 + 6000, engineSampleTime: 4)
        w.close(endReason: "completed")

        let dir = root.appendingPathComponent("20260101-120000_test_mouthed")
        let csv = try String(contentsOf: dir.appendingPathComponent("motion.csv"), encoding: .utf8)
        let lines = csv.split(separator: "\n")
        XCTAssertEqual(String(lines[0]), MotionSample.csvHeader)
        XCTAssertTrue(lines[1].hasPrefix("12345.678901,left,1,0,0,0,0.1,-0.2,0.3,"))

        let ev = try String(contentsOf: dir.appendingPathComponent("events.jsonl"), encoding: .utf8)
        XCTAssertTrue(ev.contains("\"t_cue\":2"))
        XCTAssertTrue(ev.contains("\"trial_idx\":0"))

        let timing = try JSONDecoder().decode(AudioTiming.self,
            from: Data(contentsOf: dir.appendingPathComponent("audio_timing.json")))
        XCTAssertEqual(timing.firstSampleT, 100.0, accuracy: 1e-12)
        XCTAssertEqual(timing.firstSampleHostTime, 2_400_000_000)

        let wav = try Data(contentsOf: dir.appendingPathComponent("audio.wav"))
        XCTAssertEqual(wav.count, 44 + 5 * 2)
        let dataSize = wav[40..<44].withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }
        XCTAssertEqual(dataSize, 10)
        let samples = wav[44...].withUnsafeBytes { Array($0.bindMemory(to: Int16.self)) }
        XCTAssertEqual(samples, [0, 16384, -16384, 32767, 8192])  // 1.5 clipped

        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json"))) as! [String: Any]
        XCTAssertEqual(meta["schema_version"] as? Int, 1)
        XCTAssertEqual(meta["end_reason"] as? String, "completed")
        XCTAssertEqual(meta["mode"] as? String, "mouthed")

        let blocks = try String(contentsOf: dir.appendingPathComponent("audio_blocks.csv"), encoding: .utf8)
        XCTAssertEqual(blocks, "sample_index,frames,engine_sample_time,host_time\n0,4,0,2400000000\n4,1,4,2400006000\n")
    }

    func testRefusesToOverwrite() throws {
        let w = try SessionWriter(root: root, meta: makeMeta())
        w.close(endReason: "x")
        XCTAssertThrowsError(try SessionWriter(root: root, meta: makeMeta()))
    }

    func testPeriodicFlushWithoutClose() throws {
        let w = try SessionWriter(root: root, meta: makeMeta(), flushInterval: 0.05)
        w.appendMotion(MotionSample(t: 1, sensorLocation: .right, q: (1, 0, 0, 0), rot: (0, 0, 0), uacc: (0, 0, 0), grav: (0, 0, -1)))
        Thread.sleep(forTimeInterval: 0.3)
        let csv = try String(contentsOf: w.directory.appendingPathComponent("motion.csv"), encoding: .utf8)
        XCTAssertEqual(csv.split(separator: "\n").count, 2, "motion should be on disk before close (crash safety)")
        w.close(endReason: "x")
    }
}
