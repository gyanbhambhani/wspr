import XCTest
@testable import WsprCore

/// Swift must reproduce the Python reference (fixtures from ml/scripts/make_swift_fixtures.py).
final class MotionParityTests: XCTestCase {
    struct Fixture: Decodable {
        let anchor: Double
        let samples: [[FlexValue]]
        let window: [[Double]]
        let embedding: [Double]
        let logits: [Double]
        let enroll_embeddings: [[Double]]
        let enroll_labels: [String]
        let prototypes: Prototypes
        let blended: [Double]
    }

    enum FlexValue: Decodable {
        case d(Double), s(String)
        init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let d = try? c.decode(Double.self) { self = .d(d) } else { self = .s(try c.decode(String.self)) }
        }
        var double: Double { if case .d(let v) = self { return v }; return .nan }
        var string: String { if case .s(let v) = self { return v }; return "" }
    }

    var dir: URL { Bundle.module.resourceURL!.appendingPathComponent("Fixtures") }

    func fixture() throws -> Fixture {
        try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: dir.appendingPathComponent("parity.json")))
    }

    func samples(_ f: Fixture) -> [MotionSample] {
        f.samples.map { r in
            let v = r.map(\.double)
            return MotionSample(t: v[0], sensorLocation: SensorLocation(rawValue: r[1].string)!,
                                q: (v[2], v[3], v[4], v[5]), rot: (v[6], v[7], v[8]),
                                uacc: (v[9], v[10], v[11]), grav: (v[12], v[13], v[14]))
        }
    }

    func testWindowMatchesPython() throws {
        let f = try fixture()
        let cfg = try JSONDecoder().decode(MotionModelConfig.self, from: Data(contentsOf: dir.appendingPathComponent("motion_model.json")))
        let w = try XCTUnwrap(MotionPreprocessor.window(samples: samples(f), anchor: f.anchor, spec: cfg.spec))
        XCTAssertEqual(w.count, f.window.count)
        var maxDiff = 0.0
        for (a, b) in zip(w, f.window) { for (x, y) in zip(a, b) { maxDiff = max(maxDiff, abs(x - y)) } }
        XCTAssertLessThan(maxDiff, 1e-9)
    }

    func testPrimaryStreamDropsOtherBudAndDuplicates() throws {
        let s = MotionPreprocessor.primaryStream(samples(try fixture()))
        XCTAssertTrue(s.allSatisfy { $0.sensorLocation == .left })
        XCTAssertEqual(Set(s.map(\.t)).count, s.count)
        XCTAssertEqual(s.map(\.t), s.map(\.t).sorted())
    }

    func testWindowNilOutsideData() throws {
        let f = try fixture()
        let cfg = try JSONDecoder().decode(MotionModelConfig.self, from: Data(contentsOf: dir.appendingPathComponent("motion_model.json")))
        XCTAssertNil(MotionPreprocessor.window(samples: samples(f), anchor: f.anchor + 100, spec: cfg.spec))
    }

    func testCoreMLMatchesPyTorch() async throws {
        let f = try fixture()
        let clf = try await MotionClassifier(directory: dir)
        let e = try clf.embed(window: f.window)
        let l = try clf.logits(embedding: f.embedding)
        XCTAssertLessThan(zip(e, f.embedding).map { abs($0 - $1) }.max()!, 1e-3)
        XCTAssertLessThan(zip(l, f.logits).map { abs($0 - $1) }.max()!, 1e-3)
    }

    func testPrototypesAndBlendMatchPython() throws {
        let f = try fixture()
        let cfg = try JSONDecoder().decode(MotionModelConfig.self, from: Data(contentsOf: dir.appendingPathComponent("motion_model.json")))
        let p = Prototypes.build(embeddings: f.enroll_embeddings, labels: f.enroll_labels, vocab: cfg.classes,
                                 modelId: "fixture", alpha: 0.5, tau: 0.1)
        XCTAssertEqual(Set(p.prototypes.keys), Set(f.prototypes.prototypes.keys))
        for (k, v) in p.prototypes {
            XCTAssertLessThan(zip(v, f.prototypes.prototypes[k]!).map { abs($0 - $1) }.max()!, 1e-9)
        }
        let probs = Blend.probabilities(logits: f.logits, embedding: f.embedding, classes: cfg.classes, prototypes: f.prototypes)
        XCTAssertLessThan(zip(probs, f.blended).map { abs($0 - $1) }.max()!, 1e-9)
        XCTAssertEqual(probs.reduce(0, +), 1, accuracy: 1e-9)
    }

    func testVocabulary() {
        XCTAssertEqual(Vocabulary.v1.count, 32)
        XCTAssertEqual(Vocabulary.normalize("Alfa."), "alpha")
        XCTAssertEqual(Vocabulary.normalize("X-ray"), "xray")
        XCTAssertNil(Vocabulary.normalize("rest"))
        XCTAssertEqual(Vocabulary.letter(for: "zulu"), "z")
        XCTAssertEqual(Vocabulary.command(for: "delete"), .delete)
    }
}
