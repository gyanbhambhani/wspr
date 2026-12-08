import XCTest
@testable import WsprASR

final class AudioPrepTests: XCTestCase {
    struct Fixture: Decodable {
        let rate: Double
        let input_int16: [Int]
        let trimmed_len: Int
        let out_len: Int
        let out_rms: Double
        let probe_idx: [Int]
        let probe_val: [Double]
    }

    func testMatchesPython() throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "prep_parity", withExtension: "json", subdirectory: "Fixtures"))
        let f = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
        let x = f.input_int16.map { Float($0) / 32767 }
        XCTAssertEqual(AudioPrep.vadTrim(x, sampleRate: f.rate).count, f.trimmed_len)
        let y = AudioPrep.prepare(x, sampleRate: f.rate)
        XCTAssertEqual(y.count, f.out_len)
        let rms = (y.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(y.count)).squareRoot()
        XCTAssertEqual(rms, f.out_rms, accuracy: 1e-5)
        for (i, v) in zip(f.probe_idx, f.probe_val) { XCTAssertEqual(Double(y[i]), v, accuracy: 1e-5) }
    }

    func testPercentileMatchesNumpy() {
        XCTAssertEqual(AudioPrep.percentile([1, 2, 3, 4], 10), 1.3, accuracy: 1e-12)
        XCTAssertEqual(AudioPrep.percentile([5], 95), 5)
    }

    func testSilenceUntouched() {
        let z = [Float](repeating: 0, count: 1600)
        XCTAssertEqual(AudioPrep.prepare(z, sampleRate: 16000), z)
    }
}
