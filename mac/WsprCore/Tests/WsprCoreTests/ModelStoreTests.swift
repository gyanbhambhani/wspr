import CryptoKit
import XCTest
@testable import WsprASR

final class ModelStoreTests: XCTestCase {
    var tmp: URL!

    override func setUpWithError() throws {
        tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws { try? FileManager.default.removeItem(at: tmp) }

    func makeSource(_ name: String, _ content: String) throws -> ModelManifest.File {
        let url = tmp.appendingPathComponent("src-\(name.replacingOccurrences(of: "/", with: "_"))")
        let data = Data(content.utf8)
        try data.write(to: url)
        let sha = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return ModelManifest.File(path: name, url: url, sha256: sha, size: Int64(data.count))
    }

    func manifest(_ files: [ModelManifest.File]) throws -> ModelManifest {
        let json: [String: Any] = [
            "coreml_revision": "abc",
            "models": [["id": "m", "name": "M", "size_bytes": files.reduce(0) { $0 + $1.size },
                        "files": files.map { ["path": $0.path, "url": $0.url.absoluteString,
                                              "sha256": $0.sha256, "size": $0.size] }]],
        ]
        return try JSONDecoder().decode(ModelManifest.self, from: JSONSerialization.data(withJSONObject: json))
    }

    func testBundledManifest() {
        let m = ModelManifest.bundled
        XCTAssertFalse(m.coremlRevision.isEmpty)
        XCTAssertNotNil(m.model(ModelManifest.defaultModelID))
        for model in m.models {
            XCTAssertTrue(model.files.contains { $0.path == "tokenizer.json" }, model.id)
            XCTAssertTrue(model.files.allSatisfy { $0.sha256.count == 64 && ModelStore.safeRelative($0.path) })
            XCTAssertTrue(model.files.allSatisfy { $0.url.absoluteString.contains(m.coremlRevision) || $0.path.hasPrefix("tokenizer") })
        }
    }

    func testInstallVerifiesAndResumes() async throws {
        let files = [try makeSource("a.bin", "hello"), try makeSource("sub/b.json", "{}")]
        let store = ModelStore(root: tmp.appendingPathComponent("models"), manifest: try manifest(files))
        XCTAssertFalse(store.isInstalled("m"))
        try await store.install("m")
        XCTAssertTrue(store.isInstalled("m"))
        XCTAssertEqual(try String(contentsOf: store.folder(for: "m").appendingPathComponent("sub/b.json"), encoding: .utf8), "{}")
        // Second install keeps verified files (resume path) and stays installed.
        try await store.install("m")
        XCTAssertTrue(store.isInstalled("m"))
        // Truncating a file makes the fast check fail.
        try Data("he".utf8).write(to: store.folder(for: "m").appendingPathComponent("a.bin"))
        XCTAssertFalse(store.isInstalled("m"))
    }

    func testChecksumMismatchRejected() async throws {
        var f = try makeSource("a.bin", "hello")
        f = ModelManifest.File(path: f.path, url: f.url, sha256: String(repeating: "0", count: 64), size: f.size)
        let store = ModelStore(root: tmp.appendingPathComponent("models"), manifest: try manifest([f]))
        do {
            try await store.install("m")
            XCTFail("expected checksum error")
        } catch ModelStoreError.checksumMismatch {
        }
        XCTAssertFalse(store.isInstalled("m"))
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.folder(for: "m").appendingPathComponent("a.bin").path))
    }

    func testUnsafePathRejected() async throws {
        let f = try makeSource("x", "data")
        let bad = ModelManifest.File(path: "../escape", url: f.url, sha256: f.sha256, size: f.size)
        let store = ModelStore(root: tmp.appendingPathComponent("models"), manifest: try manifest([bad]))
        do {
            try await store.install("m")
            XCTFail("expected bad path error")
        } catch ModelStoreError.badPath {
        }
    }

    func testResampler() throws {
        let x = (0..<48_000).map { Float(sin(2 * Double.pi * 440 * Double($0) / 48_000)) }
        let y = try Resampler.resample(x, from: 48_000, to: 16_000)
        XCTAssertEqual(Double(y.count), 16_000, accuracy: 64)
        let rms = sqrt(y[1000..<15000].map { $0 * $0 }.reduce(0, +) / 14000)
        XCTAssertEqual(Double(rms), 1 / 2.0.squareRoot(), accuracy: 0.02)
    }

    func testLocalModelsDetected() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let store = ModelStore(root: root)
        let dir = store.folder(for: "local-whisper-ft-x")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        XCTAssertFalse(store.isInstalled("local-whisper-ft-x"))
        for f in ["AudioEncoder.mlmodelc", "TextDecoder.mlmodelc", "MelSpectrogram.mlmodelc"] {
            try FileManager.default.createDirectory(at: dir.appendingPathComponent(f), withIntermediateDirectories: true)
        }
        try Data().write(to: dir.appendingPathComponent("tokenizer.json"))
        try Data(#"{"name": "Tuned"}"#.utf8).write(to: dir.appendingPathComponent("wspr-local.json"))
        XCTAssertTrue(store.isInstalled("local-whisper-ft-x"))
        XCTAssertEqual(store.localModels(), [ModelStore.LocalModel(id: "local-whisper-ft-x", name: "Tuned")])
        XCTAssertFalse(store.isInstalled("local-../etc"))
        try? FileManager.default.removeItem(at: root)
    }
}
