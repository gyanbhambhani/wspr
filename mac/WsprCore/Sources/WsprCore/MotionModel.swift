import CoreML
import Foundation

/// How motion windows are built (motion_model.json "spec"). Mirrors ml/wspr/datasets.py.
public struct WindowSpec: Codable, Equatable, Sendable {
    public var rate: Double
    public var pre: Double
    public var duration: Double
    public var channels: [String]
    public var gapFactor: Double
    public var nSamples: Int

    enum CodingKeys: String, CodingKey {
        case rate, pre, duration, channels
        case gapFactor = "gap_factor"
        case nSamples = "n_samples"
    }

    public func offset(_ i: Int) -> Double { -pre + Double(i) / rate }
}

public struct MotionModelConfig: Codable, Sendable {
    public var version: Int
    public var name: String
    public var classes: [String]
    public var spec: WindowSpec
    public var embedDim: Int
    public var blendAlpha: Double
    public var blendTau: Double

    enum CodingKeys: String, CodingKey {
        case version, name, classes, spec
        case embedDim = "embed_dim"
        case blendAlpha = "blend_alpha"
        case blendTau = "blend_tau"
    }
}

/// Builds model input windows from raw motion samples. Must match
/// `wspr.datasets.make_window` exactly (verified by MotionParityTests).
public enum MotionPreprocessor {
    /// Samples from the bud with the most samples (ties: first to appear), sorted by
    /// time, duplicate timestamps dropped (first kept).
    public static func primaryStream(_ samples: [MotionSample]) -> [MotionSample] {
        guard !samples.isEmpty else { return [] }
        var counts: [SensorLocation: Int] = [:]
        var firstSeen: [SensorLocation: Int] = [:]
        for (i, s) in samples.enumerated() {
            counts[s.sensorLocation, default: 0] += 1
            if firstSeen[s.sensorLocation] == nil { firstSeen[s.sensorLocation] = i }
        }
        let loc = counts.keys.min { a, b in
            counts[a]! != counts[b]! ? counts[a]! > counts[b]! : firstSeen[a]! < firstSeen[b]!
        }!
        let sorted = samples.enumerated().filter { $0.element.sensorLocation == loc }
            .sorted { $0.element.t != $1.element.t ? $0.element.t < $1.element.t : $0.offset < $1.offset }
            .map(\.element)
        var out: [MotionSample] = []
        out.reserveCapacity(sorted.count)
        for s in sorted where out.last?.t != s.t { out.append(s) }
        return out
    }

    public static func value(_ s: MotionSample, _ channel: String) -> Double {
        switch channel {
        case "rot_x": return s.rot.x
        case "rot_y": return s.rot.y
        case "rot_z": return s.rot.z
        case "uacc_x": return s.uacc.x
        case "uacc_y": return s.uacc.y
        case "uacc_z": return s.uacc.z
        case "grav_x": return s.grav.x
        case "grav_y": return s.grav.y
        case "grav_z": return s.grav.z
        case "qw": return s.q.w
        case "qx": return s.q.x
        case "qy": return s.q.y
        case "qz": return s.q.z
        case "rot_mag": return (s.rot.x * s.rot.x + s.rot.y * s.rot.y + s.rot.z * s.rot.z).squareRoot()
        case "uacc_mag": return (s.uacc.x * s.uacc.x + s.uacc.y * s.uacc.y + s.uacc.z * s.uacc.z).squareRoot()
        default: preconditionFailure("unknown channel \(channel)")
        }
    }

    /// Window of shape [channels][nSamples], baseline-corrected on offsets < 0, or nil if
    /// any grid point falls in a gap or outside the data.
    public static func window(samples: [MotionSample], anchor: Double, spec: WindowSpec) -> [[Double]]? {
        let m = primaryStream(samples)
        let n = m.count
        guard n >= 2 else { return nil }
        let t = m.map(\.t)
        let maxGap = spec.gapFactor / spec.rate
        var out = [[Double]](repeating: [Double](repeating: 0, count: spec.nSamples), count: spec.channels.count)
        let x = spec.channels.map { ch in m.map { value($0, ch) } }
        for i in 0..<spec.nSamples {
            let g = anchor + spec.offset(i)
            // j = searchsorted(t, g, side: right): first index with t[j] > g
            var lo = 0, hi = n
            while lo < hi { let mid = (lo + hi) / 2; if t[mid] <= g { lo = mid + 1 } else { hi = mid } }
            let j = lo
            guard j > 0 else { return nil }
            let jl = j - 1
            let onSample = abs(g - t[jl]) <= 1e-9
            if j == n && !onSample { return nil }
            if j < n && t[j] - t[jl] > maxGap && !onSample { return nil }
            for c in 0..<spec.channels.count {
                if j == n || onSample && j == n {
                    out[c][i] = x[c][jl]
                } else {
                    let x0 = t[jl], x1 = t[j], y0 = x[c][jl], y1 = x[c][j]
                    out[c][i] = (y1 - y0) / (x1 - x0) * (g - x0) + y0
                }
            }
        }
        let baseIdx = (0..<spec.nSamples).filter { spec.offset($0) < 0 }
        if !baseIdx.isEmpty {
            for c in 0..<out.count {
                let mean = baseIdx.reduce(0.0) { $0 + out[c][$1] } / Double(baseIdx.count)
                for i in 0..<spec.nSamples { out[c][i] -= mean }
            }
        }
        return out
    }
}

/// Per-user enrollment prototypes (prototypes.json). Mirrors ml/wspr/enrollment.py.
public struct Prototypes: Codable, Equatable, Sendable {
    public var version: Int = 1
    public var modelId: String
    public var alpha: Double
    public var tau: Double
    public var labels: [String]
    public var prototypes: [String: [Double]]
    public var counts: [String: Int]

    enum CodingKeys: String, CodingKey {
        case version, alpha, tau, labels, prototypes, counts
        case modelId = "model_id"
    }

    public init(modelId: String, alpha: Double, tau: Double, labels: [String],
                prototypes: [String: [Double]], counts: [String: Int]) {
        self.modelId = modelId; self.alpha = alpha; self.tau = tau; self.labels = labels
        self.prototypes = prototypes; self.counts = counts
    }

    static func l2n(_ v: [Double]) -> [Double] {
        let n = v.reduce(0) { $0 + $1 * $1 }.squareRoot() + 1e-8
        return v.map { $0 / n }
    }

    /// Mean L2-normalized embedding per label.
    public static func build(embeddings: [[Double]], labels: [String], vocab: [String], modelId: String,
                             alpha: Double, tau: Double) -> Prototypes {
        var sums: [String: [Double]] = [:]
        var counts: [String: Int] = [:]
        for (e, l) in zip(embeddings, labels) where vocab.contains(l) {
            let u = l2n(e)
            sums[l] = zip(sums[l] ?? [Double](repeating: 0, count: u.count), u).map { $0 + $1 }
            counts[l, default: 0] += 1
        }
        var protos: [String: [Double]] = [:]
        for (l, s) in sums { protos[l] = l2n(s.map { $0 / Double(counts[l]!) }) }
        return Prototypes(modelId: modelId, alpha: alpha, tau: tau, labels: vocab, prototypes: protos, counts: counts)
    }
}

public enum Blend {
    public static func softmax(_ z: [Double]) -> [Double] {
        let m = z.filter { $0.isFinite }.max() ?? 0
        let e = z.map { $0.isFinite ? Foundation.exp($0 - m) : 0 }
        let s = e.reduce(0, +)
        return e.map { $0 / s }
    }

    /// p = (1 − α)·softmax(logits) + α·softmax(cos(e, P)/τ); labels without a prototype get 0.
    public static func probabilities(logits: [Double], embedding: [Double], classes: [String],
                                     prototypes: Prototypes?, alpha: Double? = nil, tau: Double? = nil) -> [Double] {
        let pHead = softmax(logits)
        guard let p = prototypes, !p.prototypes.isEmpty else { return pHead }
        let a = alpha ?? p.alpha, t = tau ?? p.tau
        guard a > 0 else { return pHead }
        let e = Prototypes.l2n(embedding)
        let sims = classes.map { c -> Double in
            guard let v = p.prototypes[c] else { return -.infinity }
            return zip(e, v).reduce(0) { $0 + $1.0 * $1.1 } / t
        }
        let pProto = softmax(sims)
        return zip(pHead, pProto).map { (1 - a) * $0 + a * $1 }
    }
}

/// Runs the exported encoder and head Core ML models.
public final class MotionClassifier: @unchecked Sendable {
    public let config: MotionModelConfig
    private let encoder: MLModel
    private let head: MLModel

    /// `directory` contains motion_model.json and MotionEncoder/MotionHead as either
    /// compiled .mlmodelc (app bundle) or .mlpackage (compiled on first load).
    public init(directory: URL) async throws {
        config = try JSONDecoder().decode(MotionModelConfig.self,
                                          from: Data(contentsOf: directory.appendingPathComponent("motion_model.json")))
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuOnly  // tiny model; CPU is fastest and deterministic
        func load(_ name: String) async throws -> MLModel {
            let compiled = directory.appendingPathComponent("\(name).mlmodelc")
            if FileManager.default.fileExists(atPath: compiled.path) {
                return try MLModel(contentsOf: compiled, configuration: cfg)
            }
            let url = try await MLModel.compileModel(at: directory.appendingPathComponent("\(name).mlpackage"))
            return try MLModel(contentsOf: url, configuration: cfg)
        }
        encoder = try await load("MotionEncoder")
        head = try await load("MotionHead")
    }

    public static func isAvailable(in directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appendingPathComponent("motion_model.json").path)
    }

    public func embed(window: [[Double]]) throws -> [Double] {
        let c = config.spec.channels.count, n = config.spec.nSamples
        precondition(window.count == c && window.allSatisfy { $0.count == n })
        let arr = try MLMultiArray(shape: [1, NSNumber(value: c), NSNumber(value: n)], dataType: .float32)
        let ptr = arr.dataPointer.bindMemory(to: Float32.self, capacity: c * n)
        let s0 = arr.strides[1].intValue, s1 = arr.strides[2].intValue
        for i in 0..<c { for j in 0..<n { ptr[i * s0 + j * s1] = Float32(window[i][j]) } }
        let out = try encoder.prediction(from: MLDictionaryFeatureProvider(dictionary: ["window": arr]))
        return Self.doubles(out.featureValue(for: "embedding")!.multiArrayValue!)
    }

    public func logits(embedding: [Double]) throws -> [Double] {
        let arr = try MLMultiArray(shape: [1, NSNumber(value: embedding.count)], dataType: .float32)
        for (i, v) in embedding.enumerated() { arr[[0, NSNumber(value: i)]] = NSNumber(value: Float32(v)) }
        let out = try head.prediction(from: MLDictionaryFeatureProvider(dictionary: ["embedding": arr]))
        return Self.doubles(out.featureValue(for: "logits")!.multiArrayValue!)
    }

    static func doubles(_ a: MLMultiArray) -> [Double] {
        (0..<a.count).map { a[$0].doubleValue }
    }

    public struct Prediction: Sendable {
        public let label: String
        public let probability: Double
        public let probabilities: [String: Double]
    }

    public func classify(window: [[Double]], prototypes: Prototypes?) throws -> Prediction {
        let e = try embed(window: window)
        let l = try logits(embedding: e)
        let p = Blend.probabilities(logits: l, embedding: e, classes: config.classes, prototypes: prototypes,
                                    alpha: prototypes?.alpha ?? config.blendAlpha, tau: prototypes?.tau ?? config.blendTau)
        let best = p.indices.max { p[$0] < p[$1] }!
        return Prediction(label: config.classes[best], probability: p[best],
                          probabilities: Dictionary(uniqueKeysWithValues: zip(config.classes, p)))
    }

    /// Convenience: window from raw samples, then classify. nil if the window has gaps.
    public func classify(samples: [MotionSample], anchor: Double, prototypes: Prototypes?) throws -> Prediction? {
        guard let w = MotionPreprocessor.window(samples: samples, anchor: anchor, spec: config.spec) else { return nil }
        return try classify(window: w, prototypes: prototypes)
    }
}
