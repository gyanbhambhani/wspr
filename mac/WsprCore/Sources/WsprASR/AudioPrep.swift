import Foundation

/// Preprocessing applied to every utterance before Whisper. Mirrors
/// ml/wspr/asr.py (`vad_trim`, `gain_normalize`) and ml/wspr/whisperft/channel.py
/// (`prepare`), which the whisper fine-tune is trained with; parity is tested.
public enum AudioPrep {
    /// Trim leading/trailing silence, then normalise to -20 dBFS RMS.
    public static func prepare(_ x: [Float], sampleRate: Double) -> [Float] {
        gainNormalize(vadTrim(x, sampleRate: sampleRate))
    }

    /// Scales to a target RMS level without letting peaks exceed `peakLimit`.
    public static func gainNormalize(_ x: [Float], targetDbfs: Double = -20, peakLimit: Double = 0.98) -> [Float] {
        guard !x.isEmpty else { return x }
        var sum = 0.0, peak = 0.0
        for v in x { let d = Double(v); sum += d * d; peak = max(peak, abs(d)) }
        let rms = (sum / Double(x.count)).squareRoot()
        guard rms >= 1e-7 else { return x }
        var g = pow(10, targetDbfs / 20) / rms
        if peak * g > peakLimit { g = peakLimit / peak }
        return x.map { Float(Double($0) * g) }
    }

    /// Energy VAD relative to the clip's own noise floor; trims only the ends.
    public static func vadTrim(_ x: [Float], sampleRate: Double, frameS: Double = 0.02, padS: Double = 0.15,
                               minDbAboveFloor: Double = 6) -> [Float] {
        let n = max(1, Int((frameS * sampleRate).rounded(.toNearestOrEven)))
        let k = x.count / n
        guard k >= 3 else { return x }
        var db = [Double](repeating: 0, count: k)
        for i in 0..<k {
            var e = 0.0
            for j in (i * n)..<((i + 1) * n) { let d = Double(x[j]); e += d * d }
            db[i] = 10 * log10(e / Double(n) + 1e-12)
        }
        let floor = percentile(db, 10), top = percentile(db, 95)
        let thr = floor + max(minDbAboveFloor, 0.3 * (top - floor))
        guard let first = db.firstIndex(where: { $0 > thr }), let last = db.lastIndex(where: { $0 > thr }) else { return x }
        let pad = Int((padS / frameS).rounded(.toNearestOrEven))
        let a = max(0, first - pad), b = min(k, last + 1 + pad)
        return Array(x[(a * n)..<(b * n)])
    }

    /// numpy.percentile with the default linear interpolation.
    static func percentile(_ v: [Double], _ p: Double) -> Double {
        let s = v.sorted()
        let pos = p / 100 * Double(s.count - 1)
        let lo = Int(pos.rounded(.down)), hi = min(lo + 1, s.count - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - Double(lo))
    }
}
