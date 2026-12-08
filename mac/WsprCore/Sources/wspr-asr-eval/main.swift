// wspr-asr-eval: measures the shipping ASR engine (same code and weights as the app).
//
//   wspr-asr-eval list
//   wspr-asr-eval download   --model ID [--models-dir DIR]
//   wspr-asr-eval transcribe --model ID --input items.json --output results.json [--models-dir DIR] [--no-prep]
//
// By default audio gets the same AudioPrep (trim + gain) as the app; --no-prep skips it.
//
// items.json: {"items": [{"id": "...", "wav": "/path.wav"}, ...]}
import Foundation
import WsprASR
import WsprCore

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("error: \(msg)\n".utf8))
    exit(1)
}

var args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first else { fail("usage: wspr-asr-eval list|download|transcribe ...") }
args.removeFirst()
func opt(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}
let prep = !args.contains("--no-prep")
let store = ModelStore(root: opt("--models-dir").map { URL(fileURLWithPath: $0, isDirectory: true) } ?? ModelStore.defaultRoot)

struct Item: Codable { let id: String; let wav: String }
struct Items: Codable { let items: [Item] }
struct Result: Codable { let id: String; let transcript: Transcript; let audio_rate: Double }
struct Output: Codable {
    let model: String
    let load_s: Double
    let warmup_latency_s: Double
    let machine: String
    let items: [Result]
}

func machineDescription() -> String {
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buf = [CChar](repeating: 0, count: size)
    sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
    let len = buf.firstIndex(of: 0) ?? buf.count
    let chip = String(decoding: buf[..<len].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    return "\(chip), macOS \(ProcessInfo.processInfo.operatingSystemVersionString)"
}

switch command {
case "list":
    for m in store.manifest.models {
        print("\(m.id)\t\(m.sizeBytes / 1_000_000) MB\t\(store.isInstalled(m.id) ? "installed" : "-")")
    }
    for m in store.localModels() { print("\(m.id)\tlocal\tinstalled\t\(m.name)") }
case "download":
    guard let id = opt("--model") else { fail("--model required") }
    final class Last: @unchecked Sendable { var pct = -1 }
    let last = Last()
    do {
        try await store.install(id) { done, total in
            let pct = Int(Double(done) / Double(max(total, 1)) * 100)
            if pct != last.pct { last.pct = pct; FileHandle.standardError.write(Data("\r\(id): \(pct)%".utf8)) }
        }
        FileHandle.standardError.write(Data("\n".utf8))
        print("installed \(id) at \(store.folder(for: id).path)")
    } catch { fail(error.localizedDescription) }
case "transcribe":
    guard let id = opt("--model"), let input = opt("--input"), let output = opt("--output") else {
        fail("--model, --input, --output required")
    }
    guard store.isInstalled(id) else { fail("model \(id) not installed; run: wspr-asr-eval download --model \(id)") }
    do {
        let items = try JSONDecoder().decode(Items.self, from: Data(contentsOf: URL(fileURLWithPath: input)))
        let asr = try await Transcriber(store: store, modelID: id)
        // Warm-up on real audio so per-utterance latency excludes first-run compilation.
        var warm = Transcript(text: "", words: [], latency: 0, audioDuration: 0)
        if let first = items.items.first {
            let (x, rate) = try Resampler.readMono(url: URL(fileURLWithPath: first.wav))
            warm = try await asr.transcribe(samples: x, sampleRate: rate, prepare: prep)
        }
        var results: [Result] = []
        for (i, it) in items.items.enumerated() {
            let (x, rate) = try Resampler.readMono(url: URL(fileURLWithPath: it.wav))
            let t = try await asr.transcribe(samples: x, sampleRate: rate, prepare: prep)
            results.append(Result(id: it.id, transcript: t, audio_rate: rate))
            FileHandle.standardError.write(Data("\r\(i + 1)/\(items.items.count)".utf8))
        }
        FileHandle.standardError.write(Data("\n".utf8))
        let out = Output(model: id, load_s: asr.loadSeconds, warmup_latency_s: warm.latency,
                         machine: machineDescription(), items: results)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(out).write(to: URL(fileURLWithPath: output))
    } catch { fail(error.localizedDescription) }
default:
    fail("unknown command \(command)")
}
