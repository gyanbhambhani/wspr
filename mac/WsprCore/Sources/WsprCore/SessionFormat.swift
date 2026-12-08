import Foundation

/// Version of the on-disk session format. Bump on any breaking change and update
/// `ml/wspr/io.py` in the same commit.
public let sessionSchemaVersion = 1

public struct SessionMeta: Codable, Equatable, Sendable {
    public var schemaVersion: Int = sessionSchemaVersion
    public var sessionId: String
    public var userId: String
    public var mode: SessionMode
    public var airpodsModel: String
    public var macosVersion: String
    public var audioSampleRate: Double
    public var audioChannels: Int
    public var audioDeviceName: String
    public var promptSet: String
    public var promptLabels: [String]
    public var repsPerLabel: Int
    public var scheduleSeed: UInt64
    public var timing: ProtocolTiming
    public var appVersion: String
    public var notes: String
    public var createdAt: String
    public var endedAt: String?
    public var endReason: String?

    public init(sessionId: String, userId: String, mode: SessionMode, airpodsModel: String,
                macosVersion: String, audioSampleRate: Double, audioChannels: Int,
                audioDeviceName: String, promptSet: String, promptLabels: [String],
                repsPerLabel: Int, scheduleSeed: UInt64, timing: ProtocolTiming,
                appVersion: String, notes: String, createdAt: String) {
        self.sessionId = sessionId; self.userId = userId; self.mode = mode
        self.airpodsModel = airpodsModel; self.macosVersion = macosVersion
        self.audioSampleRate = audioSampleRate; self.audioChannels = audioChannels
        self.audioDeviceName = audioDeviceName; self.promptSet = promptSet
        self.promptLabels = promptLabels; self.repsPerLabel = repsPerLabel
        self.scheduleSeed = scheduleSeed; self.timing = timing; self.appVersion = appVersion
        self.notes = notes; self.createdAt = createdAt
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sessionId = "session_id"
        case userId = "user_id"
        case mode
        case airpodsModel = "airpods_model"
        case macosVersion = "macos_version"
        case audioSampleRate = "audio_sample_rate"
        case audioChannels = "audio_channels"
        case audioDeviceName = "audio_device_name"
        case promptSet = "prompt_set"
        case promptLabels = "prompt_labels"
        case repsPerLabel = "reps_per_label"
        case scheduleSeed = "schedule_seed"
        case timing
        case appVersion = "app_version"
        case notes
        case createdAt = "created_at"
        case endedAt = "ended_at"
        case endReason = "end_reason"
    }

    /// `<YYYYMMDD-HHMMSS>_<user>_<mode>`
    public static func makeSessionId(date: Date, userId: String, mode: SessionMode) -> String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        let safeUser = userId.lowercased().filter { $0.isLetter || $0.isNumber || $0 == "-" }
        return "\(f.string(from: date))_\(safeUser.isEmpty ? "anon" : safeUser)_\(mode.rawValue)"
    }
}

extension ProtocolTiming {
    enum CodingKeys: String, CodingKey {
        case fixation
        case responseWindow = "response_window"
        case blankMin = "blank_min"
        case blankMax = "blank_max"
        case calibrationStill = "calibration_still"
        case nodWindow = "nod_window"
    }
}

public enum SensorLocation: String, Codable, Sendable {
    case left, right, `default`
}

public struct MotionSample: Equatable, Sendable {
    public var t: Double
    public var sensorLocation: SensorLocation
    public var q: (w: Double, x: Double, y: Double, z: Double)
    public var rot: (x: Double, y: Double, z: Double)
    public var uacc: (x: Double, y: Double, z: Double)
    public var grav: (x: Double, y: Double, z: Double)

    public init(t: Double, sensorLocation: SensorLocation,
                q: (w: Double, x: Double, y: Double, z: Double),
                rot: (x: Double, y: Double, z: Double),
                uacc: (x: Double, y: Double, z: Double),
                grav: (x: Double, y: Double, z: Double)) {
        self.t = t; self.sensorLocation = sensorLocation
        self.q = q; self.rot = rot; self.uacc = uacc; self.grav = grav
    }

    public static func == (a: MotionSample, b: MotionSample) -> Bool {
        a.t == b.t && a.sensorLocation == b.sensorLocation
            && a.q == b.q && a.rot == b.rot && a.uacc == b.uacc && a.grav == b.grav
    }

    public static let csvHeader =
        "t,sensor_location,qw,qx,qy,qz,rot_x,rot_y,rot_z,uacc_x,uacc_y,uacc_z,grav_x,grav_y,grav_z"

    /// Timestamps keep microsecond precision; other values keep 9 significant digits.
    public var csvRow: String {
        func g(_ v: Double) -> String { String(format: "%.9g", v) }
        return [String(format: "%.6f", t), sensorLocation.rawValue,
                g(q.w), g(q.x), g(q.y), g(q.z),
                g(rot.x), g(rot.y), g(rot.z),
                g(uacc.x), g(uacc.y), g(uacc.z),
                g(grav.x), g(grav.y), g(grav.z)].joined(separator: ",")
    }
}

/// One line of `events.jsonl`. All times are seconds since boot.
public struct SessionEvent: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable {
        /// A prompted trial (including `rest` trials).
        case trial
        /// Calibration phases: label `still` or `nod`.
        case calibration
        /// Retroactively discards trial `trial_idx`. Append-only so a crash cannot corrupt history.
        case discard
        /// Session markers: `session_start`, `session_end`, `pause`, `resume`, `audio_config_change`, `motion_disconnect`, `motion_connect`.
        case marker
    }

    public var kind: Kind
    public var trialIdx: Int?
    public var label: String
    public var mode: SessionMode?
    public var tFixation: Double?
    public var tCue: Double?
    public var tStart: Double?
    public var tEnd: Double?
    public var t: Double?

    enum CodingKeys: String, CodingKey {
        case kind
        case trialIdx = "trial_idx"
        case label, mode
        case tFixation = "t_fixation"
        case tCue = "t_cue"
        case tStart = "t_start"
        case tEnd = "t_end"
        case t
    }

    public init(kind: Kind, trialIdx: Int? = nil, label: String, mode: SessionMode? = nil,
                tFixation: Double? = nil, tCue: Double? = nil, tStart: Double? = nil,
                tEnd: Double? = nil, t: Double? = nil) {
        self.kind = kind; self.trialIdx = trialIdx; self.label = label; self.mode = mode
        self.tFixation = tFixation; self.tCue = tCue; self.tStart = tStart; self.tEnd = tEnd; self.t = t
    }

    public func jsonLine() throws -> String {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try enc.encode(self), as: UTF8.self)
    }
}

/// Contents of `audio_timing.json`.
public struct AudioTiming: Codable, Equatable, Sendable {
    public var firstSampleHostTime: UInt64
    public var timebaseNumer: UInt32
    public var timebaseDenom: UInt32
    public var firstSampleT: Double
    public var sampleRate: Double

    enum CodingKeys: String, CodingKey {
        case firstSampleHostTime = "first_sample_host_time"
        case timebaseNumer = "timebase_numer"
        case timebaseDenom = "timebase_denom"
        case firstSampleT = "first_sample_t"
        case sampleRate = "sample_rate"
    }

    public init(firstSampleHostTime: UInt64, timebase: MachTimebase, sampleRate: Double) {
        self.firstSampleHostTime = firstSampleHostTime
        self.timebaseNumer = timebase.numer
        self.timebaseDenom = timebase.denom
        self.firstSampleT = timebase.seconds(fromHostTicks: firstSampleHostTime)
        self.sampleRate = sampleRate
    }
}
