import CoreMotion
import Foundation
import os

let motionLog = Logger(subsystem: "io.github.gyanbhambhani.wspr", category: "motion")

/// Wraps `CMHeadphoneMotionManager`. Callbacks arrive on a private serial queue.
public final class HeadphoneMotionSource: NSObject, CMHeadphoneMotionManagerDelegate, @unchecked Sendable {
    private let manager = CMHeadphoneMotionManager()
    /// AirPods only stream motion while audio is playing to them; keep a silent stream open.
    private let keepAlive = SilentOutput()
    private let queue: OperationQueue = {
        let q = OperationQueue()
        q.name = "wspr.headphone-motion"
        q.maxConcurrentOperationCount = 1
        q.qualityOfService = .userInteractive
        return q
    }()

    /// Called for every sample with the sample and the receipt time (seconds since boot).
    public var onSample: (@Sendable (MotionSample, Double) -> Void)?
    public var onConnectionChange: (@Sendable (Bool) -> Void)?
    public var onError: (@Sendable (Error) -> Void)?

    public override init() {
        super.init()
        manager.delegate = self
    }

    public var isDeviceMotionAvailable: Bool { manager.isDeviceMotionAvailable }
    public var isActive: Bool { manager.isDeviceMotionActive }

    public static var authorizationDescription: String {
        switch CMHeadphoneMotionManager.authorizationStatus() {
        case .notDetermined: return "not determined"
        case .restricted: return "restricted"
        case .denied: return "denied"
        case .authorized: return "authorized"
        @unknown default: return "unknown"
        }
    }

    private var loggedFirstSample = false

    public func start() {
        motionLog.notice("start: available=\(self.manager.isDeviceMotionAvailable) active=\(self.manager.isDeviceMotionActive) auth=\(Self.authorizationDescription, privacy: .public)")
        keepAlive.start()
        guard !manager.isDeviceMotionActive else { return }
        loggedFirstSample = false
        manager.startDeviceMotionUpdates(to: queue) { [weak self] motion, error in
            guard let self else { return }
            let received = Clock.now()
            if let error {
                motionLog.error("motion error: \(error.localizedDescription, privacy: .public) (\((error as NSError).code))")
                self.onError?(error); return
            }
            guard let m = motion else { return }
            if !self.loggedFirstSample {
                self.loggedFirstSample = true
                motionLog.notice("first motion sample t=\(m.timestamp) location=\(m.sensorLocation.rawValue)")
            }
            self.onSample?(Self.sample(from: m), received)
        }
        motionLog.notice("startDeviceMotionUpdates called; active=\(self.manager.isDeviceMotionActive)")
    }

    public func stop() {
        manager.stopDeviceMotionUpdates()
        keepAlive.stop()
    }

    deinit { manager.stopDeviceMotionUpdates() }

    static func sample(from m: CMDeviceMotion) -> MotionSample {
        let loc: SensorLocation
        switch m.sensorLocation {
        case .headphoneLeft: loc = .left
        case .headphoneRight: loc = .right
        default: loc = .default
        }
        let q = m.attitude.quaternion
        return MotionSample(
            t: m.timestamp, sensorLocation: loc,
            q: (q.w, q.x, q.y, q.z),
            rot: (m.rotationRate.x, m.rotationRate.y, m.rotationRate.z),
            uacc: (m.userAcceleration.x, m.userAcceleration.y, m.userAcceleration.z),
            grav: (m.gravity.x, m.gravity.y, m.gravity.z))
    }

    public func headphoneMotionManagerDidConnect(_ manager: CMHeadphoneMotionManager) {
        motionLog.notice("headphones connected")
        onConnectionChange?(true)
    }

    public func headphoneMotionManagerDidDisconnect(_ manager: CMHeadphoneMotionManager) {
        motionLog.notice("headphones disconnected")
        onConnectionChange?(false)
    }
}
