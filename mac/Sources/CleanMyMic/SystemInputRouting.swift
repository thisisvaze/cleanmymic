import CoreAudio
import Observation
import Foundation

@Observable
final class SystemInputRouting {
    private let defaults: UserDefaults
    private let availableDevices: () -> [AudioDevice]
    private let currentInput: () -> AudioDeviceID?
    private let selectInput: (AudioDeviceID) throws -> Void
    private var wantsSystemInput = false
    private var lastCleanupOn = false
    private var lastPreferredInputUID: String?
    private(set) var lastNonBluetoothUID: String?
    private(set) var enabled: Bool
    private(set) var avoidBluetoothInput: Bool
    private(set) var error: String?
    private var requestedClaim = false
    private var pendingInput: (from: AudioDeviceID, to: AudioDeviceID)?
    private var routingCheck: Task<Void, Never>?

    init(defaults: UserDefaults = .standard, devices: @escaping () -> [AudioDevice] = audioDevices,
         current: @escaping () -> AudioDeviceID? = { defaultDevice(input: true) },
         select: @escaping (AudioDeviceID) throws -> Void = setDefaultInput) {
        self.defaults = defaults
        availableDevices = devices
        currentInput = current
        selectInput = select
        enabled = defaults.bool(forKey: "useSystemInput")
        avoidBluetoothInput = defaults.bool(forKey: "avoidBluetoothInput")
    }

    func setEnabled(_ value: Bool, cleanupOn: Bool, preferredInputUID: String? = nil) {
        AppLog.shared.info("routing", "useSystemInput=\(value) cleanupOn=\(cleanupOn)")
        enabled = value
        defaults.set(value, forKey: "useSystemInput")
        error = nil
        update(cleanupOn: cleanupOn, preferredInputUID: preferredInputUID, allowClaim: value)
    }

    func setAvoidBluetoothInput(_ value: Bool, cleanupOn: Bool, preferredInputUID: String? = nil) {
        AppLog.shared.info("routing", "avoidBluetoothInput=\(value) cleanupOn=\(cleanupOn)")
        avoidBluetoothInput = value
        defaults.set(value, forKey: "avoidBluetoothInput")
        error = nil
        update(cleanupOn: cleanupOn, preferredInputUID: preferredInputUID)
    }

    /// Claims the Mac's default input when opted in, avoids Bluetooth inputs when requested,
    /// and always switches away from CleanMyMic when off or quitting.
    func update(cleanupOn: Bool, preferredInputUID: String? = nil, allowClaim: Bool = false, release: Bool = false) {
        lastCleanupOn = cleanupOn && !release
        if let preferredInputUID { lastPreferredInputUID = preferredInputUID }
        wantsSystemInput = cleanupOn && enabled && !release
        let leaveVirtualInput = !cleanupOn || release
        let all = availableDevices()
        if allowClaim { requestedClaim = true }
        if !wantsSystemInput { requestedClaim = false }
        guard let id = currentInput(), let current = all.first(where: { $0.id == id }) else { return }
        if current.isMicrophoneSource && !current.isBluetooth {
            lastNonBluetoothUID = current.uid
        }
        // A normal quit can finish restoring the input after the app exits.
        if defaults.string(forKey: "restoringTo") == current.uid {
            defaults.removeObject(forKey: "restoreInput")
            defaults.removeObject(forKey: "restoringTo")
        }
        if let pendingInput {
            // Core Audio can acknowledge a write before it changes the default.
            if id == pendingInput.from && all.contains(where: { $0.id == pendingInput.to }) {
                if release && all.contains(where: { $0.id == pendingInput.to && $0.uid == micUID }) {
                    // A quit/failure can arrive before our claim. Queue its inverse before leaving.
                    do {
                        AppLog.shared.info("routing", "release-inverse \(deviceSummary(current))")
                        try selectInput(id)
                        defaults.set(current.uid, forKey: "restoringTo")
                    } catch {
                        AppLog.shared.error("routing", "release-inverse failed: \(error)")
                        self.error = String(describing: error)
                    }
                    return
                }
                if !(release && current.uid == micUID) {
                    return
                }
            } else if id == pendingInput.from {
                AppLog.shared.warn("routing", "pending target \(pendingInput.to) disappeared before switch settled; retrying")
            }
            self.pendingInput = nil
            routingCheck?.cancel()
        }
        let change = SystemInputChange.decide(current: current, devices: all,
                                              previousUID: defaults.string(forKey: "restoreInput"),
                                              preferredInputUID: lastPreferredInputUID,
                                              lastNonBluetoothUID: lastNonBluetoothUID,
                                              enabled: wantsSystemInput, allowClaim: requestedClaim,
                                              leaveVirtualInput: leaveVirtualInput,
                                              avoidBluetoothInput: avoidBluetoothInput, releasing: release)
        do {
            switch change {
            case .none:
                if current.uid == micUID { requestedClaim = false }
                return
            case let .claim(target, previous):
                let dst = all.first { $0.id == target }
                AppLog.shared.info("routing", "claim \(deviceSummary(current)) -> \(deviceSummary(dst)) (previous=\(previous))")
                try selectInput(target)
                defaults.removeObject(forKey: "restoringTo")
                defaults.set(previous, forKey: "restoreInput")
                pendingInput = (id, target)
            case let .restore(target):
                let dst = all.first { $0.id == target }
                AppLog.shared.info("routing", "restore \(deviceSummary(current)) -> \(deviceSummary(dst)) release=\(release)")
                try selectInput(target)
                defaults.set(dst?.uid, forKey: "restoringTo")
                pendingInput = (id, target)
            case let .avoidBluetooth(target):
                let dst = all.first { $0.id == target }
                AppLog.shared.info("routing", "avoidBluetooth \(deviceSummary(current)) -> \(deviceSummary(dst))")
                try selectInput(target)
                if currentInput() == target {
                    if let switched = dst, switched.isMicrophoneSource && !switched.isBluetooth {
                        lastNonBluetoothUID = switched.uid
                    }
                } else {
                    pendingInput = (id, target)
                }
            case .releaseOwnership:
                AppLog.shared.info("routing", "releaseOwnership current=\(deviceSummary(current))")
                defaults.removeObject(forKey: "restoringTo")
                defaults.removeObject(forKey: "restoreInput")
                enabled = false
                defaults.set(false, forKey: "useSystemInput")
                if avoidBluetoothInput && !release && current.isBluetooth {
                    requestedClaim = false
                    self.error = nil
                    update(cleanupOn: lastCleanupOn, preferredInputUID: lastPreferredInputUID)
                    return
                }
            }
            requestedClaim = false
            self.error = nil
            if pendingInput != nil {
                routingCheck?.cancel()
                routingCheck = Task { [weak self] in
                    do { try await Task.sleep(for: .seconds(1)) } catch { return }
                    guard let self else { return }
                    if let request = pendingInput, currentInput() == request.from {
                        pendingInput = nil
                        AppLog.shared.warn("routing", "default input switch timed out after 1s: stayed on \(request.from) instead of \(request.to)")
                        self.error = "The Mac’s input did not switch. Check Sound settings."
                    } else {
                        update(cleanupOn: lastCleanupOn, preferredInputUID: lastPreferredInputUID)
                    }
                }
            }
        } catch {
            requestedClaim = false
            AppLog.shared.error("routing", "selectInput failed for \(change): \(error)")
            self.error = String(describing: error)
        }
    }
}
