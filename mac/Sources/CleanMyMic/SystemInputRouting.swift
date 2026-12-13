import CoreAudio
import Foundation
import Observation

/// A one-time choice in Sound, independent of the cleanup switch. A device
/// notification can confirm a request, but it can never initiate another one.
@Observable
final class SystemInputRouting {
    private let defaults: UserDefaults
    private let availableDevices: () -> [AudioDevice]
    private let currentInput: () -> AudioDeviceID?
    private let selectInput: (AudioDeviceID) throws -> Void
    private var pending: (from: AudioDeviceID, to: AudioDeviceID)?
    private var confirmation: Task<Void, Never>?
    private(set) var lastNonBluetoothUID: String?
    private(set) var enabled = false
    private(set) var error: String?
    var switching: Bool { pending != nil }
    var previousUID: String? { defaults.string(forKey: "restoreInput") }

    init(defaults: UserDefaults = .standard, devices: @escaping () -> [AudioDevice] = audioDevices,
         current: @escaping () -> AudioDeviceID? = { defaultDevice(input: true) },
         select: @escaping (AudioDeviceID) throws -> Void = setDefaultInput) {
        self.defaults = defaults
        availableDevices = devices
        currentInput = current
        selectInput = select
        // An old opt-in must never cause a new write on login or wake.
        defaults.removeObject(forKey: "useSystemInput")
        defaults.removeObject(forKey: "restoringTo")
        refresh()
    }

    func refresh() {
        let all = availableDevices()
        guard let id = currentInput(), let current = all.first(where: { $0.id == id }) else { return }
        enabled = current.uid == micUID
        if let pending {
            if id == pending.from && all.contains(where: { $0.id == pending.to }) { return }
            self.pending = nil
            confirmation?.cancel()
        }
        if current.isMicrophoneSource && !current.isBluetooth { lastNonBluetoothUID = current.uid }
        if !enabled, current.inputs { defaults.set(current.uid, forKey: "restoreInput") }
    }

    func setEnabled(_ value: Bool) {
        refresh()
        guard !switching, value != enabled else { return }
        let all = availableDevices()
        guard let id = currentInput(), let current = all.first(where: { $0.id == id }),
              (current.uid == micUID) != value else { return }
        let target: AudioDeviceID?
        if value {
            target = cleanMicOutput(in: all) == nil ? nil : all.first(where: { $0.uid == micUID })?.id
        } else {
            target = all.first { $0.uid == previousUID && $0.inputs && $0.uid != micUID && $0.uid != cableUID }?.id
                ?? microphoneSource([], in: all)
        }
        guard let target else {
            error = "The requested microphone isn’t available."
            return
        }
        do {
            try selectInput(target)
            AppLog.shared.info("routing", "Mac input \(id) -> \(target)")
            error = nil
            pending = (id, target)
            refresh()
            guard switching else { return }
            confirmation = Task { [weak self] in
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
                guard let self else { return }
                refresh()
                if switching {
                    pending = nil
                    error = "The Mac’s input did not switch. Check Sound settings."
                }
            }
        } catch {
            self.error = String(describing: error)
        }
    }

    /// Quit and unrecoverable failure stop the producer. Never leave the Mac
    /// listening to a dead cable or override a subsequent manual selection.
    func release() {
        refresh()
        if let pending {
            if !enabled && currentInput() == pending.from { try? selectInput(pending.from) }
            return
        }
        if enabled { setEnabled(false) }
    }
}
