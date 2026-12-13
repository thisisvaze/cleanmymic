// CleanMyMic stays ready in the menu bar, capturing only while another app opens its virtual microphone.
import AVFoundation
import CoreAudio
import ServiceManagement
import SwiftUI

@main
struct CleanMyMicApp: App {
    @State private var controller = Controller()

    init() {
        let args = CommandLine.arguments
        if args.count == 4, args[1] == "--check" { check(mic: args[2], output: args[3]) }
    }

    var body: some Scene {
        MenuBarExtra {
            MenuView(controller: controller)
        } label: {
            Image(systemName: controller.menuBarSymbol)
                .accessibilityLabel("CleanMyMic")
        }
        .menuBarExtraStyle(.window)

        Window("CleanMyMic Settings", id: "settings") {
            SettingsView(controller: controller)
        }
        .windowResizability(.contentSize)
        .defaultLaunchBehavior(.suppressed)  // opened from the menu, never at launch
    }
}

private nonisolated let studioModel = "CleanMyMicStudio"
private nonisolated let defaultModel = "Hold-10k"

/// The models the app bundles, by resource name.
nonisolated func bundledModels(_ bundle: Bundle = .main) -> [String] {
    (bundle.urls(forResourcesWithExtension: "mlmodelc", subdirectory: nil) ?? [])
        .map { $0.deletingPathExtension().lastPathComponent }.sorted()
}

nonisolated func preferredDefaultModel(in models: [String]) -> String {
    if models.contains(studioModel) { return studioModel }
    if models.contains(defaultModel) { return defaultModel }
    return models.first ?? studioModel
}

nonisolated func modelDisplayName(_ resource: String) -> String {
    switch resource {
    case studioModel: "CleanMyMic Studio"
    case defaultModel: "CleanMyMic Base"
    default: resource
    }
}

@Observable
final class Controller {
    private let defaults = UserDefaults.standard
    var noiseRemoval: Bool {
        didSet {
            defaults.set(noiseRemoval, forKey: "enabled")
            if !noiseRemoval { testing = false }  // off ends the headphone test (its didSet restarts)
            pipeline?.setMix(mix)
            if oldValue != noiseRemoval {
                AppLog.shared.info("app", "noiseRemoval=\(noiseRemoval)")
                if noiseRemoval && needsAttention { restart() }
            }
        }
    }
    let systemRouting = SystemInputRouting()
    var avoidBluetoothInput: Bool {
        didSet {
            defaults.set(avoidBluetoothInput, forKey: "avoidBluetoothInput")
            if source() != cleaning { restart() }
        }
    }
    var inputUID: String {  // "": automatic
        didSet {
            guard inputUID != oldValue else { return }
            defaults.set(inputUID, forKey: "input")
            let name = devices.first { $0.uid == inputUID }?.name
            defaults.set(name, forKey: "inputName")  // to name it while it's away
            AppLog.shared.info("routing", "selectedMic=\(inputUID.isEmpty ? "Automatic" : (name ?? inputUID))")
            if source(keepCurrent: false) != cleaning { restart() }
        }
    }
    /// If it reconnects during a call, wait for the next stream before changing the mic.
    var preferredMissing: Bool { !inputUID.isEmpty && !microphones.contains { $0.uid == inputUID } }
    var usingFallback: Bool { !inputUID.isEmpty && microphones.first { $0.id == source() }?.uid != inputUID }
    var preferredName: String { defaults.string(forKey: "inputName") ?? "Your chosen microphone" }
    var strength: Double { didSet { defaults.set(strength, forKey: "strength"); pipeline?.setMix(mix) } }
    var studioPolish: Bool { didSet { defaults.set(studioPolish, forKey: "studioPolish"); pipeline?.setStudioPolish(studioPolish) } }
    var quietWords: Bool {
        didSet {
            guard quietWords != oldValue else { return }
            defaults.set(quietWords, forKey: "quietWords")
            prepareRecovery()
        }
    }
    private var preparation: Task<Void, Never>?
    private var recovery: RecoveryResources?
    private(set) var recoveryWarning: String?

    private func prepareRecovery() {
        preparation?.cancel()
        recoveryWarning = nil
        recovery = nil
        pipeline?.setRecovery(nil)
        guard quietWords else { return }
        preparation = Task { [weak self] in
            guard !Task.isCancelled else { return }
            let resources = await Matcher.load()
            guard let self, !Task.isCancelled else { return }
            recovery = resources
            pipeline?.setRecovery(resources)
            if resources == nil { recoveryWarning = "Quiet word recovery is unavailable. You can still use standard cleanup." }
            AppLog.shared.info("app", "quietWordsReady=\(resources != nil)")
        }
    }
    /// Opt-in speaker echo cancellation using macOS Core Audio Process Taps (off by default so headphone users never get a System Audio prompt).
    var echoCancellation: Bool {
        didSet {
            defaults.set(echoCancellation, forKey: "echoCancellation")
            if !echoCancellation { echoWarning = nil }
            if oldValue != echoCancellation {
                AppLog.shared.info("app", "echoCancellation=\(echoCancellation)")
                if (consumerActive || isRunning || status == "Starting…") && !testing { restart() }
            }
        }
    }
    private(set) var echoWarning: String?
    var model: String { didSet { if model != oldValue { defaults.set(model, forKey: "model"); restart() } } }
    let models = bundledModels()
    /// Mic check: hear yourself through headphones, to compare original and cleaned. A call app opening the mic ends it.
    var testing = false { didSet { if testing != oldValue { testCleaned = true; restart() } } }
    /// The test's own comparison: never changes `noiseRemoval`, which is what calls get.
    var testCleaned = true { didSet { pipeline?.setMix(mix) } }
    var devices = audioDevices()
    private var lidClosed = macLidClosed()
    private(set) var headphones = defaultDevice(input: false)  // where a test plays: the system output
    private(set) var status = "Starting…" {
        didSet { startingSince = status == "Starting…" ? startingSince ?? Date() : nil }
    }
    private var startingSince: Date?  // how long the app has been trying to start, for the stuck check
    private var lastHealthy = Date()  // the last pass of the running pipeline's health loop
    private(set) var isRunning = false
    private var pipeline: Pipeline?
    private var cleaning: AudioDeviceID?  // the mic in use, or being started
    private var destination: AudioDeviceID?
    private var observedMic: AudioDeviceID?
    private var activityListener: AudioObjectPropertyListenerBlock?
    private var consumerActive = false
    private var generation = 0  // a newer restart() makes an older, still-awaiting start() give up
    private var startTask: Task<Void, Never>?
    private var lastDeviceSnapshot = ""

    init() {
        noiseRemoval = defaults.object(forKey: "enabled") as? Bool ?? true
        avoidBluetoothInput = defaults.bool(forKey: "avoidBluetoothInput")
        inputUID = defaults.string(forKey: "input") ?? ""
        strength = defaults.object(forKey: "strength") as? Double ?? 1
        studioPolish = defaults.object(forKey: "studioPolish") as? Bool ?? false
        quietWords = defaults.bool(forKey: "quietWords")
        echoCancellation = defaults.object(forKey: "echoCancellation") as? Bool ?? false
        let fallback = preferredDefaultModel(in: models)
        let saved = defaults.string(forKey: "model") ?? fallback
        model = models.contains(saved) ? saved : fallback  // a model dropped from the app falls back cleanly
        try? SMAppService.mainApp.register()  // start at login
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "?"
        let defIn = devices.first { $0.id == defaultDevice(input: true) }
        let defOut = devices.first { $0.id == headphones }
        let micList = devices.filter(\.isMicrophoneSource).map { deviceSummary($0) }.joined(separator: ", ")
        AppLog.shared.info("app", "launch v=\(version) model=\(model) enabled=\(noiseRemoval) polish=\(studioPolish) aec=\(echoCancellation) useSystemInput=\(systemRouting.enabled) avoidBT=\(avoidBluetoothInput) defaultIn=\(deviceSummary(defIn)) defaultOut=\(deviceSummary(defOut)) mics=[\(micList)]")
        // Ask for the mic up front: the system prompt takes focus, which would close the menu panel mid-toggle.
        if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
            Task { _ = await AVCaptureDevice.requestAccess(for: .audio) }
        }
        watch(kAudioHardwarePropertyDefaultInputDevice) { [weak self] in Task { @MainActor in self?.devicesChanged() } }
        watch(kAudioHardwarePropertyDevices) { [weak self] in Task { @MainActor in self?.devicesChanged() } }
        watch(kAudioHardwarePropertyDefaultOutputDevice) { [weak self] in Task { @MainActor in self?.outputChanged() } }
        NotificationCenter.default.addObserver(forName: NSApplication.willTerminateNotification,
                                               object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                AppLog.shared.info("app", "willTerminate")
                self?.systemRouting.release()
                self?.preparation?.cancel()
                Matcher.shutDown()
                AppLog.shared.flush()
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.didWakeNotification,
                                                          object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.woken() }
        }
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification,
                                               object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in self?.checkLid() }
        }
        Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.checkStuck() }
        }
        prepareRecovery()
        restart()
    }

    /// A hung audio path cannot be stopped from inside, and reopening the app has cleared it every time: do that.
    private func checkStuck() {
        guard audioIsStuck(startingSince: startingSince, running: isRunning, lastHealthy: lastHealthy, now: Date()) else { return }
        let last = defaults.object(forKey: "relaunched") as? Date ?? .distantPast
        let sinceStart = startingSince.map { Int(Date().timeIntervalSince($0)) } ?? -1
        let sinceHealthy = Int(Date().timeIntervalSince(lastHealthy))
        guard Date().timeIntervalSince(last) > 60 else {  // it did not help a minute ago: say so and stop trying
            AppLog.shared.error("app", "audio stuck again within 60s of relaunch (status=\(status) running=\(isRunning) startingFor=\(sinceStart)s lastHealthy=\(sinceHealthy)s)")
            isRunning = false
            status = "Audio is stuck. Quit and reopen CleanMyMic."
            return
        }
        AppLog.shared.error("app", "audio stuck -> self-relaunching (status=\(status) running=\(isRunning) startingFor=\(sinceStart)s lastHealthy=\(sinceHealthy)s)")
        AppLog.shared.flush()
        defaults.set(Date(), forKey: "relaunched")
        let fresh = NSWorkspace.OpenConfiguration()
        fresh.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: fresh) { _, _ in
            Matcher.shutDown()
            exit(0)
        }
    }

    var needsAttention: Bool { !isRunning && !["Starting…", "Ready"].contains(status) }
    var menuBarSymbol: String {
        if !noiseRemoval { return "waveform.slash" }
        if needsAttention { return "exclamationmark.triangle" }
        return isRunning ? "waveform.circle.fill" : "waveform"
    }

    var headphoneName: String { devices.first { $0.id == headphones }?.name ?? "your headphones" }
    var testBlocker: String? {
        headphoneTestBlocker(output: devices.first { $0.id == headphones },
                             isSpeaker: headphones.map(isBuiltInSpeaker) ?? false, inCall: isRunning && !testing)
    }

    private func outputChanged() {
        devices = audioDevices()
        let nextOut = defaultDevice(input: false)
        if nextOut != headphones {
            AppLog.shared.info("routing", "defaultOut changed -> \(deviceSummary(devices.first { $0.id == nextOut }))")
        }
        headphones = nextOut
        guard testing else { return }
        if testBlocker == nil { restart() } else { testing = false }  // e.g. headphones unplugged: off, not speakers
    }

    var microphones: [AudioDevice] { devices.filter(\.isMicrophoneSource) }
    var microphoneName: String { devices.first { $0.id == source() }?.name ?? "No microphone found" }
    var saveTakesDir: String? {
        guard let s = defaults.string(forKey: "saveTakesDir"), !s.isEmpty else { return nil }
        return (s as NSString).expandingTildeInPath
    }
    private var mix: Float { (testing ? testCleaned : noiseRemoval) ? Float(strength) : 0 }

    private func source(keepCurrent: Bool = true) -> AudioDeviceID? {
        let system = devices.first { $0.id == defaultDevice(input: true) }?.uid
        return physicalSource(in: devices, preferred: inputUID, current: keepCurrent && isRunning ? cleaning : nil,
                              candidates: [system, systemRouting.previousUID, systemRouting.lastNonBluetoothUID],
                              avoidBluetooth: avoidBluetoothInput, lidClosed: lidClosed)
    }

    private func checkLid() {
        if macLidClosed() != lidClosed { devicesChanged() }
    }

    private func woken() {
        AppLog.shared.info("app", "didWakeNotification")
        devices = audioDevices()
        headphones = defaultDevice(input: false)
        systemRouting.refresh()
        restart()
    }

    /// A device came or went: the mic in use, or the one we've been waiting for.
    private func devicesChanged() {
        lidClosed = macLidClosed()
        devices = audioDevices()
        headphones = defaultDevice(input: false)
        let defIn = devices.first { $0.id == defaultDevice(input: true) }
        let defOut = devices.first { $0.id == headphones }
        let micList = devices.filter(\.isMicrophoneSource).map { deviceSummary($0) }.joined(separator: ", ")
        let snapshot = "defaultIn=\(deviceSummary(defIn)) defaultOut=\(deviceSummary(defOut)) mics=[\(micList)]"
        if snapshot != lastDeviceSnapshot {
            lastDeviceSnapshot = snapshot
            AppLog.shared.info("routing", "devicesChanged \(snapshot)")
        }
        systemRouting.refresh()
        let nextSource = source()
        let nextDest = cleanMicOutput(in: devices)?.id
        let nextObserved = devices.first(where: { $0.uid == micUID })?.id
        if nextSource != cleaning || nextDest != destination || nextObserved != observedMic {
            AppLog.shared.info("routing", "restarting pipeline: source \(cleaning.map(String.init) ?? "nil")->\(nextSource.map(String.init) ?? "nil") dest \(destination.map(String.init) ?? "nil")->\(nextDest.map(String.init) ?? "nil")")
            restart()
        }
    }

    /// The public input and hidden output are separate devices: our writer must not count as a consumer.
    private func observeMic(_ device: AudioDeviceID?) throws {
        guard observedMic != device else { return }
        var property = address(kAudioDevicePropertyDeviceIsRunningSomewhere)
        if let old = observedMic, let listener = activityListener {
            AudioObjectRemovePropertyListenerBlock(old, &property, .main, listener)
        }
        observedMic = nil
        activityListener = nil
        consumerActive = false
        guard let device else { return }
        let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            Task { @MainActor in self?.micUseChanged() }
        }
        let result = AudioObjectAddPropertyListenerBlock(device, &property, .main, listener)
        guard result == noErr else { throw AudioError.activity(result) }
        observedMic = device
        activityListener = listener
    }

    private func micUseChanged() {
        guard let device = observedMic else { return }
        do {
            let active = try otherAppIsRecording(from: device)
            guard active != consumerActive else { return }
            consumerActive = active
            if active {
                let readers = otherAppReaders(from: device).joined(separator: ", ")
                AppLog.shared.info("mic", "consumerActive=true readers=[\(readers)]")
            } else {
                AppLog.shared.info("mic", "consumerActive=false")
            }
            restart()
        } catch {
            AppLog.shared.error("mic", "micUseChanged error: \(error)")
            failed(String(describing: error), generation)
        }
    }

    func quit() {
        try? observeMic(nil)
        NSApplication.shared.terminate(nil)
    }

    func refresh() { devicesChanged() }

    private func restart(recovering: Bool = false) {
        generation += 1
        let previous = startTask
        previous?.cancel()
        let gen = generation, old = pipeline
        pipeline = nil
        isRunning = false
        status = "Starting…"
        startTask = Task {
            await previous?.value  // finish stopping any superseded engine before opening the next one
            await Self.stop(old)
            guard gen == generation else { return }
            await start(gen, recovering: recovering)
        }
    }

    private func start(_ gen: Int, recovering: Bool) async {
        do {
            lidClosed = macLidClosed()
            devices = audioDevices()
            guard let output = cleanMicOutput(in: devices), let mic = devices.first(where: { $0.uid == micUID }) else {
                try observeMic(nil)
                failed("Install the CleanMyMic virtual microphone to use it in calls.", gen)
                return
            }
            try observeMic(mic.id)
            destination = output.id
            guard let input = source() else {
                cleaning = nil
                status = lidClosed ? "Mac lid closed. Open it or choose an external mic." : "No microphone found."
                return
            }
            guard let model = Bundle.main.url(forResource: model, withExtension: "mlmodelc") else {
                failed(AudioError.noModel(modelDisplayName(self.model)).description, gen)
                return
            }
            cleaning = input
            consumerActive = try otherAppIsRecording(from: mic.id)
            if testing && (consumerActive || testBlocker != nil) { testing = false; return }  // didSet restarts
            guard consumerActive || testing else {
                status = "Ready"
                AppLog.shared.info("mic", "ready gen=\(gen) source=\(deviceSummary(devices.first { $0.id == input }))")
                Task { await Self.preload(model) }  // while idle, so the next mic open does not wait for it
                return
            }
            let granted = await AVCaptureDevice.requestAccess(for: .audio)
            guard gen == generation else { return }
            guard granted else {
                failed("Allow the mic: System Settings > Privacy & Security > Microphone", gen)
                return
            }
            consumerActive = try otherAppIsRecording(from: mic.id)
            if testing && consumerActive { testing = false; return }
            guard consumerActive || testing, let target = testing ? headphones : output.id else {
                status = "Ready"
                return
            }
            let onError: @Sendable (String) -> Void = { [weak self] message in
                Task { @MainActor in self?.recover(message, gen) }
            }
            playbackWatch = PlaybackWatch(recovering: recovering)
            let takesURL = saveTakesDir.map { URL(fileURLWithPath: $0) }
            let micDev = devices.first { $0.id == input }
            let outDev = devices.first { $0.id == target }
            let micLabel = micDev?.name ?? "mic"
            let aecOn = !testing && echoCancellation
            AppLog.shared.info("mic", "starting pipeline gen=\(gen) mode=\(testing ? "test" : "call") in=\(deviceSummary(micDev)) out=\(deviceSummary(outDev)) mix=\(mix) polish=\(studioPolish) aec=\(aecOn)")
            let p = try await Self.makePipeline(model: model, input: input, output: target, mix: mix,
                                                studioPolish: studioPolish, echoCancellation: aecOn,
                                                saveTakesDir: takesURL, micName: micLabel, modelName: self.model,
                                                onError: onError)
            guard gen == generation else { return await Self.stop(p) }  // switched again while this one loaded
            pipeline = p
            p.setMix(mix)
            p.setStudioPolish(studioPolish)
            p.setRecovery(recovery)
            AppLog.shared.info("mic", "quietWords=\(recovery != nil && mix > 0)")
            echoWarning = (aecOn && !p.echoTapActive)
                ? "Couldn’t start speaker echo capture. Check System Audio Recording in System Settings."
                : nil
            lastHealthy = Date()
            isRunning = true
            status = testing ? "Testing" : "In use"
            while !Task.isCancelled {
                try await Task.sleep(for: .seconds(3))
                checkLid()
                guard gen == generation else { return }
                if !testing, let observedMic, try !otherAppIsRecording(from: observedMic) {
                    AppLog.shared.info("mic", "consumer gone on health poll; returning to Ready")
                    restart()
                    return
                }
                if let mismatch = await Self.deviceMismatch(p) {
                    AppLog.shared.error("mic", "device drift detected: \(mismatch)")
                    recover("CleanMyMic lost its microphone or output.", gen)
                    return
                }
                lastHealthy = Date()
                if !playbackWatch.advanced(to: p.samplesDelivered) {
                    AppLog.shared.error("mic", "playback stall: delivered=\(p.samplesDelivered) frames=\(p.framesDone) msPerFrame=\(String(format: "%.2f", p.msPerFrame)) canRestart=\(playbackWatch.canRestart)")
                    recover("Audio stopped reaching the selected output.", gen)
                    return
                }
            }
        } catch {
            failed(String(describing: error), gen)
        }
    }

    /// Loading a Core ML model (the Neural Engine compiles it on first use) and starting or stopping the audio
    /// engines takes up to seconds: never on the main actor, or the menu freezes.
    @concurrent
    private nonisolated static func makePipeline(model: URL, input: AudioDeviceID, output: AudioDeviceID, mix: Float,
                                                 studioPolish: Bool, echoCancellation: Bool = false,
                                                 saveTakesDir: URL? = nil, micName: String = "mic", modelName: String = "model",
                                                 onError: @escaping @Sendable (String) -> Void) async throws -> Pipeline {
        let p = try Pipeline(model: model, input: input, output: output, mix: mix, studioPolish: studioPolish,
                             echoCancellation: echoCancellation, saveTakesDir: saveTakesDir,
                             micName: micName, modelName: modelName, onError: onError)
        try p.start()
        return p
    }

    /// Loading a Core ML model takes up to seconds: never on the main actor.
    @concurrent
    private nonisolated static func preload(_ model: URL) async { try? Enhancer.preload(model) }

    @concurrent
    private nonisolated static func deviceMismatch(_ p: Pipeline) async -> String? { p.deviceMismatch }

    private var playbackWatch = PlaybackWatch(recovering: false)

    private func recover(_ message: String, _ gen: Int) {
        guard gen == generation else { return }
        AppLog.shared.warn("mic", "recover gen=\(gen) canRestart=\(playbackWatch.canRestart) msg=\(message)")
        if playbackWatch.canRestart { restart(recovering: true) }
        else { failed(message, gen) }
    }

    /// The running pipeline gave up on a device change.
    private func failed(_ message: String, _ gen: Int) {
        guard gen == generation else { return }
        AppLog.shared.error("mic", "failed gen=\(gen) msg=\(message)")
        generation += 1
        let previous = startTask
        previous?.cancel()
        let old = pipeline
        pipeline = nil
        status = message
        isRunning = false
        cleaning = nil  // the next device change tries again
        destination = nil
        systemRouting.release()
        startTask = Task {
            await previous?.value
            await Self.stop(old)
        }
    }

    @concurrent
    private nonisolated static func stop(_ p: Pipeline?) async { p?.stop() }
}

/// Internal routing test: --check "<mic>" "<output>" switches cleanup off/on in each of two four-second runs.
func check(mic: String, output: String) -> Never {
    let devices = audioDevices()
    guard let input = devices.first(where: { $0.inputs && $0.name == mic }),
          let out = devices.first(where: { $0.outputs && $0.name == output }) else {
        print("devices:", devices.map { "\($0.name) (\($0.inputs ? "in" : "")\($0.outputs ? " out" : ""))" })
        exit(1)
    }
    let chosen = preferredDefaultModel(in: bundledModels())
    let modelName = modelDisplayName(chosen)
    guard let model = Bundle.main.url(forResource: chosen, withExtension: "mlmodelc") else {
        print(AudioError.noModel(modelName))
        exit(1)
    }
    for _ in 0..<2 {
        do {
            let p = try Pipeline(model: model, input: input.id, output: out.id, mix: 1) { print("pipeline error:", $0) }
            try p.start()
            var perSecond = [Int](), done = 0
            for mix: Float in [1, 0, 1, 0] {
                p.setMix(mix)
                Thread.sleep(forTimeInterval: 1)
                perSecond.append(p.framesDone - done)
                done = p.framesDone
            }
            precondition(perSecond.allSatisfy { $0 > 0 }, "Audio stopped while switching noise removal")
            print(modelName, p.framesDone, "frames in 4 s (on/off/on/off)", perSecond,
                  String(format: "%.2f ms per frame", p.msPerFrame))
            p.stop()
        } catch {
            print(modelName, "failed:", error)
            exit(1)
        }
    }
    exit(0)
}
