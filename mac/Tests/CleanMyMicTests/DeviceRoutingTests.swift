import CoreAudio
import Foundation
import Testing
@testable import CleanMyMic

@Test func onlyThePairedVirtualOutputCanReceiveCleanAudio() {
    let mic = AudioDevice(id: 1, uid: micUID, name: "CleanMyMic", inputs: true, outputs: false)
    let cable = AudioDevice(id: 2, uid: cableUID, name: "Hidden cable", inputs: false, outputs: true)
    let headphones = AudioDevice(id: 3, uid: "headphones", name: "Headphones", inputs: false, outputs: true)
    let impostor = AudioDevice(id: 4, uid: "other", name: "CleanMyMic", inputs: true, outputs: true)
    #expect(cleanMicOutput(in: [headphones, impostor, mic, cable]) == cable)
    #expect(cleanMicOutput(in: [headphones, impostor, mic]) == nil)
    #expect(cleanMicOutput(in: [headphones, impostor, cable]) == nil)
    #expect(cleanMicOutput(in: [mic, AudioDevice(id: 2, uid: cableUID, name: "Wrong direction",
                                               inputs: true, outputs: false)]) == nil)
}

@Test func headphoneTestNeedsHeadphonesAndNoCall() {
    let headphones = AudioDevice(id: 3, uid: "airpods", name: "AirPods", inputs: true, outputs: true)
    let cable = AudioDevice(id: 2, uid: cableUID, name: "Hidden cable", inputs: false, outputs: true)
    #expect(headphoneTestBlocker(output: headphones, isSpeaker: false, inCall: false) == nil)
    #expect(headphoneTestBlocker(output: headphones, isSpeaker: true, inCall: false) != nil)  // feedback
    #expect(headphoneTestBlocker(output: headphones, isSpeaker: false, inCall: true) != nil)  // the call keeps the mic
    #expect(headphoneTestBlocker(output: cable, isSpeaker: false, inCall: false) != nil)  // would reach the call app
    #expect(headphoneTestBlocker(output: nil, isSpeaker: false, inCall: false) != nil)
}

@Test func microphoneChoicesExcludeLoopbackAndOutputDevices() {
    let devices = [
        AudioDevice(id: 1, uid: "physical", name: "Mac microphone", inputs: true, outputs: false),
        AudioDevice(id: 2, uid: micUID, name: "CleanMyMic", inputs: true, outputs: false),
        AudioDevice(id: 3, uid: cableUID, name: "Cable", inputs: true, outputs: true),
        AudioDevice(id: 4, uid: "blackhole", name: "BlackHole 2ch", inputs: true, outputs: true),
        AudioDevice(id: 5, uid: "speakers", name: "Speakers", inputs: false, outputs: true),
        AudioDevice(id: 6, uid: "CADefaultDeviceAggregate-123-1", name: "CADefaultDeviceAggregate-123-1",
                    inputs: true, outputs: true),
        AudioDevice(id: 7, uid: "zoom", name: "ZoomAudioDevice", inputs: true, outputs: true, isVirtual: true),
    ]
    #expect(devices.filter(\.isMicrophoneSource).map(\.uid) == ["physical"])
}

@Test func automaticMicrophoneRemembersThePhysicalInputAndHonorsOverrides() {
    let builtIn = AudioDevice(id: 1, uid: "builtin", name: "Mac microphone", inputs: true, outputs: false)
    let headset = AudioDevice(id: 2, uid: "headset", name: "AirPods", inputs: true, outputs: true)
    let virtual = AudioDevice(id: 3, uid: micUID, name: "CleanMyMic", inputs: true, outputs: false)
    #expect(microphoneSource(["", "headset", micUID], in: [virtual, builtIn, headset]) == headset.id)
    #expect(microphoneSource(["builtin", "headset", micUID], in: [virtual, builtIn, headset]) == builtIn.id)
    #expect(microphoneSource(["headset", "builtin", micUID], in: [virtual, builtIn]) == builtIn.id)
    #expect(microphoneSource([micUID], in: [virtual]) == nil)
}

@Test func theAppsOwnRecordingDoesNotCountAsSomeoneUsingTheMic() {
    func alone(_ readers: [(pid: pid_t, uids: [String])]) -> Bool { onlySelfRecords(from: micUID, readers: readers, me: 7) }
    #expect(alone([(7, [micUID])]))
    #expect(!alone([(7, [micUID]), (8, [micUID])]))  // Sound settings showing the level, say
    #expect(!alone([(7, [micUID]), (8, ["CADefaultDeviceAggregate-812-0"])]))  // may wrap the mic: assume it does
    #expect(!alone([(8, [micUID])]))
    #expect(!alone([(7, ["airpods"]), (8, ["usb"])]))  // the normal case: we read the physical mic
    #expect(alone([(7, [micUID]), (8, ["usb"])]))
}

@Test func aHungAudioPathIsNoticedWhetherStartingOrRunning() {
    let now = Date()
    func stuck(_ starting: TimeInterval?, running: Bool = false, healthy: TimeInterval = 0) -> Bool {
        audioIsStuck(startingSince: starting.map { now.addingTimeInterval(-$0) }, running: running,
                     lastHealthy: now.addingTimeInterval(-healthy), now: now)
    }
    #expect(!stuck(5) && stuck(16))  // a slow first model load is fine, a start that never ends is not
    #expect(!stuck(nil, running: true, healthy: 6) && stuck(nil, running: true, healthy: 16))
    #expect(!stuck(nil, running: false, healthy: 600))  // idle and ready is not stuck
}

@Test func stalledPlaybackRetriesOnceUntilSamplesFlowAgain() {
    var watch = PlaybackWatch(recovering: false)
    let firstInterval = watch.advanced(to: 0)
    #expect(!firstInterval && watch.canRestart)
    watch = PlaybackWatch(recovering: true)
    let afterRestart = watch.advanced(to: 0)
    #expect(!afterRestart && !watch.canRestart)
    let advanced = watch.advanced(to: 480)  // queued silence counts as delivered audio
    #expect(advanced && watch.canRestart)
    let stalled = !watch.advanced(to: 480)
    #expect(stalled)
}

@MainActor struct RoutingTests {
    let mic = AudioDevice(id: 1, uid: micUID, name: "CleanMyMic", inputs: true, outputs: false)
    let cable = AudioDevice(id: 2, uid: cableUID, name: "Cable", inputs: false, outputs: true)
    let usb = AudioDevice(id: 3, uid: "usb", name: "USB mic", inputs: true, outputs: false,
                          transport: kAudioDeviceTransportTypeUSB)
    let headset = AudioDevice(id: 4, uid: "bt", name: "Headset", inputs: true, outputs: false,
                              transport: kAudioDeviceTransportTypeBluetooth)
    var devices: [AudioDevice] { [mic, cable, usb, headset] }
    let suite = "dev.vaze.CleanMyMic.tests." + UUID().uuidString

    @Test func upgradeAndBluetoothChangesNeverClaimTheMacInput() {
        let prefs = UserDefaults(suiteName: suite)!
        defer { prefs.removePersistentDomain(forName: suite) }
        prefs.set(true, forKey: "useSystemInput")
        prefs.set(true, forKey: "avoidBluetoothInput")
        prefs.set(usb.uid, forKey: "restoreInput")
        var current = headset.id
        var writes: [AudioDeviceID] = []
        let router = SystemInputRouting(defaults: prefs, devices: { devices },
                                        current: { current }, select: { writes.append($0) })
        for device in [usb, headset, mic, headset] {
            current = device.id
            router.refresh()
            #expect(router.enabled == (device == mic))
        }
        router.release()
        #expect(writes.isEmpty)
        #expect(router.lastNonBluetoothUID == usb.uid)
    }

    @Test func delayedSelectionIsOneShotAndAnOverrideWins() {
        let prefs = UserDefaults(suiteName: suite)!
        defer { prefs.removePersistentDomain(forName: suite) }
        var current = usb.id
        var writes: [AudioDeviceID] = []
        let router = SystemInputRouting(defaults: prefs, devices: { devices },
                                        current: { current }, select: { writes.append($0) })
        router.setEnabled(true)
        router.refresh()
        router.setEnabled(true)
        #expect(router.switching && writes == [mic.id])
        current = mic.id
        router.refresh()
        #expect(router.enabled && !router.switching)
        #expect(router.previousUID == usb.uid)
        current = headset.id
        router.refresh()
        router.release()
        #expect(!router.enabled && writes == [mic.id])
    }

    @Test func quitDuringPendingSelectionReversesIt() {
        let prefs = UserDefaults(suiteName: suite)!
        defer { prefs.removePersistentDomain(forName: suite) }
        var writes: [AudioDeviceID] = []
        let router = SystemInputRouting(defaults: prefs, devices: { devices },
                                        current: { usb.id }, select: { writes.append($0) })
        router.setEnabled(true)
        router.release()
        #expect(writes == [mic.id, usb.id])
    }

    @Test func onlyAnExplicitRestoreOrStoppingTheProducerLeavesTheVirtualMic() {
        let prefs = UserDefaults(suiteName: suite)!
        defer { prefs.removePersistentDomain(forName: suite) }
        var current = usb.id
        var all = devices
        var writes: [AudioDeviceID] = []
        let router = SystemInputRouting(defaults: prefs, devices: { all },
                                        current: { current }, select: { writes.append($0); current = $0 })
        router.setEnabled(true)
        router.refresh()
        #expect(writes == [mic.id])
        router.setEnabled(false)
        #expect(writes == [mic.id, usb.id])
        current = mic.id
        all.removeAll { $0 == usb }
        router.refresh()
        #expect(router.enabled && writes.count == 2)
        router.release()
        #expect(writes == [mic.id, usb.id, headset.id])
    }

    @Test func keepTheActiveMicUntilItDisappears() {
        func source(_ all: [AudioDevice], _ current: AudioDeviceID?, _ preferred: String = "") -> AudioDeviceID? {
            physicalSource(in: all, preferred: preferred, current: current, candidates: [headset.uid],
                           avoidBluetooth: true, lidClosed: false)
        }
        #expect(source(devices, nil) == usb.id)
        #expect(source(devices, nil, headset.uid) == headset.id)
        #expect(source(devices, usb.id, headset.uid) == usb.id)
        #expect(source(devices, headset.id) == headset.id)
        #expect(source([mic, cable, usb], headset.id, headset.uid) == usb.id)
        #expect(source([mic, cable, headset], usb.id) == headset.id)
        #expect(source([mic, cable], mic.id) == nil)
    }

    @Test func aClosedLidMakesTheInternalMicUnavailableEvenWhenItIsTheSystemDefault() {
        let builtIn = AudioDevice(id: 5, uid: "internal", name: "Internal", inputs: true, outputs: false,
                                  transport: kAudioDeviceTransportTypeBuiltIn)
        func source(_ all: [AudioDevice], _ current: AudioDeviceID?, closed: Bool, preferred: String = "") -> AudioDeviceID? {
            physicalSource(in: all, preferred: preferred, current: current, candidates: [builtIn.uid],
                           avoidBluetooth: true, lidClosed: closed)
        }
        let docked = devices + [builtIn]
        #expect(source(docked, nil, closed: false) == builtIn.id)
        #expect(source(docked, nil, closed: true) == usb.id)
        #expect(source(docked, builtIn.id, closed: true) == usb.id)
        #expect(source(docked, usb.id, closed: false) == usb.id)
        #expect(source(docked, builtIn.id, closed: true, preferred: builtIn.uid) == nil)
        #expect(source(docked, nil, closed: true, preferred: headset.uid) == headset.id)
        #expect(source([mic, cable, builtIn], nil, closed: true) == nil)
    }
}

@Test func onlyABluetoothMicDelaysTheOutput() {
    // The wait is for a headset changing to its call profile; on any other mic it was 300 ms of silence per open.
    #expect(outputDelay(micTransport: kAudioDeviceTransportTypeBluetooth) == 0.3)
    #expect(outputDelay(micTransport: kAudioDeviceTransportTypeBluetoothLE) == 0.3)
    #expect(outputDelay(micTransport: kAudioDeviceTransportTypeBuiltIn) == 0)
    #expect(outputDelay(micTransport: kAudioDeviceTransportTypeUSB) == 0)
    #expect(outputDelay(micTransport: nil) == 0)
}

@Test func nonBluetoothFallbackPrefersWiredOverBuiltInOverContinuity() {
    let airpods = AudioDevice(id: 1, uid: "airpods", name: "AirPods Pro", inputs: true, outputs: false,
                              transport: kAudioDeviceTransportTypeBluetooth)
    let bleHeadset = AudioDevice(id: 2, uid: "ble", name: "BLE Headset", inputs: true, outputs: false,
                                 transport: kAudioDeviceTransportTypeBluetoothLE)
    let iphone = AudioDevice(id: 3, uid: "iphone", name: "iPhone Microphone", inputs: true, outputs: false,
                             transport: kAudioDeviceTransportTypeContinuityCaptureWireless)
    let macMic = AudioDevice(id: 4, uid: "mac", name: "MacBook Pro Microphone", inputs: true, outputs: false,
                             transport: kAudioDeviceTransportTypeBuiltIn)
    let studioDisplay = AudioDevice(id: 5, uid: "xdr", name: "Studio Display XDR Microphone", inputs: true, outputs: false,
                                    transport: kAudioDeviceTransportTypeUSB)
    let virtual = AudioDevice(id: 6, uid: micUID, name: "CleanMyMic", inputs: true, outputs: false,
                              transport: kAudioDeviceTransportTypeUSB)
    let all = [virtual, airpods, bleHeadset, iphone, macMic, studioDisplay]

    #expect(nonBluetoothMicrophoneSource([], in: all) == studioDisplay.id)
    #expect(nonBluetoothMicrophoneSource(["airpods"], in: all) == studioDisplay.id)
    #expect(nonBluetoothMicrophoneSource(["mac"], in: all) == macMic.id)
    #expect(nonBluetoothMicrophoneSource([], in: [virtual, airpods, bleHeadset, iphone, macMic]) == macMic.id)
    #expect(nonBluetoothMicrophoneSource([], in: [virtual, airpods, bleHeadset, iphone]) == iphone.id)
    #expect(nonBluetoothMicrophoneSource([], in: [virtual, airpods, bleHeadset]) == nil)
}

@Test func appLogWritesAndRotatesAtSizeLimit() throws {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("cmm-log-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: dir) }
    let file = dir.appendingPathComponent("cleanmymic.log")
    let backup = URL(fileURLWithPath: file.path + ".1")

    let log = AppLog(fileURL: file, maxBytes: 180)
    log.info("routing", "first-event-padding-for-rotation-check-0123456789")
    log.warn("pipeline", "second-event-padding-for-rotation-check-0123456789")
    log.error("mic", "third-event-triggers-rotation-0123456789")
    log.flush()

    let current = try String(contentsOf: file, encoding: .utf8)
    let rotated = try String(contentsOf: backup, encoding: .utf8)
    #expect(rotated.contains("[INFO] [routing] first-event"))
    #expect(current.contains("[ERROR] [mic] third-event"))
    #expect(transportTag(kAudioDeviceTransportTypeBluetooth) == "blue")
    #expect(transportTag(kAudioDeviceTransportTypeUSB) == "usb")
    #expect(transportTag(kAudioDeviceTransportTypeBuiltIn) == "bltn")
    #expect(transportTag(nil) == "none")
}
