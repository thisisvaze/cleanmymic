// The live path: mic -> 48 kHz mono frames -> engine (Enhancer) -> the chosen output device. One AVAudioEngine per
// device (they run on their own clocks). A sink node gets the mic's own small I/O buffers (an input tap would hand
// over ~100 ms at a time), a worker thread runs the model off the I/O threads, a source node plays what is ready.
//
// Devices change format under a running engine: AirPods switch to their call profile (mono, 16/24 kHz) the moment
// their mic opens, which stops an engine already playing to them. Each engine is re-wired on its own when that
// happens, so the mic is never closed and reopened (which would flip the AirPods back and forth).
import AVFoundation
import ObjCTry

nonisolated struct PlaybackWatch {
    private var lastSamples = 0
    private(set) var canRestart: Bool

    init(recovering: Bool) { canRestart = !recovering }

    mutating func advanced(to samples: Int) -> Bool {
        guard samples != lastSamples else { return false }
        lastSamples = samples
        canRestart = true
        return true
    }
}

/// Optional local raw+clean paired WAV recorder (worker thread only; off I/O threads; disabled unless `dir` is set).
/// Writes sample-aligned 48 kHz mono float32 WAVs (`*_raw.wav` and `*_clean.wav`) plus a JSON metadata sidecar.
nonisolated final class TakeRecorder {
    private let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
    private var rawFile: AVAudioFile?
    private var cleanFile: AVAudioFile?
    private var rawDelay: [[Float]]
    private let rawURL: URL
    private let cleanURL: URL
    private let metaURL: URL
    private var framesWritten = 0

    init?(dir: URL, micName: String, modelName: String, mix: Float, studioPolish: Bool, look: Int) {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let df = DateFormatter()
            df.dateFormat = "yyyyMMdd-HHmmss"
            let ts = df.string(from: Date())
            let slug: (String) -> String = { s in
                let kept = s.lowercased().map { ($0.isLetter || $0.isNumber) ? $0 : "-" }
                return String(kept).replacingOccurrences(of: "--+", with: "-", options: .regularExpression)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "-"))
            }
            let stem = "\(ts)_\(slug(micName))_\(slug(modelName))"
            rawURL = dir.appendingPathComponent("\(stem)_raw.wav")
            cleanURL = dir.appendingPathComponent("\(stem)_clean.wav")
            metaURL = dir.appendingPathComponent("\(stem).json")
            rawFile = try AVAudioFile(forWriting: rawURL, settings: format.settings,
                                      commonFormat: .pcmFormatFloat32, interleaved: false)
            cleanFile = try AVAudioFile(forWriting: cleanURL, settings: format.settings,
                                        commonFormat: .pcmFormatFloat32, interleaved: false)
            rawDelay = [[Float]](repeating: [Float](repeating: 0, count: hop), count: max(0, look) + 1)
            let meta: [String: Any] = [
                "startedAt": ISO8601DateFormatter().string(from: Date()),
                "mic": micName,
                "model": modelName,
                "mix": mix,
                "studioPolish": studioPolish,
                "sampleRate": 48000,
                "lookHops": look,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
                try? data.write(to: metaURL)
            }
        } catch {
            return nil
        }
    }

    func append(raw: [Float], clean: [Float]) {
        guard let rawFile, let cleanFile, raw.count == clean.count, !raw.isEmpty else { return }
        rawDelay.append(raw)
        let alignedRaw = rawDelay.removeFirst()
        write(alignedRaw, to: rawFile)
        write(clean, to: cleanFile)
        framesWritten += 1
    }

    private func write(_ samples: [Float], to file: AVAudioFile) {
        guard let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress, let dst = buf.floatChannelData?[0] else { return }
            dst.update(from: base, count: samples.count)
        }
        try? file.write(from: buf)
    }

    func close() {
        rawFile = nil
        cleanFile = nil
        if framesWritten < 20 {  // drop accidental <0.2 s empty opens
            let fm = FileManager.default
            try? fm.removeItem(at: rawURL)
            try? fm.removeItem(at: cleanURL)
            try? fm.removeItem(at: metaURL)
        }
    }
}

nonisolated final class Pipeline: @unchecked Sendable {  // shared with audio threads: mutable state is behind `lock`
    private let mic = AVAudioEngine(), out = AVAudioEngine()
    private let input: AudioDeviceID, output: AudioDeviceID  // where each engine belongs; set again on every rewire
    private let mono = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
    private var sink: AVAudioSinkNode!, source: AVAudioSourceNode!
    private var format: AVAudioFormat?, converter: AVAudioConverter?  // the mic's; set only while `mic` is stopped
    private var convertedBuffer: AVAudioPCMBuffer?  // preallocated for `converter` so I/O thread never allocates
    private let enhancer: Enhancer  // the worker thread's alone once running
    private let echoCancellationEnabled: Bool
    private let echoCanceler: EchoCanceler?  // worker thread only; nil unless opt-in speaker AEC is enabled
    private var echoWasBypassed = false
    private var systemTap: SystemAudioTap?  // protected by `lock`; started/stopped on `rewiring`
    private var drift = DriftResampler(targetFill: (3 * hop) / 2)  // worker thread only; absorbs mic/cable clock drift
    private let recorder: TakeRecorder?  // worker thread only; nil unless opt-in local take recording is enabled
    private let lock = NSLock()
    private var inFifo: [Float] = [], outFifo: [Float] = [], mix: Float, studioPolish: Bool, running = true, busy = 0.0, frames = 0
    private var recovery: RecoveryResources?
    private var discontinuity = false
    private var delivered = 0
    var samplesDelivered: Int { lock.withLock { delivered } }
    private let wake = DispatchSemaphore(value: 0)
    private let rewiring = DispatchQueue(label: "CleanMyMic.rewire")  // device changes, off AVAudioEngine's threads
    private var observers: [NSObjectProtocol] = []
    private let onError: @Sendable (String) -> Void
    // ponytail: the two devices' clocks drift; this drops/pads samples at the bound. Resample adaptively if it clicks.
    private static let maxQueued = 3 * hop    // output at most ~30 ms ahead of the speaker
    private static let maxInQueued = 6 * hop  // cap input queue (~60 ms) so momentary stalls never grow latency unboundedly

    var echoTapActive: Bool { lock.withLock { systemTap != nil } }

    /// onError: a device change the pipeline could not recover from (on some background thread).
    init(model: URL, input: AudioDeviceID, output: AudioDeviceID, mix: Float, studioPolish: Bool = false,
         echoCancellation: Bool = false, saveTakesDir: URL? = nil, micName: String = "mic", modelName: String = "model",
         onError: @escaping @Sendable (String) -> Void) throws {
        let enhancer = try Enhancer(model)
        enhancer.mix = mix
        enhancer.preamp.enabled = true
        enhancer.polish = StudioPolish(enabled: studioPolish, limitPeaks: true)
        self.echoCancellationEnabled = echoCancellation
        self.echoCanceler = echoCancellation ? EchoCanceler() : nil
        self.recorder = saveTakesDir.flatMap {
            TakeRecorder(dir: $0, micName: micName, modelName: modelName, mix: mix,
                         studioPolish: studioPolish, look: enhancer.look)
        }
        (self.enhancer, self.mix, self.studioPolish, self.onError) = (enhancer, mix, studioPolish, onError)
        (self.input, self.output) = (input, output)
        inFifo.reserveCapacity(Self.maxInQueued + 4096)
        outFifo.reserveCapacity(Self.maxQueued + 4096)
        sink = AVAudioSinkNode { [unowned self] _, count, list in
            receive(list, count)
            return noErr
        }
        source = AVAudioSourceNode(format: mono) { [unowned self] _, _, count, list in
            render(list, Int(count))
            return noErr
        }
        mic.attach(sink)
        out.attach(source)
        try setDevice(mic.inputNode.audioUnit!, input)
        try setDevice(out.outputNode.audioUnit!, output)
    }

    private func installConfigObservers() {
        guard observers.isEmpty else { return }
        for isMic in [true, false] {
            observers.append(NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: isMic ? mic : out, queue: nil) { [weak self] _ in
                AppLog.shared.info("pipeline", "AVAudioEngineConfigurationChange \(isMic ? "mic" : "out") input=\(self?.input ?? 0) output=\(self?.output ?? 0)")
                // let the device settle first; the pipeline may be gone by then
                self?.rewiring.asyncAfter(deadline: .now() + 0.3) { [weak self] in self?.recover(isMic) }
            })
        }
    }

    func start() throws {
        let t0 = Date()
        do {
            try Task.checkCancellation()  // the caller may have closed its mic while Core ML loaded
            let worker = Thread { self.work() }  // holds the pipeline until it sees `running` go false
            worker.qualityOfService = .userInteractive
            worker.start()
            try rewiring.sync {  // wiring, stopping and recovering run one at a time on this queue
                try retrying(label: "wire-mic") {
                    try Task.checkCancellation()
                    try wire(mic: true)
                }
                let tMic = Int(Date().timeIntervalSince(t0) * 1000)
                // a Bluetooth headset switches to its call profile once its mic opens: wire the output after that
                // ponytail: a fixed wait; a later switch is still caught by the configuration-change handler
                let delay = outputDelay(afterOpening: input)
                if delay > 0 {
                    try Task.checkCancellation()
                    Thread.sleep(forTimeInterval: delay)
                }
                try Task.checkCancellation()
                try retrying(label: "wire-out") {
                    try Task.checkCancellation()
                    try wire(mic: false)
                }
                if echoCancellationEnabled {
                    try Task.checkCancellation()
                    if lock.withLock({ running }) {
                        let tap = SystemAudioTap.start()
                        tap?.clear()
                        let keep = lock.withLock { () -> Bool in
                            guard running else { return false }
                            systemTap = tap
                            return true
                        }
                        if !keep { tap?.stop() }
                    }
                }
                // Attach observers only after initial wiring so our own startup setDevice/connect never triggers recovery.
                installConfigObservers()
                let totalMs = Int(Date().timeIntervalSince(t0) * 1000)
                let fmt = format.map { "\(Int($0.sampleRate))Hz/\($0.channelCount)ch/fmt\($0.commonFormat.rawValue)" } ?? "unknown"
                let tapActive = lock.withLock { systemTap != nil }
                AppLog.shared.info("pipeline", "started input=\(input) output=\(output) format=\(fmt) converter=\(converter != nil) aec=\(tapActive) micMs=\(tMic) btDelayMs=\(Int(delay * 1000)) totalMs=\(totalMs)")
            }
        } catch {
            let ms = Int(Date().timeIntervalSince(t0) * 1000)
            if error is CancellationError {
                AppLog.shared.info("pipeline", "start cancelled input=\(input) output=\(output) after \(ms)ms")
            } else {
                AppLog.shared.error("pipeline", "start failed input=\(input) output=\(output) after \(ms)ms: \(error)")
            }
            stop()
            throw error
        }
    }

    func stop() {
        let t0 = Date()
        lock.withLock { running = false }
        rewiring.sync {  // after any startup or recovery in flight, which could otherwise restart an engine or tap stopped here
            for o in observers { NotificationCenter.default.removeObserver(o) }
            let tapToStop: SystemAudioTap? = lock.withLock {
                let t = systemTap
                systemTap = nil
                return t
            }
            tapToStop?.stop()
            mic.stop()
            out.stop()
        }
        wake.signal()
        let ms = Int(Date().timeIntervalSince(t0) * 1000)
        let msg = "stopped input=\(input) output=\(output) frames=\(framesDone) delivered=\(samplesDelivered) msPerFrame=\(String(format: "%.2f", msPerFrame)) stopMs=\(ms)"
        if ms >= 250 { AppLog.shared.warn("pipeline", msg) } else { AppLog.shared.info("pipeline", msg) }
    }

    func setMix(_ m: Float) { lock.withLock { mix = m } }
    func setStudioPolish(_ enabled: Bool) { lock.withLock { studioPolish = enabled } }
    func setRecovery(_ resources: RecoveryResources?) {
        lock.withLock {
            if recovery !== resources { discontinuity = true }
            recovery = resources
        }
    }

    /// False once an engine has drifted to another device. Seen live: both fell back to the system defaults, so the
    /// app cleaned its own virtual mic and played into the headphones. Waits its turn behind any rewiring.
    var onIntendedDevices: Bool { deviceMismatch == nil }

    /// Describes any drift between intended and actual Core Audio devices, or nil when both match.
    var deviceMismatch: String? {
        rewiring.sync {
            let actualIn = mic.inputNode.audioUnit.flatMap(currentDevice)
            let actualOut = out.outputNode.audioUnit.flatMap(currentDevice)
            guard actualIn != input || actualOut != output else { return nil }
            return "expected in=\(input) out=\(output), actual in=\(actualIn.map(String.init) ?? "nil") out=\(actualOut.map(String.init) ?? "nil")"
        }
    }

    /// Average model time per 10 ms frame, in ms.
    var msPerFrame: Double { lock.withLock { frames > 0 ? busy / Double(frames) * 1000 : 0 } }
    var framesDone: Int { lock.withLock { frames } }

    /// (Re)connects one engine for its device's current format and starts it.
    private func wire(mic isMic: Bool) throws {
        let engine = isMic ? mic : out
        engine.stop()
        // An engine that lost its device carries on with the system default unless told again. A device that is
        // gone fails here, and the controller starts over with whatever is connected now.
        guard let unit = isMic ? mic.inputNode.audioUnit : out.outputNode.audioUnit else { throw AudioError.noInput }
        try setDevice(unit, isMic ? input : output)
        if isMic {
            lock.withLock {
                discontinuity = true
                inFifo.removeAll(keepingCapacity: true)
            }
            let f = mic.inputNode.inputFormat(forBus: 0)  // the device's format now; outputFormat can be stale after a change
            guard f.sampleRate > 0, f.channelCount > 0 else { throw AudioError.noInput }
            format = f
            converter = (f.sampleRate == 48000 && f.commonFormat == .pcmFormatFloat32) ? nil : AVAudioConverter(from: f, to: mono)
            converter?.downmix = true
            if converter != nil {
                // Preallocate up to 4096 input frames converted to 48 kHz so the real-time I/O callback never allocates.
                let cap = max(AVAudioFrameCount(4096), AVAudioFrameCount(ceil(4096.0 * 48000.0 / max(f.sampleRate, 8000.0))) + 256)
                convertedBuffer = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: cap)
            } else {
                convertedBuffer = nil
            }
            try objc { mic.connect(mic.inputNode, to: sink, format: f) }
        } else {
            try objc { out.connect(source, to: out.mainMixerNode, format: mono) }
        }
        var started: Error?
        try objc {
            do { try engine.start() } catch { started = error }
        }
        if let started { throw started }
    }

    /// A device changed format under a running engine (which stopped itself): re-wire it. On `rewiring`.
    private func recover(_ isMic: Bool) {
        guard lock.withLock({ running }) else { return }
        let kind = isMic ? "mic" : "out"
        // Ignore stale notifications triggered by our own startup/rewire when the engine is already healthy.
        if isMic {
            let currentFmt = mic.inputNode.inputFormat(forBus: 0)
            if mic.isRunning, mic.inputNode.audioUnit.flatMap(currentDevice) == input,
               let format, currentFmt.sampleRate == format.sampleRate,
               currentFmt.channelCount == format.channelCount,
               currentFmt.commonFormat == format.commonFormat {
                AppLog.shared.info("pipeline", "ignoring stale config change for \(kind) (already running on \(input))")
                return
            }
        } else {
            if out.isRunning, out.outputNode.audioUnit.flatMap(currentDevice) == output {
                AppLog.shared.info("pipeline", "ignoring stale config change for \(kind) (already running on \(output))")
                return
            }
        }
        do {
            try retrying(6, label: "recover-\(kind)") { try wire(mic: isMic) }
            let fmt = isMic ? (format.map { "\(Int($0.sampleRate))Hz/\($0.channelCount)ch" } ?? "?") : "48000Hz/1ch"
            AppLog.shared.info("pipeline", "recovered \(kind) input=\(input) output=\(output) format=\(fmt)")
        } catch {
            if lock.withLock({ running }) {
                AppLog.shared.error("pipeline", "recover \(kind) failed input=\(input) output=\(output): \(error)")
                onError("Lost the \(isMic ? "mic" : "output") when it changed format (\(error.localizedDescription)).")
            }
        }
    }

    /// A device mid-change can refuse a format for a moment: retries body while the pipeline is running.
    private func retrying(_ attempts: Int = 4, label: String = "wire", _ body: () throws -> Void) throws {
        for attempt in 1...attempts {
            do {
                return try body()
            } catch where !(error is CancellationError) && attempt < attempts && lock.withLock({ running }) && !Task.isCancelled {
                AppLog.shared.warn("pipeline", "\(label) attempt \(attempt)/\(attempts) failed: \(error)")
                Thread.sleep(forTimeInterval: 0.3)
            }
        }
    }

    /// Mic I/O thread: its buffer as 48 kHz mono, queued for the worker.
    private func receive(_ list: UnsafePointer<AudioBufferList>, _ count: AVAudioFrameCount) {
        guard let format else { return }
        if let converter, let input = AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: list, deallocator: nil) {
            let needed = AVAudioFrameCount(Double(count) * 48000.0 / format.sampleRate) + 64
            let converted: AVAudioPCMBuffer
            if let reusable = convertedBuffer, reusable.frameCapacity >= needed {
                reusable.frameLength = 0
                converted = reusable
            } else if let fallback = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: needed) {
                converted = fallback
            } else {
                return
            }
            // Conversion calls this block synchronously; older SDKs incorrectly mark it @Sendable.
            nonisolated(unsafe) var fed = false
            converter.convert(to: converted, error: nil) { _, status in
                status.pointee = fed ? .noDataNow : .haveData
                defer { fed = true }
                return fed ? nil : input
            }
            if let ch0 = converted.floatChannelData?[0], converted.frameLength > 0 {
                let buf = UnsafeBufferPointer(start: ch0, count: Int(converted.frameLength))
                lock.withLock {
                    inFifo.append(contentsOf: buf)
                    limitInputQueue()
                }
            }
        } else {
            let b = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: list))[0]
            let p = b.mData!.assumingMemoryBound(to: Float.self), n = Int(b.mNumberChannels)  // n > 1: interleaved
            if n == 1 {
                let buf = UnsafeBufferPointer(start: p, count: Int(count))
                lock.withLock {
                    inFifo.append(contentsOf: buf)
                    limitInputQueue()
                }
            } else {
                lock.withLock {
                    for i in 0..<Int(count) { inFifo.append(p[i * n]) }  // the first channel
                    limitInputQueue()
                }
            }
        }
        wake.signal()
    }

    private func limitInputQueue() {  // under lock
        guard inFifo.count > Self.maxInQueued else { return }
        inFifo.removeFirst(inFifo.count - Self.maxInQueued)
        discontinuity = true
    }

    /// Output I/O thread: what is ready, silence if nothing is.
    private func render(_ list: UnsafeMutablePointer<AudioBufferList>, _ count: Int) {
        let out = UnsafeMutableAudioBufferListPointer(list)[0].mData!.assumingMemoryBound(to: Float.self)
        lock.withLock {
            let n = min(count, outFifo.count)
            for i in 0..<count { out[i] = i < n ? outFifo[i] : 0 }
            delivered += n  // silent audio counts, starvation padding does not
            outFifo.removeFirst(n)
        }
    }

    private func work() {
        defer {
            recorder?.close()
            if let aec = echoCanceler, aec.promotions > 0 || aec.peakERLEdB > 0 {
                AppLog.shared.info("aec", "session summary peakERLE=\(String(format: "%.1f", aec.peakERLEdB))dB lastERLE=\(String(format: "%.1f", aec.lastERLEdB))dB promotions=\(aec.promotions)")
            }
        }
        while true {
            wake.wait()
            while let (rawFrame, mix, polishOn, tap, resources, gap) = nextFrame() {
                enhancer.mix = mix
                enhancer.polish.enabled = polishOn
                enhancer.setRecovery(resources, discontinuity: gap)
                var frame = rawFrame
                if let aec = echoCanceler, let tap {
                    let ref = tap.pop(count: hop)
                    if mix > 0 {
                        if echoWasBypassed {
                            aec.reset()
                            echoWasBypassed = false
                        }
                        frame = aec.process(mic: frame, ref: ref)
                    } else {
                        echoWasBypassed = true
                    }
                }
                let t = Date()
                let y = (try? enhancer.process(frame)) ?? frame
                let dt = Date().timeIntervalSince(t)
                recorder?.append(raw: rawFrame, clean: y)
                let fill = lock.withLock { outFifo.count }
                let resampled = drift.process(y, currentFill: fill)
                lock.withLock {
                    busy += dt
                    frames += 1
                    outFifo += resampled
                    if outFifo.count > Self.maxQueued { outFifo.removeFirst(outFifo.count - Self.maxQueued) }
                }
            }
            if lock.withLock({ !running }) { return }
        }
    }

    private func nextFrame() -> ([Float], Float, Bool, SystemAudioTap?, RecoveryResources?, Bool)? {
        lock.withLock {
            guard running, inFifo.count >= hop else { return nil }
            defer { inFifo.removeFirst(hop); discontinuity = false }
            return (Array(inFifo.prefix(hop)), mix, studioPolish, systemTap, recovery, discontinuity)
        }
    }
}

/// Runs body, turning an Objective-C exception from it into a thrown error.
private nonisolated func objc(_ body: () -> Void) throws {
    if let error = objcTry(body) { throw error }
}
