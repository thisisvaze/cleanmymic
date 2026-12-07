// Captures system speaker playback via macOS Core Audio Process Taps (macOS 14.2+) as a local echo-cancellation
// reference — no extra audio driver needed. Excludes CleanMyMic's own process so there is never self-feedback.
import AudioToolbox
import CoreAudio
import Foundation
import Synchronization

/// Bounded lock-protected circular reference FIFO shared between the Core Audio tap callback and worker thread.
/// Tracks the minimum buffer fill over sliding 250 ms windows so matched-clock callback bursts (512/960/1024 samples)
/// never trigger spurious sample drops or zero-pads, while genuine sustained clock drift is trimmed 1 sample at a time.
nonisolated final class ReferenceRingBuffer: @unchecked Sendable {
    static let capacity = 8192           // power of 2 (~170 ms at 48 kHz)
    private static let mask = capacity - 1
    private static let hardLagLimit = 5 * hop    // 50 ms hard ceiling on startup/stall backlog
    private static let driftWindowHops = 25      // 250 ms window to distinguish real clock drift from I/O burst cadence
    private static let driftTrimFloor = hop + 96 // trim 1 sample/hop only if minimum fill stays > 12 ms for a full window

    struct Stats: Sendable {
        var callbacks = 0
        var nonZeroCallbacks = 0
        var dropped = 0
        var underruns = 0
    }

    private struct State {
        var buffer = [Float](repeating: 0, count: capacity)
        var readIdx = 0
        var writeIdx = 0
        var count = 0
        var stats = Stats()
        var firstAudioPeak: Float = 0
        var loggedFirstAudio = false
        var minFillInWindow = Int.max
        var hopsInWindow = 0
        var sustainedExcess = false

        mutating func push(_ sample: Float) {
            if count == capacity {
                readIdx = (readIdx + 1) & mask
                count -= 1
                stats.dropped += 1
            }
            buffer[writeIdx] = sample
            writeIdx = (writeIdx + 1) & mask
            count += 1
        }

        mutating func dropOldest(_ n: Int) {
            let k = min(n, count)
            readIdx = (readIdx + k) & mask
            count -= k
            stats.dropped += k
        }

        mutating func clear() {
            readIdx = 0
            writeIdx = 0
            count = 0
            minFillInWindow = Int.max
            hopsInWindow = 0
            sustainedExcess = false
        }
    }

    private let state = Mutex(State())

    /// Called by the tap I/O callback with already-downmixed, already-resampled 48 kHz samples so lock hold is < 1 µs.
    func push(_ samples: UnsafeBufferPointer<Float>, peak: Float) {
        state.withLock { st in
            st.stats.callbacks += 1
            if peak > 1e-6 {
                st.stats.nonZeroCallbacks += 1
                if st.firstAudioPeak == 0 { st.firstAudioPeak = peak }
            }
            for i in 0..<samples.count {
                st.push(samples[i])
            }
        }
    }

    func clear() {
        state.withLock { $0.clear() }
    }

    func snapshotStats() -> Stats {
        state.withLock { $0.stats }
    }

    /// Worker thread: pops `count` 48 kHz samples into `out`, zero-padding on underrun.
    /// Returns first non-zero playback peak once (for off-I/O-thread diagnostic logging), or 0 otherwise.
    @discardableResult
    func pop(into out: inout [Float], count: Int) -> Float {
        if out.count != count { out = [Float](repeating: 0, count: count) }
        return state.withLock { st in
            var firstPeakToLog: Float = 0
            if st.firstAudioPeak > 0 && !st.loggedFirstAudio {
                st.loggedFirstAudio = true
                firstPeakToLog = st.firstAudioPeak
            }

            // Hard trim only if backlog genuinely exceeds 50 ms (e.g. worker stalled or startup burst)
            if st.count > Self.hardLagLimit + count {
                st.dropOldest(st.count - (count + hop))
                st.minFillInWindow = Int.max
                st.hopsInWindow = 0
                st.sustainedExcess = false
            }

            // Track post-pop residual fill over 250 ms windows so 512/960/1024-sample callback cadence never trims
            let residualAfterPop = max(0, st.count - count)
            st.minFillInWindow = min(st.minFillInWindow, residualAfterPop)
            st.hopsInWindow += 1
            if st.hopsInWindow >= Self.driftWindowHops {
                st.sustainedExcess = st.minFillInWindow > Self.driftTrimFloor
                st.minFillInWindow = Int.max
                st.hopsInWindow = 0
            }
            if st.sustainedExcess && st.count > count + hop / 2 {
                st.dropOldest(1)
            }

            let n = min(count, st.count)
            for i in 0..<n {
                out[i] = st.buffer[st.readIdx]
                st.readIdx = (st.readIdx + 1) & Self.mask
            }
            st.count -= n
            if n < count {
                if st.stats.nonZeroCallbacks > 0 { st.stats.underruns += 1 }
                for i in n..<count { out[i] = 0 }
            }
            return firstPeakToLog
        }
    }
}

/// Live system-audio playback tap delivering 48 kHz mono reference frames to `EchoCanceler`.
/// Real-time I/O callback uses preallocated scratch buffers (zero heap allocations) and holds the lock only for memcpy.
nonisolated final class SystemAudioTap: @unchecked Sendable {
    private static let targetRate = 48_000.0

    private let ring = ReferenceRingBuffer()
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggregateID = AudioObjectID(kAudioObjectUnknown)
    private var ioProcID: AudioDeviceIOProcID?
    private var sourceRate = 48_000.0
    private var sourceChannels = 1

    // I/O-thread-only resampling state and preallocated scratch buffers (never shared across threads)
    private var monoScratch = [Float](repeating: 0, count: 4096)
    private var resampledScratch = [Float](repeating: 0, count: 8192)
    private var resamplePhase = 0.0
    private var prevSample: Float = 0

    // Worker-thread-only output scratch
    private var popScratch = [Float](repeating: 0, count: hop)

    /// Starts a private global playback tap excluding CleanMyMic's own process.
    /// Returns nil (with a diagnostic log) if Core Audio rejects tap creation, so the mic path still runs cleanly.
    static func start() -> SystemAudioTap? {
        let tap = SystemAudioTap()
        do {
            try tap.open()
            return tap
        } catch {
            AppLog.shared.warn("aec", "SystemAudioTap failed to start: \(error)")
            tap.stop()
            return nil
        }
    }

    private func open() throws {
        var excluded: [AudioObjectID] = []
        if let selfProcess = processObjectID(for: getpid()) {
            excluded.append(selfProcess)
        }
        let desc = CATapDescription(monoGlobalTapButExcludeProcesses: excluded)
        desc.name = "CleanMyMic Echo Reference"
        desc.isPrivate = true
        desc.muteBehavior = .unmuted

        var createdTap = AudioObjectID(kAudioObjectUnknown)
        let tapStatus = AudioHardwareCreateProcessTap(desc, &createdTap)
        guard tapStatus == noErr, createdTap != kAudioObjectUnknown else {
            throw NSError(domain: "CleanMyMic.AEC", code: Int(tapStatus),
                          userInfo: [NSLocalizedDescriptionKey: "AudioHardwareCreateProcessTap status=\(tapStatus)"])
        }
        tapID = createdTap

        let tapUID = tapStringProperty(tapID, selector: kAudioTapPropertyUID) ?? desc.uuid.uuidString
        var asbd = AudioStreamBasicDescription()
        var fmtSize = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        var fmtAddr = address(kAudioTapPropertyFormat)
        if AudioObjectGetPropertyData(tapID, &fmtAddr, 0, nil, &fmtSize, &asbd) == noErr, asbd.mSampleRate > 0 {
            sourceRate = asbd.mSampleRate
            sourceChannels = max(1, Int(asbd.mChannelsPerFrame))
        }

        let aggUID = "dev.vaze.CleanMyMic.echo-tap.\(UUID().uuidString)"
        let aggDesc: [String: Any] = [
            kAudioAggregateDeviceNameKey: "CleanMyMic Echo Tap",
            kAudioAggregateDeviceUIDKey: aggUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            // Must be false: Core Audio documents that tapautostart=true blocks AudioDeviceStart until a tapped app plays audio.
            kAudioAggregateDeviceTapAutoStartKey: false,
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: true,
                ]
            ],
        ]

        var createdAgg = AudioObjectID(kAudioObjectUnknown)
        let aggStatus = AudioHardwareCreateAggregateDevice(aggDesc as CFDictionary, &createdAgg)
        guard aggStatus == noErr, createdAgg != kAudioObjectUnknown else {
            throw NSError(domain: "CleanMyMic.AEC", code: Int(aggStatus),
                          userInfo: [NSLocalizedDescriptionKey: "AudioHardwareCreateAggregateDevice status=\(aggStatus)"])
        }
        aggregateID = createdAgg

        var nomRate: Float64 = 0
        var rateSize = UInt32(MemoryLayout<Float64>.size)
        var rateAddr = address(kAudioDevicePropertyNominalSampleRate)
        if AudioObjectGetPropertyData(aggregateID, &rateAddr, 0, nil, &rateSize, &nomRate) == noErr, nomRate > 0 {
            sourceRate = nomRate
        }

        var procID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcIDWithBlock(&procID, aggregateID, nil) { [weak self] _, inInputData, _, _, _ in
            self?.receive(inInputData)
        }
        guard ioStatus == noErr, let procID else {
            throw NSError(domain: "CleanMyMic.AEC", code: Int(ioStatus),
                          userInfo: [NSLocalizedDescriptionKey: "AudioDeviceCreateIOProcIDWithBlock status=\(ioStatus)"])
        }
        ioProcID = procID

        let startStatus = AudioDeviceStart(aggregateID, procID)
        guard startStatus == noErr else {
            throw NSError(domain: "CleanMyMic.AEC", code: Int(startStatus),
                          userInfo: [NSLocalizedDescriptionKey: "AudioDeviceStart status=\(startStatus)"])
        }

        AppLog.shared.info("aec", "SystemAudioTap started tap=\(tapID) agg=\(aggregateID) rate=\(Int(sourceRate))Hz ch=\(sourceChannels) excluded=\(excluded.count)")
    }

    /// Drops buffered startup samples so speaker reference starts time-aligned with the mic.
    func clear() {
        ring.clear()
    }

    /// Real-time Core Audio tap callback: mix and resample outside the lock, then copy into the ring buffer.
    private func receive(_ listPtr: UnsafePointer<AudioBufferList>) {
        let buffers = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: listPtr))
        guard let first = buffers.first, let raw = first.mData, first.mDataByteSize > 0 else { return }

        let totalFloats = Int(first.mDataByteSize) / MemoryLayout<Float>.size
        guard totalFloats > 0 else { return }
        let ch = max(1, Int(first.mNumberChannels))
        let ptr = raw.assumingMemoryBound(to: Float.self)

        let frameCount: Int
        if buffers.count > 1 && ch == 1 {
            frameCount = min(totalFloats, monoScratch.count)
            let inv = 1.0 / Float(buffers.count)
            for i in 0..<frameCount { monoScratch[i] = 0 }
            for b in buffers {
                guard let bd = b.mData else { continue }
                let bp = bd.assumingMemoryBound(to: Float.self)
                let n = min(frameCount, Int(b.mDataByteSize) / MemoryLayout<Float>.size)
                for i in 0..<n { monoScratch[i] += bp[i] * inv }
            }
        } else if ch > 1 {
            frameCount = min(totalFloats / ch, monoScratch.count)
            let inv = 1.0 / Float(ch)
            for i in 0..<frameCount {
                var s: Float = 0
                for c in 0..<ch { s += ptr[i * ch + c] }
                monoScratch[i] = s * inv
            }
        } else {
            frameCount = min(totalFloats, monoScratch.count)
            for i in 0..<frameCount { monoScratch[i] = ptr[i] }
        }
        guard frameCount > 0 else { return }

        var peak: Float = 0
        for i in 0..<frameCount {
            let a = abs(monoScratch[i])
            if a.isFinite && a > peak { peak = a }
        }

        if abs(sourceRate - Self.targetRate) < 1.0 {
            monoScratch.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                ring.push(UnsafeBufferPointer(start: base, count: frameCount), peak: peak)
            }
        } else {
            let ratio = sourceRate / Self.targetRate
            var phase = resamplePhase
            let prev = prevSample
            var outCount = 0
            let maxOut = resampledScratch.count
            while phase < Double(frameCount) && outCount < maxOut {
                let idx = Int(floor(phase))
                let frac = Float(phase - Double(idx))
                let s0 = idx <= 0 ? prev : monoScratch[idx - 1]
                let s1 = monoScratch[min(max(idx, 0), frameCount - 1)]
                resampledScratch[outCount] = s0 + frac * (s1 - s0)
                outCount += 1
                phase += ratio
            }
            resamplePhase = phase - Double(frameCount)
            prevSample = monoScratch[frameCount - 1]
            resampledScratch.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                ring.push(UnsafeBufferPointer(start: base, count: outCount), peak: peak)
            }
        }
    }

    /// Worker thread: pops `count` 48 kHz mono speaker-reference samples (zero-padded on underrun).
    func pop(count: Int) -> [Float] {
        let firstPeak = ring.pop(into: &popScratch, count: count)
        if firstPeak > 0 {
            AppLog.shared.info("aec", "SystemAudioTap receiving playback audio (peak=\(String(format: "%.4f", firstPeak)))")
        }
        return popScratch
    }

    func stop() {
        let stats = ring.snapshotStats()
        if aggregateID != kAudioObjectUnknown {
            if let procID = ioProcID {
                AudioDeviceStop(aggregateID, procID)
                AudioDeviceDestroyIOProcID(aggregateID, procID)
                ioProcID = nil
            }
            AudioHardwareDestroyAggregateDevice(aggregateID)
            aggregateID = AudioObjectID(kAudioObjectUnknown)
        }
        if tapID != kAudioObjectUnknown {
            AudioHardwareDestroyProcessTap(tapID)
            tapID = AudioObjectID(kAudioObjectUnknown)
        }
        if stats.callbacks > 0 {
            AppLog.shared.info("aec", "SystemAudioTap stopped callbacks=\(stats.callbacks) nonZero=\(stats.nonZeroCallbacks) dropped=\(stats.dropped) underruns=\(stats.underruns)")
        }
    }

    deinit { stop() }

    private func processObjectID(for pid: pid_t) -> AudioObjectID? {
        var pid = pid
        var objID = AudioObjectID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        var addr = address(kAudioHardwarePropertyTranslatePIDToProcessObject)
        let status = withUnsafePointer(to: &pid) {
            AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr,
                                       UInt32(MemoryLayout<pid_t>.size), $0, &size, &objID)
        }
        return status == noErr && objID != kAudioObjectUnknown ? objID : nil
    }

    private func tapStringProperty(_ id: AudioObjectID, selector: AudioObjectPropertySelector) -> String? {
        var addr = address(selector)
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(id, &addr, 0, nil, &size, &value) == noErr else { return nil }
        return value?.takeRetainedValue() as String?
    }
}
