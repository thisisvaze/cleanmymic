import Foundation
import Testing
@testable import CleanMyMic

/// Deterministic LCG pseudo-random generator so DSP tests are 100% reproducible across machines.
private struct SeededNoise {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func nextUniform() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        let u = Float((state >> 33) & 0x7FFF_FFFF) / Float(0x7FFF_FFFF)
        return u * 2.0 - 1.0
    }
    /// Speech-like colored noise (simple 2-pole low-pass + voice-band tilt) so tests reflect real speaker audio.
    mutating func nextSpeechLike(count: Int, amp: Float = 0.25) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        var y1: Float = 0
        var y2: Float = 0
        for i in 0..<count {
            let x = nextUniform()
            y1 = 0.72 * y1 + 0.28 * x
            y2 = 0.55 * y2 + 0.45 * y1
            // Modulate slowly like syllables (~3.5 Hz)
            let env = 0.55 + 0.45 * sin(2 * Float.pi * 3.5 * Float(i) / 48_000.0)
            out[i] = y2 * amp * env * 2.5
        }
        return out
    }
}

/// Convolves `x` with sparse multi-tap room impulse response `(delaySamples, gain)`.
private func applyRoom(_ x: [Float], taps: [(delay: Int, gain: Float)]) -> [Float] {
    var y = [Float](repeating: 0, count: x.count)
    for (delay, gain) in taps {
        guard delay < x.count else { continue }
        for i in delay..<x.count {
            y[i] += gain * x[i - delay]
        }
    }
    return y
}

private func rmsPower(_ x: ArraySlice<Float>) -> Double {
    guard !x.isEmpty else { return 0 }
    return x.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(x.count)
}

@Test func echoCancelerPreservesMicBitIdenticallyWhenSpeakerSilent() {
    let aec = EchoCanceler()
    let zeroRef = [Float](repeating: 0, count: hop)
    for h in 0..<50 {
        let mic = (0..<hop).map { i in
            Float(0.2 * sin(2 * Double.pi * 440 * Double(h * hop + i) / 48_000))
        }
        let out = aec.process(mic: mic, ref: zeroRef)
        #expect(out == mic)
    }
}

@Test func echoCancelerAchievesHighERLEOnDelayedMultiTapRoomEcho() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4001)
    let totalSamples = 48_000 * 3  // 3 seconds
    let farEnd = rng.nextSpeechLike(count: totalSamples, amp: 0.30)
    // Realistic Studio Display -> desk -> mic room path: 32 ms direct + reflections out to 135 ms
    let room: [(Int, Float)] = [
        (1536, 0.55),   // 32 ms direct path
        (1542, -0.18),  // comb-filter desk reflection
        (2400, 0.24),   // 50 ms early reflection
        (4120, -0.14),  // 86 ms wall bounce
        (6480, 0.08),   // 135 ms late tail
    ]
    let micEcho = applyRoom(farEnd, taps: room)

    var outAll = [Float]()
    outAll.reserveCapacity(totalSamples)
    let frames = totalSamples / hop
    for f in 0..<frames {
        let s = f * hop
        let y = aec.process(mic: Array(micEcho[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)]))
        outAll.append(contentsOf: y)
    }

    // Measure ERLE over final second [2s..3s]
    let inPow = rmsPower(micEcho[(48_000 * 2)..<totalSamples])
    let outPow = rmsPower(outAll[(48_000 * 2)..<totalSamples])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(outAll.allSatisfy { $0.isFinite })
    #expect(erleDB > 18.0, "Expected >18 dB ERLE on 32-135 ms room echo, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func echoCancelerHandlesLongAcousticDelayWithin200msWindow() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4002)
    let totalSamples = 48_000 * 3
    let farEnd = rng.nextSpeechLike(count: totalSamples, amp: 0.28)
    // 145 ms acoustic delay (HDMI TV / external DAC speakers)
    let micEcho = applyRoom(farEnd, taps: [(6960, 0.50), (7440, -0.20)])

    var outAll = [Float]()
    outAll.reserveCapacity(totalSamples)
    for f in 0..<(totalSamples / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(micEcho[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }
    let inPow = rmsPower(micEcho[(48_000 * 2)..<totalSamples])
    let outPow = rmsPower(outAll[(48_000 * 2)..<totalSamples])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(erleDB > 16.0, "Expected >16 dB ERLE at 145 ms delay, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func echoCancelerPreservesNearEndVoiceDuringDoubleTalk() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4003)
    let totalSamples = 48_000 * 4  // 2s far-end-only convergence + 2s double-talk
    let farEnd = rng.nextSpeechLike(count: totalSamples, amp: 0.25)
    let echoOnly = applyRoom(farEnd, taps: [(1200, 0.50), (2100, -0.18), (3300, 0.10)])

    // Near-end speaker talks loudly during [2s..4s]
    var nearEnd = [Float](repeating: 0, count: totalSamples)
    for i in (48_000 * 2)..<totalSamples {
        let t = Double(i) / 48_000.0
        let voice = 0.14 * sin(2 * Double.pi * 190 * t)
            + 0.10 * sin(2 * Double.pi * 570 * t)
            + 0.06 * sin(2 * Double.pi * 1450 * t)
        nearEnd[i] = Float(voice)
    }
    let mic = zip(echoOnly, nearEnd).map(+)

    var outAll = [Float]()
    outAll.reserveCapacity(totalSamples)
    for f in 0..<(totalSamples / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }

    // During double-talk [2.2s..4.0s], output should closely match clean nearEnd (echo stripped, voice intact)
    let start = Int(2.2 * 48_000)
    var dot = 0.0, normOut = 0.0, normNear = 0.0, errPow = 0.0
    for i in start..<totalSamples {
        let o = Double(outAll[i]), n = Double(nearEnd[i])
        dot += o * n
        normOut += o * o
        normNear += n * n
        errPow += (o - n) * (o - n)
    }
    let corr = dot / sqrt(max(normOut * normNear, 1e-12))
    let snrDB = 10.0 * log10(normNear / max(errPow, 1e-12))
    let inEcho = rmsPower(echoOnly[start..<totalSamples])
    let inNear = rmsPower(nearEnd[start..<totalSamples])
    let preEchoIn = rmsPower(echoOnly[48_000..<(48_000 * 2)])
    let preEchoOut = rmsPower(outAll[48_000..<(48_000 * 2)])
    let preERLE = 10.0 * log10(preEchoIn / max(preEchoOut, 1e-12))
    let inSNR = 10.0 * log10(inNear / max(inEcho, 1e-12))
    #expect(corr > 0.94, "Near-end voice correlation during double-talk too low: \(String(format: "%.3f", corr))")
    #expect(snrDB > 12.0, "Double-talk SNR=\(String(format: "%.1f", snrDB))dB (inSNR=\(String(format: "%.1f", inSNR))dB preERLE=\(String(format: "%.1f", preERLE))dB peakERLE=\(String(format: "%.1f", aec.peakERLEdB))dB promos=\(aec.promotions))")
}

@Test func echoCancelerDoesNotCorruptVoiceWhenWearingHeadphones() {
    // Loud music in headphones (ref) with zero acoustic leakage into mic (pure uncorrelated near-end voice)
    let aec = EchoCanceler()
    var rngMusic = SeededNoise(seed: 0xDEAD_BEE1)
    var rngVoice = SeededNoise(seed: 0xCAFE_BAB2)
    let totalSamples = 48_000 * 3
    let headphoneMusic = rngMusic.nextSpeechLike(count: totalSamples, amp: 0.45)
    let dryVoice = rngVoice.nextSpeechLike(count: totalSamples, amp: 0.15)

    var outAll = [Float]()
    outAll.reserveCapacity(totalSamples)
    for f in 0..<(totalSamples / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(dryVoice[s..<(s + hop)]), ref: Array(headphoneMusic[s..<(s + hop)])))
    }

    let voicePow = rmsPower(dryVoice[0..<totalSamples])
    var diffPow = 0.0
    for i in 0..<totalSamples {
        let d = Double(outAll[i] - dryVoice[i])
        diffPow += d * d
    }
    diffPow /= Double(totalSamples)
    let distortionDB = 10.0 * log10(max(diffPow, 1e-12) / max(voicePow, 1e-12))
    #expect(distortionDB < -20.0, "Uncorrelated headphone ref distorted dry voice by \(String(format: "%.1f", distortionDB)) dB")
}

@Test func echoCancelerRecoversAfterAbruptEchoPathChange() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4005)
    let half = 48_000 * 2
    let total = half * 2
    let farEnd = rng.nextSpeechLike(count: total, amp: 0.30)
    let roomA = applyRoom(farEnd, taps: [(960, 0.50), (1920, -0.15)])
    let roomB = applyRoom(farEnd, taps: [(2880, -0.55), (4320, 0.22)])  // completely different delay & sign

    var mic = [Float](repeating: 0, count: total)
    for i in 0..<half { mic[i] = roomA[i] }
    for i in half..<total { mic[i] = roomB[i] }

    var outAll = [Float]()
    outAll.reserveCapacity(total)
    for f in 0..<(total / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }

    // Should reconverge on roomB within 1s and deliver strong ERLE on the final second [3s..4s]
    let inPow = rmsPower(mic[(48_000 * 3)..<total])
    let outPow = rmsPower(outAll[(48_000 * 3)..<total])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(erleDB > 15.0, "Expected >15 dB ERLE after abrupt echo-path change, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func echoCancelerResetClearsStateCleanly() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4006)
    let farEnd = rng.nextSpeechLike(count: 48_000, amp: 0.30)
    let mic = applyRoom(farEnd, taps: [(1200, 0.5)])
    for f in 0..<(48_000 / hop) {
        let s = f * hop
        _ = aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)]))
    }
    aec.reset()
    let zeroRef = [Float](repeating: 0, count: hop)
    let probe = (0..<hop).map { Float(0.1 * sin(Double($0) * 0.05)) }
    #expect(aec.process(mic: probe, ref: zeroRef) == probe)
}

@Test func echoCancelerAdaptsToSuddenSpeakerVolumeDoubling() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4007)
    let half = 48_000 * 2
    let total = half * 2
    let farEnd = rng.nextSpeechLike(count: total, amp: 0.25)
    let baseEcho = applyRoom(farEnd, taps: [(1440, 0.35), (2640, -0.12)])
    var mic = baseEcho
    for i in half..<total { mic[i] *= 2.0 }  // user turns speaker volume up +6 dB mid-call

    var outAll = [Float]()
    outAll.reserveCapacity(total)
    for f in 0..<(total / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }

    let inPow = rmsPower(mic[(48_000 * 3)..<total])
    let outPow = rmsPower(outAll[(48_000 * 3)..<total])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(erleDB > 18.0, "Expected >18 dB ERLE after +6 dB volume jump, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func echoCancelerLearnsNewDelayedReflectionWhileDirectPathUnchanged() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4008)
    let half = 48_000 * 2
    let total = 48_000 * 5  // 2s direct only -> 3s direct + strong new 65 ms reflection
    let farEnd = rng.nextSpeechLike(count: total, amp: 0.28)
    let directOnly = applyRoom(farEnd, taps: [(1200, 0.50)])
    let withNewRefl = applyRoom(farEnd, taps: [(1200, 0.50), (3120, 0.35)])

    var mic = directOnly
    for i in half..<total { mic[i] = withNewRefl[i] }

    var outAll = [Float]()
    outAll.reserveCapacity(total)
    for f in 0..<(total / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }

    let inPow = rmsPower(mic[(48_000 * 4)..<total])
    let outPow = rmsPower(outAll[(48_000 * 4)..<total])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(erleDB > 16.0, "Expected >16 dB ERLE after new delayed reflection with unchanged direct path, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func echoCancelerRecoversFromNonFiniteSamplesWithoutManualReset() {
    let aec = EchoCanceler()
    var rng = SeededNoise(seed: 0xC1EA_4009)
    let total = 48_000 * 3
    var farEnd = rng.nextSpeechLike(count: total, amp: 0.28)
    var mic = applyRoom(farEnd, taps: [(1440, 0.50), (2400, -0.18)])
    // Inject NaN and +Inf mid-stream into both ref and mic
    farEnd[24_000] = .nan
    farEnd[24_001] = .infinity
    mic[24_480] = -.infinity
    mic[24_481] = .nan

    var outAll = [Float]()
    outAll.reserveCapacity(total)
    for f in 0..<(total / hop) {
        let s = f * hop
        outAll.append(contentsOf: aec.process(mic: Array(mic[s..<(s + hop)]), ref: Array(farEnd[s..<(s + hop)])))
    }

    #expect(outAll.allSatisfy { $0.isFinite })
    let inPow = rmsPower(mic[(48_000 * 2)..<total])
    let outPow = rmsPower(outAll[(48_000 * 2)..<total])
    let erleDB = 10.0 * log10(inPow / max(outPow, 1e-12))
    #expect(erleDB > 18.0, "Expected >18 dB ERLE after NaN/Inf injection without reset, got \(String(format: "%.1f", erleDB)) dB")
}

@Test func referenceRingBufferPreservesSampleExactnessUnderBurstCadenceAndAbsorbsRealDrift() {
    // 1. Matched clocks with 960-sample tap bursts consumed in 480-sample mic hops: zero drops, zero underruns, exact samples
    let ring = ReferenceRingBuffer()
    var pushed = [Float]()
    var popped = [Float]()
    var out = [Float](repeating: 0, count: hop)
    var nextVal = 1
    for _ in 0..<100 {  // 2 seconds (100 * 960 = 96,000 samples)
        let burst = (0..<960).map { _ -> Float in defer { nextVal += 1 }; return Float(nextVal) * 0.0001 }
        pushed.append(contentsOf: burst)
        burst.withUnsafeBufferPointer { ring.push($0, peak: 0.1) }
        for _ in 0..<2 {
            ring.pop(into: &out, count: hop)
            popped.append(contentsOf: out)
        }
    }
    let matchedStats = ring.snapshotStats()
    #expect(matchedStats.dropped == 0)
    #expect(matchedStats.underruns == 0)
    #expect(popped == pushed)

    // 2. Sustained positive clock drift (+1000 ppm: tap delivers 481 samples every 2 hops = +0.5 sample/hop excess)
    let driftRing = ReferenceRingBuffer()
    // Seed with 1 hop so drift accumulates cleanly
    let seed = [Float](repeating: 0.1, count: hop)
    seed.withUnsafeBufferPointer { driftRing.push($0, peak: 0.1) }
    for cycle in 0..<300 {  // 6 seconds
        let chunkLen = (cycle % 2 == 0) ? 481 : 480
        let chunk = [Float](repeating: 0.1, count: chunkLen)
        chunk.withUnsafeBufferPointer { driftRing.push($0, peak: 0.1) }
        driftRing.pop(into: &out, count: hop)
    }
    let driftStats = driftRing.snapshotStats()
    #expect(driftStats.dropped > 0)
    #expect(driftStats.underruns == 0)
}
