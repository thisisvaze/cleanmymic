// Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF) with two-path shadow filter.
// Runs at 48 kHz mono on 480-sample (10 ms) hops with 0 ms added algorithmic latency and a 200 ms echo tail
// (20 partitions). Designed to sit immediately before CleanMyMic's neural denoiser, which cleans any remaining
// nonlinear speaker distortion after linear echo cancellation.
import Accelerate
import Foundation

nonisolated final class EchoCanceler {
    static let blockSize = hop       // 480 samples (10 ms at 48 kHz)
    static let fftSize = win         // 960 samples (20 ms, 50% overlap-save)
    static let numBins = bins        // 481 complex bins
    static let partitions = 20       // 20 * 10 ms = 200 ms acoustic echo tail
    private static let totalWeights = partitions * numBins

    private let fwd: OpaquePointer
    private let inv: OpaquePointer

    // Flat contiguous buffers (partitions * numBins) for cache locality and zero heap allocations per hop.
    private var refBlock = [Float](repeating: 0, count: fftSize)
    private var xRe = [Float](repeating: 0, count: totalWeights)
    private var xIm = [Float](repeating: 0, count: totalWeights)
    private var head = 0

    // Main (stable output) and Shadow (fast-adapting) filter weights: P x K
    private var mainRe = [Float](repeating: 0, count: totalWeights)
    private var mainIm = [Float](repeating: 0, count: totalWeights)
    private var shadRe = [Float](repeating: 0, count: totalWeights)
    private var shadIm = [Float](repeating: 0, count: totalWeights)

    // Per-bin smoothed far-end power across all partitions
    private var powerEMA = [Float](repeating: 0, count: numBins)
    private var totalPow = [Float](repeating: 0, count: numBins)

    // Pre-allocated scratch buffers (zero heap allocations per hop)
    private var micClean = [Float](repeating: 0, count: blockSize)
    private var refClean = [Float](repeating: 0, count: blockSize)
    private var scratchInR = [Float](repeating: 0, count: blockSize)
    private var scratchInI = [Float](repeating: 0, count: blockSize)
    private var scratchOutR = [Float](repeating: 0, count: blockSize)
    private var scratchOutI = [Float](repeating: 0, count: blockSize)
    private var yMainRe = [Float](repeating: 0, count: numBins)
    private var yMainIm = [Float](repeating: 0, count: numBins)
    private var yShadRe = [Float](repeating: 0, count: numBins)
    private var yShadIm = [Float](repeating: 0, count: numBins)
    private var yMainTime = [Float](repeating: 0, count: fftSize)
    private var yShadTime = [Float](repeating: 0, count: fftSize)
    private var eMain = [Float](repeating: 0, count: blockSize)
    private var eShadPad = [Float](repeating: 0, count: fftSize)
    private var eShadRe = [Float](repeating: 0, count: numBins)
    private var eShadIm = [Float](repeating: 0, count: numBins)
    private var tmpTime = [Float](repeating: 0, count: fftSize)
    private var tmpRe = [Float](repeating: 0, count: numBins)
    private var tmpIm = [Float](repeating: 0, count: numBins)
    private var outFrame = [Float](repeating: 0, count: blockSize)

    // Two-path control & diagnostic state
    private var dPowEMA: Float = 0
    private var yMainPowEMA: Float = 0
    private var dotDYEMA: Float = 0
    private var eMainPowEMA: Float = 0
    private var eShadPowEMA: Float = 0
    private var mainConverged = false
    private var refActiveCountdown = 0
    private var shadowWinStreak = 0
    private var mainDivergedFrames = 0
    private var blendMain: Float = 1.0  // smooth crossfade between eMain (1) and raw mic (0)

    /// Running echo return loss enhancement (dB) on far-end-active frames, for diagnostics/tests.
    private(set) var lastERLEdB: Float = 0
    private(set) var peakERLEdB: Float = 0
    private(set) var promotions: Int = 0

    init() {
        fwd = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(Self.fftSize), .FORWARD)!
        inv = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(Self.fftSize), .INVERSE)!
    }

    deinit {
        vDSP_DFT_DestroySetup(fwd)
        vDSP_DFT_DestroySetup(inv)
    }

    func reset() {
        for i in 0..<refBlock.count { refBlock[i] = 0 }
        for i in 0..<Self.totalWeights {
            xRe[i] = 0; xIm[i] = 0
            mainRe[i] = 0; mainIm[i] = 0
            shadRe[i] = 0; shadIm[i] = 0
        }
        for k in 0..<Self.numBins { powerEMA[k] = 0 }
        head = 0
        dPowEMA = 0
        yMainPowEMA = 0
        dotDYEMA = 0
        eMainPowEMA = 0
        eShadPowEMA = 0
        mainConverged = false
        refActiveCountdown = 0
        shadowWinStreak = 0
        mainDivergedFrames = 0
        blendMain = 1.0
        lastERLEdB = 0
    }

    /// Cancels correlated speaker echo `ref` (480 samples) from `mic` (480 samples).
    /// Returns a 480-sample frame with 0 ms added latency; exact passthrough when `ref` has been silent.
    func process(mic: [Float], ref: [Float]) -> [Float] {
        let b = Self.blockSize
        let kCount = Self.numBins
        let pCount = Self.partitions
        guard mic.count == b, ref.count == b else { return mic }

        // Sanitize any non-finite driver samples up front so NaN/Inf can never poison EMAs or filter weights.
        var micHadNonFinite = false
        for i in 0..<b {
            let m = mic[i]
            if m.isFinite {
                micClean[i] = m
            } else {
                micClean[i] = 0
                micHadNonFinite = true
            }
            let r = ref[i]
            refClean[i] = r.isFinite ? r : 0
        }

        // Check reference energy for fast silent bypass
        var refSumSq: Float = 0
        vDSP_svesq(refClean, 1, &refSumSq, vDSP_Length(b))
        let refFramePow = refSumSq / Float(b)
        if refFramePow > 1e-8 {  // > -80 dBFS
            refActiveCountdown = pCount + 4
        } else if refActiveCountdown > 0 {
            refActiveCountdown -= 1
        }

        // Shift overlap-save reference block even during tail decay
        for i in 0..<b {
            refBlock[i] = refBlock[b + i]
            refBlock[b + i] = refClean[i]
        }

        guard refActiveCountdown > 0 else {
            // Far-end completely silent for >240 ms: zero-coloration passthrough
            let base = head * kCount
            for k in 0..<kCount {
                xRe[base + k] = 0
                xIm[base + k] = 0
                powerEMA[k] *= 0.9
            }
            head = (head + 1) % pCount
            return micHadNonFinite ? micClean : mic
        }

        // 1. FFT of current 960-sample reference block into circular buffer slot
        let curHead = head
        rfft(refBlock, outRe: &tmpRe, outIm: &tmpIm)
        let headOff = curHead * kCount
        for k in 0..<kCount {
            xRe[headOff + k] = tmpRe[k]
            xIm[headOff + k] = tmpIm[k]
        }
        head = (head + 1) % pCount

        // 2. Partitioned frequency-domain convolution for Main and Shadow filters + instantaneous bin power
        for k in 0..<kCount {
            yMainRe[k] = 0; yMainIm[k] = 0
            yShadRe[k] = 0; yShadIm[k] = 0
            totalPow[k] = 0
        }
        for p in 0..<pCount {
            let slot = (curHead - p + pCount) % pCount
            let xOff = slot * kCount
            let wOff = p * kCount
            for k in 0..<kCount {
                let a = xRe[xOff + k], c = xIm[xOff + k]
                let mr = mainRe[wOff + k], mi = mainIm[wOff + k]
                let sr = shadRe[wOff + k], si = shadIm[wOff + k]
                totalPow[k] += a * a + c * c
                yMainRe[k] += a * mr - c * mi
                yMainIm[k] += a * mi + c * mr
                yShadRe[k] += a * sr - c * si
                yShadIm[k] += a * si + c * sr
            }
        }
        var meanBinPower: Float = 0
        for k in 0..<kCount {
            powerEMA[k] = 0.85 * powerEMA[k] + 0.15 * totalPow[k]
            meanBinPower += powerEMA[k]
        }
        meanBinPower /= Float(kCount)

        // 3. Overlap-save inverse FFTs (valid linear convolution lives in second half [b..<2b])
        irfft(yMainRe, yMainIm, out: &yMainTime)
        irfft(yShadRe, yShadIm, out: &yShadTime)

        var dSumSq: Float = 0
        var yMainSumSq: Float = 0
        var dotDYSum: Float = 0
        var eMainSumSq: Float = 0
        var eShadSumSq: Float = 0
        for i in 0..<b {
            let d = micClean[i]
            let ym = yMainTime[b + i]
            let em = d - ym
            let es = d - yShadTime[b + i]
            eMain[i] = em
            eShadPad[i] = 0
            eShadPad[b + i] = es
            dSumSq += d * d
            yMainSumSq += ym * ym
            dotDYSum += d * ym
            eMainSumSq += em * em
            eShadSumSq += es * es
        }
        let dPow = dSumSq / Float(b)
        let ymPow = yMainSumSq / Float(b)
        let dotDY = dotDYSum / Float(b)
        let emPow = eMainSumSq / Float(b)
        let esPow = eShadSumSq / Float(b)

        // Belt-and-suspenders self-heal if numeric state ever became non-finite
        if !dPow.isFinite || !emPow.isFinite || !esPow.isFinite || !meanBinPower.isFinite {
            reset()
            return micClean
        }

        // Smooth energies (~50 ms time constant) for stable two-path transfer decisions
        let alpha: Float = 0.2
        dPowEMA = (1 - alpha) * dPowEMA + alpha * dPow
        yMainPowEMA = (1 - alpha) * yMainPowEMA + alpha * ymPow
        dotDYEMA = (1 - alpha) * dotDYEMA + alpha * dotDY
        eMainPowEMA = (1 - alpha) * eMainPowEMA + alpha * emPow
        eShadPowEMA = (1 - alpha) * eShadPowEMA + alpha * esPow

        // Wiener projection match: dot(d, yMain) / ||yMain||^2 ≈ 1.0 iff main is locked onto the direct echo path.
        // Holds during double-talk (near-end ⊥ echo) and breaks immediately on delay/polarity/volume shifts.
        // Crucially, even while `doubleTalk` is flagged, the shadow filter still probes gently so a newly introduced
        // delayed reflection (with unchanged direct path) can still be learned and promoted without corrupting voice.
        let projMatch = yMainPowEMA > 1e-7 ? (dotDYEMA / yMainPowEMA) : 0
        let mainLocked = yMainPowEMA > 1e-7 && projMatch > 0.60 && projMatch < 1.40
        if !mainLocked {
            mainConverged = false
        } else if eMainPowEMA < 0.08 * dPowEMA {  // > 11 dB ERLE achieved across room tail
            mainConverged = true
        }
        let doubleTalk = mainConverged && mainLocked && (emPow > 0.18 * yMainPowEMA || eMainPowEMA > 0.15 * yMainPowEMA)

        // 4. Shadow filter exact constrained MDF update (zero tail [b..<2b] on every partition -> zero circular aliasing)
        if meanBinPower > 1e-6 {
            rfft(eShadPad, outRe: &eShadRe, outIm: &eShadIm)
            let mu: Float
            if doubleTalk {
                // Slow probe: safe against uncorrelated voice, yet learns any new correlated reflection in ~0.5 s
                mu = esPow > 1.20 * emPow + 1e-7 ? 0.04 : 0.22
            } else if esPow > 1.25 * dPow + 1e-7 {
                mu = 0.10
            } else {
                mu = 0.72
            }
            let reg = max(1e-5, 0.002 * meanBinPower)
            for p in 0..<pCount {
                let slot = (curHead - p + pCount) % pCount
                let xOff = slot * kCount
                let wOff = p * kCount
                for k in 0..<kCount {
                    let step = mu / (powerEMA[k] + reg)
                    let er = eShadRe[k], ei = eShadIm[k]
                    let a = xRe[xOff + k], c = xIm[xOff + k]
                    // conj(X) * E = (a - j*c)(er + j*ei)
                    tmpRe[k] = shadRe[wOff + k] + step * (a * er + c * ei)
                    tmpIm[k] = shadIm[wOff + k] + step * (a * ei - c * er)
                }
                // Enforce exact overlap-save causality: h_p[b..<2b] = 0
                irfft(tmpRe, tmpIm, out: &tmpTime)
                for i in b..<Self.fftSize { tmpTime[i] = 0 }
                rfft(tmpTime, outRe: &tmpRe, outIm: &tmpIm)
                for k in 0..<kCount {
                    shadRe[wOff + k] = tmpRe[k]
                    shadIm[wOff + k] = tmpIm[k]
                }
            }
        }

        // 5. Two-path Shadow <-> Main transfer logic (protects near-end voice & uncorrelated headphones)
        if refFramePow > 1e-6 {
            // During suspected double-talk, only promote if shadow achieves a dramatic, sustained reduction (>45% for 100 ms),
            // which uncorrelated voice cannot produce, but a newly added correlated reflection easily exceeds.
            let winRatio: Float = doubleTalk ? 0.55 : 0.85
            let rawRatio: Float = doubleTalk ? 0.65 : 0.85
            let needStreak = doubleTalk ? 10 : 4
            if eShadPowEMA < winRatio * eMainPowEMA && eShadPowEMA < rawRatio * dPowEMA {
                shadowWinStreak += 1
                if shadowWinStreak >= needStreak {
                    for i in 0..<Self.totalWeights {
                        mainRe[i] = shadRe[i]
                        mainIm[i] = shadIm[i]
                    }
                    eMainPowEMA = eShadPowEMA
                    shadowWinStreak = 0
                    mainDivergedFrames = 0
                    promotions += 1
                }
            } else {
                shadowWinStreak = 0
                let resetThresh: Float = doubleTalk ? 1.12 * eMainPowEMA : 1.15 * max(eMainPowEMA, dPowEMA)
                if eShadPowEMA > resetThresh + 1e-7 {
                    // Shadow drifted on near-end speech -> snap shadow right back to trusted main
                    for i in 0..<Self.totalWeights {
                        shadRe[i] = mainRe[i]
                        shadIm[i] = mainIm[i]
                    }
                    eShadPowEMA = eMainPowEMA
                }
            }

            if eMainPowEMA > 1.35 * dPowEMA + 1e-6 {
                mainDivergedFrames += 1
                if mainDivergedFrames >= 5 {
                    for i in 0..<Self.totalWeights {
                        mainRe[i] = 0; mainIm[i] = 0
                        shadRe[i] = 0; shadIm[i] = 0
                    }
                    eMainPowEMA = dPowEMA
                    eShadPowEMA = dPowEMA
                    yMainPowEMA = 0
                    dotDYEMA = 0
                    mainConverged = false
                    mainDivergedFrames = 0
                }
            } else {
                mainDivergedFrames = 0
            }

            if dPowEMA > 1e-8 && eMainPowEMA > 1e-12 {
                let erle = 10.0 * log10f(max(dPowEMA / eMainPowEMA, 1e-3))
                lastERLEdB = erle
                if erle > peakERLEdB { peakERLEdB = erle }
            }
        }

        // 6. Never output a signal louder/worse than raw mic (smooth crossfade prevents clicks)
        let targetBlend: Float = eMainPowEMA <= dPowEMA * 1.06 + 1e-7 ? 1.0 : 0.0
        let startBlend = blendMain
        blendMain = 0.7 * blendMain + 0.3 * targetBlend
        let endBlend = blendMain
        let invB = 1.0 / Float(b)
        for i in 0..<b {
            let w = startBlend + (endBlend - startBlend) * (Float(i) * invB)
            let v = w * eMain[i] + (1.0 - w) * micClean[i]
            outFrame[i] = v.isFinite ? min(max(v, -2.0), 2.0) : micClean[i]
        }
        return outFrame
    }

    private func rfft(_ x: [Float], outRe: inout [Float], outIm: inout [Float]) {
        let b = Self.blockSize
        for i in 0..<b {
            scratchInR[i] = x[2 * i]
            scratchInI[i] = x[2 * i + 1]
        }
        vDSP_DFT_Execute(fwd, scratchInR, scratchInI, &scratchOutR, &scratchOutI)
        outRe[0] = scratchOutR[0] * 0.5
        outIm[0] = 0
        outRe[b] = scratchOutI[0] * 0.5
        outIm[b] = 0
        for k in 1..<b {
            outRe[k] = scratchOutR[k] * 0.5
            outIm[k] = scratchOutI[k] * 0.5
        }
    }

    private func irfft(_ re: [Float], _ im: [Float], out y: inout [Float]) {
        let b = Self.blockSize
        let invN = 1.0 / Float(Self.fftSize)
        for k in 0..<b {
            scratchInR[k] = re[k]
            scratchInI[k] = im[k]
        }
        scratchInI[0] = re[b]
        vDSP_DFT_Execute(inv, scratchInR, scratchInI, &scratchOutR, &scratchOutI)
        for k in 0..<b {
            y[2 * k] = scratchOutR[k] * invN
            y[2 * k + 1] = scratchOutI[k] * invN
        }
    }
}
