// A missing or late comparison always returns the unmodified model estimate,
// never silence or a held gain.
import Foundation

nonisolated struct RecoveryPolicy {
    private var short = Mean(6, 3), long = Mean(15, 3)
    private var recent = Mean(10), fast = Mean(5), permission = Mean(10)
    private var lastClean = -10000, lastPresent = -10000, lastBreak = -10000
    private var lastVerified = -10000
    private var ceiling: Double = -110, level: Double = -110
    private var amount: Float = 0, up: Float = 0
    private let interpolation: [(Int, Float)]

    init(edges: [Int]) {
        let centers = (0..<8).map { k -> Float in
            let sum = edges[2*k] + edges[2*k + 2] - 1
            return Float(sum) * 0.5
        }
        interpolation = (0..<bins).map { k in
            var i = 0
            while i < 6 && Float(k) > centers[i+1] { i += 1 }
            let a = clip((Float(k) - centers[i]) / (centers[i+1] - centers[i]))
            return (i, a)
        }
    }

    mutating func apply(_ f: Spectra, _ p: [Float], _ s: [Float], _ q: [Float], _ t: Int) -> [Float] {
        let powers = f.powers
        let a = short.push(powers).map(db)
        let b = long.push(powers).map(db)
        let raw = a[0], base = a[1], relaxed = a[2]
        let mic = b[0], out = b[1], alt = b[2]
        let clean = p[0] > 0.8 && base > relaxed - 5 && base > raw - 10 && base > -50
        ceiling -= 0.01
        level -= 0.01
        if clean {
            lastClean = t
            ceiling = max(ceiling, Double(out))
            level = max(level, Double(mic))
        }
        let top = Float(ceiling), input = Float(level)
        if relaxed > top - 37 && relaxed > raw - 17 && p[0] > 0.45 { lastPresent = t }
        if t - lastPresent >= 46 { lastBreak = t }

        // Two independent checks: what the cleanup mask removed and the
        // level-balanced mic. Require both before relaxing any frequency band.
        let owner = q[0], faded = q[1], depth = q[2]
        let support = max(s[6], s[9] - 0.025)
        let agreement = min(s[0], s[1] + 0.04)
        let valid = s[3] > 0 && s[13] > 0
        let speech = recent.push(p[0])
        let fastSpeech = fast.push(p[0])
        let earlier = s[9] > 0.235 && s[12] >= 1.15 && agreement > 0.25
        let strong = owner > 0.76 && support > 0.22 && earlier
        let ongoing = lastClean > lastBreak && t - lastClean < 240 && s[4] <= 1.95
        let fresh = ongoing || (strong && s[4] < 2.65)
        let confident = owner > 0.56 && faded > 0.43 && depth > 0.30
        let clear = agreement > 0.155 && support > 0.15 && p[0] > 0.63
        let falling = input - mic > 6 && top - out > 7 && alt > mic - 17
        let disputed = mic - out > 7 || alt - out > 3
        let weak = disputed || (depth > 0.35 && faded > 0.53)
        let enter = valid && fresh && confident && clear && falling && weak
            && speech > 0.65 && alt > top - 35
        if permission.push(enter ? 1 : 0) >= 0.5 { lastVerified = t }
        let similar = (support > 0.12 || agreement > 0.23) && support > 0.105 && agreement > 0.10
        let keep = valid && (s[4] <= 2.2 || strong) && owner > 0.32 && similar
            && speech > 0.45 && p[0] > 0.45 && alt > mic - 20
        let active = t - lastVerified < 46 && keep
        amount += 0.24 * ((active ? 1 : 0) - amount)
        var blend = clip((amount - 0.02) / 0.94)
        blend *= clip((input - raw - 1.5) / 4) * clip((top - base - 1.5) / 4)
        blend *= clip((fastSpeech - 0.35) / 0.33)
        let desired = max(0, min(19, top - alt - 1, depth * 20 + 4))
        up += 0.28 * (desired - up)
        guard valid && blend > 0 else { return f.accepted }
        let lift = min(up, max(0, min(top - relaxed + 1, -10 - relaxed))) * clip((alt - top + 39) / 9)
        let unmask = clip((alt - out - 4) / 8) * clip((owner - 0.33) / 0.30)
        let bands = p.dropFirst().map { clip(($0 - 0.10) / 0.55) }
        let scale = pow(10, lift / 20)
        var y = f.accepted
        for k in 0..<bins {
            let (i, a) = interpolation[k]
            let weight = bands[i] * (1 - a) + bands[i + 1] * a
            let full = min(512, (1 + f.delta[k] * unmask) * scale)
            let gain = 1 + (full - 1) * weight * blend
            y[k] *= gain
            y[k + bins] *= gain
        }
        return y
    }
}
