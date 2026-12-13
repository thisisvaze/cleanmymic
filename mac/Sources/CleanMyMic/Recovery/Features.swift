// Compare what reached the microphone with what the model kept and what its
// masks removed. No signal comes from the corrected output.
import CoreML
import Foundation

nonisolated func db(_ power: Float) -> Float { 10 * log10(max(power, 1e-11)) }
nonisolated func clip(_ v: Float) -> Float { min(1, max(0, v)) }

nonisolated struct Delay<Element> {
    private var history: [Element]
    private var cursor = 0

    init(_ length: Int, _ zero: Element) {
        history = Array(repeating: zero, count: length)
    }

    mutating func push(_ x: Element) -> Element {
        let old = history[cursor]
        history[cursor] = x
        cursor = (cursor + 1) % history.count
        return old
    }
}

nonisolated struct Mean {
    private var delay: Delay<[Float]>
    private var sum: [Double]
    private let length: Double

    init(_ count: Int, _ width: Int = 1) {
        length = Double(count)
        delay = Delay(count, [Float](repeating: 0, count: width))
        sum = [Double](repeating: 0, count: width)
    }

    mutating func push(_ x: [Float]) -> [Float] {
        let old = delay.push(x)
        var out = x
        for i in sum.indices {
            sum[i] += Double(x[i]) - Double(old[i])
            out[i] = Float(sum[i] / length)
        }
        return out
    }

    mutating func push(_ x: Float) -> Float { push([x])[0] }
}

nonisolated struct Spectra {
    let mic, accepted, relaxed, delta: [Float]
    let micPower, basePower, altPower: [Float]
    let broadband: Float
    let hidden: [Float]

    static func power(_ z: [Float]) -> [Float] {
        (0..<bins).map { z[$0] * z[$0] + z[$0 + bins] * z[$0 + bins] }
    }

    init(x: [Float], y: [Float], state: [String: MLMultiArray], erb: [Int]) {
        func values(_ key: String) -> [Float] {
            MLShapedArray<Float>(converting: state[key]!).scalars
        }
        mic = x
        accepted = y
        hidden = values("h_enc_d") + values("h_enc_g")
        broadband = values("g_bb")[0] + 1
        let safe = clip(1 - 200 * values("w_res")[0])
        let bands = values("g_erb").map { max(0, 1 + $0) }
        let narrow = values("g_bin")
        let px = Self.power(x), py = Self.power(y)
        let magnitude = px.map(sqrt)
        var expanded = y
        var amount = [Float](repeating: 0, count: bins)
        for i in 0..<bins {
            let neighbors = bands[erb[max(i - 1, 0)]] + bands[erb[min(i + 1, bins - 1)]]
            var mask = 0.5 * bands[erb[i]] + 0.25 * neighbors
            if i < narrow.count { mask = min(mask, narrow[i] + 1) }
            let left = i == 0 ? 0 : magnitude[i - 1]
            let right = i == bins - 1 ? 0 : magnitude[i + 1]
            let cap = 2 * magnitude[i] + 0.6 * (left + right)
            let inverse = min(1 / max(mask, 1 / 256), cap / (sqrt(py[i]) + 1e-7))
            amount[i] = max(0, inverse - 1) * safe
            expanded[i] *= 1 + amount[i]
            expanded[i + bins] *= 1 + amount[i]
        }
        micPower = px
        basePower = py
        altPower = Self.power(expanded)
        delta = amount
        relaxed = expanded
    }

    var powers: [Float] {
        [micPower, basePower, altPower].map { $0.reduce(0, +) / Float(hop * hop) }
    }
}

nonisolated struct Acoustics {
    private var power = Mean(5, 48)
    private var encoder = Mean(5, 512)
    private var short = Mean(20, 13)
    private var long = Mean(60, 13)
    private var shape = Mean(40, 16)
    private var reference: Double = -90

    mutating func update(_ data: Spectra, edges: [Int], engine: Enhancer, tick: Bool) -> [Float]? {
        var energies = [Float]()
        energies.reserveCapacity(48)
        for p in [data.micPower, data.basePower, data.altPower] {
            for k in 0..<16 {
                energies.append(p[edges[k]..<edges[k+1]].reduce(0, +) / Float(hop * hop))
            }
        }
        let average = power.push(energies)
        let x = db(average[0..<16].reduce(0, +))
        let y = db(average[16..<32].reduce(0, +))
        let u = db(average[32..<48].reduce(0, +))
        reference = max(reference - 0.025, Double(y))
        let level = Float(reference)
        var spectrum = [Float](repeating: 0, count: bins)
        spectrum[1..<90] = data.altPower[1..<90]
        let corr = engine.irfft(spectrum, [Float](repeating: 0, count: bins))
        var best = 106
        // A real power spectrum has even autocorrelation. Always resolve
        // mirrored ties to the first lag, regardless of DFT round-off.
        for i in 107...480 where corr[i] > corr[best] { best = i }
        let voiced = corr[best] / (corr[0] + 1e-7)
        let powerBins = spectrum[1..<90]
        let flat = db(powerBins.reduce(0, +) / 89) - powerBins.map(db).reduce(0, +) / 89
        let g = data.broadband
        let stats: [Float] = [
            x, y, u, y - u, u - x, level, u - level, y - level,
            g, db(g * g), voiced, log(48000 / Float(best)), flat,
        ]
        let recent = short.push(stats)
        let earlier = long.push(stats)
        let spec = average[32..<48].map { db($0) - u }
        let color = shape.push(spec)
        let hidden = encoder.push(data.hidden)
        guard tick else { return nil }
        var result = stats + recent + earlier
        result += spec
        result += average[0..<16].map { db($0) - x }
        result += (0..<16).map { db(average[$0+32]) - db(average[$0]) }
        result += (0..<16).map { db(average[$0+16]) - db(average[$0+32]) }
        result += color
        result += hidden
        return result
    }
}

nonisolated struct OverlapAdd {
    private var tail = [Float](repeating: 0, count: hop)

    mutating func synth(_ spectrum: [Float], engine: Enhancer) -> [Float] {
        let wave = engine.irfft(Array(spectrum.prefix(bins)), Array(spectrum.suffix(bins)))
        var x = tail
        for i in 0..<hop {
            x[i] += wave[i] * engine.window[i]
            tail[i] = wave[i + hop] * engine.window[i + hop]
        }
        return x
    }
}
