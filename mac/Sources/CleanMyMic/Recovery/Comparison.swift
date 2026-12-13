// A bounded worker owns the speaker encoder. The short reference bank belongs
// to one stream, and only scores travel back to the enhancement thread.
import Accelerate
import Foundation
import Synchronization
#if RECOVERY
import SherpaOnnx
#endif

private nonisolated func unit(_ x: [Float]) -> [Float] {
    let scale = 1 / max(1e-8, sqrt(x.reduce(0) { $0 + $1 * $1 }))
    return x.map { $0 * scale }
}

private nonisolated func cosine(_ a: [Float], _ b: [Float]) -> Float {
    zip(a, b).reduce(0) { $0 + $1.0 * $1.1 }
}

private nonisolated final class Extractor {
#if RECOVERY
    private let model: OpaquePointer
    private let filter: [Float]

    init?(path: String, filter: [Float]) {
        self.filter = filter
        let created = path.withCString { file in
            "cpu".withCString { provider in
                var cfg = SherpaOnnxSpeakerEmbeddingExtractorConfig(
                    model: file, num_threads: 1, debug: 0, provider: provider)
                return SherpaOnnxCreateSpeakerEmbeddingExtractor(&cfg)
            }
        }
        guard let created else { return nil }
        guard SherpaOnnxSpeakerEmbeddingExtractorDim(created) == 512 else {
            SherpaOnnxDestroySpeakerEmbeddingExtractor(created)
            return nil
        }
        model = created
    }

    deinit { SherpaOnnxDestroySpeakerEmbeddingExtractor(model) }

    func encode(_ samples: [Float]) -> [Float]? {
        // Zero padding belongs to this comparison alone. Never read ahead.
        let pad = [Float](repeating: 0, count: 30)
        let n = samples.count / 3
        var reduced = [Float](repeating: 0, count: n)
        vDSP_desamp(pad + samples + pad, 3, filter, &reduced, vDSP_Length(n), 61)
        guard let stream = SherpaOnnxSpeakerEmbeddingExtractorCreateStream(model) else { return nil }
        defer { SherpaOnnxDestroyOnlineStream(stream) }
        SherpaOnnxOnlineStreamAcceptWaveform(stream, 16000, reduced, Int32(n))
        SherpaOnnxOnlineStreamInputFinished(stream)
        guard SherpaOnnxSpeakerEmbeddingExtractorIsReady(model, stream) == 1,
              let v = SherpaOnnxSpeakerEmbeddingExtractorComputeEmbedding(model, stream) else { return nil }
        defer { SherpaOnnxSpeakerEmbeddingExtractorDestroyEmbedding(v) }
        let embedding = Array(UnsafeBufferPointer(start: v, count: 512))
        guard embedding.allSatisfy(\.isFinite) else { return nil }
        return unit(embedding)
    }
#else
    // SwiftPM source checks and the standalone base-model tool need no binary dependencies.
    init?(path: String, filter: [Float]) { return nil }
    func encode(_ samples: [Float]) -> [Float]? { nil }
#endif
}

nonisolated struct AudioSlice: Sendable {
    let mic, accepted, relaxed: [Float]

    private func power(_ x: [Float]) -> Float {
        x.reduce(0) { $0 + $1 * $1 } / Float(x.count)
    }

    var trusted: Bool {
        let good = power(accepted)
        return good > 1.6e-6 && good > 0.42 * power(relaxed)
    }

    var signal: Float { power(accepted) }
    var total: Float { power(relaxed) }
    var raw: Float { power(mic) }
}

private nonisolated struct Anchor {
    let end: Int
    let quality: Double
    let voice, raw: [Float]
}

private nonisolated struct Tracker {
    private var bank = [Anchor]()

    private func balance(_ frames: ArraySlice<AudioSlice>) -> [Float] {
        let energy = [0, 0] + frames.map(\.raw) + [0, 0]
        let rms = frames.indices.enumerated().map { i, _ in
            sqrt(energy[i..<(i + 5)].reduce(0, +) / 5 + 1e-10)
        }
        let floor = 0.1 * (rms.max() ?? 0)
        var out = [Float]()
        out.reserveCapacity(frames.count * hop)
        for (f, r) in zip(frames, rms) {
            let gain = 1 / pow(max(r, floor), 0.85)
            out += f.mic.map { $0 * gain }
        }
        return out
    }

    private func top(_ anchors: [Anchor], _ rate: Double) -> [Anchor] {
        Array(anchors.sorted { a, b in
            a.quality + rate * Double(a.end) > b.quality + rate * Double(b.end)
        }.prefix(3))
    }

    private func centroid(_ voices: [[Float]]) -> [Float] {
        var sum = [Float](repeating: 0, count: 512)
        for v in voices {
            for i in sum.indices { sum[i] += v[i] }
        }
        return unit(sum)
    }

    mutating func compare(_ frames: [AudioSlice], end: Int, extractor: Extractor) -> [Float] {
        precondition(frames.count == 80)
        bank.removeAll { end - $0.end > 550 }
        let fraction = Double(frames.count(where: \.trusted)) / 80
        if fraction >= 0.25 && end - (bank.last?.end ?? 0) >= 30 {
            // Adjacent candidates often contain the same word with different
            // quiet tails. Rounding their scores to Float can swap references.
            let energy = frames.reduce(0.0) { $0 + Double($1.signal) } / 80
            let quality = 10 * log10(energy + 1e-12) + 8 * fraction
            if let v = extractor.encode(frames.flatMap(\.accepted)),
               let raw = extractor.encode(balance(frames[...])) {
                bank.append(Anchor(end: end, quality: quality, voice: v, raw: raw))
            }
        }
        var result = [Float](repeating: 0, count: 14)
        let best = top(bank.filter { end - $0.end >= 60 }, 0.025)
        let last = frames.suffix(60)
        let total = last.reduce(0) { $0 + $1.total } / 60
        if let first = best.first, total >= 1e-8 {
            let anchor = centroid(best.map(\.voice))
            let relaxed = last.flatMap(\.relaxed)
            let hidden = zip(relaxed, last.flatMap(\.accepted)).map(-)
            let strength = hidden.reduce(0) { $0 + $1 * $1 } / Float(hidden.count) / (total + 1e-12)
            if let current = extractor.encode(relaxed),
               let dropped = strength > 0.012 ? extractor.encode(hidden) : current {
                result[0] = cosine(anchor, current)
                result[1] = cosine(anchor, dropped)
                result[2] = cosine(current, dropped)
                result[3] = 1
                result[4] = Float(end - first.end) / 100
                result[5] = min(1, strength)
            }
        }
        let eligible = bank.filter { end - $0.end >= 45 }
        let chosen = top(eligible, 0.012)
        let recent = frames.suffix(45)
        if let first = chosen.first, let latest = eligible.last,
           let strongest = eligible.max(by: { $0.quality < $1.quality }),
           recent.reduce(0, { $0 + $1.raw }) / 45 >= 1e-8,
           let current = extractor.encode(balance(recent)) {
            let old = eligible.filter { end - $0.end >= 115 }.max { $0.quality < $1.quality } ?? first
            result[6] = cosine(centroid(chosen.map(\.raw)), current)
            result[7] = cosine(first.raw, current)
            result[8] = cosine(strongest.raw, current)
            result[9] = cosine(old.raw, current)
            result[10] = cosine(latest.raw, current)
            result[11] = Float(end - first.end) / 100
            result[12] = Float(end - old.end) / 100
            result[13] = 1
        }
        return result
    }
}

/// Load the models away from both the UI and the audio path. Only the immutable
/// parameters and stateless encoder are reusable when a call ends.
nonisolated final class RecoveryResources: Sendable {
    let weights: RecoveryWeights
    fileprivate let encoder: Mutex<Extractor>

    init?(directory: URL) {
        let url = directory.appendingPathComponent("CAM++.onnx")
        guard let weights = RecoveryWeights(directory.appendingPathComponent("QuietWords.bin")),
              verifiedData(url, sha256: "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5") != nil,
              let encoder = Extractor(path: url.path, filter: weights.filter) else { return nil }
        self.weights = weights
        self.encoder = Mutex(encoder)
    }

}

nonisolated final class Matcher: Sendable {
    private struct Slot {
        var busy = false
        var end = -1
        var scores = [Float]()
    }

    private let slot = Mutex(Slot())
    private let tracker = Mutex(Tracker())
    private static let queue = DispatchQueue(label: "CleanMyMic.comparison", qos: .userInitiated)
    private static let accepting = Mutex(true)

    static func load() async -> RecoveryResources? {
        guard let url = Bundle.main.resourceURL else { return nil }
        return await withCheckedContinuation { continuation in
            accepting.withLock { open in
                guard open else { continuation.resume(returning: nil); return }
                queue.async { continuation.resume(returning: RecoveryResources(directory: url)) }
            }
        }
    }

    func submit(_ frames: [AudioSlice], end: Int, resources: RecoveryResources) {
        _ = Self.accepting.withLockIfAvailable { open in
            guard open else { return }
            _ = slot.withLockIfAvailable { state in
                guard !state.busy else { return }
                state.busy = true
                Self.queue.async { [self] in
                    let scores = resources.encoder.withLock { encoder in
                        tracker.withLock { $0.compare(frames, end: end, extractor: encoder) }
                    }
                    slot.withLock { $0 = Slot(busy: false, end: end, scores: scores) }
                }
            }
        }
    }

    func result(end: Int) -> [Float]? {
        slot.withLockIfAvailable { $0.end == end ? $0.scores : nil } ?? nil
    }

    /// Only at process exit. A final comparison must not race native library teardown.
    static func shutDown() {
        accepting.withLock { $0 = false }
        queue.sync {}
    }
}
