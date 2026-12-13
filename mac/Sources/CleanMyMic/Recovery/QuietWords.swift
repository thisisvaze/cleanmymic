import CoreML

/// One continuous stretch of cleaned speech. The comparison sees at most the
/// last 800 ms of input. It never delays the outgoing audio for a result.
nonisolated final class QuietWords {
    private let resources: RecoveryResources
    private var controller, verifier: Recurrent
    private var policy: RecoveryPolicy
    private let matcher = Matcher()
    private var t = 0
    private var input = Delay(2, [Float](repeating: 0, count: 2 * bins))
    private var acoustic = Acoustics()
    private var mic = OverlapAdd(), base = OverlapAdd(), relaxed = OverlapAdd()
    private var window = [AudioSlice]()
    private var bands = [Float](), decision = [Float]()
    private var scores = [Float](repeating: 0, count: 14)
    private var expected = -1, received = -1

    static func supports(_ engine: Enhancer) -> Bool {
        let s = engine.state
        return engine.look == 2 && engine.c == 1 && s["g_erb"]?.count == 32
            && s["g_bb"]?.count == 1 && s["w_res"]?.count == 1 && s["g_bin"] != nil
            && (s["h_enc_d"]?.count ?? 0) + (s["h_enc_g"]?.count ?? 0) == 512
            && s["h_enc_d"] != nil && s["h_enc_g"] != nil
    }

    init(_ resources: RecoveryResources) {
        self.resources = resources
        controller = resources.weights.controller
        verifier = resources.weights.verifier
        policy = RecoveryPolicy(edges: resources.weights.edges)
        window.reserveCapacity(80)
    }

    func process(_ x: [Float], _ y: [Float], engine: Enhancer) -> [Float] {
        defer { t += 1 }
        let weights = resources.weights
        let f = Spectra(x: input.push(x), y: y, state: engine.state, erb: weights.erb)
        if window.count == 80 { window.removeFirst() }
        window.append(AudioSlice(mic: mic.synth(f.mic, engine: engine),
                                 accepted: base.synth(f.accepted, engine: engine),
                                 relaxed: relaxed.synth(f.relaxed, engine: engine)))
        if t >= 79 && (t - 79).isMultiple(of: 15) {
            matcher.submit(window, end: t + 1, resources: resources)
        }
        if let features = acoustic.update(f, edges: weights.edges, engine: engine, tick: t.isMultiple(of: 5)) {
            // Every 50 ms, allow one tick for the independent comparison.
            // A missing, late or superseded result cannot authorize a gain.
            let end = t - 5
            if end >= 80 && (end - 80).isMultiple(of: 15) { expected = end }
            if expected != received {
                if let result = matcher.result(end: expected) {
                    scores = result
                    received = expected
                } else {
                    scores = [Float](repeating: 0, count: 14)
                }
            }
            bands = controller.predict(features + scores.prefix(6))
            decision = verifier.predict(Array(features.prefix(119)) + bands + scores)
        }
        return policy.apply(f, bands, scores, decision, t)
    }
}
