import CoreML
import Testing
@testable import CleanMyMic

@Test func aMissingComparisonImmediatelyStopsRecovery() throws {
    // A steady tone, followed by a mic fade and a much deeper cleanup mask.
    // Simulate confident predictions so the policy is already lifting audio
    // when a late comparison invalidates the match.
    func spectrum(_ amplitude: Float, mask: Float) throws -> Spectra {
        var x = [Float](repeating: 0, count: bins * 2)
        x[6] = amplitude
        var state = [String: MLMultiArray]()
        for (key, count) in ["h_enc_d": 256, "h_enc_g": 256, "g_bb": 1, "w_res": 1, "g_erb": 32, "g_bin": 97] {
            let array = try MLMultiArray(shape: [NSNumber(value: count)], dataType: .float32)
            let value = NSNumber(value: key.hasPrefix("g_") ? mask - 1 : 0)
            for i in 0..<count { array[i] = value }
            state[key] = array
        }
        return Spectra(x: x, y: x.map { $0 * mask }, state: state, erb: Array(repeating: 0, count: bins))
    }
    let clear = try spectrum(48, mask: 1)
    let faint = try spectrum(8, mask: 0.1)
    let speech = [Float](repeating: 1, count: 9)
    let match = [Float](repeating: 1, count: 14)
    let decision: [Float] = [1, 1, 1]
    var policy = RecoveryPolicy(edges: (0...16).map { $0 * bins / 16 })
    for t in 0..<80 {
        let frame = t < 40 ? clear : faint
        let y = policy.apply(frame, speech, match, decision, t)
        if t < 40 { #expect(y == clear.accepted) }
        if t == 79 { #expect(y[6] > faint.accepted[6] * 2) }
    }
    for missing in [3, 13] {
        var scores = match
        scores[missing] = 0
        #expect(policy.apply(faint, speech, scores, decision, 80) == faint.accepted)
    }
}

@Test func damagedControllerWeightsFailClosed() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    try Data(repeating: 0, count: 348632).write(to: url)
    #expect(RecoveryWeights(url) == nil)
}
