// Inference only. Matches Controller and Verifier, including PyTorch's reset-gate order.
import Accelerate
import CryptoKit
import Foundation

nonisolated func verifiedData(_ url: URL, sha256: String) -> Data? {
    guard let data = try? Data(contentsOf: url),
          SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == sha256 else { return nil }
    return data
}

nonisolated struct Parameters {
    private var storage: ArraySlice<Float>

    init(_ data: Data) {
        storage = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }[...]
    }

    mutating func take(_ count: Int) -> [Float] {
        defer { storage.removeFirst(count) }
        return Array(storage.prefix(count))
    }

    var finished: Bool { storage.isEmpty }
}

private nonisolated struct Linear {
    let weight, bias: [Float]
    let count: Int

    init(_ p: inout Parameters, _ inputs: Int, _ outputs: Int) {
        count = inputs
        weight = p.take(inputs * outputs)
        bias = p.take(outputs)
    }

    func callAsFunction(_ x: [Float]) -> [Float] {
        precondition(x.count == count)
        var output = [Float](repeating: 0, count: bias.count)
        vDSP_mmul(weight, 1, x, 1, &output, 1, vDSP_Length(bias.count), 1, vDSP_Length(count))
        for i in output.indices { output[i] += bias[i] }
        return output
    }
}

private nonisolated func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

nonisolated struct Recurrent {
    private let center, scale: [Float]
    private let encode, input, hidden, output: Linear
    private var state: [Float]

    init(_ p: inout Parameters, inputs: Int, width: Int, memory: Int, outputs: Int) {
        center = p.take(inputs)
        scale = p.take(inputs)
        precondition(scale.allSatisfy { $0 > 0 })
        encode = Linear(&p, inputs, width)
        input = Linear(&p, width, 3 * memory)
        hidden = Linear(&p, memory, 3 * memory)
        output = Linear(&p, memory, outputs)
        state = [Float](repeating: 0, count: memory)
    }

    mutating func predict(_ values: [Float]) -> [Float] {
        precondition(values.count == center.count)
        var normalized = values
        for i in values.indices {
            normalized[i] = min(4, max(-4, (values[i] - center[i]) / scale[i]))
        }
        let x = input(encode(normalized).map { $0 * sigmoid($0) })
        let h = hidden(state)
        let n = state.count
        for i in state.indices {
            let reset = sigmoid(x[i] + h[i])
            let update = sigmoid(x[i + n] + h[i + n])
            let next = tanh(x[i + 2 * n] + reset * h[i + 2 * n])
            state[i] = next + update * (state[i] - next)
        }
        return output(state).map(sigmoid)
    }
}

nonisolated struct RecoveryWeights: Sendable {
    let filter: [Float]
    let erb, edges: [Int]
    let controller, verifier: Recurrent

    init?(_ url: URL) {
        // The dimensions below describe this exact little-endian float32 file.
        guard let data = verifiedData(url, sha256: "14a08fe6d159b43143a32b5f188b52d3de0d6c68cd1a49a5b066be6630f658e9"),
              data.count == 348632 else { return nil }
        var p = Parameters(data)
        guard p.take(5) == [202612, 1, 1, 1, 0] else { return nil }
        filter = p.take(61)
        erb = p.take(bins).map(Int.init)
        edges = p.take(17).map(Int.init)
        precondition(erb.allSatisfy { (0..<32).contains($0) })
        precondition(edges.first == 0 && edges.last == bins && edges == edges.sorted())
        controller = Recurrent(&p, inputs: 637, width: 80, memory: 48, outputs: 9)
        verifier = Recurrent(&p, inputs: 119 + 9 + 14, width: 48, memory: 32, outputs: 3)
        precondition(p.finished)
    }
}
