// Lightweight rotating event log for diagnosing device switches, stalls, and routing decisions.
// Never logs audio samples, speech content, or user data — only device metadata, timings, and errors.
import Foundation
import os

nonisolated final class AppLog: @unchecked Sendable {
    static let defaultDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/CleanMyMic", isDirectory: true)
    static let defaultFileURL: URL = defaultDirectory.appendingPathComponent("cleanmymic.log")

    static let shared: AppLog = {
        let name = ProcessInfo.processInfo.processName.lowercased()
        let inTests = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil
            || name.contains("xctest")
            || name.contains("testing-helper")
        return AppLog(fileURL: inTests ? nil : defaultFileURL)
    }()

    private let osLogger = Logger(subsystem: "dev.vaze.CleanMyMic", category: "runtime")
    private let queue = DispatchQueue(label: "CleanMyMic.log", qos: .utility)
    private let fileURL: URL?
    private let maxBytes: Int
    private let formatter: ISO8601DateFormatter

    init(fileURL: URL?, maxBytes: Int = 1_048_576) {
        self.fileURL = fileURL
        self.maxBytes = maxBytes
        let df = ISO8601DateFormatter()
        df.timeZone = .current
        df.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        self.formatter = df
    }

    func info(_ category: String, _ message: String) { write(level: "INFO", category: category, message: message) }
    func warn(_ category: String, _ message: String) { write(level: "WARN", category: category, message: message) }
    func error(_ category: String, _ message: String) { write(level: "ERROR", category: category, message: message) }

    /// Waits for pending writes (used in tests and right before process exit).
    func flush() { queue.sync {} }

    private func write(level: String, category: String, message: String) {
        switch level {
        case "ERROR": osLogger.error("[\(category, privacy: .public)] \(message, privacy: .public)")
        case "WARN": osLogger.warning("[\(category, privacy: .public)] \(message, privacy: .public)")
        default: osLogger.info("[\(category, privacy: .public)] \(message, privacy: .public)")
        }
        guard let fileURL else { return }
        let now = Date()
        queue.async { [self] in
            append(line: "\(formatter.string(from: now)) [\(level)] [\(category)] \(message)\n", to: fileURL)
        }
    }

    private func append(line: String, to url: URL) {
        let fm = FileManager.default
        let dir = url.deletingLastPathComponent()
        if !fm.fileExists(atPath: dir.path) {
            try? fm.createDirectory(at: dir, withIntermediateDirectories: true)
        }
        if let attrs = try? fm.attributesOfItem(atPath: url.path),
           let size = attrs[.size] as? NSNumber,
           size.intValue >= maxBytes {
            let backup = URL(fileURLWithPath: url.path + ".1")
            try? fm.removeItem(at: backup)
            try? fm.moveItem(at: url, to: backup)
        }
        guard let data = line.data(using: .utf8) else { return }
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: data)
            return
        }
        if let handle = try? FileHandle(forWritingTo: url) {
            defer { try? handle.close() }
            _ = try? handle.seekToEnd()
            try? handle.write(contentsOf: data)
        }
    }
}

/// Formats a Core Audio transport FourCC (e.g. `usb `, `blue`, `bltn`) for concise log lines.
nonisolated func transportTag(_ transport: UInt32?) -> String {
    guard let v = transport, v != 0 else { return "none" }
    let bytes = [UInt8((v >> 24) & 0xff), UInt8((v >> 16) & 0xff), UInt8((v >> 8) & 0xff), UInt8(v & 0xff)]
    if bytes.allSatisfy({ $0 >= 32 && $0 <= 126 }), let s = String(bytes: bytes, encoding: .ascii) {
        return s.trimmingCharacters(in: .whitespaces)
    }
    return String(format: "0x%08x", v)
}

nonisolated func deviceSummary(_ device: AudioDevice?) -> String {
    guard let device else { return "none" }
    return "\(device.id)(\(device.name), \(transportTag(device.transport)))"
}
