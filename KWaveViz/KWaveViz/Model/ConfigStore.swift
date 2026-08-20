//
//  ConfigStore.swift
//  Single-JSON-document persistence in Application Support, saved debounced.
//

import Foundation

enum ConfigStore {
    /// Application Support is the app's own container on iOS but the user's shared
    /// ~/Library/Application Support on a (non-sandboxed) Mac, so scope a subdirectory
    /// rather than writing config.json at its top level.
    private static var url: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask)[0]
            .appendingPathComponent("KWaveViz", isDirectory: true)
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base.appendingPathComponent("config.json")
    }

    /// Where builds before the KWaveViz subdirectory wrote the config.
    private static var legacyURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("config.json")
    }

    private static var pendingSave: DispatchWorkItem?

    static func load() -> SimConfig? {
        var data = try? Data(contentsOf: url)
        if data == nil, let legacy = try? Data(contentsOf: legacyURL) {
            // One-time migration from the pre-subdirectory location.
            try? legacy.write(to: url, options: .atomic)
            try? FileManager.default.removeItem(at: legacyURL)
            data = legacy
        }
        guard let data else { return nil }
        return try? JSONDecoder().decode(SimConfig.self, from: data)
    }

    static func save(_ config: SimConfig) {
        pendingSave?.cancel()
        if let data = try? JSONEncoder().encode(config) {
            try? data.write(to: url, options: .atomic)
        }
    }

    static func saveDebounced(_ config: SimConfig) {
        pendingSave?.cancel()
        let work = DispatchWorkItem { save(config) }
        pendingSave = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.0, execute: work)
    }
}
