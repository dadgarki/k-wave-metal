//
//  ConfigStore.swift
//  Single-JSON-document persistence in Application Support, saved debounced.
//

import Foundation

enum ConfigStore {
    private static var url: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory,
                                            in: .userDomainMask)[0]
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base.appendingPathComponent("config.json")
    }

    private static var pendingSave: DispatchWorkItem?

    static func load() -> SimConfig? {
        guard let data = try? Data(contentsOf: url) else { return nil }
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
