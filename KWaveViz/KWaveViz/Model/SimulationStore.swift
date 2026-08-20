//
//  SimulationStore.swift
//  Main-actor app state: the editable config, live stats, probe trace, and the glue to the
//  SimulationController (which owns the background simulation thread).
//

import Foundation
import Observation
import simd

@Observable
@MainActor
final class SimulationStore {
    var config = SimConfig() {
        didSet { configChanged(oldValue: oldValue) }
    }
    private(set) var stats = SimStats()
    private(set) var traceSamples: [ProbeSample] = []
    var probePosition: SIMD3<Float>? {
        didSet { pushProbe() }
    }
    var isRunning = false {
        didSet { controller.setRunning(isRunning) }
    }

    let controller = SimulationController()
    private var rebuildTask: Task<Void, Never>?

    init() {
        config = ConfigStore.load() ?? SimConfig()
        controller.onStats = { [weak self] stats in self?.stats = stats }
        controller.onProbeSample = { [weak self] sample in
            guard let self else { return }
            traceSamples.append(sample)
            if traceSamples.count > 2000 { traceSamples.removeFirst(traceSamples.count - 2000) }
        }
        controller.start()
        controller.apply(config: config)
        // Headless smoke-test hook: KWVIZ_AUTORUN starts the simulation immediately.
        if ProcessInfo.processInfo.environment["KWVIZ_AUTORUN"] != nil {
            isRunning = true
        }
    }

    func reset() {
        traceSamples.removeAll()
        controller.apply(config: config)
    }

    func appBackgrounded() {
        controller.setRunning(false)
        ConfigStore.save(config)
    }

    func appForegrounded() {
        controller.setRunning(isRunning)
    }

    /// Flush pending config edits without touching the run state (macOS, where the
    /// simulation keeps going while the app is in the background).
    func persist() {
        ConfigStore.save(config)
    }

    private func configChanged(oldValue: SimConfig) {
        ConfigStore.saveDebounced(config)
        guard oldValue.physicsKey != config.physicsKey else { return }
        // Physics edits rebuild the session, debounced so slider drags don't thrash.
        rebuildTask?.cancel()
        rebuildTask = Task { [config] in
            try? await Task.sleep(for: .milliseconds(300))
            guard !Task.isCancelled else { return }
            traceSamples.removeAll()
            controller.apply(config: config)
        }
    }

    private func pushProbe() {
        traceSamples.removeAll()
        guard let position = probePosition else {
            controller.setProbe(index: nil)
            return
        }
        let n = config.gridSize
        let x = min(max(Int(position.x * Float(n - 1)), 0), n - 1)
        let y = min(max(Int(position.y * Float(n - 1)), 0), n - 1)
        let z = min(max(Int(position.z * Float(n - 1)), 0), n - 1)
        controller.setProbe(index: x + n * (y + n * z))
    }
}
