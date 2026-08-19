//
//  SimulationController.swift
//  Owns the dedicated simulation thread: builds/rebuilds sessions, paces stepping in
//  auto-tuned batches, publishes field snapshots through the FieldPresenter, and samples
//  the probe trace. All UI-facing state is delivered on the main actor.
//

import Foundation
import KWaveKit
import Metal

struct SimStats {
    var state: SimState = .idle
    var stepsPerSecond: Double = 0
    var currentStep: Int = 0
    var simulatedTime: Double = 0
    var gridSize: Int = 0
    var thermalWarning: Bool = false
}

enum SimState: String {
    case idle, preparingPlans, running, paused, finished, failed
}

struct ProbeSample { let time: Double; let pressure: Float }

final class SimulationController {
    /// Snapshot textures and derived maps for the renderer.
    let presenter = FieldPresenter()

    /// Main-actor callbacks.
    var onStats: (@MainActor (SimStats) -> Void)?
    var onProbeSample: (@MainActor (ProbeSample) -> Void)?

    private let condition = NSCondition()
    private var thread: Thread?
    private var shouldRun = false
    private var shouldExit = false
    private var pendingConfig: SimConfig?
    private var pendingProbeIndex: Int? = nil
    private var probeIndex: Int? = nil

    private var bridge: KWSessionBridge?
    private var batchSize = 4
    private var batchCounter = 0
    private var stats = SimStats()

    /// Target wall time per batch; keeps the field refreshing ~10x/s while the camera
    /// renders at full rate from the published snapshot.
    private let targetBatchSeconds = 0.1

    func start() {
        guard thread == nil else { return }
        let thread = Thread { [weak self] in self?.threadMain() }
        thread.name = "kwave.simulation"
        thread.qualityOfService = .userInitiated
        self.thread = thread
        thread.start()
    }

    func apply(config: SimConfig) {
        condition.lock(); pendingConfig = config; condition.signal(); condition.unlock()
    }

    func setRunning(_ running: Bool) {
        condition.lock(); shouldRun = running; condition.signal(); condition.unlock()
    }

    func setProbe(index: Int?) {
        condition.lock(); pendingProbeIndex = index; probeIndexDirty = true; condition.signal(); condition.unlock()
    }
    private var probeIndexDirty = false

    func shutdown() {
        condition.lock(); shouldExit = true; condition.signal(); condition.unlock()
    }

    // MARK: - Simulation thread

    private func threadMain() {
        while true {
            var config: SimConfig?
            var run = false
            condition.lock()
            while !shouldExit && pendingConfig == nil && !(shouldRun && bridge != nil) && !probeIndexDirty {
                condition.wait()
            }
            if shouldExit { condition.unlock(); break }
            if probeIndexDirty { probeIndex = pendingProbeIndex; probeIndexDirty = false }
            config = pendingConfig; pendingConfig = nil
            run = shouldRun
            condition.unlock()

            if let config { rebuild(with: config) }
            if run, let bridge, !bridge.isFinished {
                runBatch(bridge)
            } else if run, bridge?.isFinished == true {
                publish(state: .finished)
                condition.lock(); shouldRun = false; condition.unlock()
            }
        }
        bridge = nil
    }

    private func rebuild(with config: SimConfig) {
        publish(state: .preparingPlans)
        bridge = nil                       // one session at a time: destroy before creating
        do {
            let sessionConfig = config.makeSessionConfig()
            let newBridge = try KWSessionBridge(config: sessionConfig, accumulatePMax: true)
            bridge = newBridge
            NSLog("KWaveViz: session ready, grid %d^3, dt %.3g", config.gridSize, config.dt)
            batchSize = 4
            stats.gridSize = config.gridSize
            stats.currentStep = 0
            stats.simulatedTime = 0
            try presenter.prepare(bridge: newBridge)
            publish(state: shouldRunLocked() ? .running : .paused)
        } catch {
            NSLog("KWaveViz: session rebuild failed: \(error.localizedDescription)")
            publish(state: .failed)
        }
    }

    private func runBatch(_ bridge: KWSessionBridge) {
        let started = CFAbsoluteTimeGetCurrent()
        let executed = bridge.step(by: UInt(batchSize))
        let elapsed = max(CFAbsoluteTimeGetCurrent() - started, 1e-4)

        // Zero steps without being finished means the solver threw (e.g. the iOS
        // Simulator's 31-buffer shader limit rejects the solver pipelines): stop retrying.
        if executed == 0 && !bridge.isFinished {
            NSLog("KWaveViz: solver cannot step on this device - stopping")
            publish(state: .failed)
            condition.lock(); shouldRun = false; condition.unlock()
            return
        }

        presenter.publish(bridge: bridge)

        if let probeIndex {
            let pressure = bridge.pressureHostPointer[probeIndex]
            let time = Double(bridge.currentStep) * Double(bridge.dt)
            let sample = ProbeSample(time: time, pressure: pressure)
            Task { @MainActor [onProbeSample] in onProbeSample?(sample) }
            batchSize = min(batchSize, 8)      // keep the trace reasonably dense
        }

        // Auto-tune the batch toward the target wall time.
        let stepsPerSecond = Double(executed) / elapsed
        let idealBatch = Int((stepsPerSecond * targetBatchSeconds).rounded())
        batchSize = min(max((batchSize + max(idealBatch, 1)) / 2, 1), 256)

        let thermal = ProcessInfo.processInfo.thermalState
        if thermal == .serious || thermal == .critical { batchSize = max(batchSize / 2, 1) }

        batchCounter += 1
        if batchCounter % 20 == 1 {
            let n = Int(bridge.gridDims.x)
            let center = bridge.pressureHostPointer[(n / 2) + n * ((n / 2) + n * (n / 2))]
            NSLog("KWaveViz: step %lu, %.0f steps/s, p(center)=%.4g",
                  bridge.currentStep, stepsPerSecond, center)
        }

        stats.state = .running
        stats.stepsPerSecond = stepsPerSecond
        stats.currentStep = Int(bridge.currentStep)
        stats.simulatedTime = Double(bridge.currentStep) * Double(bridge.dt)
        stats.thermalWarning = (thermal == .serious || thermal == .critical)
        let snapshot = stats
        Task { @MainActor [onStats] in onStats?(snapshot) }
    }

    private func publish(state: SimState) {
        stats.state = state
        let snapshot = stats
        Task { @MainActor [onStats] in onStats?(snapshot) }
    }

    private func shouldRunLocked() -> Bool {
        condition.lock(); defer { condition.unlock() }
        return shouldRun
    }
}
