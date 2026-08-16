//
//  ContentView.swift
//  Sidebar (controls) + Metal viewport with HUD and trace overlay.
//

import SwiftUI

struct ContentView: View {
    @Bindable var store: SimulationStore
    @State private var mode: InteractionMode = .view

    var body: some View {
        NavigationSplitView {
            SidebarView(store: store)
                .navigationTitle("k-Wave")
        } detail: {
            ZStack(alignment: .topLeading) {
                MetalView(store: store, mode: $mode)
                    .ignoresSafeArea()

                hud
                    .padding(12)

                VStack {
                    Spacer()
                    HStack(alignment: .bottom) {
                        Spacer()
                        if store.probePosition != nil {
                            TraceChartOverlay(store: store)
                                .frame(width: 380, height: 200)
                                .padding(12)
                        }
                    }
                }
            }
            .toolbar {
                ToolbarItemGroup(placement: .navigationBarTrailing) {
                    Picker("Mode", selection: $mode) {
                        ForEach(InteractionMode.allCases, id: \.self) { Text($0.rawValue) }
                    }
                    .pickerStyle(.segmented)
                    .frame(width: 160)

                    Button {
                        store.isRunning.toggle()
                    } label: {
                        Image(systemName: store.isRunning ? "pause.fill" : "play.fill")
                    }
                    .disabled(store.stats.state == .preparingPlans)

                    Button {
                        store.isRunning = false
                        store.reset()
                    } label: {
                        Image(systemName: "arrow.counterclockwise")
                    }
                }
            }
        }
    }

    private var hud: some View {
        VStack(alignment: .leading, spacing: 4) {
            switch store.stats.state {
            case .preparingPlans:
                Label("Preparing FFT plans…", systemImage: "hourglass")
            case .failed:
                Label("Simulation failed — see console", systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.red)
            case .finished:
                Label("Finished (\(store.stats.currentStep) steps)", systemImage: "checkmark.circle")
            default:
                Text("step \(store.stats.currentStep)   \(store.stats.stepsPerSecond, format: .number.precision(.fractionLength(0))) steps/s")
                Text("t = \(store.stats.simulatedTime * 1e6, format: .number.precision(.fractionLength(2))) µs   \(store.config.gridSize)³")
                    .foregroundStyle(.secondary)
                if store.stats.thermalWarning {
                    Label("Thermal throttling", systemImage: "thermometer.high")
                        .foregroundStyle(.orange)
                }
            }
        }
        .font(.system(.footnote, design: .monospaced))
        .padding(10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}
