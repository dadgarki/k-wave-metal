//
//  SidebarView.swift
//  Simulation, medium, source and display controls.
//

import SwiftUI

struct SidebarView: View {
    @Bindable var store: SimulationStore

    var body: some View {
        Form {
            Section("Simulation") {
                Picker("Grid", selection: $store.config.gridSize) {
                    ForEach([64, 96, 128, 160, 192], id: \.self) { Text("\($0)³").tag($0) }
                }
                // dx: log slider, 20 um .. 500 um.
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("dx")
                        Spacer()
                        Text("\(store.config.dx * 1e6, format: .number.precision(.fractionLength(0))) µm   (domain \(Double(store.config.gridSize) * store.config.dx * 1e3, format: .number.precision(.fractionLength(1))) mm)")
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: Binding(get: { log10(store.config.dx) },
                                          set: { store.config.dx = pow(10, $0) }),
                           in: log10(2e-5)...log10(5e-4))
                }
                // dt is set through the CFL number so the scheme stays stable for any
                // dx / sound-speed combination (dt = CFL * dx / c_max).
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("CFL (sets dt)")
                        Spacer()
                        Text("\(store.config.cfl, format: .number.precision(.fractionLength(2)))   →  dt \(store.config.dt * 1e9, format: .number.precision(.fractionLength(2))) ns")
                            .foregroundStyle(.secondary)
                    }
                    Slider(value: $store.config.cfl, in: 0.05...0.5)
                }
            }

            Section("Medium") {
                Picker("Preset", selection: presetBinding) {
                    ForEach(MediumPresets.all.map(\.name), id: \.self) { Text($0) }
                }
                ForEach($store.config.layers) { $layer in
                    DisclosureGroup(layer.name) {
                        sliderRow("c₀", value: $layer.c0, range: 1000...4000, unit: "m/s")
                        sliderRow("ρ₀", value: $layer.rho0, range: 500...2500, unit: "kg/m³")
                        sliderRow("α", value: $layer.alpha, range: 0...15, unit: "dB/MHz·cm")
                    }
                }
            }

            Section("Sources") {
                ForEach($store.config.sources) { $source in
                    DisclosureGroup(source.kind.rawValue) {
                        Picker("Type", selection: $source.kind) {
                            ForEach(SourceKind.allCases, id: \.self) { Text($0.rawValue) }
                        }
                        sliderRow("Radius", value: $source.radius, range: 1...20, unit: "cells")
                        sliderRow("Smoothing σ", value: $source.smoothing, range: 0.5...6, unit: "cells")
                        logSliderRow("Amplitude", value: $source.amplitude, range: 1e3...1e7, unit: "Pa")
                        if source.kind == .toneBurstDisc {
                            sliderRow("Frequency", value: $source.frequencyMHz, range: 0.2...5, unit: "MHz")
                            sliderRow("Cycles", value: $source.cycles, range: 1...20, unit: "")
                            Toggle("Additive", isOn: $source.additive)
                        }
                        positionRow($source)
                    }
                }
                Button("Add source") {
                    store.config.sources.append(SourceConfig(position: SIMD3(0.5, 0.5, 0.5)))
                }
                if store.config.sources.count > 1 {
                    Button("Remove last", role: .destructive) {
                        store.config.sources.removeLast()
                    }
                }
            }

            Section("Display") {
                sliderRow("Gain", value: $store.config.display.gain, range: 0.01...100, unit: "")
                sliderRow("Gamma", value: $store.config.display.gamma, range: 0.2...2, unit: "")
                sliderRow("Density", value: $store.config.display.density, range: 0...2, unit: "")
                Toggle("Peak-pressure view", isOn: $store.config.display.showPMax)
                ForEach(0..<3) { axis in
                    HStack {
                        Toggle(["X", "Y", "Z"][axis] + " slice",
                               isOn: $store.config.display.sliceEnabled[axis])
                            .frame(width: 130)
                        Slider(value: $store.config.display.sliceOffsets[axis], in: 0...1)
                            .disabled(!store.config.display.sliceEnabled[axis])
                    }
                }
            }

            Section("Probe") {
                if store.probePosition != nil {
                    Button("Clear probe") { store.probePosition = nil }
                } else {
                    Text("Switch to Probe mode and tap a slice.")
                        .foregroundStyle(.secondary)
                }
            }
        }
    }

    private var presetBinding: Binding<String> {
        Binding(
            get: {
                MediumPresets.all.first { $0.layers.map(\.name) == store.config.layers.map(\.name) }?.name
                    ?? MediumPresets.all[0].name
            },
            set: { name in
                if let preset = MediumPresets.all.first(where: { $0.name == name }) {
                    store.config.layers = preset.layers
                }
            })
    }

    private func sliderRow(_ label: String, value: Binding<Double>,
                           range: ClosedRange<Double>, unit: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                Spacer()
                Text("\(value.wrappedValue, format: .number.precision(.significantDigits(3))) \(unit)")
                    .foregroundStyle(.secondary)
            }
            Slider(value: value, in: range)
        }
    }

    private func logSliderRow(_ label: String, value: Binding<Double>,
                              range: ClosedRange<Double>, unit: String) -> some View {
        let logBinding = Binding(
            get: { log10(value.wrappedValue) },
            set: { value.wrappedValue = pow(10, $0) })
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                Spacer()
                Text("\(value.wrappedValue, format: .number.notation(.scientific).precision(.significantDigits(2))) \(unit)")
                    .foregroundStyle(.secondary)
            }
            Slider(value: logBinding, in: log10(range.lowerBound)...log10(range.upperBound))
        }
    }

    private func positionRow(_ source: Binding<SourceConfig>) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Position (drag in 3D view, or:)").font(.caption).foregroundStyle(.secondary)
            ForEach(0..<3) { axis in
                HStack {
                    Text(["x", "y", "z"][axis]).frame(width: 16)
                    Slider(value: Binding(
                        get: { Double(source.wrappedValue.position[axis]) },
                        set: { source.wrappedValue.position[axis] = Float($0) }), in: 0...1)
                }
            }
        }
    }
}
