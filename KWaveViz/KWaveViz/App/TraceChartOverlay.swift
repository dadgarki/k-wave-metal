//
//  TraceChartOverlay.swift
//  Live pressure-vs-time chart at the probe point. Samples are one per batch (interval =
//  batch size × dt), which the caption discloses.
//

import Charts
import SwiftUI

struct TraceChartOverlay: View {
    let store: SimulationStore

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Probe (batch-sampled)")
                .font(.caption)
                .foregroundStyle(.secondary)
            Chart(Array(store.traceSamples.enumerated()), id: \.offset) { _, sample in
                LineMark(x: .value("t (µs)", sample.time * 1e6),
                         y: .value("p (Pa)", sample.pressure))
                .interpolationMethod(.monotone)
            }
            .chartXAxisLabel("µs")
            .chartYAxisLabel("Pa")
        }
        .padding(10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
    }
}
