//
//  KWaveVizApp.swift
//  Entry point: builds the store, pauses simulation on background, keeps the screen awake
//  while running.
//

import SwiftUI

@main
struct KWaveVizApp: App {
    @State private var store = SimulationStore()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(store: store)
                .onChange(of: scenePhase) { _, phase in
                    switch phase {
                    case .active:
                        store.appForegrounded()
                    default:
                        store.appBackgrounded()
                    }
                }
                .onChange(of: store.isRunning) { _, running in
                    UIApplication.shared.isIdleTimerDisabled = running
                }
        }
    }
}
