//
//  KWaveVizApp.swift
//  Entry point: builds the store, handles the (platform-dependent) lifecycle, and keeps the
//  machine awake while a simulation is running.
//

import Foundation
import SwiftUI

@main
struct KWaveVizApp: App {
    @State private var store = SimulationStore()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            ContentView(store: store)
                .onChange(of: scenePhase) { _, phase in
                    #if os(macOS)
                    // A Mac keeps simulating while the app is not frontmost - there is no
                    // background-Metal restriction to work around, and long runs are the
                    // point. Just flush the config.
                    if phase != .active { store.persist() }
                    #else
                    // Metal work in the background terminates an iOS app, so pause instead.
                    switch phase {
                    case .active:
                        store.appForegrounded()
                    default:
                        store.appBackgrounded()
                    }
                    #endif
                }
                .onChange(of: store.isRunning) { _, running in
                    IdleSleep.disabled = running
                }
        }
        #if os(macOS)
        .defaultSize(width: 1280, height: 820)
        #endif
    }
}

/// Keeps the device from going to sleep mid-simulation.
@MainActor
enum IdleSleep {
    #if os(macOS)
    private static var activity: NSObjectProtocol?
    #endif

    static var disabled = false {
        didSet {
            guard disabled != oldValue else { return }
            #if os(macOS)
            if disabled {
                activity = ProcessInfo.processInfo.beginActivity(
                    options: [.userInitiated, .idleSystemSleepDisabled],
                    reason: "Running a k-Wave simulation")
            } else if let activity {
                ProcessInfo.processInfo.endActivity(activity)
                Self.activity = nil
            }
            #else
            UIApplication.shared.isIdleTimerDisabled = disabled
            #endif
        }
    }
}
