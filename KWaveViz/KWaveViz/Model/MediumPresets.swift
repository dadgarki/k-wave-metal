//
//  MediumPresets.swift
//  Built-in medium configurations.
//

import Foundation

enum MediumPresets {
    static let water: [MediumLayer] = [
        MediumLayer(name: "Water", thickness: 1.0, c0: 1500, rho0: 1000, alpha: 0),
    ]

    static let waterAbsorbing: [MediumLayer] = [
        MediumLayer(name: "Water (absorbing)", thickness: 1.0, c0: 1500, rho0: 1000, alpha: 0.75),
    ]

    /// A crude transcranial stack along z: water standoff, skull-like layer, brain-like bulk.
    static let transcranial: [MediumLayer] = [
        MediumLayer(name: "Water",  thickness: 0.25, c0: 1500, rho0: 1000, alpha: 0),
        MediumLayer(name: "Skull",  thickness: 0.10, c0: 2800, rho0: 1900, alpha: 8),
        MediumLayer(name: "Brain",  thickness: 0.65, c0: 1560, rho0: 1040, alpha: 0.6),
    ]

    static let all: [(name: String, layers: [MediumLayer])] = [
        ("Water", water),
        ("Absorbing water", waterAbsorbing),
        ("Transcranial (water/skull/brain)", transcranial),
    ]
}
