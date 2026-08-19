//
//  SimConfig.swift
//  Codable description of everything the user can edit: grid, medium layers, sources,
//  display settings. Converted to a KWSessionConfig (bridge) by makeSessionConfig().
//

import Foundation
import KWaveKit
import simd

/// One horizontal (z-stacked) medium layer.
struct MediumLayer: Codable, Equatable, Identifiable {
    var id = UUID()
    var name: String
    /// Fraction of the z extent this layer occupies (normalized against siblings).
    var thickness: Double
    var c0: Double      // m/s
    var rho0: Double    // kg/m^3
    var alpha: Double   // dB/(MHz^y cm)
}

enum SourceKind: String, Codable, CaseIterable {
    case pressureBall = "Pressure ball (p0)"
    case toneBurstDisc = "Tone-burst disc"
}

struct SourceConfig: Codable, Equatable, Identifiable {
    var id = UUID()
    var kind: SourceKind = .pressureBall
    /// Normalized position in the grid, each component in [0, 1].
    var position: SIMD3<Float> = SIMD3(0.5, 0.5, 0.25)
    /// Radius in grid cells.
    var radius: Double = 4
    /// Gaussian smoothing sigma in cells (edge softness of the ball; z-thickness of the
    /// disc). Lower values sharpen the source but reintroduce axis-streak artifacts.
    var smoothing: Double = 1.5
    /// Pa for pressure sources.
    var amplitude: Double = 1e5
    /// MHz, tone-burst sources only.
    var frequencyMHz: Double = 1.0
    /// Cycles in the burst envelope.
    var cycles: Double = 5
    /// true = additive source (with k-space correction), false = dirichlet.
    var additive: Bool = true
}

struct DisplayConfig: Codable, Equatable {
    var gain: Double = 1.0            // multiplied into tanh(p * gain / pref)
    var gamma: Double = 0.8
    var density: Double = 0.6         // 0 disables the volume term
    var sliceEnabled: [Bool] = [false, false, true]
    var sliceOffsets: [Double] = [0.5, 0.5, 0.5]
    var showPMax: Bool = false
}

struct SimConfig: Codable, Equatable {
    /// Cubic grid edge length.
    var gridSize: Int = 128
    /// Grid spacing [m].
    var dx: Double = 1e-4
    /// CFL number used to derive dt.
    var cfl: Double = 0.3
    /// Simulation step cap.
    var nt: Int = 100_000
    var layers: [MediumLayer] = MediumPresets.water
    var sources: [SourceConfig] = [SourceConfig()]
    var display = DisplayConfig()

    var maxSoundSpeed: Double { layers.map(\.c0).max() ?? 1500 }
    var dt: Double { cfl * dx / maxSoundSpeed }
    var isHomogeneous: Bool {
        layers.count == 1 || layers.allSatisfy {
            $0.c0 == layers[0].c0 && $0.rho0 == layers[0].rho0 && $0.alpha == layers[0].alpha
        }
    }
    /// Fields that change the physics (a change requires a session rebuild).
    struct PhysicsKey: Equatable {
        let gridSize: Int; let dx: Double; let cfl: Double
        let layers: [MediumLayer]; let sources: [SourceConfig]
    }
    var physicsKey: PhysicsKey {
        PhysicsKey(gridSize: gridSize, dx: dx, cfl: cfl, layers: layers, sources: sources)
    }
}

// MARK: - Session-config construction

extension SimConfig {
    /// Build the bridge config: scalar or layered medium fields plus source geometry/signals.
    func makeSessionConfig() -> KWSessionConfig {
        let n = gridSize
        let cellCount = n * n * n
        let config = KWSessionConfig()
        config.nx = UInt32(n); config.ny = UInt32(n); config.nz = UInt32(n)
        config.dx = Float(dx)
        config.dt = Float(dt)
        config.nt = UInt32(nt)

        let anyAbsorption = layers.contains { $0.alpha > 0 }
        config.absorbing = anyAbsorption ? 1 : 0
        config.alphaPower = 1.5
        config.bOnA = 0

        if isHomogeneous {
            config.c0 = Float(layers[0].c0)
            config.rho0 = Float(layers[0].rho0)
            config.alphaCoeff = Float(layers[0].alpha)
        } else {
            let fields = Self.layeredFields(layers: layers, n: n)
            config.c0Field = fields.c0
            config.rho0Field = fields.rho0
            config.rho0SgxField = fields.rho0      // z-layered: x/y staggering is identity
            config.rho0SgyField = fields.rho0
            config.rho0SgzField = fields.rho0Sgz
            if anyAbsorption { config.alphaField = fields.alpha }
            // Scalars still describe the background for logging/reference values.
            config.c0 = Float(layers[0].c0)
            config.rho0 = Float(layers[0].rho0)
            config.alphaCoeff = Float(layers[0].alpha)
        }

        // Sources. Both kinds are band-limited before injection: a hard-edged (let alone
        // 1-cell) source is a spectral delta on the Fourier grid and produces sinc side
        // lobes streaking along the axes (MATLAB k-Wave smooths p0 by default for the same
        // reason). p0 balls get a Gaussian profile; disc signals get a raised-cosine
        // aperture taper via per-point signals.
        var p0: [Float]? = nil
        var pressureIndices: [UInt64] = []
        var pressureSignal: [Float] = []
        var pressureAdditive = true
        var pressureMany = false

        for source in sources {
            let center = SIMD3<Int>(Int(source.position.x * Float(n - 1)),
                                    Int(source.position.y * Float(n - 1)),
                                    Int(source.position.z * Float(n - 1)))
            switch source.kind {
            case .pressureBall:
                if p0 == nil { p0 = [Float](repeating: 0, count: cellCount) }
                Self.stampGaussianBall(into: &p0!, n: n, center: center,
                                       radius: source.radius,
                                       sigma: max(source.smoothing, 0.5),
                                       value: Float(source.amplitude))
            case .toneBurstDisc:
                // Only the first tone-burst source drives the shared signal (k-Wave has one
                // pressure-source signal); its disc spans the plane z = center.z.
                guard pressureIndices.isEmpty else { continue }
                let disc = Self.taperedDisc(n: n, center: center, radius: source.radius,
                                            sigmaZ: max(source.smoothing, 0.5))
                guard !disc.isEmpty else { continue }
                pressureIndices = disc.map(\.index)
                let base = Self.toneBurst(frequencyMHz: source.frequencyMHz,
                                          cycles: source.cycles,
                                          amplitude: source.amplitude,
                                          dt: dt, maxSteps: min(nt, 4000))
                // Point-major per step: signal[point + nPoints * step].
                pressureSignal = [Float](repeating: 0, count: disc.count * base.count)
                for step in 0..<base.count {
                    for (point, element) in disc.enumerated() {
                        pressureSignal[point + disc.count * step] = base[step] * element.weight
                    }
                }
                pressureMany = true
                pressureAdditive = source.additive
            }
        }

        if let p0 { config.p0Field = p0.withUnsafeBufferPointer { Data(buffer: $0) } }
        if !pressureIndices.isEmpty {
            config.pressureSourceIndices = pressureIndices.withUnsafeBufferPointer { Data(buffer: $0) }
            config.pressureSourceSignal = pressureSignal.withUnsafeBufferPointer { Data(buffer: $0) }
            config.pressureSourceMode = pressureAdditive ? 2 : 0
            config.pressureSourceMany = pressureMany
        }
        return config
    }

    // MARK: Field builders

    static func layeredFields(layers: [MediumLayer], n: Int)
        -> (c0: Data, rho0: Data, rho0Sgz: Data, alpha: Data) {
        let total = max(layers.map(\.thickness).reduce(0, +), 1e-9)
        // Per-z-plane values.
        var c0z = [Float](repeating: 1500, count: n)
        var rhoz = [Float](repeating: 1000, count: n)
        var alphaz = [Float](repeating: 0, count: n)
        var z0 = 0
        for layer in layers {
            let z1 = min(n, z0 + Int((layer.thickness / total * Double(n)).rounded()))
            for z in z0..<max(z1, z0) {
                c0z[z] = Float(layer.c0); rhoz[z] = Float(layer.rho0); alphaz[z] = Float(layer.alpha)
            }
            z0 = z1
        }
        if z0 < n { for z in z0..<n { c0z[z] = c0z[max(z0 - 1, 0)]; rhoz[z] = rhoz[max(z0 - 1, 0)]; alphaz[z] = alphaz[max(z0 - 1, 0)] } }

        let planeCount = n * n
        var c0 = [Float](repeating: 0, count: planeCount * n)
        var rho0 = [Float](repeating: 0, count: planeCount * n)
        var rho0Sgz = [Float](repeating: 0, count: planeCount * n)
        var alpha = [Float](repeating: 0, count: planeCount * n)
        for z in 0..<n {
            let rhoStaggered = 0.5 * (rhoz[z] + rhoz[min(z + 1, n - 1)])
            for i in 0..<planeCount {
                let index = z * planeCount + i
                c0[index] = c0z[z]; rho0[index] = rhoz[z]
                rho0Sgz[index] = rhoStaggered; alpha[index] = alphaz[z]
            }
        }
        func data(_ a: [Float]) -> Data { a.withUnsafeBufferPointer { Data(buffer: $0) } }
        return (data(c0), data(rho0), data(rho0Sgz), data(alpha))
    }

    /// Stamp a band-limited pressure ball: a flat core of `radius` cells with a Gaussian
    /// skirt of the given sigma (edge softness), truncated at radius + 5 sigma. A binary
    /// ball puts energy at all spatial frequencies and rings along the grid axes.
    static func stampGaussianBall(into field: inout [Float], n: Int, center: SIMD3<Int>,
                                  radius: Double, sigma: Double, value: Float) {
        let cutoff = Int((radius + 5 * sigma).rounded(.up))
        let twoSigma2 = 2 * sigma * sigma
        for dz in -cutoff...cutoff {
            let z = center.z + dz
            guard z >= 0 && z < n else { continue }
            for dy in -cutoff...cutoff {
                let y = center.y + dy
                guard y >= 0 && y < n else { continue }
                for dxi in -cutoff...cutoff {
                    let x = center.x + dxi
                    guard x >= 0 && x < n else { continue }
                    let distance = Double(dxi * dxi + dy * dy + dz * dz).squareRoot()
                    let overshoot = Swift.max(distance - radius, 0)
                    let contribution = value * Float(exp(-overshoot * overshoot / twoSigma2))
                    let index = x + n * (y + n * z)
                    // max keeps the amplitude slider meaning "peak" when sources overlap.
                    field[index] = Swift.max(field[index], contribution)
                }
            }
        }
    }

    /// Disc source points centered on the plane z = center.z: raised-cosine aperture taper
    /// in-plane (weight 1 at the center, smoothly 0 at the rim) and a Gaussian profile of
    /// the given sigma across z, so the aperture is band-limited in all three dimensions -
    /// a single-cell-thick driven plane is a spatial delta in z and streaks along that axis.
    static func taperedDisc(n: Int, center: SIMD3<Int>, radius: Double,
                            sigmaZ: Double) -> [(index: UInt64, weight: Float)] {
        var disc: [(index: UInt64, weight: Float)] = []
        let r = Int(radius.rounded(.up))
        let zCutoff = Int((3 * sigmaZ).rounded(.up))
        let twoSigmaZ2 = 2 * sigmaZ * sigmaZ
        for dz in -zCutoff...zCutoff {
            let z = center.z + dz
            guard z >= 0 && z < n else { continue }
            let zWeight = exp(-Double(dz * dz) / twoSigmaZ2)
            for dy in -r...r {
                let y = center.y + dy
                guard y >= 0 && y < n else { continue }
                for dxi in -r...r {
                    let x = center.x + dxi
                    guard x >= 0 && x < n else { continue }
                    let distance = Double(dxi * dxi + dy * dy).squareRoot()
                    guard distance <= radius else { continue }
                    let radial = 0.5 * (1 + cos(.pi * distance / max(radius, 1e-9)))
                    disc.append((UInt64(1 + x + n * (y + n * z)), Float(radial * zWeight)))
                }
            }
        }
        return disc.sorted { $0.index < $1.index }
    }

    static func toneBurst(frequencyMHz: Double, cycles: Double, amplitude: Double,
                          dt: Double, maxSteps: Int) -> [Float] {
        let frequency = frequencyMHz * 1e6
        let burstDuration = cycles / frequency
        let steps = min(maxSteps, Int((3 * burstDuration / dt).rounded(.up)))
        var signal = [Float](repeating: 0, count: max(steps, 1))
        for i in 0..<signal.count {
            let t = Double(i) * dt
            let envelope = exp(-pow((t - burstDuration) / (burstDuration / 2), 2))
            signal[i] = Float(amplitude * envelope * sin(2 * .pi * frequency * t))
        }
        return signal
    }
}
