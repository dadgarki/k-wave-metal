//
//  SimConfig.swift
//  Codable description of everything the user can edit: grid, medium layers, sources,
//  display settings. Converted to a KWSessionConfig (bridge) by makeSessionConfig().
//

import Foundation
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

        // Sources.
        var p0: [Float]? = nil
        var pressureIndices: [UInt64] = []
        var pressureSignal: [Float] = []
        var pressureAdditive = true

        for source in sources {
            let center = SIMD3<Int>(Int(source.position.x * Float(n - 1)),
                                    Int(source.position.y * Float(n - 1)),
                                    Int(source.position.z * Float(n - 1)))
            switch source.kind {
            case .pressureBall:
                if p0 == nil { p0 = [Float](repeating: 0, count: cellCount) }
                Self.stampBall(into: &p0!, n: n, center: center,
                               radius: source.radius, value: Float(source.amplitude))
            case .toneBurstDisc:
                // Only the first tone-burst source drives the shared signal (k-Wave has one
                // pressure-source signal); its disc spans the plane z = center.z.
                guard pressureIndices.isEmpty else { continue }
                pressureIndices = Self.discIndices(n: n, center: center, radius: source.radius)
                pressureSignal = Self.toneBurst(frequencyMHz: source.frequencyMHz,
                                                cycles: source.cycles,
                                                amplitude: source.amplitude,
                                                dt: dt, maxSteps: min(nt, 4000))
                pressureAdditive = source.additive
            }
        }

        if let p0 { config.p0Field = p0.withUnsafeBufferPointer { Data(buffer: $0) } }
        if !pressureIndices.isEmpty {
            config.pressureSourceIndices = pressureIndices.withUnsafeBufferPointer { Data(buffer: $0) }
            config.pressureSourceSignal = pressureSignal.withUnsafeBufferPointer { Data(buffer: $0) }
            config.pressureSourceMode = pressureAdditive ? 2 : 0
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

    static func stampBall(into field: inout [Float], n: Int, center: SIMD3<Int>,
                          radius: Double, value: Float) {
        let r = Int(radius.rounded(.up))
        let r2 = radius * radius
        for dz in -r...r {
            let z = center.z + dz
            guard z >= 0 && z < n else { continue }
            for dy in -r...r {
                let y = center.y + dy
                guard y >= 0 && y < n else { continue }
                for dxi in -r...r {
                    let x = center.x + dxi
                    guard x >= 0 && x < n else { continue }
                    if Double(dxi * dxi + dy * dy + dz * dz) <= r2 {
                        field[x + n * (y + n * z)] = value
                    }
                }
            }
        }
    }

    /// 1-based linear indices of a disc in the plane z = center.z.
    static func discIndices(n: Int, center: SIMD3<Int>, radius: Double) -> [UInt64] {
        var indices: [UInt64] = []
        let r = Int(radius.rounded(.up))
        let r2 = radius * radius
        let z = min(max(center.z, 0), n - 1)
        for dy in -r...r {
            let y = center.y + dy
            guard y >= 0 && y < n else { continue }
            for dxi in -r...r {
                let x = center.x + dxi
                guard x >= 0 && x < n else { continue }
                if Double(dxi * dxi + dy * dy) <= r2 {
                    indices.append(UInt64(1 + x + n * (y + n * z)))
                }
            }
        }
        return indices.sorted()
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
