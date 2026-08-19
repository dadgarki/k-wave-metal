//
//  main.swift
//  Minimal command-line exerciser of the KWaveKit package (also used to debug autorelease
//  behavior outside XCTest). Creates a small session, steps it, prints the field maximum.
//

import Foundation
import KWaveKit

func makeConfig(n: Int) -> KWSessionConfig {
    let config = KWSessionConfig()
    config.nx = UInt32(n)
    config.ny = UInt32(n)
    config.nz = UInt32(n)
    config.dx = 1e-4
    config.dt = 1e-8
    config.nt = 200
    config.c0 = 1500
    config.rho0 = 1000
    config.absorbing = 0
    config.bOnA = 0

    var p0 = [Float](repeating: 0, count: n * n * n)
    let c = Float(n) / 2
    for z in 0..<n {
        for y in 0..<n {
            for x in 0..<n {
                let r2 = (Float(x) - c) * (Float(x) - c)
                       + (Float(y) - c) * (Float(y) - c)
                       + (Float(z) - c) * (Float(z) - c)
                p0[x + n * (y + n * z)] = 1e5 * exp(-r2 / 18)
            }
        }
    }
    config.p0Field = p0.withUnsafeBufferPointer { Data(buffer: $0) }
    return config
}

let n = 64
var bridge: KWSessionBridge?

try autoreleasepool {
    bridge = try KWSessionBridge(config: makeConfig(n: n), accumulatePMax: true)
    print("A: session created")
    _ = bridge!.step(by: 3)
    print("A: stepped 3")
}
print("A popped OK (bridge still alive)")

autoreleasepool {
    let field = UnsafeBufferPointer(start: bridge!.pressureHostPointer, count: n * n * n)
    var maxAbs: Float = 0
    for v in field { maxAbs = max(maxAbs, abs(v)) }
    print("B: max|p| after 3 steps: \(maxAbs)")
}
print("B popped OK")

autoreleasepool {
    bridge = nil
    print("C: session destroyed")
}
print("C popped OK")
