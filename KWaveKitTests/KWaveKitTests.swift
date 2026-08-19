//
//  KWaveKitTests.swift
//  Smoke test of the SwiftPM product: creates a real session (which exercises device
//  selection, the runtime MSL compile of the solver kernels, and VkFFT plan generation),
//  steps it, and checks the field is live and finite. Numerical agreement with the CLI is
//  covered separately by the CMake kwave-session-test target.
//

import XCTest
import KWaveKit

final class KWaveKitTests: XCTestCase {

    func testHomogeneousP0BallSession() throws {
        let n = 64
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

        // Gaussian p0 ball in the center.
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

        let bridge = try KWSessionBridge(config: config, accumulatePMax: true)

        let executed = bridge.step(by: 50)
        XCTAssertEqual(executed, 50)
        XCTAssertEqual(bridge.currentStep, 50)
        XCTAssertFalse(bridge.isFinished)

        // The wave must have left the center and the field must be finite everywhere.
        let field = UnsafeBufferPointer(start: bridge.pressureHostPointer, count: n * n * n)
        var maxAbs: Float = 0
        for value in field {
            XCTAssertTrue(value.isFinite, "non-finite pressure in the field")
            maxAbs = max(maxAbs, abs(value))
        }
        XCTAssertGreaterThan(maxAbs, 1e2, "field looks dead - kernels did not run")
        XCTAssertLessThan(maxAbs, 1e6, "field blew up")

        let center = field[n / 2 + n * (n / 2 + n * (n / 2))]
        XCTAssertLessThan(abs(center), 1e5, "center pressure did not decay from p0")

        // pMax accumulation is served from a live buffer.
        XCTAssertNotNil(bridge.pMaxBuffer)
    }
}
