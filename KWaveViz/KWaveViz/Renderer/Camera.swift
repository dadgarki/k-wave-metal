//
//  Camera.swift
//  Turntable camera around the unit cube (azimuth/elevation/distance), plus the matrices
//  the raymarcher needs.
//

import Foundation
import simd

struct Camera {
    var azimuth: Float = 0.6
    var elevation: Float = 0.35
    var distance: Float = 2.6
    var target = SIMD3<Float>(0.5, 0.5, 0.5)

    mutating func orbit(deltaAzimuth: Float, deltaElevation: Float) {
        azimuth += deltaAzimuth
        elevation = min(max(elevation + deltaElevation, -1.45), 1.45)
    }

    mutating func dolly(scale: Float) {
        distance = min(max(distance / scale, 1.2), 8.0)
    }

    /// Camera position in model (unit-cube) space.
    var position: SIMD3<Float> {
        let x = distance * cos(elevation) * sin(azimuth)
        let y = distance * cos(elevation) * cos(azimuth)
        let z = distance * sin(elevation)
        return target + SIMD3(x, y, z)
    }

    func viewProjection(aspect: Float) -> simd_float4x4 {
        let view = Self.lookAt(eye: position, center: target, up: SIMD3(0, 0, 1))
        let projection = Self.perspective(fovYRadians: 0.9, aspect: aspect, near: 0.05, far: 20)
        return projection * view
    }

    static func lookAt(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let f = simd_normalize(center - eye)
        let s = simd_normalize(simd_cross(f, up))
        let u = simd_cross(s, f)
        return simd_float4x4(columns: (
            SIMD4(s.x, u.x, -f.x, 0),
            SIMD4(s.y, u.y, -f.y, 0),
            SIMD4(s.z, u.z, -f.z, 0),
            SIMD4(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)))
    }

    static func perspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1 / tan(fovYRadians * 0.5)
        let xs = ys / aspect
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4(xs, 0, 0, 0),
            SIMD4(0, ys, 0, 0),
            SIMD4(0, 0, zs, -1),
            SIMD4(0, 0, zs * near, 0)))
    }
}
