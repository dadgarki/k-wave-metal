//
//  TransferFunction.swift
//  Builds the 1D diverging colormap lookup texture (blue -> white -> red) sampled by the
//  raymarcher at 0.5 + 0.5*tanh(p*gain).
//

import Foundation
import Metal

enum TransferFunction {
    static func makeColormapTexture(device: MTLDevice) -> MTLTexture? {
        let width = 256
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type1D
        descriptor.pixelFormat = .rgba8Unorm
        descriptor.width = width
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        // Cool-warm diverging ramp (Moreland-style endpoints).
        let cold = SIMD3<Double>(0.23, 0.30, 0.75)
        let warm = SIMD3<Double>(0.71, 0.02, 0.15)
        let white = SIMD3<Double>(0.95, 0.95, 0.95)
        var pixels = [UInt8](repeating: 0, count: width * 4)
        for i in 0..<width {
            let t = Double(i) / Double(width - 1)          // 0..1, 0.5 = zero pressure
            let color: SIMD3<Double>
            if t < 0.5 {
                let u = t * 2
                color = cold * (1 - u) + white * u
            } else {
                let u = (t - 0.5) * 2
                color = white * (1 - u) + warm * u
            }
            pixels[i * 4 + 0] = UInt8(max(0, min(255, color.x * 255)))
            pixels[i * 4 + 1] = UInt8(max(0, min(255, color.y * 255)))
            pixels[i * 4 + 2] = UInt8(max(0, min(255, color.z * 255)))
            pixels[i * 4 + 3] = 255
        }
        texture.replace(region: MTLRegionMake1D(0, width), mipmapLevel: 0,
                        withBytes: pixels, bytesPerRow: width * 4)
        return texture
    }
}
