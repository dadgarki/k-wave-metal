//
//  FieldPresenter.swift
//  Bridges the quiesced solver state to renderer-owned resources: double-buffered r32f 3D
//  textures of the pressure field, a 3D texture of the running pMax, and a 2D |pMax|
//  projection. Runs on the simulation thread; the renderer only ever reads the published
//  snapshot, so tearing is structurally impossible.
//

import Foundation
import KWaveKit
import Metal

final class FieldPresenter {
    private(set) var device: MTLDevice?
    private var queue: MTLCommandQueue?
    private var uploadPipeline: MTLComputePipelineState?
    private var mipPipeline: MTLComputePipelineState?

    private var fieldTextures: [MTLTexture] = []
    private var pMaxTexture: MTLTexture?
    private var mipTexture: MTLTexture?
    private var dims = SIMD3<UInt32>(0, 0, 0)

    /// Index of the currently published field texture (renderer reads this atomically).
    private let publishedIndex = ManagedAtomic(0)
    private var writeIndex = 0
    /// Monotonic generation counter (renderer can skip redundant work).
    let generation = ManagedAtomic(0)

    var publishedFieldTexture: MTLTexture? {
        fieldTextures.isEmpty ? nil : fieldTextures[publishedIndex.load()]
    }
    var publishedPMaxTexture: MTLTexture? { pMaxTexture }
    var publishedMipTexture: MTLTexture? { mipTexture }
    var gridDims: SIMD3<UInt32> { dims }

    func prepare(bridge: KWSessionBridge) throws {
        let device = bridge.device
        self.device = device
        queue = device.makeCommandQueue()
        let library = device.makeDefaultLibrary()
        guard let library,
              let uploadFunction = library.makeFunction(name: "kwviz_uploadField"),
              let mipFunction = library.makeFunction(name: "kwviz_pmaxMip") else {
            throw NSError(domain: "KWaveViz", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "renderer kernels missing from metallib"])
        }
        uploadPipeline = try device.makeComputePipelineState(function: uploadFunction)
        mipPipeline = try device.makeComputePipelineState(function: mipFunction)

        dims = bridge.gridDims
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type3D
        descriptor.pixelFormat = .r32Float
        descriptor.width = Int(dims.x); descriptor.height = Int(dims.y); descriptor.depth = Int(dims.z)
        descriptor.usage = [.shaderRead, .shaderWrite]
        descriptor.storageMode = .private

        fieldTextures = try (0..<2).map { _ in
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw NSError(domain: "KWaveViz", code: 3,
                              userInfo: [NSLocalizedDescriptionKey: "3D texture allocation failed"])
            }
            return texture
        }
        pMaxTexture = device.makeTexture(descriptor: descriptor)

        let mipDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: Int(dims.x), height: Int(dims.y), mipmapped: false)
        mipDescriptor.usage = [.shaderRead, .shaderWrite]
        mipDescriptor.storageMode = .private
        mipTexture = device.makeTexture(descriptor: mipDescriptor)

        publish(bridge: bridge)   // initial snapshot (p0 visible before the first step)
    }

    /// Called on the simulation thread with the solver quiesced.
    func publish(bridge: KWSessionBridge) {
        guard let queue, let uploadPipeline, !fieldTextures.isEmpty,
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeComputeCommandEncoder() else { return }

        var uploadParams = KwvizUploadParams(dims: dims)
        let threadsPerGroup = MTLSize(width: 8, height: 8, depth: 4)
        let gridExtent = MTLSize(width: Int(dims.x), height: Int(dims.y), depth: Int(dims.z))

        encoder.setComputePipelineState(uploadPipeline)
        encoder.setBuffer(bridge.pressureBuffer, offset: 0, index: 0)
        encoder.setBytes(&uploadParams, length: MemoryLayout<KwvizUploadParams>.stride, index: 1)
        encoder.setTexture(fieldTextures[writeIndex], index: 0)
        encoder.dispatchThreads(gridExtent, threadsPerThreadgroup: threadsPerGroup)

        if let pMaxBuffer = bridge.pMaxBuffer, let pMaxTexture {
            encoder.setBuffer(pMaxBuffer, offset: 0, index: 0)
            encoder.setTexture(pMaxTexture, index: 0)
            encoder.dispatchThreads(gridExtent, threadsPerThreadgroup: threadsPerGroup)
        }
        encoder.endEncoding()

        if let pMaxBuffer = bridge.pMaxBuffer, let mipPipeline, let mipTexture,
           let mipEncoder = commandBuffer.makeComputeCommandEncoder() {
            var mipParams = KwvizMipParams(dims: dims)
            mipEncoder.setComputePipelineState(mipPipeline)
            mipEncoder.setBuffer(pMaxBuffer, offset: 0, index: 0)
            mipEncoder.setBytes(&mipParams, length: MemoryLayout<KwvizMipParams>.stride, index: 1)
            mipEncoder.setTexture(mipTexture, index: 0)
            mipEncoder.dispatchThreads(MTLSize(width: Int(dims.x), height: Int(dims.y), depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            mipEncoder.endEncoding()
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        publishedIndex.store(writeIndex)
        writeIndex = (writeIndex + 1) % fieldTextures.count
        generation.wrappingIncrement()
    }
}

/// Minimal atomic int (avoids importing swift-atomics as a dependency).
final class ManagedAtomic {
    private let lock = NSLock()
    private var value: Int
    init(_ value: Int) { self.value = value }
    func load() -> Int { lock.lock(); defer { lock.unlock() }; return value }
    func store(_ newValue: Int) { lock.lock(); value = newValue; lock.unlock() }
    func wrappingIncrement() { lock.lock(); value &+= 1; lock.unlock() }
}
