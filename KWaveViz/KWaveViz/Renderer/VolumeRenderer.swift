//
//  VolumeRenderer.swift
//  MTKViewDelegate: draws the bounding box + source proxies (opaque pass) and the volume
//  raymarch with analytic slice compositing (translucent pass) from the FieldPresenter's
//  published snapshot textures.
//

import Foundation
import Metal
import MetalKit
import simd

final class VolumeRenderer: NSObject, MTKViewDelegate {
    private let presenter: FieldPresenter
    var camera = Camera()
    var display = DisplayConfig()
    /// Reference pressure [Pa] the transfer function normalizes against (max source
    /// amplitude); gain then spans +-40 dB around it instead of saturating on raw Pascals.
    var referencePressure: Float = 1e5
    /// Normalized source positions to draw as proxies.
    var sourceMarkers: [SIMD3<Float>] = []
    /// Normalized probe position (when set).
    var probeMarker: SIMD3<Float>?

    private var device: MTLDevice?
    private var queue: MTLCommandQueue?
    private var solidPipeline: MTLRenderPipelineState?
    private var volumePipeline: MTLRenderPipelineState?
    private var depthWriteState: MTLDepthStencilState?
    private var depthReadState: MTLDepthStencilState?
    private var colormap: MTLTexture?
    private var boxEdges: MTLBuffer?
    private var cubeBackfaces: MTLBuffer?
    private var markerVertices: MTLBuffer?

    init(presenter: FieldPresenter) {
        self.presenter = presenter
        super.init()
    }

    func attach(to view: MTKView) {
        guard let device = view.device else { return }
        guard self.device !== device else { return }
        self.device = device
        queue = device.makeCommandQueue()
        colormap = TransferFunction.makeColormapTexture(device: device)

        guard let library = device.makeDefaultLibrary() else { return }

        let solidDescriptor = MTLRenderPipelineDescriptor()
        solidDescriptor.vertexFunction = library.makeFunction(name: "kwviz_solidVert")
        solidDescriptor.fragmentFunction = library.makeFunction(name: "kwviz_solidFrag")
        solidDescriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        solidDescriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        solidPipeline = try? device.makeRenderPipelineState(descriptor: solidDescriptor)

        let volumeDescriptor = MTLRenderPipelineDescriptor()
        volumeDescriptor.vertexFunction = library.makeFunction(name: "kwviz_volumeVert")
        volumeDescriptor.fragmentFunction = library.makeFunction(name: "kwviz_volumeFrag")
        volumeDescriptor.colorAttachments[0].pixelFormat = view.colorPixelFormat
        volumeDescriptor.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        let blend = volumeDescriptor.colorAttachments[0]!
        blend.isBlendingEnabled = true
        blend.sourceRGBBlendFactor = .one                      // premultiplied
        blend.destinationRGBBlendFactor = .oneMinusSourceAlpha
        blend.sourceAlphaBlendFactor = .one
        blend.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        volumePipeline = try? device.makeRenderPipelineState(descriptor: volumeDescriptor)

        let depthWrite = MTLDepthStencilDescriptor()
        depthWrite.depthCompareFunction = .less
        depthWrite.isDepthWriteEnabled = true
        depthWriteState = device.makeDepthStencilState(descriptor: depthWrite)
        let depthRead = MTLDepthStencilDescriptor()
        depthRead.depthCompareFunction = .lessEqual
        depthRead.isDepthWriteEnabled = false
        depthReadState = device.makeDepthStencilState(descriptor: depthRead)

        boxEdges = Self.makeBoxEdgeBuffer(device: device)
        cubeBackfaces = Self.makeCubeBuffer(device: device)
        markerVertices = device.makeBuffer(length: MemoryLayout<SIMD3<Float>>.stride * 6 * 16,
                                           options: .storageModeShared)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let queue,
              let solidPipeline, let volumePipeline,
              let descriptor = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let commandBuffer = queue.makeCommandBuffer(),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: descriptor) else { return }

        let aspect = Float(view.drawableSize.width / max(view.drawableSize.height, 1))
        var uniforms = makeUniforms(aspect: aspect)

        // --- Opaque: bounding box + markers ---
        encoder.setRenderPipelineState(solidPipeline)
        encoder.setDepthStencilState(depthWriteState)
        if let boxEdges {
            var color = SIMD4<Float>(0.6, 0.65, 0.7, 1)
            encoder.setVertexBuffer(boxEdges, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<KwvizUniforms>.stride, index: 1)
            encoder.setVertexBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
            encoder.drawPrimitives(type: .line, vertexStart: 0, vertexCount: 24)
        }
        drawMarkers(encoder: encoder, uniforms: &uniforms)

        // --- Volume + slices ---
        if let field = presenter.publishedFieldTexture, let cubeBackfaces {
            encoder.setRenderPipelineState(volumePipeline)
            encoder.setDepthStencilState(depthReadState)
            encoder.setCullMode(.front)                        // draw back faces only
            encoder.setVertexBuffer(cubeBackfaces, offset: 0, index: 0)
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<KwvizUniforms>.stride, index: 1)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<KwvizUniforms>.stride, index: 1)
            encoder.setFragmentTexture(field, index: 0)
            encoder.setFragmentTexture(presenter.publishedPMaxTexture ?? field, index: 1)
            encoder.setFragmentTexture(colormap, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 36)
        }

        encoder.endEncoding()
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    // MARK: - Helpers

    private func makeUniforms(aspect: Float) -> KwvizUniforms {
        let viewProjection = camera.viewProjection(aspect: aspect)
        var slices = SIMD3<Float>(-1, -1, -1)
        for axis in 0..<3 where display.sliceEnabled[axis] {
            slices[axis] = Float(display.sliceOffsets[axis])
        }
        return KwvizUniforms(
            modelViewProjection: viewProjection,
            modelViewProjectionInverse: viewProjection.inverse,
            cameraPosition: camera.position,
            sliceOffsets: slices,
            gain: Float(display.gain) / max(referencePressure, 1e-6),
            gamma: Float(display.gamma),
            density: Float(display.density),
            showPMax: display.showPMax ? 1 : 0,
            stepCount: 192)
    }

    private func drawMarkers(encoder: MTLRenderCommandEncoder, uniforms: inout KwvizUniforms) {
        guard let markerVertices else { return }
        var markers: [(SIMD3<Float>, SIMD4<Float>)] = sourceMarkers.map {
            ($0, SIMD4<Float>(1.0, 0.8, 0.1, 1))
        }
        if let probeMarker { markers.append((probeMarker, SIMD4<Float>(0.2, 1.0, 0.4, 1))) }
        guard !markers.isEmpty else { return }

        let pointer = markerVertices.contents().bindMemory(to: SIMD3<Float>.self,
                                                           capacity: 6 * markers.count)
        let s: Float = 0.015
        for (index, marker) in markers.prefix(16).enumerated() {
            let c = marker.0
            // Small octahedron-ish cross of two triangles facing up/down (cheap proxy).
            let base = index * 6
            pointer[base + 0] = c + SIMD3(-s, -s, 0); pointer[base + 1] = c + SIMD3(s, -s, 0)
            pointer[base + 2] = c + SIMD3(0, s, 0)
            pointer[base + 3] = c + SIMD3(-s, s, 0);  pointer[base + 4] = c + SIMD3(s, s, 0)
            pointer[base + 5] = c + SIMD3(0, -s, 0)
        }
        encoder.setVertexBuffer(markerVertices, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<KwvizUniforms>.stride, index: 1)
        for (index, marker) in markers.prefix(16).enumerated() {
            var color = marker.1
            encoder.setVertexBytes(&color, length: MemoryLayout<SIMD4<Float>>.stride, index: 2)
            encoder.drawPrimitives(type: .triangle, vertexStart: index * 6, vertexCount: 6)
        }
    }

    private static func cubeCorners() -> [SIMD3<Float>] {
        var corners: [SIMD3<Float>] = []
        for index in 0..<8 {
            let x: Float = (index & 1) != 0 ? 1 : 0
            let y: Float = (index & 2) != 0 ? 1 : 0
            let z: Float = (index & 4) != 0 ? 1 : 0
            corners.append(SIMD3<Float>(x, y, z))
        }
        return corners
    }

    private static func makeBoxEdgeBuffer(device: MTLDevice) -> MTLBuffer? {
        let corners = cubeCorners()
        let edges: [(Int, Int)] = [(0,1),(2,3),(4,5),(6,7), (0,2),(1,3),(4,6),(5,7), (0,4),(1,5),(2,6),(3,7)]
        var vertices: [SIMD3<Float>] = []
        for (a, b) in edges { vertices.append(corners[a]); vertices.append(corners[b]) }
        return device.makeBuffer(bytes: vertices,
                                 length: MemoryLayout<SIMD3<Float>>.stride * vertices.count,
                                 options: .storageModeShared)
    }

    private static func makeCubeBuffer(device: MTLDevice) -> MTLBuffer? {
        // 12 triangles of the unit cube, counter-clockwise outward.
        let p = cubeCorners()
        let faces: [[Int]] = [
            [0, 2, 3, 0, 3, 1],   // z = 0
            [4, 5, 7, 4, 7, 6],   // z = 1
            [0, 1, 5, 0, 5, 4],   // y = 0
            [2, 6, 7, 2, 7, 3],   // y = 1
            [0, 4, 6, 0, 6, 2],   // x = 0
            [1, 3, 7, 1, 7, 5],   // x = 1
        ]
        var vertices: [SIMD3<Float>] = []
        for face in faces { for index in face { vertices.append(p[index]) } }
        return device.makeBuffer(bytes: vertices,
                                 length: MemoryLayout<SIMD3<Float>>.stride * vertices.count,
                                 options: .storageModeShared)
    }
}
