//
//  MetalView.swift
//  MTKView wrapper with the touch interaction model: turntable camera (1-finger orbit,
//  pinch dolly), source-proxy pickup-and-drag on touch-down hit test, and probe placement
//  taps (in probe mode) onto the nearest enabled slice plane.
//

import Foundation
import MetalKit
import SwiftUI
import simd

enum InteractionMode: String, CaseIterable { case view = "View", probe = "Probe" }

struct MetalView: UIViewRepresentable {
    let store: SimulationStore
    @Binding var mode: InteractionMode

    func makeCoordinator() -> Coordinator { Coordinator(store: store) }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.06, green: 0.07, blue: 0.09, alpha: 1)
        view.preferredFramesPerSecond = 60
        view.delegate = context.coordinator.renderer
        context.coordinator.renderer.attach(to: view)

        let pan = UIPanGestureRecognizer(target: context.coordinator,
                                         action: #selector(Coordinator.handlePan(_:)))
        pan.maximumNumberOfTouches = 1
        view.addGestureRecognizer(pan)
        let pinch = UIPinchGestureRecognizer(target: context.coordinator,
                                             action: #selector(Coordinator.handlePinch(_:)))
        view.addGestureRecognizer(pinch)
        let tap = UITapGestureRecognizer(target: context.coordinator,
                                         action: #selector(Coordinator.handleTap(_:)))
        view.addGestureRecognizer(tap)
        return view
    }

    func updateUIView(_ view: MTKView, context: Context) {
        let coordinator = context.coordinator
        coordinator.mode = mode
        coordinator.renderer.display = store.config.display
        coordinator.renderer.referencePressure =
            Float(store.config.sources.map(\.amplitude).max() ?? 1e5)
        coordinator.renderer.sourceMarkers = store.config.sources.map(\.position)
        coordinator.renderer.probeMarker = store.probePosition
    }

    @MainActor
    final class Coordinator: NSObject {
        let store: SimulationStore
        let renderer: VolumeRenderer
        var mode: InteractionMode = .view

        private var draggingSourceIndex: Int?

        init(store: SimulationStore) {
            self.store = store
            self.renderer = VolumeRenderer(presenter: store.controller.presenter)
        }

        @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
            guard let view = gesture.view else { return }
            switch gesture.state {
            case .began:
                draggingSourceIndex = hitTestSource(at: gesture.location(in: view), in: view)
            case .changed:
                let translation = gesture.translation(in: view)
                gesture.setTranslation(.zero, in: view)
                if let index = draggingSourceIndex {
                    dragSource(index: index, translation: translation, in: view)
                } else {
                    renderer.camera.orbit(deltaAzimuth: Float(translation.x) * 0.008,
                                          deltaElevation: Float(translation.y) * 0.008)
                }
            default:
                draggingSourceIndex = nil
            }
        }

        @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
            guard gesture.state == .changed else { return }
            renderer.camera.dolly(scale: Float(gesture.scale))
            gesture.scale = 1
        }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            guard mode == .probe, let view = gesture.view else { return }
            let display = store.config.display
            // Place the probe on the nearest enabled slice plane along the tap ray.
            guard let axis = (0..<3).first(where: { display.sliceEnabled[$0] }) else { return }
            let offset = Float(display.sliceOffsets[axis])
            if let position = intersectPlane(axis: axis, offset: offset,
                                             screenPoint: gesture.location(in: view), in: view) {
                store.probePosition = position.clamped01()
            }
        }

        // MARK: Picking helpers

        /// Screen-space hit test against source markers (44pt pickup radius).
        private func hitTestSource(at point: CGPoint, in view: UIView) -> Int? {
            let aspect = Float(view.bounds.width / max(view.bounds.height, 1))
            let viewProjection = renderer.camera.viewProjection(aspect: aspect)
            for (index, source) in store.config.sources.enumerated() {
                let clip = viewProjection * SIMD4(source.position, 1)
                guard clip.w > 0 else { continue }
                let ndc = SIMD2(clip.x, clip.y) / clip.w
                let screen = CGPoint(x: CGFloat(ndc.x * 0.5 + 0.5) * view.bounds.width,
                                     y: CGFloat(0.5 - ndc.y * 0.5) * view.bounds.height)
                if hypot(screen.x - point.x, screen.y - point.y) < 44 { return index }
            }
            return nil
        }

        /// Drag a source in the camera-facing plane through its current position.
        private func dragSource(index: Int, translation: CGPoint, in view: UIView) {
            guard index < store.config.sources.count else { return }
            let camera = renderer.camera
            let right = simd_normalize(simd_cross(camera.target - camera.position, SIMD3<Float>(0, 0, 1)))
            let up = simd_normalize(simd_cross(right, camera.target - camera.position))
            let scale = camera.distance * 0.0012
            var position = store.config.sources[index].position
            position += right * Float(translation.x) * scale
            position += up * Float(-translation.y) * scale
            store.config.sources[index].position = position.clamped01()
        }

        /// Intersect the tap ray with an axis-aligned plane inside the unit cube.
        private func intersectPlane(axis: Int, offset: Float,
                                    screenPoint: CGPoint, in view: UIView) -> SIMD3<Float>? {
            let aspect = Float(view.bounds.width / max(view.bounds.height, 1))
            let inverse = renderer.camera.viewProjection(aspect: aspect).inverse
            let ndc = SIMD2(Float(screenPoint.x / view.bounds.width) * 2 - 1,
                            1 - Float(screenPoint.y / view.bounds.height) * 2)
            var far = inverse * SIMD4(ndc.x, ndc.y, 1, 1)
            far /= far.w
            let origin = renderer.camera.position
            let direction = simd_normalize(SIMD3(far.x, far.y, far.z) - origin)
            guard abs(direction[axis]) > 1e-6 else { return nil }
            let t = (offset - origin[axis]) / direction[axis]
            guard t > 0 else { return nil }
            let hit = origin + direction * t
            guard (0...1).contains(hit.x), (0...1).contains(hit.y), (0...1).contains(hit.z) else {
                return nil
            }
            return hit
        }
    }
}

extension SIMD3<Float> {
    func clamped01() -> SIMD3<Float> {
        SIMD3(Swift.min(Swift.max(x, 0), 1), Swift.min(Swift.max(y, 0), 1), Swift.min(Swift.max(z, 0), 1))
    }
}
