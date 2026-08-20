//
//  MetalView.swift
//  MTKView wrapper and the interaction model, shared by the iPad and Mac apps: turntable
//  camera (drag to orbit, pinch or scroll to dolly), source-proxy pickup-and-drag on a
//  press hit test, and probe placement (in probe mode) onto the nearest enabled slice plane.
//
//  All picking math works in top-left-origin view coordinates (the UIKit convention). The
//  AppKit handlers flip incoming points and translations, so the shared code below never
//  has to care which platform it is running on.
//

import Foundation
import MetalKit
import SwiftUI
import simd

#if os(macOS)
import AppKit
#else
import UIKit
#endif

enum InteractionMode: String, CaseIterable { case view = "View", probe = "Probe" }

// UIViewRepresentable / NSViewRepresentable are both @MainActor protocols; the shared
// helpers live outside those conformances, so state the isolation explicitly.
@MainActor
struct MetalView {
    let store: SimulationStore
    @Binding var mode: InteractionMode

    func makeCoordinator() -> Coordinator { Coordinator(store: store) }

    /// Shared MTKView setup; gesture wiring is platform specific (see the extensions below).
    fileprivate func configure(_ view: MTKView, coordinator: Coordinator) {
        view.device = MTLCreateSystemDefaultDevice()
        view.colorPixelFormat = .bgra8Unorm_srgb
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0.06, green: 0.07, blue: 0.09, alpha: 1)
        view.preferredFramesPerSecond = 60
        view.delegate = coordinator.renderer
        coordinator.renderer.attach(to: view)
    }

    /// Push the current SwiftUI state into the renderer.
    fileprivate func sync(coordinator: Coordinator) {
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

        // MARK: Platform-independent interaction
        // Points and translations arrive in top-left-origin view coordinates.

        func pressBegan(at point: CGPoint, in view: MTKView) {
            draggingSourceIndex = hitTestSource(at: point, in: view)
        }

        func dragChanged(translation: CGPoint, in view: MTKView) {
            if let index = draggingSourceIndex {
                dragSource(index: index, translation: translation, in: view)
            } else {
                renderer.camera.orbit(deltaAzimuth: Float(translation.x) * 0.008,
                                      deltaElevation: Float(translation.y) * 0.008)
            }
        }

        func dragEnded() {
            draggingSourceIndex = nil
        }

        /// Dolly the camera; the clamp keeps a violent scroll or pinch from inverting the
        /// distance (Camera.dolly divides by the scale).
        func dolly(scale: Float) {
            renderer.camera.dolly(scale: min(max(scale, 0.2), 5))
        }

        func probeTapped(at point: CGPoint, in view: MTKView) {
            guard mode == .probe else { return }
            let display = store.config.display
            // Place the probe on the nearest enabled slice plane along the pick ray.
            guard let axis = (0..<3).first(where: { display.sliceEnabled[$0] }) else { return }
            let offset = Float(display.sliceOffsets[axis])
            if let position = intersectPlane(axis: axis, offset: offset,
                                             screenPoint: point, in: view) {
                store.probePosition = position.clamped01()
            }
        }

        // MARK: Picking helpers

        /// Screen-space hit test against source markers (44pt pickup radius).
        private func hitTestSource(at point: CGPoint, in view: MTKView) -> Int? {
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
        private func dragSource(index: Int, translation: CGPoint, in view: MTKView) {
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

        /// Intersect the pick ray with an axis-aligned plane inside the unit cube.
        private func intersectPlane(axis: Int, offset: Float,
                                    screenPoint: CGPoint, in view: MTKView) -> SIMD3<Float>? {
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

#if os(macOS)

/// MTKView that also reports scroll-wheel zoom. A trackpad pinch arrives as a magnification
/// gesture instead, so this is what gives a plain mouse a way to dolly.
final class ScrollableMTKView: MTKView {
    weak var scrollTarget: MetalView.Coordinator?

    override func scrollWheel(with event: NSEvent) {
        guard event.scrollingDeltaY != 0 else { return }
        // Precise (trackpad / Magic Mouse) deltas arrive in far smaller increments than the
        // line-based deltas of a notched wheel.
        let step = event.hasPreciseScrollingDeltas ? 0.004 : 0.04
        scrollTarget?.dolly(scale: Float(1 + event.scrollingDeltaY * step))
    }
}

extension MetalView: NSViewRepresentable {
    func makeNSView(context: Context) -> MTKView {
        let view = ScrollableMTKView()
        view.scrollTarget = context.coordinator
        configure(view, coordinator: context.coordinator)

        let pan = NSPanGestureRecognizer(target: context.coordinator,
                                         action: #selector(Coordinator.handlePan(_:)))
        view.addGestureRecognizer(pan)
        let magnify = NSMagnificationGestureRecognizer(target: context.coordinator,
                                                       action: #selector(Coordinator.handleMagnify(_:)))
        view.addGestureRecognizer(magnify)
        let click = NSClickGestureRecognizer(target: context.coordinator,
                                             action: #selector(Coordinator.handleClick(_:)))
        view.addGestureRecognizer(click)
        return view
    }

    func updateNSView(_ view: MTKView, context: Context) {
        sync(coordinator: context.coordinator)
    }
}

extension MetalView.Coordinator {
    /// AppKit's y axis points up unless the view is flipped; the shared math wants top-left.
    private func topLeft(_ point: CGPoint, in view: MTKView) -> CGPoint {
        view.isFlipped ? point : CGPoint(x: point.x, y: view.bounds.height - point.y)
    }

    @objc func handlePan(_ gesture: NSPanGestureRecognizer) {
        guard let view = gesture.view as? MTKView else { return }
        switch gesture.state {
        case .began:
            pressBegan(at: topLeft(gesture.location(in: view), in: view), in: view)
        case .changed:
            let translation = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            let dy = view.isFlipped ? translation.y : -translation.y
            dragChanged(translation: CGPoint(x: translation.x, y: dy), in: view)
        default:
            dragEnded()
        }
    }

    @objc func handleMagnify(_ gesture: NSMagnificationGestureRecognizer) {
        guard gesture.state == .changed else { return }
        // NSMagnificationGestureRecognizer accumulates from 0, UIPinchGestureRecognizer from 1.
        dolly(scale: Float(1 + gesture.magnification))
        gesture.magnification = 0
    }

    @objc func handleClick(_ gesture: NSClickGestureRecognizer) {
        guard let view = gesture.view as? MTKView else { return }
        probeTapped(at: topLeft(gesture.location(in: view), in: view), in: view)
    }
}

#else

extension MetalView: UIViewRepresentable {
    func makeUIView(context: Context) -> MTKView {
        let view = MTKView()
        configure(view, coordinator: context.coordinator)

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
        sync(coordinator: context.coordinator)
    }
}

extension MetalView.Coordinator {
    @objc func handlePan(_ gesture: UIPanGestureRecognizer) {
        guard let view = gesture.view as? MTKView else { return }
        switch gesture.state {
        case .began:
            pressBegan(at: gesture.location(in: view), in: view)
        case .changed:
            let translation = gesture.translation(in: view)
            gesture.setTranslation(.zero, in: view)
            dragChanged(translation: translation, in: view)
        default:
            dragEnded()
        }
    }

    @objc func handlePinch(_ gesture: UIPinchGestureRecognizer) {
        guard gesture.state == .changed else { return }
        dolly(scale: Float(gesture.scale))
        gesture.scale = 1
    }

    @objc func handleTap(_ gesture: UITapGestureRecognizer) {
        guard let view = gesture.view as? MTKView else { return }
        probeTapped(at: gesture.location(in: view), in: view)
    }
}

#endif

extension SIMD3<Float> {
    func clamped01() -> SIMD3<Float> {
        SIMD3(Swift.min(Swift.max(x, 0), 1), Swift.min(Swift.max(y, 0), 1), Swift.min(Swift.max(z, 0), 1))
    }
}
