# KWaveViz

Companion app for `kspaceFirstOrder-Metal`, for **iPad and Mac**: runs the full k-Wave
pseudospectral ultrasound solver **on-device** (any iPad with M1 or newer, any Apple Silicon
Mac) and visualizes the live 3D pressure field — draggable orthogonal slices, translucent
volume rendering, interactive source placement, layered medium presets, a live probe trace,
and an accumulating peak-pressure view.

Both platforms build the same Swift sources from one xcodegen project; only the input layer,
the app lifecycle and packaging differ.

## Running it

```sh
brew install xcodegen         # once
cd KWaveViz
xcodegen generate
open KWaveViz.xcodeproj
```

In Xcode pick the scheme and run:

| Scheme | Runs on |
|---|---|
| `KWaveViz` | iPad (select your team under Signing & Capabilities first) |
| `KWaveViz-macOS` | this Mac — no signing setup needed for a local run |

The Mac target is the quickest way to exercise the solver and the renderer, since it needs
no device, no provisioning and no deploy step. Expect roughly 460 steps/s at 128³ on an
M3 Max.

**The iOS Simulator runs the UI but cannot run the solver.** Its Metal layer caps shaders at
31 buffer bindings and flattens argument buffers, counting each of the solver's 66 matrix
pointers as a separate binding — every solver pipeline is rejected with "only 31 buffers are
supported in the simulator". VkFFT plan compilation and the renderer do work there, so the
Simulator is useful for UI work; the app detects the condition and shows "Simulation failed"
instead of stepping. Run the Mac target instead when you want real physics without an iPad.

## First-run checklist (things worth verifying on hardware)

1. **FFT plan compilation**: on a new grid size the HUD shows "Preparing FFT plans…" for a
   few seconds (VkFFT generates and compiles Metal shaders at runtime, and KWaveKit compiles
   the solver kernels from source on first use). Same-size restarts skip the plan build.
2. **Steps/s**: expect several hundred steps/s at 64³ and tens at 160–192³ on an M-series
   iPad; the batch size auto-tunes so the field refreshes ~10×/s regardless.
3. **Physics sanity**: pick the "Transcranial" preset with a tone-burst source — the wave
   should visibly refract and attenuate at the skull layer; the peak-pressure view (toggle
   in Display) accumulates the focus.
4. Thermal: sustained runs on a fanless iPad will throttle; the HUD shows a warning and
   the app backs off its batch cadence automatically.

## Interaction model

| | iPad | Mac |
|---|---|---|
| Orbit | 1-finger drag | drag with the mouse or trackpad |
| Zoom | pinch | trackpad pinch, or scroll wheel |
| Move a source | drag from the gold marker | drag from the gold marker |
| Place the probe | tap a slice in Probe mode | click a slice in Probe mode |

- Dragging near a **source marker** (gold) picks it up and moves it in the camera-facing
  plane; the simulation re-runs automatically 300 ms after you stop editing.
- **Probe mode** (toolbar) places the probe (green) on the nearest enabled slice plane; a
  live pressure-vs-time chart appears (sampled once per batch — the caption says so).
- Slices, gain/gamma/density, colormap behavior, medium layers and source parameters live
  in the sidebar. Everything persists across launches, in
  `Application Support/KWaveViz/config.json`.

## Platform differences

- **Lifecycle**: iOS pauses the simulation whenever the app leaves the foreground (Metal
  work in the background terminates the app). A Mac keeps simulating when the app is not
  frontmost and only flushes the config, so long runs survive a window switch.
- **Idle sleep**: iOS disables the idle timer while running; macOS holds a
  `ProcessInfo.beginActivity` assertion instead.
- **Coordinates**: all picking math uses top-left-origin view coordinates (the UIKit
  convention). The AppKit handlers flip incoming points and pan translations for the
  (unflipped) `MTKView`, so `MetalView`'s shared code is platform-agnostic.

## Architecture (one paragraph)

The solver comes from the **KWaveKit Swift package** at the repo root (`packages:` in
project.yml → `import KWaveKit`); the app itself is pure Swift plus its renderer shaders.
KWaveKit compiles the solver C++ with no HDF5 (`KWaveCore/Hdf5Stubs.cpp` + header shim) and
compiles the solver's Metal kernels **at runtime** from embedded MSL source with fast math
off — SwiftPM cannot pin Metal compiler flags, and fast math NaNs the absorption terms —
so the first launch spends a few extra seconds in the Metal compiler alongside the VkFFT
plan build. A dedicated simulation thread owns a `KWSessionBridge` (the package's only
Swift↔C++ crossing) and steps it in auto-tuned batches; after each batch the
`FieldPresenter` snapshots the shared pressure buffer into double-buffered r32f 3D textures
that the `MTKView` raymarcher reads — the renderer never touches live solver memory.
