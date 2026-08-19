# KWaveViz

iPad companion app for `kspaceFirstOrder-Metal`: runs the full k-Wave pseudospectral
ultrasound solver **on-device** (any iPad with M1 or newer) and visualizes the live 3D
pressure field — draggable orthogonal slices, translucent volume rendering, source
placement by touch, layered medium presets, a live probe trace, and an accumulating
peak-pressure view.

## Running it

```sh
brew install xcodegen         # once
cd KWaveViz
xcodegen generate
open KWaveViz.xcodeproj
```

In Xcode: select the KWaveViz target → Signing & Capabilities → choose your team, then run
on your iPad.

**The Simulator runs the UI but cannot run the solver.** The Simulator's Metal layer caps
shaders at 31 buffer bindings and flattens argument buffers, counting each of the solver's
66 matrix pointers as a separate binding — every solver pipeline is rejected with "only 31
buffers are supported in the simulator". VkFFT plan compilation and the renderer do work
there, so the Simulator is useful for UI work; the app detects the condition and shows
"Simulation failed" instead of stepping. Physics requires a physical iPad (M1 or newer).

## First-run checklist (things worth verifying on hardware)

1. **FFT plan compilation**: on a new grid size the HUD shows "Preparing FFT plans…" for a
   few seconds (VkFFT generates and compiles Metal shaders at runtime — the one
   runtime-codegen dependency). Same-size restarts skip this.
2. **Steps/s**: expect several hundred steps/s at 64³ and tens at 160–192³ on an M-series
   iPad; the batch size auto-tunes so the field refreshes ~10×/s regardless.
3. **Physics sanity**: pick the "Transcranial" preset with a tone-burst source — the wave
   should visibly refract and attenuate at the skull layer; the peak-pressure view (toggle
   in Display) accumulates the focus.
4. Thermal: sustained runs on a fanless iPad will throttle; the HUD shows a warning and
   the app backs off its batch cadence automatically.

## Interaction model

- **1-finger drag** orbits, **pinch** zooms (turntable camera).
- Dragging near a **source marker** (gold) picks it up and moves it in the camera-facing
  plane; the simulation re-runs automatically 300 ms after you stop editing.
- **Probe mode** (toolbar): tap a slice plane to place the probe (green); a live
  pressure-vs-time chart appears (sampled once per batch — the caption says so).
- Slices, gain/gamma/density, colormap behavior, medium layers and source parameters live
  in the sidebar. Everything persists across launches.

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
