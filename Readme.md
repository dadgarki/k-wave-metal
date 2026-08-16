# kspaceFirstOrder-Metal

A Metal port of the k-Wave pseudospectral ultrasound solver (`kspaceFirstOrder`, C++ v1.3 /
solver 3.6) that runs the full simulation time loop on Apple Silicon GPUs. Derived from the
CUDA version by the SC@FIT Research Group, Brno University of Technology; distributed, like
the original, under the GNU LGPL v3.

## Status

Validated against the OpenMP CPU reference (`k-wave-omp-darwin`) at fp32 machine precision
(relative L2 ≤ 1.5e-6 over a 19-case battery): 2D and 3D, homogeneous and heterogeneous
media, lossless / power-law / Stokes absorption, linear and nonlinear equations of state,
p0 / pressure / velocity sources in dirichlet, additive and additive-no-correction modes,
index and cuboid sensor masks, raw / rms / max / min reductions, velocity sampling, final
snapshots, and bit-exact checkpoint/restart.

Performance (Apple M3 Max, 256³ grid, 200 steps, power-law absorption):
about 25 ms/timestep vs 127 ms/timestep for the all-core CPU build — **5× faster**, in the
current fully synchronous mode (one command buffer per step, waited on).

Not implemented yet: `--u_non_staggered_raw` (batched 1D FFTs) and axisymmetric
simulations (not present in the CUDA version either). Both are documented as future work in
the project plan.

## Building

Requirements: macOS 14+, Xcode command line tools (Metal toolchain), Homebrew `hdf5`,
`zlib`, and optionally `libomp` (parallel host-side preprocessing) and `fftw` (only for the
FFT spike tool).

```sh
cmake -S . -B build
cmake --build build -j
./build/kspaceFirstOrder-Metal --help
```

The Metal shaders are compiled to a `metallib` at build time and embedded in the binary;
there is nothing to install alongside it. `./build/kspaceFirstOrder-Metal --metal-selftest`
smoke-tests the GPU plumbing without an input file.

## Usage

Command-line compatible with the CUDA/OMP versions (same HDF5 input format, file
version 1.2, e.g. produced by MATLAB k-Wave `'SaveToDisk'` or k-wave-python):

```sh
./build/kspaceFirstOrder-Metal -i input.h5 -o output.h5
```

The `-g` flag selects a Metal device by index (default: system default device). The CUDA
block-size tuning flags are accepted but ignored.

## Architecture notes

- **One argument buffer** (`KernelContext`: device constants + a table of 66 buffer GPU
  addresses) is bound at index 0 of every solver kernel — the Metal analogue of the CUDA
  version's `__constant__` memory containers. The shared host/MSL header is
  `KSpaceSolver/Kernels/KernelContext.h`.
- **Function constants** specialize the kernels at pipeline-creation time on the five
  simulation flags (2D/3D, scalar rho0/BonA/c0/alpha); only the one combination actually
  simulated is compiled.
- **Unified memory**: every matrix is a shared-storage `MTLBuffer`; host preprocessing
  writes directly into GPU-visible memory and all host↔device copies are no-ops.
- **FFT**: VkFFT's Metal backend (vendored, `third_party/VkFFT`), wrapped behind
  `IFftBackend` with exact cuFFT semantics (out-of-place, unnormalized R2C/C2R). Chosen
  over MPSGraph by the spike in `tests/fft-spike` (better speed on all shapes, correct
  odd/non-power-of-two sizes).
- **Synchronization**: one command buffer per time step, serial compute encoders; sensor
  flushing is one step delayed as in the CUDA version. GPU-side buffer zeroing uses
  stream-ordered blit fills.

## Validation

`tests/` contains the harness: `generate_inputs.py` builds solver input files with
k-wave-python (`save_to_disk_exit`), `run_compare.py` runs the same input through the OMP
reference build and this solver and compares every output dataset (relative L2 and L-inf).

```sh
cd tests
python3 -m venv venv && ./venv/bin/pip install k-wave-python h5py numpy
./venv/bin/python generate_inputs.py
./venv/bin/python run_compare.py t01 t02 t03 t04 t05
```
