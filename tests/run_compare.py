#!/usr/bin/env python3
"""Run one or more validation cases through the OMP reference solver and the Metal solver,
then compare every float dataset in the two output files.

Usage: ./venv/bin/python run_compare.py [--flags "..."] case [case ...]
"""

import argparse
import os
import subprocess
import sys

import h5py
import numpy as np

HERE      = os.path.dirname(os.path.abspath(__file__))
OMP_BIN   = "/Users/ehsan/source/repos/k-wave-toolbox/k-wave-omp-darwin/build/kspaceFirstOrder-OMP"
METAL_BIN = os.path.join(HERE, "..", "build", "kspaceFirstOrder-Metal")

# Default acceptance thresholds (fp32, two independent FFT implementations).
REL_L2_MAX = 1e-4
LINF_MAX   = 5e-3

# Bookkeeping datasets that are expected to differ or are not physics output.
SKIP = {"Nt", "t_index", "dt", "dx", "dy", "dz", "Nx", "Ny", "Nz"}


def run(binary, input_file, output_file, extra_flags):
    cmd = [binary, "-i", input_file, "-o", output_file] + extra_flags
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        print(result.stderr[-2000:])
        raise RuntimeError(f"{os.path.basename(binary)} failed on {input_file}")


def compare(reference_file, test_file):
    """Compare float datasets (recursing into groups); returns (name, relL2, linf, passed)."""
    rows = []
    with h5py.File(reference_file, "r") as fRef, h5py.File(test_file, "r") as fTest:
        names = []
        fRef.visititems(lambda n, obj: names.append(n) if isinstance(obj, h5py.Dataset) else None)
        for name in names:
            if name.split("/")[0] in SKIP:
                continue
            ref = np.asarray(fRef[name], dtype=np.float64)
            if name not in fTest:
                rows.append((name + " MISSING", np.inf, np.inf, False))
                continue
            test = np.asarray(fTest[name], dtype=np.float64)
            if ref.shape != test.shape:
                rows.append((name + f" shape {ref.shape} vs {test.shape}", np.inf, np.inf, False))
                continue
            nanNote = ""
            if np.isnan(ref).any():
                nanNote += " [NaN in OMP]"
            if np.isnan(test).any():
                nanNote += " [NaN in Metal]"
            refNorm  = np.linalg.norm(ref)
            refScale = np.max(np.abs(ref))
            relL2 = np.linalg.norm(test - ref) / (refNorm if refNorm > 0 else 1.0)
            linf  = np.max(np.abs(test - ref)) / (refScale if refScale > 0 else 1.0)
            if False:
                nanNote += " [both all-zero]"
            rows.append((name + nanNote, relL2, linf,
                         relL2 < REL_L2_MAX and linf < LINF_MAX and not nanNote))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--flags", default="", help="extra solver flags, e.g. '--p_max --u_raw'")
    parser.add_argument("--skip-run", action="store_true", help="only compare existing outputs")
    args = parser.parse_args()

    extra = args.flags.split() if args.flags else []
    allPassed = True

    for case in args.cases:
        inp   = os.path.join(HERE, "inputs", f"{case}.h5")
        oOmp  = os.path.join(HERE, "outputs", f"{case}_omp.h5")
        oMetal = os.path.join(HERE, "outputs", f"{case}_metal.h5")

        if not args.skip_run:
            for f in (oOmp, oMetal):
                if os.path.exists(f):
                    os.remove(f)
            run(OMP_BIN, inp, oOmp, extra)
            run(METAL_BIN, inp, oMetal, extra)

        print(f"\n=== {case} {'(' + args.flags + ')' if args.flags else ''} ===")
        rows = compare(oOmp, oMetal)
        for name, relL2, linf, ok in rows:
            status = "OK  " if ok else "FAIL"
            print(f"  {status}  {name:24s}  relL2 {relL2:9.3e}   relLinf {linf:9.3e}")
            allPassed &= ok

    print("\n" + ("ALL PASSED" if allPassed else "FAILURES PRESENT"))
    return 0 if allPassed else 1


if __name__ == "__main__":
    sys.exit(main())
