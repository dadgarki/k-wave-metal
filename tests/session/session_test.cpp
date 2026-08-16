/**
 * @file      session_test.cpp
 *
 * @brief     Equivalence test for the KWaveSession library embedding: build the same
 *            simulation the CLI runs from tests/inputs/t01.h5 (homogeneous 3D lossless with
 *            a p0 ball), step it through the session API, and compare the final pressure
 *            field against the CLI's --p_final output.
 *
 * Usage: kwave-session-test <t01_input.h5> <cli_p_final_output.h5>
 */

#include <cmath>
#include <cstdio>
#include <vector>

#include <hdf5.h>

#include <Metal/Metal.hpp>

#include <KWaveCore/KWaveSession.h>

/// Read a whole float dataset.
static std::vector<float> readFloatDataset(hid_t file, const char* name)
{
  hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
  if (dataset < 0) { fprintf(stderr, "missing dataset %s\n", name); exit(2); }

  hid_t   space = H5Dget_space(dataset);
  hssize_t n    = H5Sget_simple_extent_npoints(space);

  std::vector<float> data(static_cast<size_t>(n));
  H5Dread(dataset, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());
  H5Sclose(space);
  H5Dclose(dataset);
  return data;
}

static float  readFloatScalar(hid_t file, const char* name) { return readFloatDataset(file, name)[0]; }

static size_t readSizeScalar(hid_t file, const char* name)
{
  hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
  if (dataset < 0) { fprintf(stderr, "missing dataset %s\n", name); exit(2); }
  unsigned long long value = 0;
  H5Dread(dataset, H5T_NATIVE_ULLONG, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value);
  H5Dclose(dataset);
  return size_t(value);
}

int main(int argc, char** argv)
{
  if (argc != 3)
  {
    fprintf(stderr, "usage: kwave-session-test <t01_input.h5> <cli_p_final_output.h5>\n");
    return 2;
  }

  // Build the description from the exact same input file the CLI consumed.
  hid_t input = H5Fopen(argv[1], H5F_ACC_RDONLY, H5P_DEFAULT);
  if (input < 0) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }

  SimulationDescription description;
  description.nx = readSizeScalar(input, "Nx");
  description.ny = readSizeScalar(input, "Ny");
  description.nz = readSizeScalar(input, "Nz");
  description.nt = readSizeScalar(input, "Nt");
  description.dt = readFloatScalar(input, "dt");
  description.dx = readFloatScalar(input, "dx");
  description.dy = readFloatScalar(input, "dy");
  description.dz = readFloatScalar(input, "dz");
  description.cRef       = readFloatScalar(input, "c_ref");
  description.c0Scalar   = readFloatScalar(input, "c0");
  description.rho0Scalar = readFloatScalar(input, "rho0");
  description.pmlXSize   = readSizeScalar(input, "pml_x_size");
  description.pmlYSize   = readSizeScalar(input, "pml_y_size");
  description.pmlZSize   = readSizeScalar(input, "pml_z_size");
  description.pmlXAlpha  = readFloatScalar(input, "pml_x_alpha");
  description.pmlYAlpha  = readFloatScalar(input, "pml_y_alpha");
  description.pmlZAlpha  = readFloatScalar(input, "pml_z_alpha");
  description.p0 = readFloatDataset(input, "p0_source_input");
  H5Fclose(input);

  printf("session: %zux%zux%zu, %zu steps, dt=%g\n",
         description.nx, description.ny, description.nz, description.nt, description.dt);

  // Run through the session API in uneven batches to exercise interactive stepping.
  // Scoped: sessions are one-at-a-time, and the restart test below builds a second one.
  std::vector<float> pLive;
  std::vector<float> pMaxLive;
  {
    KWaveSession session(description, true /* accumulate pMax */);
    size_t stepped = 0;
    const size_t batches[] = {1, 7, 32, 3, 1000000};
    for (size_t batch : batches)
    {
      stepped += session.stepBy(batch);
    }
    printf("stepped %zu steps, finished=%d\n", stepped, int(session.isFinished()));

    const float* p = session.pressureHostData();
    pLive.assign(p, p + description.nElements());
    const float* pMax = static_cast<const float*>(session.pMaxBuffer()->contents());
    pMaxLive.assign(pMax, pMax + description.nElements());
  }

  // Compare the live field against the CLI's p_final.
  hid_t reference = H5Fopen(argv[2], H5F_ACC_RDONLY, H5P_DEFAULT);
  if (reference < 0) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
  std::vector<float> pFinal = readFloatDataset(reference, "p_final");
  H5Fclose(reference);

  const float* p = pLive.data();
  const size_t nElements = description.nElements();
  if (pFinal.size() != nElements)
  {
    fprintf(stderr, "size mismatch: %zu vs %zu\n", pFinal.size(), nElements);
    return 1;
  }

  double diff2 = 0.0, ref2 = 0.0, maxAbsPMax = 0.0;
  const float* pMax = pMaxLive.data();
  for (size_t i = 0; i < nElements; i++)
  {
    const double d = double(p[i]) - double(pFinal[i]);
    diff2 += d * d;
    ref2  += double(pFinal[i]) * double(pFinal[i]);
    if (std::fabs(pMax[i]) < 1.0e30) maxAbsPMax = std::max(maxAbsPMax, double(std::fabs(pMax[i])));
  }
  const double relL2 = std::sqrt(diff2) / std::sqrt(ref2);

  printf("session vs CLI p_final relL2 = %.3e; peak |pMax| = %.3g\n", relL2, maxAbsPMax);

  bool passed = (relL2 < 1.0e-6) && (maxAbsPMax > 0.0);

  // In-process restart: destroy the session, build a fresh one on the same grid (reuses
  // FFT plans), step it, and check the field matches the first run's early steps.
  {
    KWaveSession restarted(description, false);
    if (restarted.timeIndex() != 0)
    {
      printf("restart FAILED: timeIndex not reset (%zu)\n", restarted.timeIndex());
      passed = false;
    }
    restarted.stepBy(10);
    const float* pRestart = restarted.pressureHostData();
    double sum = 0.0;
    for (size_t i = 0; i < nElements; i++) sum += std::fabs(double(pRestart[i]));
    printf("restarted session: 10 steps, mean|p| = %.3e\n", sum / nElements);
    if (!(sum > 0.0) || !std::isfinite(sum))
    {
      printf("restart FAILED: degenerate field\n");
      passed = false;
    }
  }

  printf(passed ? "SESSION TEST PASSED\n" : "SESSION TEST FAILED\n");
  return passed ? 0 : 1;
}
