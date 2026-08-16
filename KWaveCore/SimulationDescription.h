/**
 * @file      SimulationDescription.h
 *
 * @brief     Programmatic simulation setup for library embeddings of the solver (the KWaveViz
 *            iPad app and the session self-test). Carries everything the CLI solver reads
 *            from the HDF5 input file; consumed by Parameters::initFromDescription and
 *            KWaveSession, no file involved.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef KWAVE_SIMULATION_DESCRIPTION_H
#define KWAVE_SIMULATION_DESCRIPTION_H

#include <cstddef>
#include <vector>

/**
 * @struct  SimulationDescription
 * @brief   Complete in-memory description of a simulation.
 * @details Heterogeneous medium quantities are used when the corresponding vector is
 *          non-empty (size nx*ny*nz, x fastest); otherwise the scalar applies. If rho0 is
 *          heterogeneous, all three (two in 2D) staggered variants must be provided too.
 *          Source indices follow the input-file convention: 1-based linear indices
 *          (the solver rebases them during preprocessing).
 */
struct SimulationDescription
{
  /**
   * @struct SignalSource
   * @brief  A time-varying source: geometry indices plus one signal per driven quantity.
   */
  struct SignalSource
  {
    /// 1-based linear grid indices of the source points (empty = source absent).
    std::vector<size_t> indices;
    /// Source signal; length defines how many time steps the source is active.
    /// With many == true the layout is one series per source point, point-major per step.
    std::vector<float>  signal;
    /// Source mode: 0 dirichlet, 1 additive-no-correction, 2 additive (with correction).
    unsigned int        mode = 0;
    /// One signal per source point instead of a single shared signal.
    bool                many = false;

    bool isActive() const { return !indices.empty() && !signal.empty(); }
    /// Number of time steps the source drives.
    size_t activeSteps() const
    {
      return (indices.empty() || signal.empty()) ? 0
               : (many ? signal.size() / indices.size() : signal.size());
    }
  };

  /**
   * @struct VelocitySource
   * @brief  Velocity source components sharing one geometry (the u_source_index convention).
   */
  struct VelocitySource
  {
    /// 1-based linear grid indices shared by all driven components.
    std::vector<size_t> indices;
    /// Per-component signals; an empty vector leaves that component undriven.
    std::vector<float>  signalUx;
    std::vector<float>  signalUy;
    std::vector<float>  signalUz;
    /// Source mode: 0 dirichlet, 1 additive-no-correction, 2 additive.
    unsigned int        mode = 0;
    /// One signal per source point instead of a single shared signal.
    bool                many = false;
  };

  //------------------------------------------------- Grid -----------------------------------------------------------//
  /// Grid points in each dimension; nz == 1 selects a 2D simulation.
  size_t nx = 0;
  size_t ny = 0;
  size_t nz = 1;
  /// Time step [s].
  float  dt = 0.0f;
  /// Grid spacing [m].
  float  dx = 0.0f;
  float  dy = 0.0f;
  float  dz = 0.0f;
  /// Total number of time steps the session may run (also bounds progress reporting).
  size_t nt = 0;
  /// Reference sound speed for the k-space correction [m/s]; 0 = use max c0.
  float  cRef = 0.0f;

  //------------------------------------------------- PML ------------------------------------------------------------//
  size_t pmlXSize  = 10;
  size_t pmlYSize  = 10;
  size_t pmlZSize  = 10;
  float  pmlXAlpha = 2.0f;
  float  pmlYAlpha = 2.0f;
  float  pmlZAlpha = 2.0f;

  //------------------------------------------------ Medium ----------------------------------------------------------//
  /// Sound speed [m/s].
  float              c0Scalar = 1500.0f;
  std::vector<float> c0;
  /// Ambient density [kg/m^3] and its staggered-grid variants.
  float              rho0Scalar = 1000.0f;
  std::vector<float> rho0;
  std::vector<float> rho0Sgx;
  std::vector<float> rho0Sgy;
  std::vector<float> rho0Sgz;
  /// Nonlinearity: enabled when bOnAScalar != 0 or bOnA is non-empty.
  float              bOnAScalar = 0.0f;
  std::vector<float> bOnA;
  /// Absorption: 0 lossless, 1 power law, 2 Stokes.
  unsigned int       absorbing = 0;
  /// Absorption coefficient [dB/(MHz^y cm)].
  float              alphaCoeffScalar = 0.0f;
  std::vector<float> alphaCoeff;
  /// Power-law exponent y (must not be 1).
  float              alphaPower = 1.5f;

  //------------------------------------------------ Sources ---------------------------------------------------------//
  /// Initial pressure field (size nx*ny*nz) or empty for none.
  std::vector<float> p0;
  /// Time-varying pressure source.
  SignalSource       pressureSource;
  /// Time-varying velocity source (shared geometry, per-component signals).
  VelocitySource     velocitySource;

  //------------------------------------------------ Helpers ---------------------------------------------------------//
  bool   is3D() const       { return nz > 1; }
  size_t nElements() const  { return nx * ny * nz; }
  bool   isNonlinear() const { return (bOnAScalar != 0.0f) || !bOnA.empty(); }
};// end of SimulationDescription

#endif /* KWAVE_SIMULATION_DESCRIPTION_H */
