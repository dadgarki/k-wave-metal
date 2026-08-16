/**
 * @file      KWaveSession.h
 *
 * @brief     Library-style embedding of the Metal k-Wave solver: build a simulation from an
 *            in-memory description (no HDF5, no command line), step it interactively, and
 *            read the live pressure field straight from its shared Metal buffer. Used by the
 *            KWaveViz iPad app and the macOS session self-test.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef KWAVE_SESSION_H
#define KWAVE_SESSION_H

#include <functional>
#include <memory>

#include <KWaveCore/SimulationDescription.h>
#include <Utils/DimensionSizes.h>

class KSpaceFirstOrderSolver;
namespace MTL
{
  class Buffer;
  class Device;
  class CommandQueue;
}

/**
 * @class   KWaveSession
 * @brief   One interactive simulation: description in, steppable solver out.
 * @details At most one session may exist at a time (the solver's Parameters class is a
 *          singleton). Destroy the old session before creating the next; FFT plans are
 *          reused automatically when the grid shape does not change. All methods must be
 *          called from one thread. Errors throw std::exception subclasses - nothing exits.
 */
class KWaveSession
{
  public:
    /**
     * @brief Build a session: validates the description, allocates and fills all matrices,
     *        creates FFT plans and pipeline states, and runs the preprocessing phase.
     * @param [in] description    - The simulation to run.
     * @param [in] accumulatePMax - Track the running per-voxel signed pressure maximum
     *                              every step (one extra small kernel per step).
     * @throw std::invalid_argument / std::runtime_error on invalid setups or Metal errors.
     */
    explicit KWaveSession(const SimulationDescription& description,
                          const bool                   accumulatePMax = false);
    /// Destructor - frees the simulation; FFT plans survive for same-shape successors.
    ~KWaveSession();

    KWaveSession(const KWaveSession&) = delete;
    KWaveSession& operator=(const KWaveSession&) = delete;

    /**
     * @brief  Advance the simulation by up to n time steps (stops at the description's nt).
     * @param  [in] n - Number of steps to run; blocks until the GPU finished them.
     * @return Number of steps actually executed.
     */
    size_t stepBy(const size_t n);

    /// True once the simulation has reached its final time step.
    bool isFinished() const;

    /// Current time step index.
    size_t timeIndex() const;
    /// Grid dimensions.
    const DimensionSizes& dims() const { return mDims; }
    /// Time step [s].
    float dt() const { return mDt; }

    /// The live pressure field: shared-storage Metal buffer of nx*ny*nz floats (x fastest).
    MTL::Buffer* pressureBuffer() const;
    /// Host view of the pressure field (valid whenever stepBy is not executing).
    const float* pressureHostData() const;

    /// Running per-voxel signed pressure maximum (nullptr unless accumulatePMax was set).
    MTL::Buffer* pMaxBuffer() const { return mPMaxBuffer; }
    /// Restart the pressure-maximum accumulation.
    void resetPMax();

    /// The Metal device the simulation runs on (share it with any renderer).
    MTL::Device* device() const;
    /// The solver's command queue.
    MTL::CommandQueue* commandQueue() const;

  private:
    /// Copy description data (medium, sources, sensor) into the solver's shared buffers.
    void fillMatrices(const SimulationDescription& description);
    /// FFT plans, preprocessing, pipeline states, kernel-context buffer.
    void prepare();

    /// The solver instance (this class is its friend).
    std::unique_ptr<KSpaceFirstOrderSolver> mSolver;
    /// The single-time-step implementation for this simulation's flag combination.
    std::function<void(KSpaceFirstOrderSolver&)> mStepFunction;

    /// Grid dimensions and time step, cached from the description.
    DimensionSizes mDims;
    float          mDt = 0.0f;
    size_t         mNt = 0;

    /// Running signed pressure maximum (retained), or nullptr.
    MTL::Buffer*   mPMaxBuffer = nullptr;

    /// Grid shape of the previous session, to decide whether FFT plans can be reused.
    static DimensionSizes sLastPlannedDims;
};// end of KWaveSession
//----------------------------------------------------------------------------------------------------------------------

#endif /* KWAVE_SESSION_H */
