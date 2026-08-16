/**
 * @file      KWaveSession.cpp
 *
 * @brief     Implementation of the library-style solver embedding: description-driven setup,
 *            interactive stepping, and direct field access.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <cstring>
#include <limits>
#include <stdexcept>

#include <Metal/Metal.hpp>

#include <KWaveCore/KWaveSession.h>
#include <KSpaceSolver/KSpaceFirstOrderSolver.h>
#include <MatrixClasses/FftComplexMatrix.h>
#include <OutputStreams/OutputStreamsMetalKernels.h>
#include <Parameters/Parameters.h>

using MI = MatrixContainer::MatrixIdx;
using SD = Parameters::SimulationDimension;

DimensionSizes KWaveSession::sLastPlannedDims = DimensionSizes(0, 0, 0);

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

KWaveSession::KWaveSession(const SimulationDescription& description,
                           const bool                   accumulatePMax)
{
  Parameters& params = Parameters::getInstance();

  // FFT plans survive same-shape sessions; a shape change tears them down first.
  const DimensionSizes newDims(description.nx, description.ny, description.nz);
  if (!(sLastPlannedDims == newDims))
  {
    FftComplexMatrix::destroyAllPlansAndStaticData();
    sLastPlannedDims = DimensionSizes(0, 0, 0);
  }

  params.resetSimulationState();
  params.initFromDescription(description);
  params.selectDevice();          // no-op after the first session in the process

  KSpaceFirstOrderSolver::sPreserveStaticGpuState = true;

  mSolver.reset(new KSpaceFirstOrderSolver());
  mDims = newDims;
  mDt   = description.dt;
  mNt   = description.nt;

  mSolver->allocateMemory();
  fillMatrices(description);
  prepare();
  sLastPlannedDims = newDims;

  // Resolve the per-step implementation for this simulation's flag combination.
  mStepFunction = KSpaceFirstOrderSolver::sComputeTimeStepImp[
    std::make_tuple(params.getSimulationDimension(),
                    params.getRho0ScalarFlag(),
                    params.getBOnAScalarFlag(),
                    params.getC0ScalarFlag(),
                    params.getAlphaCoeffScalarFlag())];

  if (accumulatePMax)
  {
    mPMaxBuffer = device()->newBuffer(mDims.nElements() * sizeof(float),
                                      MTL::ResourceStorageModeShared);
    if (!mPMaxBuffer)
    {
      throw std::bad_alloc();
    }
    resetPMax();
  }
}// end of KWaveSession
//----------------------------------------------------------------------------------------------------------------------

KWaveSession::~KWaveSession()
{
  if (mPMaxBuffer)
  {
    mPMaxBuffer->release();
  }
  // The solver destructor frees all matrices and pipeline states it owns; FFT plans and
  // sampling pipelines stay alive (sPreserveStaticGpuState) for the next session.
  mSolver.reset();
}// end of ~KWaveSession
//----------------------------------------------------------------------------------------------------------------------

/**
 * Advance the simulation by up to n time steps.
 */
size_t KWaveSession::stepBy(const size_t n)
{
  Parameters& params = Parameters::getInstance();

  size_t executed = 0;
  while ((executed < n) && (params.getTimeIndex() < mNt))
  {
    mStepFunction(*mSolver);
    executed++;

    if (mPMaxBuffer)
    {
      // Reuses the whole-domain sampling kernel with the max operator.
      OutputStreamsMetalKernels::sampleAll(BaseOutputStream::ReduceOperator::kMax,
                                           mPMaxBuffer,
                                           mSolver->getRealMatrix(MI::kP).getDeviceBuffer(),
                                           mDims.nElements());
      params.getMetalParameters().getComputeContext().commitAndWait();
    }
  }
  return executed;
}// end of stepBy
//----------------------------------------------------------------------------------------------------------------------

bool KWaveSession::isFinished() const
{
  return Parameters::getInstance().getTimeIndex() >= mNt;
}// end of isFinished
//----------------------------------------------------------------------------------------------------------------------

size_t KWaveSession::timeIndex() const
{
  return Parameters::getInstance().getTimeIndex();
}// end of timeIndex
//----------------------------------------------------------------------------------------------------------------------

MTL::Buffer* KWaveSession::pressureBuffer() const
{
  return mSolver->getRealMatrix(MI::kP).getDeviceBuffer();
}// end of pressureBuffer
//----------------------------------------------------------------------------------------------------------------------

const float* KWaveSession::pressureHostData() const
{
  return mSolver->getRealMatrix(MI::kP).getHostData();
}// end of pressureHostData
//----------------------------------------------------------------------------------------------------------------------

/**
 * Restart the pressure-maximum accumulation.
 */
void KWaveSession::resetPMax()
{
  if (!mPMaxBuffer) return;

  float* data = static_cast<float*>(mPMaxBuffer->contents());
  const size_t nElements = mDims.nElements();
  for (size_t i = 0; i < nElements; i++)
  {
    data[i] = -std::numeric_limits<float>::max();
  }
}// end of resetPMax
//----------------------------------------------------------------------------------------------------------------------

MTL::Device* KWaveSession::device() const
{
  return Parameters::getInstance().getMetalParameters().getDevice();
}// end of device
//----------------------------------------------------------------------------------------------------------------------

MTL::CommandQueue* KWaveSession::commandQueue() const
{
  return Parameters::getInstance().getMetalParameters().getCommandQueue();
}// end of commandQueue
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Copy description data into the solver's shared buffers (the file-driven path's
 * loadDataFromInputFile equivalent). Index data follows the input-file convention:
 * 1-based, rebased by the solver during preprocessing.
 */
void KWaveSession::fillMatrices(const SimulationDescription& d)
{
  const size_t nElements = d.nElements();

  auto copyReal = [this](const MI idx, const std::vector<float>& src)
  {
    std::memcpy(mSolver->getRealMatrix(idx).getHostData(), src.data(), src.size() * sizeof(float));
  };
  auto copyIndex = [this](const MI idx, const std::vector<size_t>& src)
  {
    std::memcpy(mSolver->getIndexMatrix(idx).getHostData(), src.data(), src.size() * sizeof(size_t));
  };

  // Minimal 1-point sensor mask (1-based center index); no output streams exist, so it is
  // never sampled - it only keeps the standard preprocessing path intact.
  mSolver->getIndexMatrix(MI::kSensorMaskIndex).getHostData()[0] =
    1 + (d.nz / 2) * d.nx * d.ny + (d.ny / 2) * d.nx + (d.nx / 2);

  // Medium. kC2 holds raw c0 until preprocessing squares it; density matrices hold raw
  // staggered rho0 until preprocessing converts them to dt/rho0Sg*.
  if (!d.c0.empty())   copyReal(MI::kC2, d.c0);
  if (!d.rho0.empty())
  {
    copyReal(MI::kRho0,      d.rho0);
    copyReal(MI::kDtRho0Sgx, d.rho0Sgx);
    copyReal(MI::kDtRho0Sgy, d.rho0Sgy);
    if (d.is3D()) copyReal(MI::kDtRho0Sgz, d.rho0Sgz);
  }
  if (!d.bOnA.empty()) copyReal(MI::kBOnA, d.bOnA);
  // A heterogeneous alpha map is staged in temp1 (the file-driven path loads it there too).
  if ((d.absorbing != 0) && !d.alphaCoeff.empty()) copyReal(MI::kTemp1RealND, d.alphaCoeff);

  // Sources.
  if (!d.p0.empty())
  {
    if (d.p0.size() != nElements)
    {
      throw std::invalid_argument("KWaveSession: p0 must have nx*ny*nz elements.");
    }
    copyReal(MI::kInitialPressureSourceInput, d.p0);
  }

  if (d.pressureSource.isActive())
  {
    copyIndex(MI::kPressureSourceIndex, d.pressureSource.indices);
    copyReal(MI::kPressureSourceInput,  d.pressureSource.signal);
  }

  const auto& u = d.velocitySource;
  if (!u.indices.empty() && (!u.signalUx.empty() || !u.signalUy.empty() || !u.signalUz.empty()))
  {
    copyIndex(MI::kVelocitySourceIndex, u.indices);
    if (!u.signalUx.empty())            copyReal(MI::kVelocityXSourceInput, u.signalUx);
    if (!u.signalUy.empty())            copyReal(MI::kVelocityYSourceInput, u.signalUy);
    if (d.is3D() && !u.signalUz.empty()) copyReal(MI::kVelocityZSourceInput, u.signalUz);
  }
}// end of fillMatrices
//----------------------------------------------------------------------------------------------------------------------

/**
 * FFT plans, preprocessing, pipeline states, kernel-context buffer - the middle of the CLI
 * solver's compute() without any of its file I/O or logging.
 */
void KWaveSession::prepare()
{
  Parameters& params = Parameters::getInstance();

  mSolver->initializeFftPlans();

  if (params.isSimulation3D())
  {
    mSolver->preProcessing<SD::k3D>();
  }
  else
  {
    mSolver->preProcessing<SD::k2D>();
  }

  mSolver->mSolverKernels.reset(new SolverMetalKernels(params.getMetalParameters()));
  mSolver->mMetalMatrixContainer.create(mSolver->mMatrixContainer);
}// end of prepare
//----------------------------------------------------------------------------------------------------------------------
