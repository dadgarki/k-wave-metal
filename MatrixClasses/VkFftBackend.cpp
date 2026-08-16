/**
 * @file      VkFftBackend.cpp
 *
 * @brief     VkFFT (Metal backend) implementation of IFftBackend.
 *
 * @details   This translation unit owns the single vkFFT.h inclusion. vkFFT.h defines the
 *            metal-cpp private-implementation macros itself, which makes this file also the
 *            project's metal-cpp implementation TU - no other file may define
 *            NS/MTL/CA_PRIVATE_IMPLEMENTATION.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

// vkFFT.h must come first: it defines the metal-cpp implementation macros and includes
// Metal.hpp itself; any earlier plain include would strip the implementation symbols.
#define VKFFT_BACKEND 5
#include "vkFFT.h"

#include <stdexcept>

#include <MatrixClasses/VkFftBackend.h>
#include <Parameters/Parameters.h>

/// Holder of the VkFFT application and the planning sizes it points into.
struct VkFftBackend::Impl
{
  VkFFTApplication app          = VKFFT_ZERO_INIT;
  pfUINT           complexBytes = 0;
  pfUINT           realBytes    = 0;
  bool             initialized  = false;
};

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

VkFftBackend::~VkFftBackend()
{
  if (mImpl)
  {
    if (mImpl->initialized)
    {
      deleteVkFFT(&mImpl->app);
    }
    delete mImpl;
  }
}// end of ~VkFftBackend
//----------------------------------------------------------------------------------------------------------------------

void VkFftBackend::createPlanR2C(const DimensionSizes& realMatrixDims)
{
  ensurePlan(realMatrixDims);
}// end of createPlanR2C
//----------------------------------------------------------------------------------------------------------------------

void VkFftBackend::createPlanC2R(const DimensionSizes& realMatrixDims)
{
  ensurePlan(realMatrixDims);
}// end of createPlanC2R
//----------------------------------------------------------------------------------------------------------------------

void VkFftBackend::execR2C(MetalComputeContext& context,
                           MTL::Buffer*         realInput,
                           MTL::Buffer*         complexOutput)
{
  append(context, -1, realInput, complexOutput);
}// end of execR2C
//----------------------------------------------------------------------------------------------------------------------

void VkFftBackend::execC2R(MetalComputeContext& context,
                           MTL::Buffer*         complexInput,
                           MTL::Buffer*         realOutput)
{
  append(context, 1, realOutput, complexInput);
}// end of execC2R
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Create the shared VkFFT application for the given real-domain dims (idempotent).
 * One application serves both directions and every matrix pair - buffers arrive per launch.
 */
void VkFftBackend::ensurePlan(const DimensionSizes& realMatrixDims)
{
  if (mImpl)
  {
    if (!(mRealDims == realMatrixDims))
    {
      throw std::runtime_error("VkFftBackend: plans for two different shapes requested.");
    }
    return;
  }

  MetalParameters& metalParams = Parameters::getInstance().getMetalParameters();

  mImpl     = new Impl();
  mRealDims = realMatrixDims;

  const size_t nReal    = realMatrixDims.nElements();
  const size_t nComplex = (realMatrixDims.nx / 2 + 1) * realMatrixDims.ny * realMatrixDims.nz;

  mImpl->realBytes    = pfUINT(nReal * sizeof(float));
  mImpl->complexBytes = pfUINT(nComplex * 2 * sizeof(float));

  const bool is3D = (realMatrixDims.nz > 1);

  VkFFTConfiguration conf = VKFFT_ZERO_INIT;
  conf.FFTdim  = is3D ? 3 : 2;
  conf.size[0] = pfUINT(realMatrixDims.nx);
  conf.size[1] = pfUINT(realMatrixDims.ny);
  conf.size[2] = pfUINT(is3D ? realMatrixDims.nz : 1);
  conf.device  = metalParams.getDevice();
  conf.queue   = metalParams.getCommandQueue();

  conf.performR2C       = 1;    // R2C/C2R decomposition
  conf.normalize        = 0;    // cuFFT semantics: no normalization in either direction
  conf.isInputFormatted = 1;    // real data lives in a separate, unpadded buffer
  conf.inverseReturnToInputBuffer = 1;   // C2R writes the real result to the "input" buffer

  conf.bufferSize      = &mImpl->complexBytes;
  conf.inputBufferSize = &mImpl->realBytes;

  const VkFFTResult result = initializeVkFFT(&mImpl->app, conf);
  if (result != VKFFT_SUCCESS)
  {
    throw std::runtime_error("VkFftBackend: initializeVkFFT failed with code " +
                             std::to_string(int(result)) + ".");
  }
  mImpl->initialized = true;
}// end of ensurePlan
//----------------------------------------------------------------------------------------------------------------------

/**
 * Append one transform to the compute context's current command buffer/encoder.
 * VkFFT rebinds buffer slots on the shared encoder, so solver dispatches re-bind the
 * KernelContext at every dispatch (see SolverMetalKernels::dispatch1D).
 */
void VkFftBackend::append(MetalComputeContext& context,
                          int                  direction,
                          MTL::Buffer*         realBuffer,
                          MTL::Buffer*         complexBuffer)
{
  if (!mImpl || !mImpl->initialized)
  {
    throw std::runtime_error("VkFftBackend: transform requested before plan creation.");
  }

  VkFFTLaunchParams launch = VKFFT_ZERO_INIT;
  launch.commandBuffer  = context.commandBuffer();
  launch.commandEncoder = context.encoder();
  launch.inputBuffer    = &realBuffer;
  launch.buffer         = &complexBuffer;

  const VkFFTResult result = VkFFTAppend(&mImpl->app, direction, &launch);
  if (result != VKFFT_SUCCESS)
  {
    throw std::runtime_error("VkFftBackend: VkFFTAppend failed with code " +
                             std::to_string(int(result)) + ".");
  }
}// end of append
//----------------------------------------------------------------------------------------------------------------------
