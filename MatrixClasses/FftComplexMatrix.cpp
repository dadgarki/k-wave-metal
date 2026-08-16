/**
 * @file      FftComplexMatrix.cpp
 *
 * @brief     The implementation of the ND R2C/C2R transform wrapper. Plan creation routes to
 *            the selected GPU FFT backend; the backend itself is chosen and implemented in
 *            the FFT milestone (VkFFT-Metal vs MPSGraph spike).
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <stdexcept>

#include <MatrixClasses/FftComplexMatrix.h>
#include <MatrixClasses/RealMatrix.h>
#include <MatrixClasses/VkFftBackend.h>
#include <Parameters/Parameters.h>

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Static members ----------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

std::unique_ptr<IFftBackend> FftComplexMatrix::sBackend = nullptr;

/// Error message for the not-yet-implemented batched 1D transforms.
namespace
{
  const char* kErrFmt1DFftNotImplemented =
    "The batched 1D FFT path (--u_non_staggered_raw) is not implemented in the Metal version yet.";
}

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Create the FFT plan for the 2D/3D Real-to-Complex transform.
 */
void FftComplexMatrix::createR2CFftPlanND(const DimensionSizes& inMatrixDims)
{
  ensureBackend();
  sBackend->createPlanR2C(inMatrixDims);
}// end of createR2CFftPlanND
//----------------------------------------------------------------------------------------------------------------------

/**
 * Create the FFT plan for the 2D/3D Complex-to-Real transform.
 */
void FftComplexMatrix::createC2RFftPlanND(const DimensionSizes& outMatrixDims)
{
  ensureBackend();
  sBackend->createPlanC2R(outMatrixDims);
}// end of createC2RFftPlanND
//----------------------------------------------------------------------------------------------------------------------

void FftComplexMatrix::createR2CFftPlan1DX(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::createR2CFftPlan1DY(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::createR2CFftPlan1DZ(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::createC2RFftPlan1DX(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::createC2RFftPlan1DY(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::createC2RFftPlan1DZ(const DimensionSizes&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
//----------------------------------------------------------------------------------------------------------------------

/**
 * Destroy all plans and the FFT backend.
 */
void FftComplexMatrix::destroyAllPlansAndStaticData()
{
  sBackend.reset();
}// end of destroyAllPlansAndStaticData
//----------------------------------------------------------------------------------------------------------------------

/**
 * Encode a forward 2D/3D Real-to-Complex transform of inMatrix into this matrix.
 */
void FftComplexMatrix::computeR2CFftND(RealMatrix& inMatrix)
{
  getBackend().execR2C(Parameters::getInstance().getMetalParameters().getComputeContext(),
                       inMatrix.getDeviceBuffer(),
                       getDeviceBuffer());
}// end of computeR2CFftND
//----------------------------------------------------------------------------------------------------------------------

/**
 * Encode an inverse 2D/3D Complex-to-Real transform of this matrix into outMatrix.
 */
void FftComplexMatrix::computeC2RFftND(RealMatrix& outMatrix)
{
  getBackend().execC2R(Parameters::getInstance().getMetalParameters().getComputeContext(),
                       getDeviceBuffer(),
                       outMatrix.getDeviceBuffer());
}// end of computeC2RFftND
//----------------------------------------------------------------------------------------------------------------------

void FftComplexMatrix::computeR2CFft1DX(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::computeR2CFft1DY(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::computeR2CFft1DZ(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::computeC2RFft1DX(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::computeC2RFft1DY(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
void FftComplexMatrix::computeC2RFft1DZ(RealMatrix&)
{
  throw std::runtime_error(kErrFmt1DFftNotImplemented);
}
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Protected methods -------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Get the backend, throwing std::runtime_error if no plan has been created yet.
 */
IFftBackend& FftComplexMatrix::getBackend()
{
  if (!sBackend)
  {
    throw std::runtime_error("FFT plans have not been created.");
  }
  return *sBackend;
}// end of getBackend
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Create sBackend if it does not exist yet.
 */
void FftComplexMatrix::ensureBackend()
{
  if (!sBackend)
  {
    // VkFFT's Metal backend, chosen by the M2 spike (beats MPSGraph on correctness across
    // odd/non-pow2 shapes and on speed at every tested size).
    sBackend.reset(new VkFftBackend());
  }
}// end of ensureBackend
//----------------------------------------------------------------------------------------------------------------------
