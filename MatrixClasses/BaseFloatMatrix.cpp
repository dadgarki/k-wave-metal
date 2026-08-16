/**
 * @file      BaseFloatMatrix.cpp
 *
 * @author    Jiri Jaros \n
 *            Faculty of Information Technology \n
 *            Brno University of Technology \n
 *            jarosjir@fit.vutbr.cz
 *
 * @brief     The implementation file containing the base class for single precision floating
 *            point numbers (floats). Metal port: the matrix is backed by one shared-storage
 *            MTLBuffer, so host and device share the same memory and no transfers are needed.
 *
 * @copyright Copyright (C) 2011 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#include <Metal/Metal.hpp>

#include <MatrixClasses/BaseFloatMatrix.h>
#include <Parameters/Parameters.h>
#include <Utils/DimensionSizes.h>
#include <Logger/Logger.h>

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Default constructor.
 */
BaseFloatMatrix::BaseFloatMatrix()
  : BaseMatrix(),
    mDimensionSizes(),
    mSize(0),
    mCapacity(0),
    mHostData(nullptr),
    mBuffer(nullptr)
{

}// end of BaseFloatMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Zero all allocated elements in parallel. \n
 * Also work as the first touch strategy on NUMA machines.
 */
void BaseFloatMatrix::zeroMatrix()
{
  #pragma omp parallel for schedule (static)
  for (size_t i = 0; i < mCapacity; i++)
  {
    mHostData[i] = 0.0f;
  }
}// end of zeroMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Zero all allocated elements on device, in command-stream order (the CUDA version used
 * cudaMemset on the default stream; a host-side memset would run before the GPU executes
 * this time step's earlier kernels that share the buffer).
 */
void BaseFloatMatrix::zeroDeviceMatrix()
{
  Parameters::getInstance().getMetalParameters().getComputeContext()
    .fillWithZeros(mBuffer, mCapacity * sizeof(float));
}// end of zeroDeviceMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Calculate matrix = scalar / matrix.
 */
void BaseFloatMatrix::scalarDividedBy(const float scalar)
{
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < mCapacity; i++)
  {
    mHostData[i] = scalar / mHostData[i];
  }
}// end of scalarDividedBy
//----------------------------------------------------------------------------------------------------------------------

/**
 * Copy data from host -> device. A no-op with unified memory.
 */
void BaseFloatMatrix::copyToDevice()
{

}// end of copyToDevice
//----------------------------------------------------------------------------------------------------------------------

/**
 * Copy data from device -> host. A no-op with unified memory.
 */
void BaseFloatMatrix::copyFromDevice()
{

}// end of copyFromDevice
//----------------------------------------------------------------------------------------------------------------------


//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Protected methods -------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Allocate a shared-storage Metal buffer sized by the capacity and expose its contents as the
 * host data pointer. The buffer contents are page aligned, satisfying every alignment
 * requirement the code previously met with _mm_malloc.
 */
void BaseFloatMatrix::allocateMemory()
{
  const size_t sizeInBytes = mCapacity * sizeof(float);

  mBuffer = Parameters::getInstance().getMetalParameters().getDevice()
              ->newBuffer(sizeInBytes, MTL::ResourceStorageModeShared);
  if (!mBuffer)
  {
    throw std::bad_alloc();
  }

  mHostData = static_cast<float*>(mBuffer->contents());

  // This has to be done for simulations based on input sources
  zeroMatrix();
}// end of allocateMemory
//----------------------------------------------------------------------------------------------------------------------

/**
 * Free memory.
 */
void BaseFloatMatrix::freeMemory()
{
  if (mBuffer)
  {
    mBuffer->release();
  }
  mBuffer   = nullptr;
  mHostData = nullptr;
}// end of freeMemory
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//
