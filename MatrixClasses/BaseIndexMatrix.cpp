/**
 * @file      BaseIndexMatrix.cpp
 *
 * @author    Jiri Jaros \n
 *            Faculty of Information Technology \n
 *            Brno University of Technology \n
 *            jarosjir@fit.vutbr.cz
 *
 * @brief     The implementation file containing the base class for index matrices (based on
 *            the size_t datatype). Metal port: the matrix is backed by one shared-storage
 *            MTLBuffer, so host and device share the same memory and no transfers are needed.
 *
 * @copyright Copyright (C) 2011 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#include <Metal/Metal.hpp>

#include <MatrixClasses/BaseIndexMatrix.h>
#include <Parameters/Parameters.h>
#include <Utils/DimensionSizes.h>

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Default constructor.
 */
BaseIndexMatrix::BaseIndexMatrix()
  : BaseMatrix(),
    mDimensionSizes(),
    mSize(0),
    mCapacity(0),
    mHostData(nullptr),
    mBuffer(nullptr)
{

}// end of BaseIndexMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Zero all allocated elements in parallel. \n
 * Also work as the first touch strategy on NUMA machines.
 */
void BaseIndexMatrix::zeroMatrix()
{
  #pragma omp parallel for schedule (static)
  for (size_t i = 0; i < mCapacity; i++)
  {
    mHostData[i] = size_t(0);
  }
}// end of zeroMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Copy data from host -> device. A no-op with unified memory.
 */
void BaseIndexMatrix::copyToDevice()
{

}// end of copyToDevice
//----------------------------------------------------------------------------------------------------------------------

/**
 * Copy data from device -> host. A no-op with unified memory.
 */
void BaseIndexMatrix::copyFromDevice()
{

}// end of copyFromDevice
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Protected methods -------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Allocate a shared-storage Metal buffer sized by the capacity and expose its contents as the
 * host data pointer.
 */
void BaseIndexMatrix::allocateMemory()
{
  const size_t sizeInBytes = mCapacity * sizeof(size_t);

  mBuffer = Parameters::getInstance().getMetalParameters().getDevice()
              ->newBuffer(sizeInBytes, MTL::ResourceStorageModeShared);
  if (!mBuffer)
  {
    throw std::bad_alloc();
  }

  mHostData = static_cast<size_t*>(mBuffer->contents());

  zeroMatrix();
}// end of allocateMemory
//----------------------------------------------------------------------------------------------------------------------

/**
 * Free memory.
 */
void BaseIndexMatrix::freeMemory()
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
