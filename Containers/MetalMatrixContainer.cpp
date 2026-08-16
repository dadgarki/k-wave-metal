/**
 * @file      MetalMatrixContainer.cpp
 *
 * @brief     The implementation of the KernelContext argument buffer: DeviceConstants and the
 *            GPU address table of all matrices.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <stdexcept>

#include <Metal/Metal.hpp>

#include <Containers/MetalMatrixContainer.h>
#include <KSpaceSolver/Kernels/KernelContext.h>
#include <MatrixClasses/BaseFloatMatrix.h>
#include <MatrixClasses/BaseIndexMatrix.h>
#include <Parameters/Parameters.h>

// The shared MatrixId enum is the host <-> GPU ABI. Verify it stays in lockstep with
// MatrixContainer::MatrixIdx, whose values index the address table.
using MI  = MatrixContainer::MatrixIdx;
static_assert(kMatrixContainerSize == MatrixContainer::getMatrixIdxCount(),
              "MatrixId and MatrixContainer::MatrixIdx diverge in size");
static_assert(size_t(MatrixId::kKappa)             == size_t(MI::kKappa) &&
              size_t(MatrixId::kP)                 == size_t(MI::kP) &&
              size_t(MatrixId::kDtRho0Sgz)         == size_t(MI::kDtRho0Sgz) &&
              size_t(MatrixId::kPmlZ)              == size_t(MI::kPmlZ) &&
              size_t(MatrixId::kAbsorbNabla2)      == size_t(MI::kAbsorbNabla2) &&
              size_t(MatrixId::kDelayMask)         == size_t(MI::kDelayMask) &&
              size_t(MatrixId::kDzudznSgz)         == size_t(MI::kDzudznSgz) &&
              size_t(MatrixId::kZShiftNegR)        == size_t(MI::kZShiftNegR) &&
              size_t(MatrixId::kTempFftX)          == size_t(MI::kTempCufftX) &&
              size_t(MatrixId::kTempFftShift)      == size_t(MI::kTempCufftShift),
              "MatrixId and MatrixContainer::MatrixIdx diverge in values");

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

MetalMatrixContainer::~MetalMatrixContainer()
{
  // Detach from the (longer-lived) compute context: the encoder bootstrap captured `this`
  // and the kernel-context buffer is about to be released.
  if (mContextBuffer)
  {
    MetalComputeContext& context = Parameters::getInstance().getMetalParameters().getComputeContext();
    context.setEncoderBootstrap(nullptr);
    context.setKernelContextBuffer(nullptr);

    mContextBuffer->release();
  }
}// end of ~MetalMatrixContainer
//----------------------------------------------------------------------------------------------------------------------

/**
 * Allocate the KernelContext buffer, fill it and install the encoder bootstrap.
 */
void MetalMatrixContainer::create(MatrixContainer& matrixContainer)
{
  MetalParameters& metalParams = Parameters::getInstance().getMetalParameters();

  mContextBuffer = metalParams.getDevice()->newBuffer(sizeof(KernelContext),
                                                      MTL::ResourceStorageModeShared);
  if (!mContextBuffer)
  {
    throw std::bad_alloc();
  }

  update(matrixContainer);

  metalParams.getComputeContext().setKernelContextBuffer(mContextBuffer);
  metalParams.getComputeContext().setEncoderBootstrap(
    [this](MTL::ComputeCommandEncoder* encoder) { bootstrapEncoder(encoder); });
}// end of create
//----------------------------------------------------------------------------------------------------------------------

/**
 * Refresh the DeviceConstants and address table.
 */
void MetalMatrixContainer::update(MatrixContainer& matrixContainer)
{
  fillDeviceConstants();
  fillAddressTable(matrixContainer);
}// end of update
//----------------------------------------------------------------------------------------------------------------------

/**
 * Bootstrap a freshly opened compute encoder.
 */
void MetalMatrixContainer::bootstrapEncoder(MTL::ComputeCommandEncoder* encoder) const
{
  encoder->setBuffer(mContextBuffer, 0, 0);

  if (!mResidentBuffers.empty())
  {
    encoder->useResources(reinterpret_cast<const MTL::Resource* const*>(mResidentBuffers.data()),
                          mResidentBuffers.size(),
                          MTL::ResourceUsageRead | MTL::ResourceUsageWrite);
  }
}// end of bootstrapEncoder
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Fill the DeviceConstants part of the context buffer from Parameters.
 * Field-for-field port of CudaParameters::setUpDeviceConstants.
 */
void MetalMatrixContainer::fillDeviceConstants()
{
  Parameters&          params          = Parameters::getInstance();
  const DimensionSizes fullDimSizes    = params.getFullDimensionSizes();
  const DimensionSizes reducedDimSizes = params.getReducedDimensionSizes();

  DeviceConstants& c = static_cast<KernelContext*>(mContextBuffer->contents())->c;

  c.simulationDimension = (params.isSimulation3D()) ? 3u : 2u;

  c.nx        = static_cast<unsigned int>(fullDimSizes.nx);
  c.ny        = static_cast<unsigned int>(fullDimSizes.ny);
  c.nz        = static_cast<unsigned int>(fullDimSizes.nz);
  c.nElements = static_cast<unsigned int>(fullDimSizes.nElements());

  c.nxComplex        = static_cast<unsigned int>(reducedDimSizes.nx);
  c.nyComplex        = static_cast<unsigned int>(reducedDimSizes.ny);
  c.nzComplex        = static_cast<unsigned int>(reducedDimSizes.nz);
  c.nElementsComplex = static_cast<unsigned int>(reducedDimSizes.nElements());

  c.fftDivider  = 1.0f / fullDimSizes.nElements();
  c.fftDividerX = 1.0f / fullDimSizes.nx;
  c.fftDividerY = 1.0f / fullDimSizes.ny;
  c.fftDividerZ = 1.0f / fullDimSizes.nz;

  c.dt    = params.getDt();
  c.dtBy2 = params.getDt() * 2.0f;
  c.c2    = params.getC2Scalar();

  c.rho0      = params.getRho0Scalar();
  c.dtRho0    = params.getRho0Scalar() * params.getDt();
  c.dtRho0Sgx = params.getDtRho0SgxScalar();
  c.dtRho0Sgy = params.getDtRho0SgyScalar();
  c.dtRho0Sgz = params.getDtRho0SgzScalar();

  c.bOnA      = params.getBOnAScalar();
  c.absorbTau = params.getAbsorbTauScalar();
  c.absorbEta = params.getAbsorbEtaScalar();

  c.velocitySourceSize = static_cast<unsigned int>(params.getVelocitySourceIndexSize());
  c.velocitySourceMode = static_cast<unsigned int>(params.getVelocitySourceMode());
  c.velocitySourceMany = static_cast<unsigned int>(params.getVelocitySourceMany());

  c.pressureSourceSize = static_cast<unsigned int>(params.getPressureSourceIndexSize());
  c.pressureSourceMode = static_cast<unsigned int>(params.getPressureSourceMode());
  c.pressureSourceMany = static_cast<unsigned int>(params.getPressureSourceMany());

  c.pad0 = 0u;
  c.pad1 = 0u;
}// end of fillDeviceConstants
//----------------------------------------------------------------------------------------------------------------------

/**
 * Fill the address table part of the context buffer from the matrix container.
 * Absent matrices get address 0; kernels never dereference them thanks to the
 * function-constant specialization (mirrors the CUDA nullptr semantics).
 */
void MetalMatrixContainer::fillAddressTable(MatrixContainer& matrixContainer)
{
  KernelContext* context = static_cast<KernelContext*>(mContextBuffer->contents());

  for (size_t i = 0; i < kMatrixContainerSize; i++)
  {
    context->matrices[i] = 0;
  }
  mResidentBuffers.clear();

  matrixContainer.forEachRecord(
    [this, context](const MatrixContainer::MatrixIdx matrixIdx, const MatrixRecord& record)
    {
      if (!record.matrixPtr) return;

      using MatrixType = MatrixRecord::MatrixType;

      MTL::Buffer* buffer =
        (record.matrixType == MatrixType::kIndex)
          ? static_cast<BaseIndexMatrix*>(record.matrixPtr)->getDeviceBuffer()
          : static_cast<BaseFloatMatrix*>(record.matrixPtr)->getDeviceBuffer();

      if (buffer)
      {
        context->matrices[size_t(matrixIdx)] = buffer->gpuAddress();
        mResidentBuffers.push_back(buffer);
      }
    });
}// end of fillAddressTable
//----------------------------------------------------------------------------------------------------------------------
