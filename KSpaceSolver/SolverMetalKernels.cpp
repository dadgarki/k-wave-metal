/**
 * @file      SolverMetalKernels.cpp
 *
 * @brief     The host-side implementation encoding all Metal compute kernels used in the
 *            solver: pipeline-state creation with function-constant specialization, and the
 *            per-kernel dispatch methods.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <algorithm>
#include <stdexcept>

#include <Metal/Metal.hpp>

#include <KSpaceSolver/SolverMetalKernels.h>
#include <MatrixClasses/RealMatrix.h>
#include <MatrixClasses/IndexMatrix.h>
#include <MatrixClasses/FftComplexMatrix.h>
#include <Parameters/Parameters.h>
#include <Utils/MetalUtils.h>

/// Kernel function names in the metallib, indexed by KernelId.
static const char* kKernelNames[] =
{
  "computePressureGradient",
  "computeVelocityUniform",
  "computeVelocityHomogeneousNonuniform",
  "computeVelocityGradient",
  "computeVelocityGradientShiftNonuniform",
  "computeDensityNonlinear",
  "computeDensityLinear",
  "sumPressureNonlinearLossless",
  "computePressureTermsNonlinearPowerLaw",
  "computeAbsorbtionTerm",
  "sumPressureTermsNonlinearPowerLaw",
  "sumPressureNonlinearStokes",
  "sumPressureLinearLossless",
  "computePressureTermsLinearPowerLaw",
  "sumPressureTermsLinearPowerLaw",
  "sumPressureLinearStokes",
  "addPressureSource",
  "addTransducerSource",
  "addVelocitySource",
  "addPressureScaledSource",
  "addVelocityScaledSource",
  "insertSourceIntoScalingMatrix",
  "computeSourceGradient",
  "addInitialPressureSource",
  "computeInitialVelocityUniform",
  "computeInitialVelocityHomogeneousNonuniform",
};

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public methods ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Constructor - captures the specialization flags from Parameters.
 */
SolverMetalKernels::SolverMetalKernels(MetalParameters& metalParams)
  : mMetalParams(metalParams),
    mPsos{}
{
  const Parameters& params = Parameters::getInstance();

  mIsSim3D             = params.isSimulation3D();
  mRho0ScalarFlag      = params.getRho0ScalarFlag();
  mBOnAScalarFlag      = params.getBOnAScalarFlag();
  mC0ScalarFlag        = params.getC0ScalarFlag();
  // The absorb tau/eta values depend on c0, so they are matrices whenever c0 is
  // heterogeneous even if alpha_coeff itself is scalar - mirroring the alpha-flag remap in
  // the sComputeMainLoopImp dispatch table (c0 == false && alpha == true -> alpha = false).
  mAlphaCoefScalarFlag = params.getAlphaCoeffScalarFlag() && params.getC0ScalarFlag();

  mNElements        = params.getFullDimensionSizes().nElements();
  mNElementsComplex = params.getReducedDimensionSizes().nElements();
}// end of SolverMetalKernels
//----------------------------------------------------------------------------------------------------------------------

SolverMetalKernels::~SolverMetalKernels()
{
  for (auto& pso : mPsos)
  {
    if (pso) pso->release();
  }
}// end of ~SolverMetalKernels
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute spectral part of pressure gradient in between FFTs (k-space grid).
 */
void SolverMetalKernels::computePressureGradient()
{
  dispatch1D(KernelId::kComputePressureGradient, mNElementsComplex);
}// end of computePressureGradient
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic velocity for a uniform grid.
 */
void SolverMetalKernels::computeVelocityUniform()
{
  dispatch1D(KernelId::kComputeVelocityUniform, mNElements);
}// end of computeVelocityUniform
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic velocity for homogenous medium and nonuniform grid.
 */
void SolverMetalKernels::computeVelocityHomogeneousNonuniform()
{
  dispatch1D(KernelId::kComputeVelocityHomogeneousNonuniform, mNElements);
}// end of computeVelocityHomogeneousNonuniform
//----------------------------------------------------------------------------------------------------------------------

void SolverMetalKernels::computeVelocityShiftInX()
{
  throw std::runtime_error("computeVelocityShiftInX: --u_non_staggered_raw is not implemented "
                           "in the Metal version yet.");
}
void SolverMetalKernels::computeVelocityShiftInY()
{
  throw std::runtime_error("computeVelocityShiftInY: --u_non_staggered_raw is not implemented "
                           "in the Metal version yet.");
}
void SolverMetalKernels::computeVelocityShiftInZ()
{
  throw std::runtime_error("computeVelocityShiftInZ: --u_non_staggered_raw is not implemented "
                           "in the Metal version yet.");
}
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute spatial part of the velocity gradient in between FFTs on uniform grid (k-space grid).
 */
void SolverMetalKernels::computeVelocityGradient()
{
  dispatch1D(KernelId::kComputeVelocityGradient, mNElementsComplex);
}// end of computeVelocityGradient
//----------------------------------------------------------------------------------------------------------------------

/**
 * Shift gradient of acoustic velocity on non-uniform grid.
 */
void SolverMetalKernels::computeVelocityGradientShiftNonuniform()
{
  dispatch1D(KernelId::kComputeVelocityGradientShiftNonuniform, mNElements);
}// end of computeVelocityGradientShiftNonuniform
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic density for non-linear case.
 */
void SolverMetalKernels::computeDensityNonlinear()
{
  dispatch1D(KernelId::kComputeDensityNonlinear, mNElements);
}// end of computeDensityNonlinear
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic density for linear case.
 */
void SolverMetalKernels::computeDensityLinear()
{
  dispatch1D(KernelId::kComputeDensityLinear, mNElements);
}// end of computeDensityLinear
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms for new pressure in nonlinear lossless case.
 */
void SolverMetalKernels::sumPressureNonlinearLossless()
{
  dispatch1D(KernelId::kSumPressureNonlinearLossless, mNElements);
}// end of sumPressureNonlinearLossless
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute three temporary sums in the new pressure formula in non-linear power law case.
 */
void SolverMetalKernels::computePressureTermsNonlinearPowerLaw(RealMatrix& densitySum,
                                                               RealMatrix& nonlinearTerm,
                                                               RealMatrix& velocityGradientSum)
{
  dispatch1D(KernelId::kComputePressureTermsNonlinearPowerLaw, mNElements,
             {densitySum.getDeviceBuffer(), nonlinearTerm.getDeviceBuffer(),
              velocityGradientSum.getDeviceBuffer()});
}// end of computePressureTermsNonlinearPowerLaw
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute absorbing term with absorbNabla1 and absorbNabla2 (k-space grid, two spectra).
 */
void SolverMetalKernels::computeAbsorbtionTerm()
{
  dispatch1D(KernelId::kComputeAbsorbtionTerm, mNElementsComplex);
}// end of computeAbsorbtionTerm
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms to compute new pressure in non-linear power law case.
 */
void SolverMetalKernels::sumPressureTermsNonlinearPowerLaw(const RealMatrix& nonlinearTerm,
                                                           const RealMatrix& absorbTauTerm,
                                                           const RealMatrix& absorbEtaTerm)
{
  dispatch1D(KernelId::kSumPressureTermsNonlinearPowerLaw, mNElements,
             {nonlinearTerm.getDeviceBuffer(), absorbTauTerm.getDeviceBuffer(),
              absorbEtaTerm.getDeviceBuffer()});
}// end of sumPressureTermsNonlinearPowerLaw
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms to compute new pressure in nonlinear stokes case.
 */
void SolverMetalKernels::sumPressureNonlinearStokes()
{
  dispatch1D(KernelId::kSumPressureNonlinearStokes, mNElements);
}// end of sumPressureNonlinearStokes
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms for new pressure in linear lossless case.
 */
void SolverMetalKernels::sumPressureLinearLossless()
{
  dispatch1D(KernelId::kSumPressureLinearLossless, mNElements);
}// end of sumPressureLinearLossless
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute two temporary sums in the new pressure formula for linear power law case.
 */
void SolverMetalKernels::computePressureTermsLinearPowerLaw(RealMatrix& densitySum,
                                                            RealMatrix& velocityGradientSum)
{
  dispatch1D(KernelId::kComputePressureTermsLinearPowerLaw, mNElements,
             {densitySum.getDeviceBuffer(), velocityGradientSum.getDeviceBuffer()});
}// end of computePressureTermsLinearPowerLaw
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms to compute new pressure in linear power law case.
 */
void SolverMetalKernels::sumPressureTermsLinearPowerLaw(const RealMatrix& absorbTauTerm,
                                                        const RealMatrix& absorbEtaTerm,
                                                        const RealMatrix& densitySum)
{
  dispatch1D(KernelId::kSumPressureTermsLinearPowerLaw, mNElements,
             {absorbTauTerm.getDeviceBuffer(), absorbEtaTerm.getDeviceBuffer(),
              densitySum.getDeviceBuffer()});
}// end of sumPressureTermsLinearPowerLaw
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sum sub-terms to compute new pressure in linear stokes case.
 */
void SolverMetalKernels::sumPressureLinearStokes()
{
  dispatch1D(KernelId::kSumPressureLinearStokes, mNElements);
}// end of sumPressureLinearStokes
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add in pressure source term. The kernel reads sources from the KernelContext.
 */
void SolverMetalKernels::addPressureSource(const MatrixContainer& container)
{
  const unsigned int timeIndex =
    static_cast<unsigned int>(Parameters::getInstance().getTimeIndex());
  const size_t sourceSize =
    container.getMatrix<IndexMatrix>(MatrixContainer::MatrixIdx::kPressureSourceIndex).size();

  dispatch1D(KernelId::kAddPressureSource, sourceSize, {}, &timeIndex, sizeof(timeIndex));
}// end of addPressureSource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add transducer data source to velocity x component.
 */
void SolverMetalKernels::addTransducerSource(const MatrixContainer& container)
{
  const unsigned int timeIndex =
    static_cast<unsigned int>(Parameters::getInstance().getTimeIndex());
  const size_t sourceSize =
    container.getMatrix<IndexMatrix>(MatrixContainer::MatrixIdx::kVelocitySourceIndex).size();

  dispatch1D(KernelId::kAddTransducerSource, sourceSize, {}, &timeIndex, sizeof(timeIndex));
}// end of addTransducerSource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add in velocity source terms to the given velocity component.
 */
void SolverMetalKernels::addVelocitySource(RealMatrix&        velocity,
                                           const RealMatrix&  velocitySourceInput,
                                           const IndexMatrix& velocitySourceIndex)
{
  const unsigned int timeIndex =
    static_cast<unsigned int>(Parameters::getInstance().getTimeIndex());

  dispatch1D(KernelId::kAddVelocitySource, velocitySourceIndex.size(),
             {velocity.getDeviceBuffer(), velocitySourceInput.getDeviceBuffer(),
              velocitySourceIndex.getDeviceBuffer()},
             &timeIndex, sizeof(timeIndex));
}// end of addVelocitySource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add scaled pressure source to acoustic density.
 */
void SolverMetalKernels::addPressureScaledSource(const RealMatrix& scalingSource)
{
  dispatch1D(KernelId::kAddPressureScaledSource, mNElements,
             {scalingSource.getDeviceBuffer()});
}// end of addPressureScaledSource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add scaled velocity source to the given velocity component.
 */
void SolverMetalKernels::addVelocityScaledSource(RealMatrix&       velocity,
                                                 const RealMatrix& scalingSource)
{
  dispatch1D(KernelId::kAddVelocityScaledSource, mNElements,
             {velocity.getDeviceBuffer(), scalingSource.getDeviceBuffer()});
}// end of addVelocityScaledSource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Insert source signal into scaling matrix.
 */
void SolverMetalKernels::insertSourceIntoScalingMatrix(RealMatrix&        scaledSource,
                                                       const RealMatrix&  sourceInput,
                                                       const IndexMatrix& sourceIndex,
                                                       const size_t       manyFlag)
{
  struct { unsigned int timeIndex; unsigned int manyFlag; } scalars =
  {
    static_cast<unsigned int>(Parameters::getInstance().getTimeIndex()),
    static_cast<unsigned int>(manyFlag)
  };

  dispatch1D(KernelId::kInsertSourceIntoScalingMatrix, sourceIndex.size(),
             {scaledSource.getDeviceBuffer(), sourceInput.getDeviceBuffer(),
              sourceIndex.getDeviceBuffer()},
             &scalars, sizeof(scalars));
}// end of insertSourceIntoScalingMatrix
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute source gradient (k-space grid).
 */
void SolverMetalKernels::computeSourceGradient(FftComplexMatrix& sourceSpectrum,
                                               const RealMatrix& sourceKappa)
{
  dispatch1D(KernelId::kComputeSourceGradient, mNElementsComplex,
             {sourceSpectrum.getDeviceBuffer(), sourceKappa.getDeviceBuffer()});
}// end of computeSourceGradient
//----------------------------------------------------------------------------------------------------------------------

/**
 * Add initial pressure source to the pressure matrix and update density matrices.
 */
void SolverMetalKernels::addInitialPressureSource()
{
  dispatch1D(KernelId::kAddInitialPressureSource, mNElements);
}// end of addInitialPressureSource
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic velocity for initial pressure problem, homogenous medium, non-uniform grid.
 */
void SolverMetalKernels::computeInitialVelocityHomogeneousNonuniform()
{
  dispatch1D(KernelId::kComputeInitialVelocityHomogeneousNonuniform, mNElements);
}// end of computeInitialVelocityHomogeneousNonuniform
//----------------------------------------------------------------------------------------------------------------------

/**
 * Compute acoustic velocity for initial pressure problem, uniform grid.
 */
void SolverMetalKernels::computeInitialVelocityUniform()
{
  dispatch1D(KernelId::kComputeInitialVelocityUniform, mNElements);
}// end of computeInitialVelocityUniform
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Private methods --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Get (creating and caching on first use) the pipeline state for a kernel. The five
 * specialization flags are baked in as function constants, mirroring the CUDA template
 * parameters - but only for the one combination this simulation actually runs.
 */
MTL::ComputePipelineState* SolverMetalKernels::pso(const KernelId kernelId)
{
  MTL::ComputePipelineState*& cached = mPsos[size_t(kernelId)];
  if (cached) return cached;

  // Pool scoped to the specialization: function/pipeline creation autoreleases framework
  // temporaries that must drain before the MTL::Function released below goes away.
  ScopedAutoreleasePool pool;

  MTL::FunctionConstantValues* constants = MTL::FunctionConstantValues::alloc()->init();
  constants->setConstantValue(&mIsSim3D,             MTL::DataTypeBool, NS::UInteger(0));
  constants->setConstantValue(&mRho0ScalarFlag,      MTL::DataTypeBool, NS::UInteger(1));
  constants->setConstantValue(&mBOnAScalarFlag,      MTL::DataTypeBool, NS::UInteger(2));
  constants->setConstantValue(&mC0ScalarFlag,        MTL::DataTypeBool, NS::UInteger(3));
  constants->setConstantValue(&mAlphaCoefScalarFlag, MTL::DataTypeBool, NS::UInteger(4));

  NS::Error*  error = nullptr;
  const char* name  = kKernelNames[size_t(kernelId)];

  MTL::Function* function = mMetalParams.getLibrary()->newFunction(
    NS::String::string(name, NS::UTF8StringEncoding), constants, &error);
  constants->release();
  if (!function)
  {
    throwMetalError(std::string("Failed to specialize Metal kernel '") + name + "'", error);
  }

  cached = mMetalParams.getDevice()->newComputePipelineState(function, &error);
  function->release();
  if (!cached)
  {
    throwMetalError(std::string("Failed to create pipeline state for Metal kernel '") + name + "'",
                    error);
  }

  return cached;
}// end of pso
//----------------------------------------------------------------------------------------------------------------------

/**
 * Encode a 1D dispatch of the kernel over nThreads threads (one thread per element).
 * dispatchThreads (non-uniform threadgroups) issues exactly nThreads threads, so kernels
 * need no bounds check - matching the CUDA grid-stride loops' coverage exactly.
 */
void SolverMetalKernels::dispatch1D(const KernelId kernelId,
                                    const size_t   nThreads,
                                    const std::initializer_list<MTL::Buffer*>& buffers,
                                    const void*    scalars,
                                    const size_t   scalarsSize)
{
  if (nThreads == 0) return;

  MetalComputeContext&        context  = mMetalParams.getComputeContext();
  MTL::ComputePipelineState*  pipeline = pso(kernelId);
  MTL::ComputeCommandEncoder* encoder  = context.encoder();

  encoder->setComputePipelineState(pipeline);
  // Re-bind the KernelContext each dispatch - the FFT library rebinds slots on this encoder.
  encoder->setBuffer(context.getKernelContextBuffer(), 0, 0);

  NS::UInteger bufferIndex = 1;
  for (MTL::Buffer* buffer : buffers)
  {
    encoder->setBuffer(buffer, 0, bufferIndex++);
  }
  if (scalars)
  {
    encoder->setBytes(scalars, scalarsSize, bufferIndex);
  }

  const NS::UInteger executionWidth = pipeline->threadExecutionWidth();
  NS::UInteger groupWidth = std::min<NS::UInteger>(pipeline->maxTotalThreadsPerThreadgroup(), 256);
  groupWidth = std::max(executionWidth, (groupWidth / executionWidth) * executionWidth);

  encoder->dispatchThreads(MTL::Size(nThreads, 1, 1), MTL::Size(groupWidth, 1, 1));
}// end of dispatch1D
//----------------------------------------------------------------------------------------------------------------------
