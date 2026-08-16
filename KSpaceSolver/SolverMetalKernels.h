/**
 * @file      SolverMetalKernels.h
 *
 * @author    Jiri Jaros (original SolverCudaKernels) \n
 *            Faculty of Information Technology \n
 *            Brno University of Technology \n
 *            jarosjir@fit.vutbr.cz
 *
 * @brief     The host-side class encoding all Metal compute kernels used in the solver.
 *            Metal replacement for the SolverCudaKernels template class.
 *
 * @details   Where CUDA compiled all 32 combinations of the five specialization flags
 *            (simulation dimension, rho0/BonA/c0/alphaCoef scalar) as templates, Metal
 *            specializes at pipeline-creation time via function constants - after the input
 *            file is parsed, so exactly one pipeline state per kernel is created for the
 *            flag combination actually simulated. The class is therefore a regular class
 *            constructed with the flags, not a template.
 *
 * @copyright Copyright (C) 2011 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#ifndef SOLVER_METAL_KERNELS_H
#define SOLVER_METAL_KERNELS_H

#include <array>
#include <cstddef>
#include <initializer_list>

#include <Containers/MatrixContainer.h>

class RealMatrix;
class IndexMatrix;
class FftComplexMatrix;
class MetalParameters;
class MetalComputeContext;
namespace MTL
{
  class Buffer;
  class ComputePipelineState;
}

/**
 * @class   SolverMetalKernels
 * @brief   Encodes the solver's Metal compute kernels into the compute context.
 * @details Method surface mirrors SolverCudaKernels. Elementwise kernels take no explicit
 *          arguments - they read matrix addresses and scalars from the KernelContext buffer
 *          bound at index 0 by the encoder bootstrap. Kernels operating on temporary or
 *          source matrices additionally bind those buffers at indices 1+.
 */
class SolverMetalKernels
{
  public:
    /// Default constructor not allowed.
    SolverMetalKernels() = delete;
    /**
     * @brief Constructor - captures the specialization flags from Parameters.
     * @param [in] metalParams - Metal runtime (device, library, compute context).
     */
    explicit SolverMetalKernels(MetalParameters& metalParams);
    /// Copy constructor not allowed.
    SolverMetalKernels(const SolverMetalKernels&) = delete;
    /// Destructor.
    ~SolverMetalKernels();

    /// Operator = not allowed.
    SolverMetalKernels& operator=(const SolverMetalKernels&) = delete;

    /// Compute spectral part of pressure gradient in between FFTs.
    void computePressureGradient();

    /// Compute acoustic velocity for a uniform grid.
    void computeVelocityUniform();
    /// Compute acoustic velocity for homogenous medium and nonuniform grid.
    void computeVelocityHomogeneousNonuniform();

    /// Compute the velocity shift in Fourier space over x (--u_non_staggered, not implemented yet).
    void computeVelocityShiftInX();
    /// Compute the velocity shift in Fourier space over y (--u_non_staggered, not implemented yet).
    void computeVelocityShiftInY();
    /// Compute the velocity shift in Fourier space over z (--u_non_staggered, not implemented yet).
    void computeVelocityShiftInZ();

    /// Compute spatial part of the velocity gradient in between FFTs on uniform grid.
    void computeVelocityGradient();
    /// Shift gradient of acoustic velocity on non-uniform grid.
    void computeVelocityGradientShiftNonuniform();

    /// Compute acoustic density for non-linear case.
    void computeDensityNonlinear();
    /// Compute acoustic density for linear case.
    void computeDensityLinear();

    /// Sum sub-terms for new pressure in nonlinear lossless case.
    void sumPressureNonlinearLossless();
    /**
     * @brief Compute three temporary sums in the new pressure formula in non-linear power law case.
     * @param [out] densitySum          - rhox + rhoy + rhoz;
     * @param [out] nonlinearTerm       - BonA * (rhox + rhoy + rhoz)^2 / (2 * rho0) + (rhox + rhoy + rhoz);
     * @param [out] velocityGradientSum - rho0 * (duxdx + duydy + duzdz);
     */
    void computePressureTermsNonlinearPowerLaw(RealMatrix& densitySum,
                                               RealMatrix& nonlinearTerm,
                                               RealMatrix& velocityGradientSum);
    /// Compute absorbing term with absorbNabla1 and absorbNabla2.
    void computeAbsorbtionTerm();
    /**
     * @brief Sum sub-terms to compute new pressure in non-linear power law case.
     * @param [in] nonlinearTerm - Nonlinear term.
     * @param [in] absorbTauTerm - Absorb tau term from the pressure eq.
     * @param [in] absorbEtaTerm - Absorb eta term from the pressure eq.
     */
    void sumPressureTermsNonlinearPowerLaw(const RealMatrix& nonlinearTerm,
                                           const RealMatrix& absorbTauTerm,
                                           const RealMatrix& absorbEtaTerm);
    /// Sum sub-terms to compute new pressure in nonlinear stokes case.
    void sumPressureNonlinearStokes();

    /// Sum sub-terms for new pressure in linear lossless case.
    void sumPressureLinearLossless();
    /**
     * @brief Compute two temporary sums in the new pressure formula for linear power law case.
     * @param [out] densitySum          - rhox + rhoy + rhoz;
     * @param [out] velocityGradientSum - rho0 * (duxdx + duydy + duzdz);
     */
    void computePressureTermsLinearPowerLaw(RealMatrix& densitySum,
                                            RealMatrix& velocityGradientSum);
    /**
     * @brief Sum sub-terms to compute new pressure in linear power law case.
     * @param [in] absorbTauTerm - Absorb tau term from the pressure eq.
     * @param [in] absorbEtaTerm - Absorb eta term from the pressure eq.
     * @param [in] densitySum    - Sum of acoustic density.
     */
    void sumPressureTermsLinearPowerLaw(const RealMatrix& absorbTauTerm,
                                        const RealMatrix& absorbEtaTerm,
                                        const RealMatrix& densitySum);
    /// Sum sub-terms to compute new pressure in linear stokes case.
    void sumPressureLinearStokes();

    /**
     * @brief Add in pressure source term.
     * @param [in] container - Container with all matrices.
     */
    void addPressureSource(const MatrixContainer& container);
    /**
     * @brief Add transducer data source to velocity x component.
     * @param [in] container - Container with all matrices.
     */
    void addTransducerSource(const MatrixContainer& container);
    /**
     * @brief Add in velocity source terms.
     * @param [in, out] velocity            - Velocity matrix to update.
     * @param [in]      velocitySourceInput - Source input to add.
     * @param [in]      velocitySourceIndex - Source geometry index matrix.
     */
    void addVelocitySource(RealMatrix&        velocity,
                           const RealMatrix&  velocitySourceInput,
                           const IndexMatrix& velocitySourceIndex);

    /**
     * @brief Add scaled pressure source to acoustic density.
     * @param [in] scalingSource - Scaled source.
     */
    void addPressureScaledSource(const RealMatrix& scalingSource);
    /**
     * @brief Add scaled velocity source to acoustic density.
     * @param [in, out] velocity      - Velocity matrix to update.
     * @param [in]      scalingSource - Scaled source.
     */
    void addVelocityScaledSource(RealMatrix&       velocity,
                                 const RealMatrix& scalingSource);
    /**
     * @brief Insert source signal into scaling matrix.
     * @param [out] scaledSource - Temporary matrix to insert the source into before scaling.
     * @param [in]  sourceInput  - Source input signal.
     * @param [in]  sourceIndex  - Source geometry.
     * @param [in]  manyFlag     - Number of time series in the source input.
     */
    void insertSourceIntoScalingMatrix(RealMatrix&        scaledSource,
                                       const RealMatrix&  sourceInput,
                                       const IndexMatrix& sourceIndex,
                                       const size_t       manyFlag);
    /**
     * @brief Compute source gradient.
     * @param [in, out] sourceSpectrum - Source spectrum.
     * @param [in]      sourceKappa    - Source kappa.
     */
    void computeSourceGradient(FftComplexMatrix& sourceSpectrum,
                               const RealMatrix& sourceKappa);

    /// Add initial pressure source to the pressure matrix and update density matrices.
    void addInitialPressureSource();

    /// Compute acoustic velocity for initial pressure problem, homogenous medium, non-uniform grid.
    void computeInitialVelocityHomogeneousNonuniform();
    /// Compute acoustic velocity for initial pressure problem, uniform grid.
    void computeInitialVelocityUniform();

  private:
    /**
     * @enum  KernelId
     * @brief Identifiers of the kernel functions in the metallib, used to index the pipeline cache.
     */
    enum class KernelId : size_t
    {
      kComputePressureGradient = 0,
      kComputeVelocityUniform,
      kComputeVelocityHomogeneousNonuniform,
      kComputeVelocityGradient,
      kComputeVelocityGradientShiftNonuniform,
      kComputeDensityNonlinear,
      kComputeDensityLinear,
      kSumPressureNonlinearLossless,
      kComputePressureTermsNonlinearPowerLaw,
      kComputeAbsorbtionTerm,
      kSumPressureTermsNonlinearPowerLaw,
      kSumPressureNonlinearStokes,
      kSumPressureLinearLossless,
      kComputePressureTermsLinearPowerLaw,
      kSumPressureTermsLinearPowerLaw,
      kSumPressureLinearStokes,
      kAddPressureSource,
      kAddTransducerSource,
      kAddVelocitySource,
      kAddPressureScaledSource,
      kAddVelocityScaledSource,
      kInsertSourceIntoScalingMatrix,
      kComputeSourceGradient,
      kAddInitialPressureSource,
      kComputeInitialVelocityUniform,
      kComputeInitialVelocityHomogeneousNonuniform,

      kCount
    };// end of KernelId

    /// Get (creating and caching on first use) the pipeline state for a kernel.
    MTL::ComputePipelineState* pso(const KernelId kernelId);

    /**
     * @brief Encode a 1D dispatch of the kernel over nThreads threads (one thread per element).
     * @param [in] kernelId - Which kernel to dispatch.
     * @param [in] nThreads - Number of threads (grid elements).
     * @param [in] buffers  - Optional explicit buffers bound from index 1 upward.
     * @param [in] scalars  - Optional POD blob bound via setBytes after the explicit buffers.
     */
    void dispatch1D(const KernelId kernelId,
                    const size_t   nThreads,
                    const std::initializer_list<MTL::Buffer*>& buffers = {},
                    const void*    scalars     = nullptr,
                    const size_t   scalarsSize = 0);

    /// Metal runtime, not owned.
    MetalParameters& mMetalParams;

    /// The five specialization flags baked into every pipeline created by this instance.
    bool mIsSim3D;
    bool mRho0ScalarFlag;
    bool mBOnAScalarFlag;
    bool mC0ScalarFlag;
    bool mAlphaCoefScalarFlag;

    /// Full grid element count (real space).
    size_t mNElements;
    /// Reduced grid element count (k-space).
    size_t mNElementsComplex;

    /// Pipeline cache indexed by KernelId.
    std::array<MTL::ComputePipelineState*, size_t(KernelId::kCount)> mPsos;
};// end of SolverMetalKernels
//----------------------------------------------------------------------------------------------------------------------

#endif /* SOLVER_METAL_KERNELS_H */
