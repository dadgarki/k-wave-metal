/**
 * @file      VkFftBackend.h
 *
 * @brief     The production GPU FFT backend: VkFFT's Metal backend, wrapped behind
 *            IFftBackend. Chosen by the M2 spike over MPSGraph (better performance on all
 *            tested shapes, exact cuFFT semantics including odd and non-power-of-two sizes).
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef VK_FFT_BACKEND_H
#define VK_FFT_BACKEND_H

#include <MatrixClasses/FftComplexMatrix.h>
#include <Utils/DimensionSizes.h>

/**
 * @class   VkFftBackend
 * @brief   IFftBackend implementation on top of VkFFT (Metal backend).
 * @details One VkFFT application serves both directions: R2C appends with direction -1,
 *          C2R with direction +1 (inverseReturnToInputBuffer). Real buffers are unpadded
 *          and supplied per launch; the complex buffer uses the cuFFT (nx/2+1, ny, nz)
 *          layout. No normalization in either direction (fftDivider lives in the kernels).
 */
class VkFftBackend : public IFftBackend
{
  public:
    /// Constructor.
    VkFftBackend() = default;
    /// Destructor - releases the VkFFT application.
    virtual ~VkFftBackend() override;

    virtual void createPlanR2C(const DimensionSizes& realMatrixDims) override;
    virtual void createPlanC2R(const DimensionSizes& realMatrixDims) override;

    virtual void execR2C(MetalComputeContext& context,
                         MTL::Buffer*         realInput,
                         MTL::Buffer*         complexOutput) override;
    virtual void execC2R(MetalComputeContext& context,
                         MTL::Buffer*         complexInput,
                         MTL::Buffer*         realOutput) override;

  private:
    /// Create the shared VkFFT application for the given real-domain dims (idempotent).
    void ensurePlan(const DimensionSizes& realMatrixDims);

    /**
     * @brief Append one transform to the compute context's current command buffer/encoder.
     * @param [in] context       - Compute context to encode into.
     * @param [in] direction     - -1 forward (R2C), +1 inverse (C2R).
     * @param [in] realBuffer    - Unpadded real buffer (input for R2C, output for C2R).
     * @param [in] complexBuffer - Complex buffer in cuFFT layout.
     */
    void append(MetalComputeContext& context,
                int                  direction,
                MTL::Buffer*         realBuffer,
                MTL::Buffer*         complexBuffer);

    /// Opaque holder of the VkFFT application (vkFFT.h stays private to the .cpp).
    struct Impl;
    Impl* mImpl = nullptr;

    /// Real-domain dims the plan was created for.
    DimensionSizes mRealDims = DimensionSizes(0, 0, 0);
};// end of VkFftBackend
//----------------------------------------------------------------------------------------------------------------------

#endif /* VK_FFT_BACKEND_H */
