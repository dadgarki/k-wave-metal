/**
 * @file      FftComplexMatrix.h
 *
 * @author    Jiri Jaros (original CufftComplexMatrix) \n
 *            Faculty of Information Technology \n
 *            Brno University of Technology \n
 *            jarosjir@fit.vutbr.cz
 *
 * @brief     The header file containing the class implementing ND Real-To-Complex and
 *            Complex-To-Real transforms on the Metal GPU. This is the Metal replacement for
 *            CufftComplexMatrix; the actual FFT computation is delegated to an exchangeable
 *            backend (VkFFT or MPSGraph) behind the IFftBackend interface.
 *
 * @copyright Copyright (C) 2011 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#ifndef FFT_COMPLEX_MATRIX_H
#define FFT_COMPLEX_MATRIX_H

#include <memory>

#include <MatrixClasses/ComplexMatrix.h>

class RealMatrix;
class MetalComputeContext;
namespace MTL { class Buffer; }

/**
 * @class   IFftBackend
 * @brief   Interface hiding the concrete GPU FFT library behind uniform plan/exec calls.
 * @details Semantics contract (must match cuFFT, the physics kernels depend on it):
 *          \li R2C is out-of-place, real (nx, ny, nz) -> complex (nx/2+1, ny, nz).
 *          \li C2R is out-of-place, the inverse shape mapping.
 *          \li Neither direction normalizes - a round trip scales the data by nElements;
 *              the 1/N divider is folded into the physics kernels (fftDivider).
 *          \li exec* encodes GPU work into the compute context's current command buffer;
 *              the backend may end the context's current encoder (breakEncoder) if it must
 *              create its own.
 */
class IFftBackend
{
  public:
    virtual ~IFftBackend() = default;

    /**
     * @brief Create the forward plan for the given real-domain dimension sizes.
     * @param [in] realMatrixDims - Dimension sizes of the real (input) matrix.
     * @throw std::runtime_error  - If the plan can't be created.
     */
    virtual void createPlanR2C(const DimensionSizes& realMatrixDims) = 0;
    /**
     * @brief Create the inverse plan for the given real-domain dimension sizes.
     * @param [in] realMatrixDims - Dimension sizes of the real (output) matrix.
     * @throw std::runtime_error  - If the plan can't be created.
     */
    virtual void createPlanC2R(const DimensionSizes& realMatrixDims) = 0;

    /**
     * @brief Encode a forward R2C transform.
     * @param [in]  context       - Compute context to encode into.
     * @param [in]  realInput     - Buffer with real input data.
     * @param [out] complexOutput - Buffer receiving complex output data.
     */
    virtual void execR2C(MetalComputeContext& context,
                         MTL::Buffer*         realInput,
                         MTL::Buffer*         complexOutput) = 0;
    /**
     * @brief Encode an inverse C2R transform. The complex input may be overwritten.
     * @param [in]  context       - Compute context to encode into.
     * @param [in]  complexInput  - Buffer with complex input data.
     * @param [out] realOutput    - Buffer receiving real output data.
     */
    virtual void execC2R(MetalComputeContext& context,
                         MTL::Buffer*         complexInput,
                         MTL::Buffer*         realOutput) = 0;
};// end of IFftBackend
//----------------------------------------------------------------------------------------------------------------------

/**
 * @class   FftComplexMatrix
 * @brief   Class implementing ND (3D, 2D) Real-To-Complex and Complex-To-Real transforms on
 *          the Metal GPU. Method surface mirrors CufftComplexMatrix.
 * @details The 1D batched transforms (only needed for the --u_non_staggered output) are not
 *          implemented yet and throw; see the project plan's future-work notes.
 */
class FftComplexMatrix : public ComplexMatrix
{
  public:
    /// Default constructor not allowed.
    FftComplexMatrix() = delete;
    /**
     * @brief Constructor, inherited from ComplexMatrix.
     * @param [in] dimensionSizes - Dimension sizes of the matrix.
     */
    FftComplexMatrix(const DimensionSizes& dimensionSizes) : ComplexMatrix(dimensionSizes) { };
    /// Copy constructor not allowed.
    FftComplexMatrix(const FftComplexMatrix&) = delete;
    /// Destructor (Inherited from ComplexMatrix).
    virtual ~FftComplexMatrix() = default;

    /// Operator = is not allowed.
    FftComplexMatrix& operator=(const FftComplexMatrix&) = delete;

    /**
     * @brief Create the FFT plan for the 2D/3D Real-to-Complex transform.
     * @param [in] inMatrixDims  - The dimension sizes of the input matrix.
     * @throw std::runtime_error - If the plan can't be created.
     */
    static void createR2CFftPlanND(const DimensionSizes& inMatrixDims);
    /**
     * @brief Create the FFT plan for the 2D/3D Complex-to-Real transform.
     * @param [in] outMatrixDims - The dimension sizes of the output matrix.
     * @throw std::runtime_error - If the plan can't be created.
     */
    static void createC2RFftPlanND(const DimensionSizes& outMatrixDims);

    /// Create 1DX R2C plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createR2CFftPlan1DX(const DimensionSizes& inMatrixDims);
    /// Create 1DY R2C plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createR2CFftPlan1DY(const DimensionSizes& inMatrixDims);
    /// Create 1DZ R2C plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createR2CFftPlan1DZ(const DimensionSizes& inMatrixDims);
    /// Create 1DX C2R plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createC2RFftPlan1DX(const DimensionSizes& outMatrixDims);
    /// Create 1DY C2R plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createC2RFftPlan1DY(const DimensionSizes& outMatrixDims);
    /// Create 1DZ C2R plan - not implemented in the Metal port yet (--u_non_staggered).
    static void createC2RFftPlan1DZ(const DimensionSizes& outMatrixDims);

    /// Destroy all plans and the FFT backend.
    static void destroyAllPlansAndStaticData();

    /**
     * @brief Encode a forward 2D/3D Real-to-Complex transform of inMatrix into this matrix.
     * @param [in] inMatrix      - Real input matrix.
     * @throw std::runtime_error - If the plan is missing or execution fails.
     */
    void computeR2CFftND(RealMatrix& inMatrix);
    /**
     * @brief Encode an inverse 2D/3D Complex-to-Real transform of this matrix into outMatrix.
     * @param [out] outMatrix    - Real output matrix.
     * @throw std::runtime_error - If the plan is missing or execution fails.
     */
    void computeC2RFftND(RealMatrix& outMatrix);

    /// 1DX forward transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeR2CFft1DX(RealMatrix& inMatrix);
    /// 1DY forward transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeR2CFft1DY(RealMatrix& inMatrix);
    /// 1DZ forward transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeR2CFft1DZ(RealMatrix& inMatrix);
    /// 1DX inverse transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeC2RFft1DX(RealMatrix& outMatrix);
    /// 1DY inverse transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeC2RFft1DY(RealMatrix& outMatrix);
    /// 1DZ inverse transform - not implemented in the Metal port yet (--u_non_staggered).
    void computeC2RFft1DZ(RealMatrix& outMatrix);

  protected:
    /// The FFT backend shared by all instances; created by the first createXXFftPlanND call.
    static std::unique_ptr<IFftBackend> sBackend;

    /// Get the backend, throwing std::runtime_error if no plan has been created yet.
    static IFftBackend& getBackend();

  private:
    /// Create sBackend if it does not exist yet.
    static void ensureBackend();
};// end of FftComplexMatrix
//----------------------------------------------------------------------------------------------------------------------

#endif /* FFT_COMPLEX_MATRIX_H */
