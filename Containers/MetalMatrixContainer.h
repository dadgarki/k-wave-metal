/**
 * @file      MetalMatrixContainer.h
 *
 * @brief     The class building and maintaining the KernelContext argument buffer: the
 *            DeviceConstants and the table of GPU addresses of all matrices, bound at
 *            buffer(0) of every solver kernel. Metal replacement for CudaMatrixContainer
 *            and CudaDeviceConstants' upload path.
 *
 * @copyright Copyright (C) 2019 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#ifndef METAL_MATRIX_CONTAINER_H
#define METAL_MATRIX_CONTAINER_H

#include <vector>

#include <Containers/MatrixContainer.h>

namespace MTL
{
  class Buffer;
  class ComputeCommandEncoder;
}

/**
 * @class   MetalMatrixContainer
 * @brief   Builds the KernelContext buffer from a populated MatrixContainer and installs the
 *          per-encoder bootstrap (bind at index 0 + mark all matrices resident).
 * @details Create it once after MatrixContainer::createMatrices(); call update() again after
 *          checkpoint restore (buffer contents may be refreshed at any time the GPU is idle).
 */
class MetalMatrixContainer
{
  public:
    /// Default constructor.
    MetalMatrixContainer() = default;
    /// Copy constructor not allowed.
    MetalMatrixContainer(const MetalMatrixContainer&) = delete;
    /// Destructor.
    ~MetalMatrixContainer();

    /// Operator = not allowed.
    MetalMatrixContainer& operator=(const MetalMatrixContainer&) = delete;

    /**
     * @brief Allocate the KernelContext buffer, fill constants and the address table, and
     *        install the encoder bootstrap on the compute context.
     * @param [in] matrixContainer - Populated matrix container.
     */
    void create(MatrixContainer& matrixContainer);

    /// Refresh the DeviceConstants and address table (e.g., after checkpoint restore).
    void update(MatrixContainer& matrixContainer);

    /// Get the KernelContext buffer (bound at index 0 of every solver kernel).
    MTL::Buffer* getContextBuffer() const { return mContextBuffer; }

    /**
     * @brief Bootstrap a freshly opened compute encoder: bind the KernelContext buffer at
     *        index 0 and declare every matrix buffer resident for indirect access.
     * @param [in] encoder - The encoder to bootstrap.
     */
    void bootstrapEncoder(MTL::ComputeCommandEncoder* encoder) const;

  private:
    /// Fill the DeviceConstants part of the context buffer from Parameters.
    void fillDeviceConstants();
    /// Fill the address table part of the context buffer from the matrix container.
    void fillAddressTable(MatrixContainer& matrixContainer);

    /// The KernelContext buffer (retained).
    MTL::Buffer*              mContextBuffer = nullptr;
    /// All matrix buffers, for the per-encoder useResources call.
    std::vector<MTL::Buffer*> mResidentBuffers;
};// end of MetalMatrixContainer
//----------------------------------------------------------------------------------------------------------------------

#endif /* METAL_MATRIX_CONTAINER_H */
