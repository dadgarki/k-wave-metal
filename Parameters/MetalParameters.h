/**
 * @file      MetalParameters.h
 *
 * @brief     The class responsible for Metal runtime setup: device selection, command queue,
 *            shader library and the compute context used to encode work. Metal replacement
 *            for CudaParameters.
 *
 * @copyright Copyright (C) 2015 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#ifndef METAL_PARAMETERS_H
#define METAL_PARAMETERS_H

#include <functional>
#include <string>

#include <Metal/Metal.hpp>

#include <Utils/DimensionSizes.h>

/**
 * @class   MetalComputeContext
 * @brief   Owns the current command buffer and compute encoder for the simulation.
 * @details All kernel encodes go through this class. A lazily opened serial compute encoder
 *          provides CUDA-default-stream ordering semantics. The FFT backend may require its
 *          own encoder; breakEncoder() ends the current one while keeping the command buffer.
 */
class MetalComputeContext
{
  public:
    /// Constructor.
    explicit MetalComputeContext(MTL::CommandQueue* queue) : mQueue(queue) {}
    /// Destructor - does not flush outstanding work.
    ~MetalComputeContext();

    /// Copy constructor not allowed.
    MetalComputeContext(const MetalComputeContext&) = delete;
    /// Operator = not allowed.
    MetalComputeContext& operator=(const MetalComputeContext&) = delete;

    /// Get the current compute encoder, opening a command buffer and encoder if needed.
    MTL::ComputeCommandEncoder* encoder();
    /// Get the current command buffer, opening one if needed.
    MTL::CommandBuffer*         commandBuffer();

    /// End the current encoder but keep the command buffer open (used around the FFT library).
    void breakEncoder();

    /**
     * @brief   Zero a buffer in command-stream order (GPU-side blit fill).
     * @details The Metal equivalent of cudaMemset on the default stream: the zero happens
     *          after all previously encoded work and before anything encoded later. A plain
     *          host-side memset would run before the GPU executes this step's earlier kernels.
     * @param   [in] buffer      - Buffer to zero.
     * @param   [in] sizeInBytes - Number of bytes to zero.
     */
    void fillWithZeros(MTL::Buffer* buffer, const size_t sizeInBytes);

    /**
     * @brief  Commit the current command buffer.
     * @return The committed command buffer (retained by the context until the next commit),
     *         or nullptr if nothing was encoded.
     */
    MTL::CommandBuffer* commit();

    /// Commit the current command buffer and wait for the GPU to finish it.
    void commitAndWait();

    /// Wait until every command buffer committed by this context has completed.
    void waitForAllWork();

    /**
     * @brief Set the hook invoked whenever a new compute encoder is opened.
     * @details Used by MetalMatrixContainer to bind the KernelContext buffer at index 0 and
     *          mark all matrix buffers resident (useResources) on every fresh encoder.
     */
    void setEncoderBootstrap(std::function<void(MTL::ComputeCommandEncoder*)> bootstrap)
    {
      mEncoderBootstrap = std::move(bootstrap);
    }

    /**
     * @brief Set/get the KernelContext buffer solver dispatches bind at index 0.
     * @details The FFT library rebinds buffer slots on the shared encoder, so every solver
     *          dispatch re-binds this buffer rather than relying on the encoder bootstrap.
     */
    void setKernelContextBuffer(MTL::Buffer* buffer) { mKernelContextBuffer = buffer; }
    /// Get the KernelContext buffer (may be nullptr before the container is created).
    MTL::Buffer* getKernelContextBuffer() const      { return mKernelContextBuffer; }

  private:
    /// Throw std::runtime_error if the command buffer finished with an error.
    static void checkCommandBufferError(MTL::CommandBuffer* commandBuffer);

    /// Command queue, not owned.
    MTL::CommandQueue*          mQueue;
    /// Current, uncommitted command buffer (retained), or nullptr.
    MTL::CommandBuffer*         mCommandBuffer  = nullptr;
    /// Current open compute encoder, or nullptr.
    MTL::ComputeCommandEncoder* mEncoder        = nullptr;
    /// Most recently committed command buffer (retained), or nullptr.
    MTL::CommandBuffer*         mLastCommitted  = nullptr;
    /// KernelContext buffer bound at index 0 of every solver dispatch, not owned.
    MTL::Buffer*                mKernelContextBuffer = nullptr;
    /// Per-encoder bootstrap hook.
    std::function<void(MTL::ComputeCommandEncoder*)> mEncoderBootstrap;
};// end of MetalComputeContext
//----------------------------------------------------------------------------------------------------------------------

/**
 * @class   MetalParameters
 * @brief   Class responsible for Metal runtime setup.
 * @details Selects the Metal device, creates the command queue, loads the shader library
 *          embedded in the executable and owns the MetalComputeContext. The class can only
 *          be constructed from inside Parameters and there mustn't be more than 1 instance.
 */
class MetalParameters
{
  public:
    /// Only Parameters can create this class.
    friend class Parameters;

    /// Copy constructor not allowed.
    MetalParameters(const MetalParameters&) = delete;
    /// Destructor.
    ~MetalParameters();

    /// Operator = not allowed.
    MetalParameters& operator=(const MetalParameters&) = delete;

    /**
     * @brief  Get index of the device being used.
     * @return Index into MTLCopyAllDevices of the selected device.
     */
    int getDeviceIdx() const { return mDeviceIdx; }

    /**
     * @brief  Get the name of the device being used.
     * @return Name of the GPU being used, e.g., "Apple M3 Max", or "N/A" before selection.
     */
    std::string getDeviceName() const;

    /**
     * @brief Select Metal device for execution and create queue, library and context.
     * @param [in] deviceIdx     - Device to acquire, default is the system default device.
     *
     * @throw std::runtime_error - If there is no Metal device with the given index.
     * @throw std::runtime_error - If the device does not support the required feature set
     *                             (Apple7 family and argument buffers tier 2).
     */
    void selectDevice(const int deviceIdx = kDefaultDeviceIdx);

    /// Get the Metal device.
    MTL::Device*        getDevice()        const { return mDevice; }
    /// Get the command queue.
    MTL::CommandQueue*  getCommandQueue()  const { return mCommandQueue; }
    /// Get the shader library (embedded metallib).
    MTL::Library*       getLibrary()       const { return mLibrary; }
    /// Get the compute context used to encode all GPU work.
    MetalComputeContext& getComputeContext()     { return *mComputeContext; }

    /**
     * @brief  Check the simulation memory footprint against the device working set size.
     * @param  [in] requiredBytes - Bytes the simulation is about to allocate.
     * @return true if the footprint fits into the recommended working set.
     */
    bool checkMemory(const size_t requiredBytes) const;

    /// Default device index - use the system default Metal device.
    static constexpr int kDefaultDeviceIdx = -1;

  private:
    /// Default constructor - only friend class can create an instance.
    MetalParameters() = default;

    /// Load the metallib embedded in the executable into mLibrary.
    void loadEmbeddedLibrary();

    /// Index of the device the code is being run on (-1 = system default).
    int                  mDeviceIdx      = kDefaultDeviceIdx;
    /// Selected Metal device (retained).
    MTL::Device*         mDevice         = nullptr;
    /// Command queue (retained).
    MTL::CommandQueue*   mCommandQueue   = nullptr;
    /// Shader library from the embedded metallib (retained).
    MTL::Library*        mLibrary        = nullptr;
    /// Compute context wrapping the command queue.
    MetalComputeContext* mComputeContext = nullptr;
};// end of MetalParameters
//----------------------------------------------------------------------------------------------------------------------

#endif /* METAL_PARAMETERS_H */
