/**
 * @file      MetalParameters.cpp
 *
 * @brief     The implementation file for Metal runtime setup - device selection, command
 *            queue, embedded shader library and the compute context.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <stdexcept>

#include <dispatch/dispatch.h>
#include <TargetConditionals.h>

#include <Parameters/MetalParameters.h>
#include <Utils/MetalUtils.h>

#ifndef KWAVE_DEFAULT_METAL_LIBRARY
// Byte array with the compiled metallib, generated at build time by cmake/EmbedMetallib.cmake.
extern "C" const unsigned char kspaceKernelsMetallib[];
extern "C" const unsigned long kspaceKernelsMetallibSize;
#endif

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ MetalComputeContext -----------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

MetalComputeContext::~MetalComputeContext()
{
  if (mEncoder)
  {
    mEncoder->endEncoding();
    mEncoder->release();
  }
  if (mCommandBuffer) mCommandBuffer->release();
  if (mLastCommitted) mLastCommitted->release();
}// end of ~MetalComputeContext
//----------------------------------------------------------------------------------------------------------------------

/**
 * Get the current command buffer, opening one if needed.
 */
MTL::CommandBuffer* MetalComputeContext::commandBuffer()
{
  if (!mCommandBuffer)
  {
    mCommandBuffer = mQueue->commandBuffer();
    mCommandBuffer->retain();
  }
  return mCommandBuffer;
}// end of commandBuffer
//----------------------------------------------------------------------------------------------------------------------

/**
 * Get the current compute encoder, opening a command buffer and encoder if needed.
 */
MTL::ComputeCommandEncoder* MetalComputeContext::encoder()
{
  if (!mEncoder)
  {
    mEncoder = commandBuffer()->computeCommandEncoder();
    mEncoder->retain();
    if (mEncoderBootstrap) mEncoderBootstrap(mEncoder);
  }
  return mEncoder;
}// end of encoder
//----------------------------------------------------------------------------------------------------------------------

/**
 * End the current encoder but keep the command buffer open.
 */
void MetalComputeContext::breakEncoder()
{
  if (mEncoder)
  {
    mEncoder->endEncoding();
    mEncoder->release();
    mEncoder = nullptr;
  }
}// end of breakEncoder
//----------------------------------------------------------------------------------------------------------------------

/**
 * Zero a buffer in command-stream order via a blit fill.
 */
void MetalComputeContext::fillWithZeros(MTL::Buffer* buffer, const size_t sizeInBytes)
{
  breakEncoder();

  MTL::BlitCommandEncoder* blitEncoder = commandBuffer()->blitCommandEncoder();
  blitEncoder->fillBuffer(buffer, NS::Range(0, sizeInBytes), 0);
  blitEncoder->endEncoding();
}// end of fillWithZeros
//----------------------------------------------------------------------------------------------------------------------

/**
 * Commit the current command buffer.
 */
MTL::CommandBuffer* MetalComputeContext::commit()
{
  breakEncoder();
  if (!mCommandBuffer) return mLastCommitted;

  mCommandBuffer->commit();
  if (mLastCommitted) mLastCommitted->release();
  mLastCommitted = mCommandBuffer;   // transfer the retain
  mCommandBuffer = nullptr;
  return mLastCommitted;
}// end of commit
//----------------------------------------------------------------------------------------------------------------------

/**
 * Commit the current command buffer and wait for the GPU to finish it.
 */
void MetalComputeContext::commitAndWait()
{
  MTL::CommandBuffer* committed = commit();
  if (committed)
  {
    committed->waitUntilCompleted();
    checkCommandBufferError(committed);
  }
}// end of commitAndWait
//----------------------------------------------------------------------------------------------------------------------

/**
 * Wait until every command buffer committed by this context has completed.
 */
void MetalComputeContext::waitForAllWork()
{
  // Command buffers on one queue execute in order, so waiting for the newest is sufficient.
  commitAndWait();
}// end of waitForAllWork
//----------------------------------------------------------------------------------------------------------------------

/**
 * Throw std::runtime_error if the command buffer finished with an error.
 */
void MetalComputeContext::checkCommandBufferError(MTL::CommandBuffer* commandBuffer)
{
  if (commandBuffer->status() == MTL::CommandBufferStatusError)
  {
    throwMetalError("Metal command buffer execution failed", commandBuffer->error());
  }
}// end of checkCommandBufferError
//----------------------------------------------------------------------------------------------------------------------

//--------------------------------------------------------------------------------------------------------------------//
//-------------------------------------------------- MetalParameters -------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

MetalParameters::~MetalParameters()
{
  delete mComputeContext;
  if (mLibrary)      mLibrary->release();
  if (mCommandQueue) mCommandQueue->release();
  if (mDevice)       mDevice->release();
}// end of ~MetalParameters
//----------------------------------------------------------------------------------------------------------------------

/**
 * Get the name of the device being used.
 */
std::string MetalParameters::getDeviceName() const
{
  return (mDevice) ? toStdString(mDevice->name()) : "N/A";
}// end of getDeviceName
//----------------------------------------------------------------------------------------------------------------------

/**
 * Select Metal device for execution and create queue, library and context.
 */
void MetalParameters::selectDevice(const int deviceIdx)
{
  // Re-entrant calls (library embeddings creating several sessions per process) reuse the
  // existing device, queue, library and compute context. Guard on the LAST thing this
  // routine creates, so a failed earlier attempt is retried from scratch rather than
  // half-reused.
  if (mComputeContext)
  {
    return;
  }
  if (mDevice)
  {
    mDevice->release();
    mDevice = nullptr;
  }
  if (mCommandQueue)
  {
    mCommandQueue->release();
    mCommandQueue = nullptr;
  }
  if (mLibrary)
  {
    mLibrary->release();
    mLibrary = nullptr;
  }

  if (deviceIdx == kDefaultDeviceIdx)
  {
    mDevice = MTL::CreateSystemDefaultDevice();
    if (!mDevice)
    {
      throw std::runtime_error("No Metal device available.");
    }
    mDeviceIdx = 0;
  }
  else
  {
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    // iOS has a single GPU and no MTLCopyAllDevices; any explicit index means the default.
    mDevice = MTL::CreateSystemDefaultDevice();
    if (!mDevice)
    {
      throw std::runtime_error("No Metal device available.");
    }
    mDeviceIdx = 0;
#else
    NS::Array* devices = MTL::CopyAllDevices();
    if (!devices || deviceIdx < 0 || NS::UInteger(deviceIdx) >= devices->count())
    {
      if (devices) devices->release();
      throw std::runtime_error("Requested Metal device index does not exist.");
    }
    mDevice = devices->object<MTL::Device>(NS::UInteger(deviceIdx));
    mDevice->retain();
    devices->release();
    mDeviceIdx = deviceIdx;
#endif
  }

#if defined(TARGET_OS_SIMULATOR) && TARGET_OS_SIMULATOR
  // The iOS Simulator's Metal device advertises a restricted feature family regardless of
  // the host GPU; skip the gate (the simulator translates onto the Mac GPU, which is
  // Apple7+ on every machine that can run this Xcode).
#else
  if (!mDevice->supportsFamily(MTL::GPUFamilyApple7))
  {
    mDevice->release();
    mDevice = nullptr;
    throw std::runtime_error("The Metal device does not support the required feature set "
                             "(Apple7 GPU family, i.e., Apple M1 or newer).");
  }
#endif

  mCommandQueue = mDevice->newCommandQueue();
  if (!mCommandQueue)
  {
    throw std::runtime_error("Failed to create a Metal command queue.");
  }

  loadEmbeddedLibrary();

  mComputeContext = new MetalComputeContext(mCommandQueue);
}// end of selectDevice
//----------------------------------------------------------------------------------------------------------------------

/**
 * Check the simulation memory footprint against the device working set size.
 */
bool MetalParameters::checkMemory(const size_t requiredBytes) const
{
  return (mDevice) && (requiredBytes <= mDevice->recommendedMaxWorkingSetSize());
}// end of checkMemory
//----------------------------------------------------------------------------------------------------------------------

/**
 * Load the metallib embedded in the executable into mLibrary.
 */
void MetalParameters::loadEmbeddedLibrary()
{
#ifdef KWAVE_DEFAULT_METAL_LIBRARY
  // App builds: Xcode compiles the solver .metal files into the app's default library.
  mLibrary = mDevice->newDefaultLibrary();
  if (!mLibrary)
  {
    throw std::runtime_error("Failed to load the app's default Metal shader library.");
  }
#else
  dispatch_data_t libraryData = dispatch_data_create(kspaceKernelsMetallib,
                                                     kspaceKernelsMetallibSize,
                                                     nullptr,
                                                     DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  NS::Error* error = nullptr;
  mLibrary = mDevice->newLibrary(libraryData, &error);
  dispatch_release(libraryData);

  if (!mLibrary)
  {
    throwMetalError("Failed to load the embedded Metal shader library", error);
  }
#endif
}// end of loadEmbeddedLibrary
//----------------------------------------------------------------------------------------------------------------------
