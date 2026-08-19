/**
 * @file      OutputStreamsMetalKernels.cpp
 *
 * @brief     Host-side implementation encoding the sensor-data sampling Metal kernels, with a
 *            lazy pipeline cache specialized on the reduction operator via function constants.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <algorithm>
#include <map>

#include <Metal/Metal.hpp>

#include <OutputStreams/OutputStreamsMetalKernels.h>
#include <Parameters/Parameters.h>
#include <Utils/MetalUtils.h>

namespace
{
  /// Sampling kernel functions in the metallib.
  enum class SamplerId
  {
    kSampleIndex,
    kSampleCuboid,
    kSampleAll,
    kPostProcessingRms
  };

  const std::map<SamplerId, const char*> kSamplerNames
  {
    {SamplerId::kSampleIndex,       "sampleIndex"},
    {SamplerId::kSampleCuboid,      "sampleCuboid"},
    {SamplerId::kSampleAll,         "sampleAll"},
    {SamplerId::kPostProcessingRms, "samplePostProcessingRms"},
  };

  /// Function constant index carrying the reduction operator (see OutputStreamKernels.metal).
  constexpr NS::UInteger kReduceOpFunctionConstantIdx = 10;

  /// Pipeline cache keyed by (kernel, reduce operator).
  std::map<std::pair<SamplerId, unsigned int>, MTL::ComputePipelineState*> sPipelines;

  /**
   * Get (creating and caching on first use) the pipeline for a sampling kernel + operator.
   */
  MTL::ComputePipelineState* pso(const SamplerId    samplerId,
                                 const unsigned int reduceOp)
  {
    auto cached = sPipelines.find({samplerId, reduceOp});
    if (cached != sPipelines.end()) return cached->second;

    // Pool scoped to the specialization - see SolverMetalKernels::pso.
    ScopedAutoreleasePool pool;

    MetalParameters& metalParams = Parameters::getInstance().getMetalParameters();

    MTL::FunctionConstantValues* constants = MTL::FunctionConstantValues::alloc()->init();
    constants->setConstantValue(&reduceOp, MTL::DataTypeUInt, kReduceOpFunctionConstantIdx);

    NS::Error*  error = nullptr;
    const char* name  = kSamplerNames.at(samplerId);

    MTL::Function* function = metalParams.getLibrary()->newFunction(
      NS::String::string(name, NS::UTF8StringEncoding), constants, &error);
    constants->release();
    if (!function)
    {
      throwMetalError(std::string("Failed to specialize Metal kernel '") + name + "'", error);
    }

    MTL::ComputePipelineState* pipeline =
      metalParams.getDevice()->newComputePipelineState(function, &error);
    function->release();
    if (!pipeline)
    {
      throwMetalError(std::string("Failed to create pipeline state for Metal kernel '") + name + "'",
                      error);
    }

    sPipelines[{samplerId, reduceOp}] = pipeline;
    return pipeline;
  }// end of pso

  /**
   * Encode a 1D dispatch of a sampling kernel. The sampling buffer is bound at index 1 with
   * the given byte offset, remaining explicit buffers from index 2, scalars via setBytes last.
   */
  void dispatchSampler(const SamplerId    samplerId,
                       const unsigned int reduceOp,
                       MTL::Buffer*       samplingBuffer,
                       const size_t       samplingOffsetBytes,
                       const std::initializer_list<MTL::Buffer*>& buffers,
                       const void*        scalars,
                       const size_t       scalarsSize,
                       const size_t       nThreads)
  {
    if (nThreads == 0) return;

    MTL::ComputePipelineState*  pipeline = pso(samplerId, reduceOp);
    MTL::ComputeCommandEncoder* encoder  =
      Parameters::getInstance().getMetalParameters().getComputeContext().encoder();

    encoder->setComputePipelineState(pipeline);
    encoder->setBuffer(samplingBuffer, samplingOffsetBytes, 1);

    NS::UInteger bufferIndex = 2;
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
  }// end of dispatchSampler
}// end of anonymous namespace

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Public routines --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Sample the source matrix using the index sensor mask and store data in buffer.
 */
void OutputStreamsMetalKernels::sampleIndex(const BaseOutputStream::ReduceOperator reduceOp,
                                            MTL::Buffer* samplingBuffer,
                                            const size_t samplingOffset,
                                            MTL::Buffer* sourceData,
                                            MTL::Buffer* sensorData,
                                            const size_t nSamples)
{
  const unsigned int nSamples32 = static_cast<unsigned int>(nSamples);

  dispatchSampler(SamplerId::kSampleIndex, static_cast<unsigned int>(reduceOp),
                  samplingBuffer, samplingOffset * sizeof(float),
                  {sourceData, sensorData},
                  &nSamples32, sizeof(nSamples32),
                  nSamples);
}// end of sampleIndex
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sample data inside one cuboid and store it to buffer.
 */
void OutputStreamsMetalKernels::sampleCuboid(const BaseOutputStream::ReduceOperator reduceOp,
                                             MTL::Buffer* samplingBuffer,
                                             const size_t samplingOffset,
                                             MTL::Buffer* sourceData,
                                             const size_t topLeftCorner[3],
                                             const size_t bottomRightCorner[3],
                                             const size_t matrixSize[3],
                                             const size_t nSamples)
{
  struct
  {
    unsigned int tlX, tlY, tlZ;
    unsigned int brX, brY, brZ;
    unsigned int msX, msY, msZ;
    unsigned int nSamples;
  } scalars =
  {
    static_cast<unsigned int>(topLeftCorner[0]),
    static_cast<unsigned int>(topLeftCorner[1]),
    static_cast<unsigned int>(topLeftCorner[2]),
    static_cast<unsigned int>(bottomRightCorner[0]),
    static_cast<unsigned int>(bottomRightCorner[1]),
    static_cast<unsigned int>(bottomRightCorner[2]),
    static_cast<unsigned int>(matrixSize[0]),
    static_cast<unsigned int>(matrixSize[1]),
    static_cast<unsigned int>(matrixSize[2]),
    static_cast<unsigned int>(nSamples)
  };

  dispatchSampler(SamplerId::kSampleCuboid, static_cast<unsigned int>(reduceOp),
                  samplingBuffer, samplingOffset * sizeof(float),
                  {sourceData},
                  &scalars, sizeof(scalars),
                  nSamples);
}// end of sampleCuboid
//----------------------------------------------------------------------------------------------------------------------

/**
 * Sample the whole domain and apply the given operator.
 */
void OutputStreamsMetalKernels::sampleAll(const BaseOutputStream::ReduceOperator reduceOp,
                                          MTL::Buffer* samplingBuffer,
                                          MTL::Buffer* sourceData,
                                          const size_t nSamples)
{
  const unsigned int nSamples32 = static_cast<unsigned int>(nSamples);

  dispatchSampler(SamplerId::kSampleAll, static_cast<unsigned int>(reduceOp),
                  samplingBuffer, 0,
                  {sourceData},
                  &nSamples32, sizeof(nSamples32),
                  nSamples);
}// end of sampleAll
//----------------------------------------------------------------------------------------------------------------------

/**
 * Calculate post-processing for RMS.
 */
void OutputStreamsMetalKernels::postProcessingRms(MTL::Buffer* samplingBuffer,
                                                  const float  scalingCoeff,
                                                  const size_t nSamples)
{
  struct
  {
    float        scalingCoeff;
    unsigned int nSamples;
  } scalars = {scalingCoeff, static_cast<unsigned int>(nSamples)};

  // The reduce operator does not matter for post-processing; use kNone's pipeline.
  dispatchSampler(SamplerId::kPostProcessingRms,
                  static_cast<unsigned int>(BaseOutputStream::ReduceOperator::kNone),
                  samplingBuffer, 0,
                  {},
                  &scalars, sizeof(scalars),
                  nSamples);
}// end of postProcessingRms
//----------------------------------------------------------------------------------------------------------------------

/**
 * Release all cached pipeline states.
 */
void OutputStreamsMetalKernels::destroyCachedPipelines()
{
  for (auto& it : sPipelines)
  {
    it.second->release();
  }
  sPipelines.clear();
}// end of destroyCachedPipelines
//----------------------------------------------------------------------------------------------------------------------
