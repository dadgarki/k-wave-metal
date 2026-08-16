/**
 * @file      OutputStreamsMetalKernels.h
 *
 * @brief     Host-side functions encoding the sensor-data sampling Metal kernels.
 *            Metal replacement for the OutputStreamsCudaKernels namespace.
 *
 * @details   Where CUDA specialized the reduction operator (none/rms/max/min) as a template,
 *            Metal bakes it in as a function constant; pipeline states are created lazily per
 *            (kernel, operator) pair actually used.
 *
 * @copyright Copyright (C) 2016 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org),
 * distributed under the GNU Lesser General Public License v3.
 */

#ifndef OUTPUT_STREAMS_METAL_KERNELS_H
#define OUTPUT_STREAMS_METAL_KERNELS_H

#include <OutputStreams/BaseOutputStream.h>

namespace MTL { class Buffer; }

/**
 * @namespace OutputStreamsMetalKernels
 * @brief     List of Metal kernels used for sampling data.
 */
namespace OutputStreamsMetalKernels
{
  /**
   * @brief Sample the source matrix using the index sensor mask and store data in buffer.
   *
   * @param [in]  reduceOp       - Reduction operator.
   * @param [out] samplingBuffer - Buffer to sample data into.
   * @param [in]  samplingOffset - Offset into the sampling buffer, in elements.
   * @param [in]  sourceData     - Source matrix buffer.
   * @param [in]  sensorData     - Sensor mask buffer.
   * @param [in]  nSamples       - Number of sampled points.
   */
  void sampleIndex(const BaseOutputStream::ReduceOperator reduceOp,
                   MTL::Buffer* samplingBuffer,
                   const size_t samplingOffset,
                   MTL::Buffer* sourceData,
                   MTL::Buffer* sensorData,
                   const size_t nSamples);

  /**
   * @brief Sample data inside one cuboid and store it to buffer.
   *
   * @param [in]  reduceOp          - Reduction operator.
   * @param [out] samplingBuffer    - Buffer to sample data into.
   * @param [in]  samplingOffset    - Offset into the sampling buffer, in elements.
   * @param [in]  sourceData        - Source matrix buffer.
   * @param [in]  topLeftCorner     - Top left corner of the cuboid (x, y, z).
   * @param [in]  bottomRightCorner - Bottom right corner of the cuboid, inclusive (x, y, z).
   * @param [in]  matrixSize        - Size of the matrix being sampled (x, y, z).
   * @param [in]  nSamples          - Number of grid points inside the cuboid.
   */
  void sampleCuboid(const BaseOutputStream::ReduceOperator reduceOp,
                    MTL::Buffer* samplingBuffer,
                    const size_t samplingOffset,
                    MTL::Buffer* sourceData,
                    const size_t topLeftCorner[3],
                    const size_t bottomRightCorner[3],
                    const size_t matrixSize[3],
                    const size_t nSamples);

  /**
   * @brief Sample the whole domain and apply the given operator.
   *
   * @param [in]     reduceOp       - Reduction operator.
   * @param [in,out] samplingBuffer - Buffer to sample data into.
   * @param [in]     sourceData     - Source matrix buffer.
   * @param [in]     nSamples       - Number of sampled points.
   */
  void sampleAll(const BaseOutputStream::ReduceOperator reduceOp,
                 MTL::Buffer* samplingBuffer,
                 MTL::Buffer* sourceData,
                 const size_t nSamples);

  /**
   * @brief Calculate post-processing for RMS.
   *
   * @param [in,out] samplingBuffer - Buffer to apply post-processing on.
   * @param [in]     scalingCoeff   - Scaling coefficient.
   * @param [in]     nSamples       - Number of elements.
   */
  void postProcessingRms(MTL::Buffer* samplingBuffer,
                         const float  scalingCoeff,
                         const size_t nSamples);

  /// Release all cached pipeline states (called once at solver teardown).
  void destroyCachedPipelines();
}// end of OutputStreamsMetalKernels
//----------------------------------------------------------------------------------------------------------------------

#endif /* OUTPUT_STREAMS_METAL_KERNELS_H */
