/**
 * @file      OutputStreamKernels.metal
 *
 * @brief     Metal kernels sampling sensor data during the simulation. Ported from
 *            OutputStreamsCudaKernels.cu; the reduction operator arrives as a function
 *            constant, so dead branches are stripped at pipeline-creation time.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <metal_stdlib>
using namespace metal;

/// Reduction operator (BaseOutputStream::ReduceOperator): 0 none, 1 rms, 2 max, 3 min.
constant uint reduceOp [[function_constant(10)]];

constant uint kReduceNone = 0;
constant uint kReduceRms  = 1;
constant uint kReduceMax  = 2;
constant uint kReduceMin  = 3;

/// Apply the reduction operator to one sampling-buffer slot.
inline void applyReduce(device float& slot, const float sample)
{
  switch (reduceOp)
  {
    case kReduceNone: slot  = sample;                break;
    case kReduceRms:  slot += sample * sample;       break;
    case kReduceMax:  slot  = max(slot, sample);     break;
    case kReduceMin:  slot  = min(slot, sample);     break;
  }
}

/**
 * Sample the source matrix using the index sensor mask.
 */
kernel void sampleIndex(device float*        samplingBuffer [[buffer(1)]],
                        const device float*  sourceData     [[buffer(2)]],
                        const device ulong*  sensorData     [[buffer(3)]],
                        constant uint&       nSamples       [[buffer(4)]],
                        uint                 i              [[thread_position_in_grid]])
{
  applyReduce(samplingBuffer[i], sourceData[sensorData[i]]);
}// end of sampleIndex

/// Scalar parameters of the cuboid sampling kernel (see OutputStreamsMetalKernels.cpp).
struct CuboidParams
{
  uint tlX, tlY, tlZ;
  uint brX, brY, brZ;
  uint msX, msY, msZ;
  uint nSamples;
};

/**
 * Sample data inside one cuboid.
 */
kernel void sampleCuboid(device float*         samplingBuffer [[buffer(1)]],
                         const device float*   sourceData     [[buffer(2)]],
                         constant CuboidParams& p             [[buffer(3)]],
                         uint                  i              [[thread_position_in_grid]])
{
  // Transform the buffer index to a position inside the sampled matrix.
  const uint cuboidSizeX = p.brX - p.tlX + 1;
  const uint cuboidSizeY = p.brY - p.tlY + 1;
  const uint slabSize    = cuboidSizeX * cuboidSizeY;

  const uint localZ = i / slabSize;
  const uint localY = (i % slabSize) / cuboidSizeX;
  const uint localX = (i % slabSize) % cuboidSizeX;

  const uint position = (localZ + p.tlZ) * p.msX * p.msY +
                        (localY + p.tlY) * p.msX +
                        (localX + p.tlX);

  applyReduce(samplingBuffer[i], sourceData[position]);
}// end of sampleCuboid

/**
 * Sample the whole domain with an aggregating operator.
 */
kernel void sampleAll(device float*        samplingBuffer [[buffer(1)]],
                      const device float*  sourceData     [[buffer(2)]],
                      constant uint&       nSamples       [[buffer(3)]],
                      uint                 i              [[thread_position_in_grid]])
{
  applyReduce(samplingBuffer[i], sourceData[i]);
}// end of sampleAll

/// Scalar parameters of the RMS post-processing kernel.
struct RmsParams
{
  float scalingCoeff;
  uint  nSamples;
};

/**
 * Post-processing for RMS: buffer = sqrt(buffer * scalingCoeff).
 */
kernel void samplePostProcessingRms(device float*      samplingBuffer [[buffer(1)]],
                                    constant RmsParams& p             [[buffer(2)]],
                                    uint               i              [[thread_position_in_grid]])
{
  samplingBuffer[i] = sqrt(samplingBuffer[i] * p.scalingCoeff);
}// end of samplePostProcessingRms
