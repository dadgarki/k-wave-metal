/**
 * @file mps_fft.mm
 * @brief MPSGraph FFT candidate of the backend spike: out-of-place unnormalized R2C/C2R via
 *        realToHermiteanFFT / HermiteanToRealFFT, driven through MTLBuffer-backed tensor data.
 */

#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

#include "spike_common.h"
#include "mps_fft.h"

/// Relative L-inf between two float arrays.
static double relLinfMps(const float* a, const float* b, size_t n)
{
  double maxDiff = 0.0, maxMag = 1e-30;
  for (size_t i = 0; i < n; i++)
  {
    maxDiff = std::max(maxDiff, double(std::fabs(a[i] - b[i])));
    maxMag  = std::max(maxMag,  double(std::fabs(b[i])));
  }
  return maxDiff / maxMag;
}

BackendResult runMpsGraphFft(MTL::Device*       devicePtr,
                             MTL::CommandQueue* queuePtr,
                             const Shape&       shape,
                             const float*       input,
                             const float*       reference)
{
  BackendResult result;

  @autoreleasepool
  {
    // metal-cpp objects are toll-free bridged ObjC objects.
    id<MTLDevice>       device = (__bridge id<MTLDevice>)(void*)devicePtr;
    id<MTLCommandQueue> queue  = (__bridge id<MTLCommandQueue>)(void*)queuePtr;

    const bool   is3D     = shape.nz > 1;
    const int    nxc      = shape.nx / 2 + 1;
    const size_t nReal    = size_t(shape.nx) * shape.ny * shape.nz;
    const size_t nComplex = size_t(nxc) * shape.ny * shape.nz;

    id<MTLBuffer> realBuf    = [device newBufferWithLength:nReal * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> realOutBuf = [device newBufferWithLength:nReal * sizeof(float)
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> cplxBuf    = [device newBufferWithLength:nComplex * 2 * sizeof(float)
                                                   options:MTLResourceStorageModeShared];

    NSArray<NSNumber*>* realShape = is3D
      ? @[@(shape.nz), @(shape.ny), @(shape.nx)]
      : @[@(shape.ny), @(shape.nx)];
    NSArray<NSNumber*>* cplxShape = is3D
      ? @[@(shape.nz), @(shape.ny), @(nxc)]
      : @[@(shape.ny), @(nxc)];
    NSArray<NSNumber*>* axes = is3D ? @[@0, @1, @2] : @[@0, @1];

    MPSGraphFFTDescriptor* descriptor = [MPSGraphFFTDescriptor descriptor];
    descriptor.scalingMode        = MPSGraphFFTScalingModeNone;   // cuFFT semantics
    descriptor.roundToOddHermitean = (shape.nx % 2) ? YES : NO;

    // Forward graph: real -> hermitean complex.
    MPSGraph* forwardGraph = [[MPSGraph alloc] init];
    MPSGraphTensor* fwdIn  = [forwardGraph placeholderWithShape:realShape
                                                       dataType:MPSDataTypeFloat32
                                                           name:nil];
    MPSGraphTensor* fwdOut = [forwardGraph realToHermiteanFFTWithTensor:fwdIn
                                                                   axes:axes
                                                             descriptor:descriptor
                                                                   name:nil];

    // Inverse graph: hermitean complex -> real.
    MPSGraph* inverseGraph = [[MPSGraph alloc] init];
    MPSGraphTensor* invIn  = [inverseGraph placeholderWithShape:cplxShape
                                                       dataType:MPSDataTypeComplexFloat32
                                                           name:nil];
    MPSGraphTensor* invOut = [inverseGraph HermiteanToRealFFTWithTensor:invIn
                                                                   axes:axes
                                                             descriptor:descriptor
                                                                   name:nil];

    MPSGraphTensorData* realData = [[MPSGraphTensorData alloc] initWithMTLBuffer:realBuf
                                                                           shape:realShape
                                                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensorData* cplxData = [[MPSGraphTensorData alloc] initWithMTLBuffer:cplxBuf
                                                                           shape:cplxShape
                                                                        dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData* realOutData = [[MPSGraphTensorData alloc] initWithMTLBuffer:realOutBuf
                                                                              shape:realShape
                                                                           dataType:MPSDataTypeFloat32];

    auto runForward = [&]()
    {
      MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
      [forwardGraph encodeToCommandBuffer:commandBuffer
                                    feeds:@{fwdIn : realData}
                            targetOperations:nil
                        resultsDictionary:@{fwdOut : cplxData}
                      executionDescriptor:nil];
      [commandBuffer commit];
      [commandBuffer waitUntilCompleted];
    };
    auto runInverse = [&]()
    {
      MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
      [inverseGraph encodeToCommandBuffer:commandBuffer
                                    feeds:@{invIn : cplxData}
                            targetOperations:nil
                        resultsDictionary:@{invOut : realOutData}
                      executionDescriptor:nil];
      [commandBuffer commit];
      [commandBuffer waitUntilCompleted];
    };

    @try
    {
      std::memcpy(realBuf.contents, input, nReal * sizeof(float));
      runForward();
      result.planOk = true;

      result.forwardLinf = relLinfMps(static_cast<const float*>(cplxBuf.contents),
                                      reference, nComplex * 2);
      result.forwardOk = result.forwardLinf < 1e-5;

      runInverse();
      std::vector<float> scaled(nReal);
      for (size_t i = 0; i < nReal; i++) scaled[i] = input[i] * float(nReal);
      result.roundTripLinf = relLinfMps(static_cast<const float*>(realOutBuf.contents),
                                        scaled.data(), nReal);
      result.roundTripOk = result.roundTripLinf < 1e-5;

      // Performance: 3 forward + 3 inverse per measured "pair" batch, like a solver step.
      const int warmup = 5, iters = 50;
      auto encodeStep = [&]()
      {
        MPSCommandBuffer* commandBuffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
        for (int p = 0; p < 3; p++)
        {
          [forwardGraph encodeToCommandBuffer:commandBuffer
                                        feeds:@{fwdIn : realData}
                             targetOperations:nil
                            resultsDictionary:@{fwdOut : cplxData}
                          executionDescriptor:nil];
          [inverseGraph encodeToCommandBuffer:commandBuffer
                                        feeds:@{invIn : cplxData}
                             targetOperations:nil
                            resultsDictionary:@{invOut : realOutData}
                          executionDescriptor:nil];
        }
        [commandBuffer commit];
        [commandBuffer waitUntilCompleted];
      };

      for (int i = 0; i < warmup; i++) encodeStep();
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; i++) encodeStep();
      auto t1 = std::chrono::steady_clock::now();
      result.msPerPair = std::chrono::duration<double, std::milli>(t1 - t0).count() / (iters * 3);
    }
    @catch (NSException* exception)
    {
      static char msg[256];
      snprintf(msg, sizeof(msg), "MPSGraph exception: %s",
               exception.reason.UTF8String);
      result.error = msg;
    }
  }

  return result;
}
