/**
 * @file      fft_spike.cpp
 *
 * @brief     FFT backend spike for the k-Wave Metal port: validates and benchmarks VkFFT's
 *            Metal backend (and, via mps_fft.h, MPSGraph) against an FFTW host reference for
 *            the exact transform semantics the solver needs - out-of-place, unnormalized ND
 *            R2C/C2R in single precision, k-Wave memory layout (x fastest).
 *
 * Usage: fft-spike [nx ny nz]      (no args: run the standard shape battery)
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <fftw3.h>

// VkFFT with the Metal backend. vkFFT.h supplies the metal-cpp private implementation, so
// this file must be the only metal-cpp implementation TU in this binary.
#define VKFFT_BACKEND 5
#include "vkFFT.h"

#include "spike_common.h"
#include "mps_fft.h"

//----------------------------------------------------------------------------------------------------------------------

/// FFTW reference forward R2C (unnormalized), k-Wave layout: x fastest.
static void fftwReference(const Shape& s, const std::vector<float>& input,
                          std::vector<float>& complexOut)
{
  const int nxc = s.nx / 2 + 1;
  complexOut.resize(size_t(2) * nxc * s.ny * s.nz);

  std::vector<float> inCopy(input);   // FFTW may destroy input
  fftwf_plan plan = (s.nz > 1)
    ? fftwf_plan_dft_r2c_3d(s.nz, s.ny, s.nx, inCopy.data(),
                            reinterpret_cast<fftwf_complex*>(complexOut.data()), FFTW_ESTIMATE)
    : fftwf_plan_dft_r2c_2d(s.ny, s.nx, inCopy.data(),
                            reinterpret_cast<fftwf_complex*>(complexOut.data()), FFTW_ESTIMATE);
  fftwf_execute(plan);
  fftwf_destroy_plan(plan);
}

/// Relative L-inf between two float arrays.
static double relLinf(const float* a, const float* b, size_t n)
{
  double maxDiff = 0.0, maxMag = 1e-30;
  for (size_t i = 0; i < n; i++)
  {
    maxDiff = std::max(maxDiff, double(std::fabs(a[i] - b[i])));
    maxMag  = std::max(maxMag,  double(std::fabs(b[i])));
  }
  return maxDiff / maxMag;
}

//----------------------------------------------------------------------------------------------------------------------

static BackendResult runVkFft(MTL::Device* device, MTL::CommandQueue* queue,
                              const Shape& s, const std::vector<float>& input,
                              const std::vector<float>& reference)
{
  BackendResult result;

  const size_t nReal    = size_t(s.nx) * s.ny * s.nz;
  const size_t nComplex = size_t(s.nx / 2 + 1) * s.ny * s.nz;

  MTL::Buffer* realBuf    = device->newBuffer(nReal * sizeof(float), MTL::ResourceStorageModeShared);
  MTL::Buffer* realOutBuf = device->newBuffer(nReal * sizeof(float), MTL::ResourceStorageModeShared);
  MTL::Buffer* cplxBuf    = device->newBuffer(nComplex * 2 * sizeof(float), MTL::ResourceStorageModeShared);

  std::memcpy(realBuf->contents(), input.data(), nReal * sizeof(float));

  VkFFTConfiguration conf = VKFFT_ZERO_INIT;
  conf.FFTdim  = (s.nz > 1) ? 3 : 2;
  conf.size[0] = pfUINT(s.nx);
  conf.size[1] = pfUINT(s.ny);
  conf.size[2] = pfUINT(std::max(s.nz, 1));
  conf.device  = device;
  conf.queue   = queue;
  conf.performR2C       = 1;
  conf.normalize        = 0;                      // cuFFT semantics: no normalization
  conf.isInputFormatted = 1;                      // real input is a separate, unpadded buffer
  conf.inverseReturnToInputBuffer = 1;            // C2R writes real output to the input buffer

  pfUINT complexBytes = pfUINT(nComplex * 2 * sizeof(float));
  pfUINT realBytes    = pfUINT(nReal * sizeof(float));
  conf.bufferSize      = &complexBytes;
  conf.inputBufferSize = &realBytes;

  VkFFTApplication app = VKFFT_ZERO_INIT;
  VkFFTResult      res = initializeVkFFT(&app, conf);
  if (res != VKFFT_SUCCESS)
  {
    static char msg[64];
    snprintf(msg, sizeof(msg), "initializeVkFFT failed: %d", int(res));
    result.error = msg;
    return result;
  }
  result.planOk = true;

  auto runPair = [&](MTL::Buffer* realIn, MTL::Buffer* realOut, bool forwardOnly) -> VkFFTResult
  {
    MTL::CommandBuffer* cmdBuf = queue->commandBuffer();

    VkFFTLaunchParams launch = VKFFT_ZERO_INIT;
    launch.commandBuffer = cmdBuf;
    MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
    launch.commandEncoder = encoder;
    launch.inputBuffer = &realIn;
    launch.buffer      = &cplxBuf;

    VkFFTResult r = VkFFTAppend(&app, -1, &launch);
    if ((r == VKFFT_SUCCESS) && !forwardOnly)
    {
      launch.inputBuffer = &realOut;
      r = VkFFTAppend(&app, 1, &launch);
    }
    encoder->endEncoding();
    cmdBuf->commit();
    cmdBuf->waitUntilCompleted();
    return r;
  };

  // Correctness: forward vs FFTW.
  if (runPair(realBuf, realOutBuf, true) == VKFFT_SUCCESS)
  {
    result.forwardLinf = relLinf(static_cast<const float*>(cplxBuf->contents()),
                                 reference.data(), nComplex * 2);
    result.forwardOk   = result.forwardLinf < 1e-5;
  }
  else
  {
    result.error = "forward VkFFTAppend failed";
  }

  // Correctness: unnormalized round trip == N * x.
  std::memcpy(realBuf->contents(), input.data(), nReal * sizeof(float));
  if (runPair(realBuf, realOutBuf, false) == VKFFT_SUCCESS)
  {
    std::vector<float> scaled(nReal);
    for (size_t i = 0; i < nReal; i++) scaled[i] = input[i] * float(nReal);
    result.roundTripLinf = relLinf(static_cast<const float*>(realOutBuf->contents()),
                                   scaled.data(), nReal);
    result.roundTripOk   = result.roundTripLinf < 1e-5;
  }

  // Performance: pairs of (R2C + C2R), 6 transforms per command buffer like a solver step.
  {
    const int warmup = 5, iters = 50;
    auto encodeStep = [&]()
    {
      MTL::CommandBuffer* cmdBuf = queue->commandBuffer();
      VkFFTLaunchParams launch = VKFFT_ZERO_INIT;
      launch.commandBuffer = cmdBuf;
      MTL::ComputeCommandEncoder* encoder = cmdBuf->computeCommandEncoder();
      launch.commandEncoder = encoder;
      for (int p = 0; p < 3; p++)
      {
        launch.inputBuffer = &realBuf;
        launch.buffer      = &cplxBuf;
        VkFFTAppend(&app, -1, &launch);
        launch.inputBuffer = &realOutBuf;
        VkFFTAppend(&app, 1, &launch);
      }
      encoder->endEncoding();
      cmdBuf->commit();
      cmdBuf->waitUntilCompleted();
    };

    for (int i = 0; i < warmup; i++) encodeStep();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; i++) encodeStep();
    auto t1 = std::chrono::steady_clock::now();
    result.msPerPair = std::chrono::duration<double, std::milli>(t1 - t0).count() / (iters * 3);
  }

  deleteVkFFT(&app);
  realBuf->release();
  realOutBuf->release();
  cplxBuf->release();
  return result;
}

//----------------------------------------------------------------------------------------------------------------------

static void report(const char* name, const Shape& s, const BackendResult& r)
{
  if (!r.planOk)
  {
    printf("  %-8s  %4dx%4dx%4d  PLAN FAILED (%s)\n", name, s.nx, s.ny, s.nz,
           r.error ? r.error : "?");
    return;
  }
  printf("  %-8s  %4dx%4dx%4d  fwd %-4s (Linf %.2e)   roundtrip %-4s (Linf %.2e)   %8.3f ms/pair\n",
         name, s.nx, s.ny, s.nz,
         r.forwardOk ? "OK" : "FAIL", r.forwardLinf,
         r.roundTripOk ? "OK" : "FAIL", r.roundTripLinf,
         r.msPerPair);
}

int main(int argc, char** argv)
{
  std::vector<Shape> shapes;
  if (argc == 4)
  {
    shapes.push_back({atoi(argv[1]), atoi(argv[2]), atoi(argv[3])});
  }
  else
  {
    shapes = {{256, 256, 1}, {128, 128, 128}, {256, 256, 256},
              {512, 512, 256}, {96, 100, 108}, {216, 216, 216}, {101, 96, 88}};
  }

  MTL::Device*       device = MTL::CreateSystemDefaultDevice();
  MTL::CommandQueue* queue  = device->newCommandQueue();
  printf("FFT spike on %s\n\n", device->name()->utf8String());

  for (const Shape& s : shapes)
  {
    const size_t nReal = size_t(s.nx) * s.ny * s.nz;

    std::vector<float> input(nReal);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : input) v = dist(rng);

    std::vector<float> reference;
    fftwReference(s, input, reference);

    BackendResult vk = runVkFft(device, queue, s, input, reference);
    report("VkFFT", s, vk);

    BackendResult mps = runMpsGraphFft(device, queue, s, input.data(), reference.data());
    report("MPSGraph", s, mps);

    printf("\n");
  }

  queue->release();
  device->release();
  return 0;
}
