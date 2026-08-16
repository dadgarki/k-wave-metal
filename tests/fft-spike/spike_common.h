/**
 * @file spike_common.h
 * @brief Shared types of the FFT backend spike.
 */

#ifndef SPIKE_COMMON_H
#define SPIKE_COMMON_H

namespace MTL
{
  class Device;
  class CommandQueue;
}

struct Shape { int nx, ny, nz; };

struct BackendResult
{
  bool   planOk        = false;
  bool   forwardOk     = false;
  bool   roundTripOk   = false;
  double forwardLinf   = 0.0;   // relative L-inf of forward vs FFTW
  double roundTripLinf = 0.0;   // relative L-inf of unnormalized round trip vs N*x
  double msPerPair     = 0.0;   // wall time per (R2C + C2R) pair, steady state
  const char* error    = nullptr;
};

#endif /* SPIKE_COMMON_H */
