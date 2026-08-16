/**
 * @file mps_fft.h
 * @brief MPSGraph FFT candidate of the backend spike, implemented in mps_fft.mm (ObjC++).
 */

#ifndef MPS_FFT_H
#define MPS_FFT_H

#include "spike_common.h"

/**
 * @brief Validate and benchmark MPSGraph's realToHermitean/HermiteanToReal FFT for one shape.
 * @param [in] device    - Metal device (metal-cpp pointer, toll-free ObjC bridge inside).
 * @param [in] queue     - Command queue.
 * @param [in] shape     - Transform shape (k-Wave layout, x fastest).
 * @param [in] input     - Real input data, nx*ny*nz floats.
 * @param [in] reference - FFTW forward reference, (nx/2+1)*ny*nz interleaved complex floats.
 */
BackendResult runMpsGraphFft(MTL::Device*       device,
                             MTL::CommandQueue* queue,
                             const Shape&       shape,
                             const float*       input,
                             const float*       reference);

#endif /* MPS_FFT_H */
