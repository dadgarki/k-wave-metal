/**
 * @file      MetalComplex.h
 *
 * @brief     Complex single-precision arithmetic on float2 for the MSL kernels.
 *            Metal replacement for the cuFloatComplex operators in CudaUtils.cuh.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#ifndef METAL_COMPLEX_H
#define METAL_COMPLEX_H

#ifdef __METAL_VERSION__

/// Complex multiplication of two float2 values.
inline float2 complexMul(const float2 a, const float2 b)
{
  return float2(a.x * b.x - a.y * b.y,
                a.x * b.y + a.y * b.x);
}

/// Multiply a complex value by a real scalar.
inline float2 complexScale(const float2 a, const float s)
{
  return a * s;
}

#endif // __METAL_VERSION__

#endif /* METAL_COMPLEX_H */
