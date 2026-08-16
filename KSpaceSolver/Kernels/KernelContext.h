/**
 * @file      KernelContext.h
 *
 * @author    Ehsan (Metal port), derived from work by Jiri Jaros \n
 *            Faculty of Information Technology \n
 *            Brno University of Technology \n
 *            jarosjir@fit.vutbr.cz
 *
 * @brief     Shared host/MSL header defining the kernel argument buffer layout: simulation
 *            constants and the table of GPU addresses of all matrices. This is the Metal
 *            replacement for CudaDeviceConstants (constant memory) and CudaMatrixContainer.
 *
 *            The same file compiles under host clang (C++17) and the Metal shading language.
 *            The host fills one MTLBuffer with a KernelContext value (pointer slots receive
 *            MTLBuffer.gpuAddress values) and binds it at buffer(0) of every solver kernel.
 *
 * @copyright Copyright (C) 2016 - 2020 SC\@FIT Research Group, Brno University of Technology, CZ.
 *            Metal port modifications (C) 2026.
 *
 * This file is part of the C++ extension of the k-Wave Toolbox (http://www.k-wave.org).
 * k-Wave is distributed under the GNU Lesser General Public License v3.
 */

#ifndef KERNEL_CONTEXT_H
#define KERNEL_CONTEXT_H

#ifdef __METAL_VERSION__
  #include <metal_stdlib>
  using namespace metal;
  typedef uint  KcUint;
  typedef float KcFloat;
#else
  #include <cstdint>
  typedef unsigned int KcUint;
  typedef float        KcFloat;
#endif

/**
 * @enum  MatrixId
 * @brief Matrix identifiers, value-compatible with MatrixContainer::MatrixIdx (host side
 *        static_asserts this in MetalMatrixContainer.cpp). Used to index the address table.
 */
enum class MatrixId : KcUint
{
  kKappa = 0,
  kSourceKappa,
  kC2,
  kP,

  kRhoX,
  kRhoY,
  kRhoZ,

  kUxSgx,
  kUySgy,
  kUzSgz,

  kDuxdx,
  kDuydy,
  kDuzdz,

  kRho0,
  kDtRho0Sgx,
  kDtRho0Sgy,
  kDtRho0Sgz,

  kDdxKShiftPosR,
  kDdyKShiftPos,
  kDdzKShiftPos,

  kDdxKShiftNegR,
  kDdyKShiftNeg,
  kDdzKShiftNeg,

  kPmlXSgx,
  kPmlYSgy,
  kPmlZSgz,
  kPmlX,
  kPmlY,
  kPmlZ,

  kBOnA,
  kAbsorbTau,
  kAbsorbEta,
  kAbsorbNabla1,
  kAbsorbNabla2,

  kSensorMaskIndex,
  kSensorMaskCorners,

  kInitialPressureSourceInput,
  kPressureSourceInput,
  kTransducerSourceInput,
  kVelocityXSourceInput,
  kVelocityYSourceInput,
  kVelocityZSourceInput,
  kPressureSourceIndex,
  kVelocitySourceIndex,
  kDelayMask,

  kDxudxn,
  kDyudyn,
  kDzudzn,
  kDxudxnSgx,
  kDyudynSgy,
  kDzudznSgz,

  kUxShifted,
  kUyShifted,
  kUzShifted,

  kXShiftNegR,
  kYShiftNegR,
  kZShiftNegR,

  kTemp1RealND,
  kTemp2RealND,
  kTemp3RealND,
  kTempFftX,
  kTempFftY,
  kTempFftZ,
  kTempFftShift
};// end of MatrixId

/// Number of entries in the matrix address table (== MatrixContainer::getMatrixIdxCount()).
#define kMatrixContainerSize (KcUint(MatrixId::kTempFftShift) + 1u)

/**
 * @struct DeviceConstants
 * @brief  Scalar simulation constants visible to every kernel. Field-for-field port of
 *         CudaDeviceConstants; all members are 32-bit so host and MSL layouts agree.
 *         Only 32b sizes are used since grids are bounded by 2^32 elements.
 */
struct DeviceConstants
{
  /// Dimensionality of the simulation (2 or 3). Kernels normally use function constants instead.
  KcUint simulationDimension;
  /// Size of x dimension.
  KcUint nx;
  /// Size of y dimension.
  KcUint ny;
  /// Size of z dimension.
  KcUint nz;
  /// Total number of elements.
  KcUint nElements;
  /// Size of complex x dimension (nx / 2 + 1).
  KcUint nxComplex;
  /// Size of complex y dimension.
  KcUint nyComplex;
  /// Size of complex z dimension.
  KcUint nzComplex;
  /// Complex number of elements.
  KcUint nElementsComplex;

  /// Normalization constant for the ND FFT (1 / nElements).
  KcFloat fftDivider;
  /// Normalization constant for 1D FFT over x.
  KcFloat fftDividerX;
  /// Normalization constant for 1D FFT over y.
  KcFloat fftDividerY;
  /// Normalization constant for 1D FFT over z.
  KcFloat fftDividerZ;

  /// dt
  KcFloat dt;
  /// 2.0 * dt
  KcFloat dtBy2;
  /// c^2 in the homogeneous case.
  KcFloat c2;

  /// rho0 in the homogeneous case.
  KcFloat rho0;
  /// dt * rho0 in the homogeneous case.
  KcFloat dtRho0;
  /// dt / rho0Sgx in the homogeneous case.
  KcFloat dtRho0Sgx;
  /// dt / rho0Sgy in the homogeneous case.
  KcFloat dtRho0Sgy;
  /// dt / rho0Sgz in the homogeneous case.
  KcFloat dtRho0Sgz;

  /// B/A value in the homogeneous case.
  KcFloat bOnA;

  /// AbsorbTau value in the homogeneous case.
  KcFloat absorbTau;
  /// AbsorbEta value in the homogeneous case.
  KcFloat absorbEta;

  /// Size of the velocity source.
  KcUint velocitySourceSize;
  /// Velocity source mode (Parameters::SourceMode: 0 dirichlet, 1 additive-no-correction, 2 additive).
  KcUint velocitySourceMode;
  /// Velocity source many flag.
  KcUint velocitySourceMany;

  /// Size of the pressure source mask.
  KcUint pressureSourceSize;
  /// Pressure source mode.
  KcUint pressureSourceMode;
  /// Pressure source many flag.
  KcUint pressureSourceMany;

  /// Padding so the pointer table that follows is 8-byte aligned on both compilers.
  KcUint pad0;
  KcUint pad1;
};// end of DeviceConstants

#ifndef __METAL_VERSION__
static_assert(sizeof(DeviceConstants) % 8 == 0, "DeviceConstants must be 8-byte padded");
static_assert(sizeof(DeviceConstants) == 32 * 4, "DeviceConstants layout changed unexpectedly");
#endif

/**
 * @struct KernelContext
 * @brief  The complete buffer(0) layout: constants followed by the matrix address table.
 *         On the host the table holds MTLBuffer.gpuAddress values (0 for absent matrices);
 *         in MSL the same bytes are typed as device pointers (argument buffer, Tier 2).
 */
struct KernelContext
{
  DeviceConstants c;
#ifdef __METAL_VERSION__
  device float* matrices[kMatrixContainerSize];
#else
  uint64_t      matrices[kMatrixContainerSize];
#endif
};// end of KernelContext

#ifdef __METAL_VERSION__
/// Return the float data of a matrix in the container.
inline device float* getRealData(constant KernelContext& ctx, MatrixId matrixId)
{
  return ctx.matrices[KcUint(matrixId)];
}
/// Return the complex (float2) data of a matrix in the container.
inline device float2* getComplexData(constant KernelContext& ctx, MatrixId matrixId)
{
  return reinterpret_cast<device float2*>(ctx.matrices[KcUint(matrixId)]);
}
/// Return the index (64-bit) data of a matrix in the container.
inline device ulong* getIndexData(constant KernelContext& ctx, MatrixId matrixId)
{
  return reinterpret_cast<device ulong*>(ctx.matrices[KcUint(matrixId)]);
}

/// Decompose a linear index into 3D real-space coordinates (z is 0 in 2D simulations).
inline uint3 getReal3DCoords(constant DeviceConstants& c, uint i)
{
  return uint3(i % c.nx, (i / c.nx) % c.ny, i / (c.nx * c.ny));
}
/// Decompose a linear index into 3D k-space (complex) coordinates.
inline uint3 getComplex3DCoords(constant DeviceConstants& c, uint i)
{
  return uint3(i % c.nxComplex, (i / c.nxComplex) % c.nyComplex, i / (c.nxComplex * c.nyComplex));
}
#endif // __METAL_VERSION__

#endif /* KERNEL_CONTEXT_H */
