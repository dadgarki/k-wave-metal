/**
 * @file      SolverKernels.metal
 *
 * @brief     Metal compute kernels of the k-space solver, ported from SolverCudaKernels.cu.
 *            All kernels read matrix addresses and scalars from the KernelContext argument
 *            buffer bound at index 0; the five specialization flags arrive as function
 *            constants, so dead branches are stripped at pipeline-creation time.
 *
 * This file is part of the Metal port of the C++ extension of the k-Wave Toolbox
 * (http://www.k-wave.org), distributed under the GNU Lesser General Public License v3.
 */

#include <metal_stdlib>
using namespace metal;

#include <KSpaceSolver/Kernels/KernelContext.h>
#include <KSpaceSolver/Kernels/MetalComplex.h>

/// Specialization flags, mirroring the CUDA template parameters (SolverMetalKernels.cpp).
constant bool isSim3D             [[function_constant(0)]];
constant bool rho0ScalarFlag      [[function_constant(1)]];
constant bool bOnAScalarFlag      [[function_constant(2)]];
constant bool c0ScalarFlag        [[function_constant(3)]];
constant bool alphaCoefScalarFlag [[function_constant(4)]];

//--------------------------------------------------------------------------------------------------------------------//
//--------------------------------------------------- Self test ------------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Self-test kernel exercised by the hidden --metal-selftest flag: writes a recognizable
 * function of the index and the constants into the pressure matrix through the full
 * KernelContext path.
 */
kernel void selfTest(constant KernelContext& ctx [[buffer(0)]],
                     uint                    i   [[thread_position_in_grid]])
{
  device float* p = getRealData(ctx, MatrixId::kP);

  p[i] = float(i) * ctx.c.dt + (isSim3D ? 1.0f : 2.0f);
}// end of selfTest

// The physics kernels (ported one for one from SolverCudaKernels.cu) land here with the
// linear-lossless milestone; see SolverMetalKernels.cpp for the host-side dispatch table.
