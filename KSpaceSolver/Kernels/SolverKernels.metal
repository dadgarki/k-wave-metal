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

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Common helpers ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/// Source mode constants (value-compatible with Parameters::SourceMode).
enum SourceMode : uint
{
  kSourceModeDirichlet            = 0u,
  kSourceModeAdditiveNoCorrection = 1u,
  kSourceModeAdditive             = 2u
};

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Velocity kernels --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Compute spectral part of pressure gradient in between FFTs (one thread per complex element).
 *
 * Matlab: bsxfun(@times, ddx_k_shift_pos, kappa .* p_k) (and y, z variants).
 */
kernel void computePressureGradient(constant KernelContext& ctx [[buffer(0)]],
                                    uint                    i   [[thread_position_in_grid]])
{
  const device float2* ddxKShiftPos = getComplexData(ctx, MatrixId::kDdxKShiftPosR);
  const device float2* ddyKShiftPos = getComplexData(ctx, MatrixId::kDdyKShiftPos);
  const device float2* ddzKShiftPos = getComplexData(ctx, MatrixId::kDdzKShiftPos);

  const device float*  kappa = getRealData(ctx, MatrixId::kKappa);

  device float2* ifftX = getComplexData(ctx, MatrixId::kTempFftX);
  device float2* ifftY = getComplexData(ctx, MatrixId::kTempFftY);
  device float2* ifftZ = getComplexData(ctx, MatrixId::kTempFftZ);

  const uint3 coords = getComplex3DCoords(ctx.c, i);

  // p_k lives in the x FFT buffer; scale by kappa (complex * real, elementwise).
  const float2 eKappa = ifftX[i] * kappa[i];

  ifftX[i] = complexMul(eKappa, ddxKShiftPos[coords.x]);
  ifftY[i] = complexMul(eKappa, ddyKShiftPos[coords.y]);
  if (isSim3D)
  {
    ifftZ[i] = complexMul(eKappa, ddzKShiftPos[coords.z]);
  }
}// end of computePressureGradient

/**
 * Compute acoustic velocity for a uniform grid (one thread per real element).
 *
 * Matlab: ux_sgx = bsxfun(@times, pml_x_sgx, bsxfun(@times, pml_x_sgx, ux_sgx)
 *                  - dt .* rho0_sgx_inv .* real(ifftX)) (and y, z variants).
 */
kernel void computeVelocityUniform(constant KernelContext& ctx [[buffer(0)]],
                                   uint                    i   [[thread_position_in_grid]])
{
  const device float* dtRho0SgxMatrix = getRealData(ctx, MatrixId::kDtRho0Sgx);
  const device float* dtRho0SgyMatrix = getRealData(ctx, MatrixId::kDtRho0Sgy);
  const device float* dtRho0SgzMatrix = getRealData(ctx, MatrixId::kDtRho0Sgz);

  const device float* ifftX = getRealData(ctx, MatrixId::kTemp1RealND);
  const device float* ifftY = getRealData(ctx, MatrixId::kTemp2RealND);
  const device float* ifftZ = getRealData(ctx, MatrixId::kTemp3RealND);

  const device float* pmlX  = getRealData(ctx, MatrixId::kPmlXSgx);
  const device float* pmlY  = getRealData(ctx, MatrixId::kPmlYSgy);
  const device float* pmlZ  = getRealData(ctx, MatrixId::kPmlZSgz);

  device float* uxSgx = getRealData(ctx, MatrixId::kUxSgx);
  device float* uySgy = getRealData(ctx, MatrixId::kUySgy);
  device float* uzSgz = getRealData(ctx, MatrixId::kUzSgz);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  const float dtRho0Sgx = (rho0ScalarFlag) ? ctx.c.dtRho0Sgx : dtRho0SgxMatrix[i];
  const float dtRho0Sgy = (rho0ScalarFlag) ? ctx.c.dtRho0Sgy : dtRho0SgyMatrix[i];

  uxSgx[i] = (uxSgx[i] * pmlX[coords.x] - ctx.c.fftDivider * ifftX[i] * dtRho0Sgx) * pmlX[coords.x];
  uySgy[i] = (uySgy[i] * pmlY[coords.y] - ctx.c.fftDivider * ifftY[i] * dtRho0Sgy) * pmlY[coords.y];

  if (isSim3D)
  {
    const float dtRho0Sgz = (rho0ScalarFlag) ? ctx.c.dtRho0Sgz : dtRho0SgzMatrix[i];

    uzSgz[i] = (uzSgz[i] * pmlZ[coords.z] - ctx.c.fftDivider * ifftZ[i] * dtRho0Sgz) * pmlZ[coords.z];
  }
}// end of computeVelocityUniform

/**
 * Compute acoustic velocity for homogeneous medium and nonuniform grid (one thread per real element).
 *
 * Matlab: ux_sgx = bsxfun(@times, pml_x_sgx, bsxfun(@times, pml_x_sgx, ux_sgx)
 *                  - dt .* rho0_sgx_inv .* dxudxn_sgx .* real(ifftX)) (and y, z variants).
 */
kernel void computeVelocityHomogeneousNonuniform(constant KernelContext& ctx [[buffer(0)]],
                                                 uint                    i   [[thread_position_in_grid]])
{
  const float dividerX = ctx.c.dtRho0Sgx * ctx.c.fftDivider;
  const float dividerY = ctx.c.dtRho0Sgy * ctx.c.fftDivider;
  const float dividerZ = (isSim3D) ? ctx.c.dtRho0Sgz * ctx.c.fftDivider : 1.0f;

  const device float* dxudxnSgx = getRealData(ctx, MatrixId::kDxudxnSgx);
  const device float* dyudynSgy = getRealData(ctx, MatrixId::kDyudynSgy);
  const device float* dzudznSgz = getRealData(ctx, MatrixId::kDzudznSgz);

  const device float* ifftX = getRealData(ctx, MatrixId::kTemp1RealND);
  const device float* ifftY = getRealData(ctx, MatrixId::kTemp2RealND);
  const device float* ifftZ = getRealData(ctx, MatrixId::kTemp3RealND);

  const device float* pmlX  = getRealData(ctx, MatrixId::kPmlXSgx);
  const device float* pmlY  = getRealData(ctx, MatrixId::kPmlYSgy);
  const device float* pmlZ  = getRealData(ctx, MatrixId::kPmlZSgz);

  device float* uxSgx = getRealData(ctx, MatrixId::kUxSgx);
  device float* uySgy = getRealData(ctx, MatrixId::kUySgy);
  device float* uzSgz = getRealData(ctx, MatrixId::kUzSgz);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  uxSgx[i] = (uxSgx[i] * pmlX[coords.x] - dividerX * dxudxnSgx[coords.x] * ifftX[i]) * pmlX[coords.x];
  uySgy[i] = (uySgy[i] * pmlY[coords.y] - dividerY * dyudynSgy[coords.y] * ifftY[i]) * pmlY[coords.y];

  if (isSim3D)
  {
    uzSgz[i] = (uzSgz[i] * pmlZ[coords.z] - dividerZ * dzudznSgz[coords.z] * ifftZ[i]) * pmlZ[coords.z];
  }
}// end of computeVelocityHomogeneousNonuniform

/**
 * Compute spatial part of the velocity gradient in between FFTs on uniform grid
 * (one thread per complex element).
 *
 * Matlab: bsxfun(@times, ddx_k_shift_neg, kappa .* fftn(ux_sgx)) (and y, z variants).
 */
kernel void computeVelocityGradient(constant KernelContext& ctx [[buffer(0)]],
                                    uint                    i   [[thread_position_in_grid]])
{
  const device float2* ddxKShiftNeg = getComplexData(ctx, MatrixId::kDdxKShiftNegR);
  const device float2* ddyKShiftNeg = getComplexData(ctx, MatrixId::kDdyKShiftNeg);
  const device float2* ddzKShiftNeg = getComplexData(ctx, MatrixId::kDdzKShiftNeg);

  const device float*  kappa = getRealData(ctx, MatrixId::kKappa);

  device float2* fftX = getComplexData(ctx, MatrixId::kTempFftX);
  device float2* fftY = getComplexData(ctx, MatrixId::kTempFftY);
  device float2* fftZ = getComplexData(ctx, MatrixId::kTempFftZ);

  const uint3 coords = getComplex3DCoords(ctx.c, i);

  const float eKappa = kappa[i] * ctx.c.fftDivider;

  fftX[i] = complexMul(fftX[i] * eKappa, ddxKShiftNeg[coords.x]);
  fftY[i] = complexMul(fftY[i] * eKappa, ddyKShiftNeg[coords.y]);

  if (isSim3D)
  {
    fftZ[i] = complexMul(fftZ[i] * eKappa, ddzKShiftNeg[coords.z]);
  }
}// end of computeVelocityGradient

/**
 * Shift gradient of acoustic velocity on non-uniform grid (one thread per real element).
 */
kernel void computeVelocityGradientShiftNonuniform(constant KernelContext& ctx [[buffer(0)]],
                                                   uint                    i   [[thread_position_in_grid]])
{
  const device float* duxdxn = getRealData(ctx, MatrixId::kDxudxn);
  const device float* duydyn = getRealData(ctx, MatrixId::kDyudyn);
  const device float* duzdzn = getRealData(ctx, MatrixId::kDzudzn);

  device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  duxdx[i] *= duxdxn[coords.x];
  duydy[i] *= duydyn[coords.y];

  if (isSim3D)
  {
    duzdz[i] *= duzdzn[coords.z];
  }
}// end of computeVelocityGradientShiftNonuniform

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Density kernels --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Compute acoustic density for the non-linear case (one thread per real element).
 *
 * Matlab: rho0_plus_rho = 2 .* (rhox + rhoy + rhoz) + rho0;
 *         rhox = bsxfun(@times, pml_x, bsxfun(@times, pml_x, rhox)
 *                - dt .* rho0_plus_rho .* duxdx) (and y, z variants).
 */
kernel void computeDensityNonlinear(constant KernelContext& ctx [[buffer(0)]],
                                    uint                    i   [[thread_position_in_grid]])
{
  const device float* pmlX  = getRealData(ctx, MatrixId::kPmlX);
  const device float* pmlY  = getRealData(ctx, MatrixId::kPmlY);
  const device float* pmlZ  = getRealData(ctx, MatrixId::kPmlZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix = getRealData(ctx, MatrixId::kRho0);

  device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  const float rho0    = (rho0ScalarFlag) ? ctx.c.rho0 : rho0Matrix[i];
  // 3D and 2D summation
  const float sumRhos = (isSim3D) ? (rhoX[i] + rhoY[i] + rhoZ[i]) : (rhoX[i] + rhoY[i]);

  const float sumRhosDt = (2.0f * sumRhos + rho0) * ctx.c.dt;

  rhoX[i] = pmlX[coords.x] * ((pmlX[coords.x] * rhoX[i]) - sumRhosDt * duxdx[i]);
  rhoY[i] = pmlY[coords.y] * ((pmlY[coords.y] * rhoY[i]) - sumRhosDt * duydy[i]);

  if (isSim3D)
  {
    rhoZ[i] = pmlZ[coords.z] * ((pmlZ[coords.z] * rhoZ[i]) - sumRhosDt * duzdz[i]);
  }
}// end of computeDensityNonlinear

/**
 * Compute acoustic density for the linear case (one thread per real element).
 *
 * Matlab: rhox = bsxfun(@times, pml_x, bsxfun(@times, pml_x, rhox) - dt .* rho0 .* duxdx)
 *         (and y, z variants).
 */
kernel void computeDensityLinear(constant KernelContext& ctx [[buffer(0)]],
                                 uint                    i   [[thread_position_in_grid]])
{
  const device float* pmlX  = getRealData(ctx, MatrixId::kPmlX);
  const device float* pmlY  = getRealData(ctx, MatrixId::kPmlY);
  const device float* pmlZ  = getRealData(ctx, MatrixId::kPmlZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix = getRealData(ctx, MatrixId::kRho0);

  device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  const float dtRho0 = (rho0ScalarFlag) ? ctx.c.dtRho0 : ctx.c.dt * rho0Matrix[i];

  rhoX[i] = pmlX[coords.x] * (pmlX[coords.x] * rhoX[i] - dtRho0 * duxdx[i]);
  rhoY[i] = pmlY[coords.y] * (pmlY[coords.y] * rhoY[i] - dtRho0 * duydy[i]);

  if (isSim3D)
  {
    rhoZ[i] = pmlZ[coords.z] * (pmlZ[coords.z] * rhoZ[i] - dtRho0 * duzdz[i]);
  }
}// end of computeDensityLinear

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Pressure kernels -------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Sum sub-terms for new pressure in the non-linear lossless case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* (rhox + rhoy + rhoz
 *             + medium.BonA .* (rhox + rhoy + rhoz).^2 ./ (2 .* rho0));
 */
kernel void sumPressureNonlinearLossless(constant KernelContext& ctx [[buffer(0)]],
                                         uint                    i   [[thread_position_in_grid]])
{
  const device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  const device float* rho0Matrix = getRealData(ctx, MatrixId::kRho0);
  const device float* bOnAMatrix = getRealData(ctx, MatrixId::kBOnA);
  const device float* c2Matrix   = getRealData(ctx, MatrixId::kC2);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float rho0 = (rho0ScalarFlag) ? ctx.c.rho0 : rho0Matrix[i];
  const float bOnA = (bOnAScalarFlag) ? ctx.c.bOnA : bOnAMatrix[i];
  const float c2   = (c0ScalarFlag)   ? ctx.c.c2   : c2Matrix[i];

  const float rhoSum = (isSim3D) ? rhoX[i] + rhoY[i] + rhoZ[i] : rhoX[i] + rhoY[i];

  p[i] = c2 * (rhoSum + (bOnA * (rhoSum * rhoSum) / (2.0f * rho0)));
}// end of sumPressureNonlinearLossless

/**
 * Compute three temporary sums in the new pressure formula, non-linear power law case
 * (one thread per real element).
 *
 * densitySum          = rhox + rhoy + rhoz;
 * nonlinearTerm       = BonA .* (rhox + rhoy + rhoz).^2 ./ (2 .* rho0) + densitySum;
 * velocityGradientSum = rho0 .* (duxdx + duydy + duzdz);
 */
kernel void computePressureTermsNonlinearPowerLaw(constant KernelContext& ctx                 [[buffer(0)]],
                                                  device float*           densitySum          [[buffer(1)]],
                                                  device float*           nonlinearTerm       [[buffer(2)]],
                                                  device float*           velocityGradientSum [[buffer(3)]],
                                                  uint                    i                   [[thread_position_in_grid]])
{
  const device float* rhoX  = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY  = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ  = getRealData(ctx, MatrixId::kRhoZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix = getRealData(ctx, MatrixId::kRho0);
  const device float* bOnAMatrix = getRealData(ctx, MatrixId::kBOnA);

  const float rho0 = (rho0ScalarFlag) ? ctx.c.rho0 : rho0Matrix[i];
  const float bonA = (bOnAScalarFlag) ? ctx.c.bOnA : bOnAMatrix[i];

  const float rhoSum = (isSim3D) ? (rhoX[i] + rhoY[i] + rhoZ[i])   : (rhoX[i] + rhoY[i]);
  const float duSum  = (isSim3D) ? (duxdx[i] + duydy[i] + duzdz[i]) : (duxdx[i] + duydy[i]);

  densitySum[i]          = rhoSum;
  nonlinearTerm[i]       = ((bonA * rhoSum * rhoSum) / (2.0f * rho0)) + rhoSum;
  velocityGradientSum[i] = rho0 * duSum;
}// end of computePressureTermsNonlinearPowerLaw

/**
 * Compute absorbing term with absorbNabla1 and absorbNabla2 (one thread per complex element).
 *
 * Matlab: fftPart1 = absorbNabla1 .* fftPart1;
 *         fftPart2 = absorbNabla2 .* fftPart2;
 */
kernel void computeAbsorbtionTerm(constant KernelContext& ctx [[buffer(0)]],
                                  uint                    i   [[thread_position_in_grid]])
{
  const device float* absorbNabla1 = getRealData(ctx, MatrixId::kAbsorbNabla1);
  const device float* absorbNabla2 = getRealData(ctx, MatrixId::kAbsorbNabla2);

  device float2* fftPart1 = getComplexData(ctx, MatrixId::kTempFftX);
  device float2* fftPart2 = getComplexData(ctx, MatrixId::kTempFftY);

  fftPart1[i] *= absorbNabla1[i];
  fftPart2[i] *= absorbNabla2[i];
}// end of computeAbsorbtionTerm

/**
 * Sum sub-terms to compute new pressure, non-linear power law case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* (nonlinearTerm + absorb_tau .* absorbTauTerm - absorb_eta .* absorbEtaTerm);
 */
kernel void sumPressureTermsNonlinearPowerLaw(constant KernelContext& ctx           [[buffer(0)]],
                                              const device float*     nonlinearTerm [[buffer(1)]],
                                              const device float*     absorbTauTerm [[buffer(2)]],
                                              const device float*     absorbEtaTerm [[buffer(3)]],
                                              uint                    i             [[thread_position_in_grid]])
{
  const device float* c2Matrix        = getRealData(ctx, MatrixId::kC2);
  const device float* absorbTauMatrix = getRealData(ctx, MatrixId::kAbsorbTau);
  const device float* absorbEtaMatrix = getRealData(ctx, MatrixId::kAbsorbEta);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float c2        = (c0ScalarFlag)        ? ctx.c.c2        : c2Matrix[i];
  const float absorbTau = (alphaCoefScalarFlag) ? ctx.c.absorbTau : absorbTauMatrix[i];
  const float absorbEta = (alphaCoefScalarFlag) ? ctx.c.absorbEta : absorbEtaMatrix[i];

  p[i] = c2 * (nonlinearTerm[i] + (ctx.c.fftDivider *
               ((absorbTauTerm[i] * absorbTau) - (absorbEtaTerm[i] * absorbEta))));
}// end of sumPressureTermsNonlinearPowerLaw

/**
 * Sum sub-terms to compute new pressure in the non-linear stokes case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* ((rhox + rhoy + rhoz)
 *             + absorb_tau .* rho0 .* (duxdx + duydy + duzdz)
 *             + medium.BonA .* (rhox + rhoy + rhoz).^2 ./ (2 .* rho0));
 */
kernel void sumPressureNonlinearStokes(constant KernelContext& ctx [[buffer(0)]],
                                       uint                    i   [[thread_position_in_grid]])
{
  const device float* rhoX  = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY  = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ  = getRealData(ctx, MatrixId::kRhoZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix      = getRealData(ctx, MatrixId::kRho0);
  const device float* bOnAMatrix      = getRealData(ctx, MatrixId::kBOnA);
  const device float* c2Matrix        = getRealData(ctx, MatrixId::kC2);
  const device float* absorbTauMatrix = getRealData(ctx, MatrixId::kAbsorbTau);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float rho0      = (rho0ScalarFlag)      ? ctx.c.rho0      : rho0Matrix[i];
  const float bOnA      = (bOnAScalarFlag)      ? ctx.c.bOnA      : bOnAMatrix[i];
  const float c2        = (c0ScalarFlag)        ? ctx.c.c2        : c2Matrix[i];
  const float absorbTau = (alphaCoefScalarFlag) ? ctx.c.absorbTau : absorbTauMatrix[i];

  const float rhoSum = (isSim3D) ? rhoX[i]  + rhoY[i]  + rhoZ[i]  : rhoX[i]  + rhoY[i];
  const float duSum  = (isSim3D) ? duxdx[i] + duydy[i] + duzdz[i] : duxdx[i] + duydy[i];

  p[i] = c2 * (rhoSum + absorbTau * rho0 * duSum + ((bOnA * rhoSum * rhoSum) / (2.0f * rho0)));
}// end of sumPressureNonlinearStokes

/**
 * Sum sub-terms for new pressure in the linear lossless case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* (rhox + rhoy + rhoz);
 */
kernel void sumPressureLinearLossless(constant KernelContext& ctx [[buffer(0)]],
                                      uint                    i   [[thread_position_in_grid]])
{
  const device float* c2Matrix = getRealData(ctx, MatrixId::kC2);

  const device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float c2         = (c0ScalarFlag) ? ctx.c.c2 : c2Matrix[i];
  const float sumDensity = (isSim3D) ? rhoX[i] + rhoY[i] + rhoZ[i] : rhoX[i] + rhoY[i];

  p[i] = c2 * sumDensity;
}// end of sumPressureLinearLossless

/**
 * Compute two temporary sums in the new pressure formula, linear power law case
 * (one thread per real element).
 *
 * densitySum          = rhox + rhoy + rhoz;
 * velocityGradientSum = rho0 .* (duxdx + duydy + duzdz);
 */
kernel void computePressureTermsLinearPowerLaw(constant KernelContext& ctx                 [[buffer(0)]],
                                               device float*           densitySum          [[buffer(1)]],
                                               device float*           velocityGradientSum [[buffer(2)]],
                                               uint                    i                   [[thread_position_in_grid]])
{
  const device float* rhoX  = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY  = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ  = getRealData(ctx, MatrixId::kRhoZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix = getRealData(ctx, MatrixId::kRho0);

  const float rho0 = (rho0ScalarFlag) ? ctx.c.rho0 : rho0Matrix[i];

  densitySum[i]     = (isSim3D) ? rhoX[i] + rhoY[i] + rhoZ[i] : rhoX[i] + rhoY[i];
  const float duSum = (isSim3D) ? duxdx[i] + duydy[i] + duzdz[i] : duxdx[i] + duydy[i];

  velocityGradientSum[i] = rho0 * duSum;
}// end of computePressureTermsLinearPowerLaw

/**
 * Sum sub-terms to compute new pressure, linear power law case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* (densitySum + absorb_tau .* absorbTauTerm - absorb_eta .* absorbEtaTerm);
 */
kernel void sumPressureTermsLinearPowerLaw(constant KernelContext& ctx           [[buffer(0)]],
                                           const device float*     absorbTauTerm [[buffer(1)]],
                                           const device float*     absorbEtaTerm [[buffer(2)]],
                                           const device float*     densitySum    [[buffer(3)]],
                                           uint                    i             [[thread_position_in_grid]])
{
  const device float* c2Matrix        = getRealData(ctx, MatrixId::kC2);
  const device float* absorbTauMatrix = getRealData(ctx, MatrixId::kAbsorbTau);
  const device float* absorbEtaMatrix = getRealData(ctx, MatrixId::kAbsorbEta);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float c2        = (c0ScalarFlag)        ? ctx.c.c2        : c2Matrix[i];
  const float absorbTau = (alphaCoefScalarFlag) ? ctx.c.absorbTau : absorbTauMatrix[i];
  const float absorbEta = (alphaCoefScalarFlag) ? ctx.c.absorbEta : absorbEtaMatrix[i];

  p[i] = c2 * (densitySum[i] + (ctx.c.fftDivider *
              (absorbTauTerm[i] * absorbTau - absorbEtaTerm[i] * absorbEta)));
}// end of sumPressureTermsLinearPowerLaw

/**
 * Sum sub-terms to compute new pressure in the linear stokes case (one thread per real element).
 *
 * Matlab: p = c0.^2 .* ((rhox + rhoy + rhoz) + absorb_tau .* rho0 .* (duxdx + duydy + duzdz));
 */
kernel void sumPressureLinearStokes(constant KernelContext& ctx [[buffer(0)]],
                                    uint                    i   [[thread_position_in_grid]])
{
  const device float* rhoX  = getRealData(ctx, MatrixId::kRhoX);
  const device float* rhoY  = getRealData(ctx, MatrixId::kRhoY);
  const device float* rhoZ  = getRealData(ctx, MatrixId::kRhoZ);

  const device float* duxdx = getRealData(ctx, MatrixId::kDuxdx);
  const device float* duydy = getRealData(ctx, MatrixId::kDuydy);
  const device float* duzdz = getRealData(ctx, MatrixId::kDuzdz);

  const device float* rho0Matrix      = getRealData(ctx, MatrixId::kRho0);
  const device float* c2Matrix        = getRealData(ctx, MatrixId::kC2);
  const device float* absorbTauMatrix = getRealData(ctx, MatrixId::kAbsorbTau);

  device float* p = getRealData(ctx, MatrixId::kP);

  const float rho0      = (rho0ScalarFlag)      ? ctx.c.rho0      : rho0Matrix[i];
  const float c2        = (c0ScalarFlag)        ? ctx.c.c2        : c2Matrix[i];
  const float absorbTau = (alphaCoefScalarFlag) ? ctx.c.absorbTau : absorbTauMatrix[i];

  const float rhoSum = (isSim3D) ? rhoX[i]  + rhoY[i]  + rhoZ[i]  : rhoX[i]  + rhoY[i];
  const float duSum  = (isSim3D) ? duxdx[i] + duydy[i] + duzdz[i] : duxdx[i] + duydy[i];

  p[i] = c2 * (rhoSum + absorbTau * rho0 * duSum);
}// end of sumPressureLinearStokes

//--------------------------------------------------------------------------------------------------------------------//
//-------------------------------------------------- Source kernels --------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/**
 * Add pressure source to acoustic density (one thread per source-mask element).
 * Handles the dirichlet and additive-no-correction modes; the additive mode goes through
 * the scaled-source path instead.
 */
kernel void addPressureSource(constant KernelContext& ctx       [[buffer(0)]],
                              constant uint&          timeIndex [[buffer(1)]],
                              uint                    i         [[thread_position_in_grid]])
{
  const device float* pressureSourceInput = getRealData(ctx, MatrixId::kPressureSourceInput);
  const device ulong* pressureSourceIndex = getIndexData(ctx, MatrixId::kPressureSourceIndex);

  device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  // Set 1D or 2D step for source. The product can exceed 2^32, keep it 64-bit.
  const ulong index2D = (ctx.c.pressureSourceMany == 0)
                           ? ulong(timeIndex)
                           : ulong(timeIndex) * ulong(ctx.c.pressureSourceSize);

  const ulong target = pressureSourceIndex[i];
  const float value  = (ctx.c.pressureSourceMany == 0) ? pressureSourceInput[index2D]
                                                       : pressureSourceInput[index2D + i];

  switch (ctx.c.pressureSourceMode)
  {
    case kSourceModeDirichlet:
    {
      rhoX[target] = value;
      rhoY[target] = value;
      if (isSim3D)
      {
        rhoZ[target] = value;
      }
      break;
    }
    case kSourceModeAdditiveNoCorrection:
    {
      rhoX[target] += value;
      rhoY[target] += value;
      if (isSim3D)
      {
        rhoZ[target] += value;
      }
      break;
    }
    default:
    {
      break;
    }
  }
}// end of addPressureSource

/**
 * Add transducer data source to the velocity x component (one thread per source-mask element).
 */
kernel void addTransducerSource(constant KernelContext& ctx       [[buffer(0)]],
                                constant uint&          timeIndex [[buffer(1)]],
                                uint                    i         [[thread_position_in_grid]])
{
  const device ulong* velocitySourceIndex   = getIndexData(ctx, MatrixId::kVelocitySourceIndex);
  const device ulong* delayMask             = getIndexData(ctx, MatrixId::kDelayMask);
  const device float* transducerSourceInput = getRealData(ctx, MatrixId::kTransducerSourceInput);

  device float* uxSgx = getRealData(ctx, MatrixId::kUxSgx);

  uxSgx[velocitySourceIndex[i]] += transducerSourceInput[delayMask[i] + timeIndex];
}// end of addTransducerSource

/**
 * Add velocity source terms to the given velocity component (one thread per source-mask element).
 * Handles the dirichlet and additive-no-correction modes.
 */
kernel void addVelocitySource(constant KernelContext& ctx                 [[buffer(0)]],
                              device float*           velocity            [[buffer(1)]],
                              const device float*     velocitySourceInput [[buffer(2)]],
                              const device ulong*     velocitySourceIndex [[buffer(3)]],
                              constant uint&          timeIndex           [[buffer(4)]],
                              uint                    i                   [[thread_position_in_grid]])
{
  // Set 1D or 2D step for source. The product can exceed 2^32, keep it 64-bit.
  const ulong index2D = (ctx.c.velocitySourceMany == 0)
                           ? ulong(timeIndex)
                           : ulong(timeIndex) * ulong(ctx.c.velocitySourceSize);

  const float value = (ctx.c.velocitySourceMany == 0) ? velocitySourceInput[index2D]
                                                      : velocitySourceInput[index2D + i];

  if (ctx.c.velocitySourceMode == kSourceModeDirichlet)
  {
    velocity[velocitySourceIndex[i]] = value;
  }

  if (ctx.c.velocitySourceMode == kSourceModeAdditiveNoCorrection)
  {
    velocity[velocitySourceIndex[i]] += value;
  }
}// end of addVelocitySource

/**
 * Add scaled pressure source to acoustic density (one thread per real element).
 */
kernel void addPressureScaledSource(constant KernelContext& ctx          [[buffer(0)]],
                                    const device float*     scaledSource [[buffer(1)]],
                                    uint                    i            [[thread_position_in_grid]])
{
  device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  const float eScaledSource = scaledSource[i];
  rhoX[i] += eScaledSource;
  rhoY[i] += eScaledSource;
  if (isSim3D)
  {
    rhoZ[i] += eScaledSource;
  }
}// end of addPressureScaledSource

/**
 * Add scaled velocity source to the given velocity component (one thread per real element).
 */
kernel void addVelocityScaledSource(device float*       velocity     [[buffer(1)]],
                                    const device float* scaledSource [[buffer(2)]],
                                    uint                i            [[thread_position_in_grid]])
{
  velocity[i] += scaledSource[i];
}// end of addVelocityScaledSource

/// Scalar parameters of insertSourceIntoScalingMatrix (see SolverMetalKernels.cpp).
struct InsertSourceScalars
{
  uint timeIndex;
  uint manyFlag;
};

/**
 * Insert source signal into the scaling matrix (one thread per source-mask element).
 * The source size equals the dispatch size, recovered via [[threads_per_grid]].
 */
kernel void insertSourceIntoScalingMatrix(device float*                 scaledSource [[buffer(1)]],
                                          const device float*           sourceInput  [[buffer(2)]],
                                          const device ulong*           sourceIndex  [[buffer(3)]],
                                          constant InsertSourceScalars& s            [[buffer(4)]],
                                          uint                          i            [[thread_position_in_grid]],
                                          uint                          sourceSize   [[threads_per_grid]])
{
  // Set 1D or 2D step for source. The product can exceed 2^32, keep it 64-bit.
  const ulong index2D = (s.manyFlag != 0) ? ulong(s.timeIndex) * ulong(sourceSize)
                                          : ulong(s.timeIndex);

  scaledSource[sourceIndex[i]] = (s.manyFlag != 0) ? sourceInput[index2D + i]
                                                   : sourceInput[index2D];
}// end of insertSourceIntoScalingMatrix

/**
 * Compute source gradient: scale the source spectrum by source kappa and the FFT divider
 * (one thread per complex element).
 */
kernel void computeSourceGradient(constant KernelContext& ctx            [[buffer(0)]],
                                  device float2*          sourceSpectrum [[buffer(1)]],
                                  const device float*     sourceKappa    [[buffer(2)]],
                                  uint                    i              [[thread_position_in_grid]])
{
  sourceSpectrum[i] *= sourceKappa[i] * ctx.c.fftDivider;
}// end of computeSourceGradient

/**
 * Add initial pressure source into p, rhoX, rhoY, rhoZ (one thread per real element).
 *
 * Matlab: p = source.p0;
 *         rhox = source.p0 ./ (3 .* c.^2); (2 in 2D; and y, z variants)
 */
kernel void addInitialPressureSource(constant KernelContext& ctx [[buffer(0)]],
                                     uint                    i   [[thread_position_in_grid]])
{
  const float dimScalingFactor = (isSim3D) ? 3.0f : 2.0f;

  const device float* sourceInput = getRealData(ctx, MatrixId::kInitialPressureSourceInput);
  const device float* c2          = getRealData(ctx, MatrixId::kC2);

  device float* p    = getRealData(ctx, MatrixId::kP);
  device float* rhoX = getRealData(ctx, MatrixId::kRhoX);
  device float* rhoY = getRealData(ctx, MatrixId::kRhoY);
  device float* rhoZ = getRealData(ctx, MatrixId::kRhoZ);

  p[i] = sourceInput[i];

  const float tmp = (c0ScalarFlag) ? sourceInput[i] / (dimScalingFactor * ctx.c.c2)
                                   : sourceInput[i] / (dimScalingFactor * c2[i]);

  rhoX[i] = tmp;
  rhoY[i] = tmp;
  if (isSim3D)
  {
    rhoZ[i] = tmp;
  }
}// end of addInitialPressureSource

/**
 * Compute acoustic velocity for the initial pressure problem on a uniform grid
 * (one thread per real element).
 *
 * Matlab: ux_sgx = dt ./ rho0_sgx .* ifft(ux_sgx); (and y, z variants)
 */
kernel void computeInitialVelocityUniform(constant KernelContext& ctx [[buffer(0)]],
                                          uint                    i   [[thread_position_in_grid]])
{
  device float* uxSgx = getRealData(ctx, MatrixId::kUxSgx);
  device float* uySgy = getRealData(ctx, MatrixId::kUySgy);
  device float* uzSgz = getRealData(ctx, MatrixId::kUzSgz);

  if (rho0ScalarFlag)
  {
    const float dividerX = ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgx;
    const float dividerY = ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgy;
    const float dividerZ = (isSim3D) ? ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgz : 1.0f;

    uxSgx[i] *= dividerX;
    uySgy[i] *= dividerY;
    if (isSim3D)
    {
      uzSgz[i] *= dividerZ;
    }
  }
  else
  { // heterogeneous
    const float divider = ctx.c.fftDivider * 0.5f;

    const device float* dtRho0Sgx = getRealData(ctx, MatrixId::kDtRho0Sgx);
    const device float* dtRho0Sgy = getRealData(ctx, MatrixId::kDtRho0Sgy);
    const device float* dtRho0Sgz = getRealData(ctx, MatrixId::kDtRho0Sgz);

    uxSgx[i] *= dtRho0Sgx[i] * divider;
    uySgy[i] *= dtRho0Sgy[i] * divider;
    if (isSim3D)
    {
      uzSgz[i] *= dtRho0Sgz[i] * divider;
    }
  }
}// end of computeInitialVelocityUniform

/**
 * Compute acoustic velocity for the initial pressure problem, homogeneous medium,
 * non-uniform grid (one thread per real element).
 *
 * Matlab: ux_sgx = dt ./ rho0_sgx .* dxudxn_sgx .* ifft(ux_sgx); (and y, z variants)
 */
kernel void computeInitialVelocityHomogeneousNonuniform(constant KernelContext& ctx [[buffer(0)]],
                                                        uint                    i   [[thread_position_in_grid]])
{
  const float dividerX = ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgx;
  const float dividerY = ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgy;
  const float dividerZ = (isSim3D) ? ctx.c.fftDivider * 0.5f * ctx.c.dtRho0Sgz : 1.0f;

  const device float* dxudxnSgx = getRealData(ctx, MatrixId::kDxudxnSgx);
  const device float* dyudynSgy = getRealData(ctx, MatrixId::kDyudynSgy);
  const device float* dzudznSgz = getRealData(ctx, MatrixId::kDzudznSgz);

  device float* uxSgx = getRealData(ctx, MatrixId::kUxSgx);
  device float* uySgy = getRealData(ctx, MatrixId::kUySgy);
  device float* uzSgz = getRealData(ctx, MatrixId::kUzSgz);

  const uint3 coords = getReal3DCoords(ctx.c, i);

  uxSgx[i] *= dividerX * dxudxnSgx[coords.x];
  uySgy[i] *= dividerY * dyudynSgy[coords.y];

  if (isSim3D)
  {
    uzSgz[i] *= dividerZ * dzudznSgz[coords.z];
  }
}// end of computeInitialVelocityHomogeneousNonuniform
