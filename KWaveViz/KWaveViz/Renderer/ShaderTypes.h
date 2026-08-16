//
//  ShaderTypes.h
//  Types shared between the Swift renderer and the kwviz_* shaders (imported into Swift via
//  the bridging header; compiled into MSL directly).
//

#ifndef KWVIZ_SHADER_TYPES_H
#define KWVIZ_SHADER_TYPES_H

#include <simd/simd.h>

/// Per-frame uniforms of the volume/slice raymarcher and the solid pass.
typedef struct
{
  matrix_float4x4 modelViewProjection;
  matrix_float4x4 modelViewProjectionInverse;
  /// Camera position in model space (the unit cube).
  vector_float3   cameraPosition;
  /// Normalized slice offsets in [0,1]; negative disables the slice.
  vector_float3   sliceOffsets;
  /// Transfer-function gain applied as tanh(p * gain).
  float           gain;
  /// Opacity exponent for the volume term.
  float           gamma;
  /// Density multiplier for the volume term (0 disables volume rendering).
  float           density;
  /// 1 = composite the pMax field instead of the live pressure.
  unsigned int    showPMax;
  /// Number of raymarch steps.
  unsigned int    stepCount;
} KwvizUniforms;

/// Scalars of the buffer -> 3D-texture upload kernel.
typedef struct
{
  vector_uint3 dims;
} KwvizUploadParams;

/// Scalars of the pMax projection kernel.
typedef struct
{
  vector_uint3 dims;
} KwvizMipParams;

#endif /* KWVIZ_SHADER_TYPES_H */
