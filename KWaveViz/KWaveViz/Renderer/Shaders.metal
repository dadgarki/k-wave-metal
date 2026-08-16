//
//  Shaders.metal
//  KWaveViz renderer: volume raymarch with analytic slice compositing, solid pass for the
//  bounding box and source proxies, and the field-upload / pMax-projection compute kernels.
//  All functions are kwviz_-prefixed - they share the app's default.metallib with the
//  solver kernels.
//

#include <metal_stdlib>
using namespace metal;

#include "ShaderTypes.h"

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------ Compute kernels ---------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

/// Copy the solver's linear pressure buffer (x fastest) into a 3D texture.
kernel void kwviz_uploadField(const device float*         field   [[buffer(0)]],
                              constant KwvizUploadParams& params  [[buffer(1)]],
                              texture3d<float, access::write> out [[texture(0)]],
                              uint3 gid [[thread_position_in_grid]])
{
  if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z) return;

  const uint index = gid.x + params.dims.x * (gid.y + params.dims.y * gid.z);
  float value = field[index];
  if (value < -1.0e30f) value = 0.0f;   // pMax sentinel for untouched cells
  out.write(float4(value, 0.0f, 0.0f, 0.0f), gid);
}

/// Project the running |pMax| along z into a 2D map (for the focusing thumbnail).
kernel void kwviz_pmaxMip(const device float*      pMax   [[buffer(0)]],
                          constant KwvizMipParams& params [[buffer(1)]],
                          texture2d<float, access::write> out [[texture(0)]],
                          uint2 gid [[thread_position_in_grid]])
{
  if (gid.x >= params.dims.x || gid.y >= params.dims.y) return;

  float peak = 0.0f;
  for (uint z = 0; z < params.dims.z; z++)
  {
    const float value = pMax[gid.x + params.dims.x * (gid.y + params.dims.y * z)];
    if (value > -1.0e30f)   // skip untouched -FLT_MAX cells
    {
      peak = max(peak, fabs(value));
    }
  }
  out.write(float4(peak, 0.0f, 0.0f, 0.0f), gid);
}

//--------------------------------------------------------------------------------------------------------------------//
//-------------------------------------------------- Solid pass ------------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

struct KwvizSolidVertexIn
{
  float3 position [[attribute(0)]];
};

struct KwvizSolidVarying
{
  float4 position [[position]];
  float4 color;
};

/// Lines/quads in model space with a per-draw color (bounding box, source proxies).
vertex KwvizSolidVarying kwviz_solidVert(const device float3* vertices [[buffer(0)]],
                                         constant KwvizUniforms&     uniforms [[buffer(1)]],
                                         constant float4&            color    [[buffer(2)]],
                                         uint vid [[vertex_id]])
{
  KwvizSolidVarying out;
  out.position = uniforms.modelViewProjection * float4(float3(vertices[vid]), 1.0f);
  out.color    = color;
  return out;
}

fragment float4 kwviz_solidFrag(KwvizSolidVarying in [[stage_in]])
{
  return in.color;
}

//--------------------------------------------------------------------------------------------------------------------//
//------------------------------------------------- Volume pass ------------------------------------------------------//
//--------------------------------------------------------------------------------------------------------------------//

struct KwvizVolumeVarying
{
  float4 position [[position]];
  float3 exitPoint;   // model-space position on the cube's back face
};

/// Back faces of the unit cube; the fragment stage builds the ray from the camera.
vertex KwvizVolumeVarying kwviz_volumeVert(const device float3* vertices [[buffer(0)]],
                                           constant KwvizUniforms&     uniforms [[buffer(1)]],
                                           uint vid [[vertex_id]])
{
  KwvizVolumeVarying out;
  const float3 p = float3(vertices[vid]);
  out.position  = uniforms.modelViewProjection * float4(p, 1.0f);
  out.exitPoint = p;
  return out;
}

/// Map a signed field value through the diverging transfer function.
static inline float4 kwviz_transfer(float value, float gain, float gamma, float density,
                                    texture1d<float> colormap, sampler smp)
{
  const float t     = tanh(value * gain);          // [-1, 1]
  const float3 rgb  = colormap.sample(smp, 0.5f + 0.5f * t).rgb;
  const float alpha = pow(fabs(t), gamma) * density;
  return float4(rgb, alpha);
}

/// Front-to-back premultiplied compositing of one sample into the accumulator.
static inline void kwviz_composite(thread float4& accum, float4 sample)
{
  const float weight = (1.0f - accum.a) * sample.a;
  accum.rgb += sample.rgb * weight;
  accum.a   += weight;
}

fragment float4 kwviz_volumeFrag(KwvizVolumeVarying      in       [[stage_in]],
                                 constant KwvizUniforms& uniforms [[buffer(1)]],
                                 texture3d<float>        field    [[texture(0)]],
                                 texture3d<float>        pmax     [[texture(1)]],
                                 texture1d<float>        colormap [[texture(2)]])
{
  constexpr sampler volumeSampler(address::clamp_to_edge, filter::linear);
  constexpr sampler lutSampler(address::clamp_to_edge, filter::linear);

  // Ray through the cube: from the camera to this fragment's back-face point.
  const float3 direction = normalize(in.exitPoint - uniforms.cameraPosition);

  // Clip the ray to the unit box.
  const float3 invDir = 1.0f / direction;
  const float3 t0s    = (float3(0.0f) - uniforms.cameraPosition) * invDir;
  const float3 t1s    = (float3(1.0f) - uniforms.cameraPosition) * invDir;
  const float3 tMins  = min(t0s, t1s);
  const float3 tMaxs  = max(t0s, t1s);
  float tEntry = max(max(tMins.x, tMins.y), max(tMins.z, 0.0f));
  float tExit  = min(min(tMaxs.x, tMaxs.y), tMaxs.z);
  if (tExit <= tEntry) discard_fragment();

  // Analytic slice-plane intersections (sorted insertion of up to 3 planes).
  float planeTs[3] = {1.0e30f, 1.0e30f, 1.0e30f};
  int planeCount = 0;
  for (int axis = 0; axis < 3; axis++)
  {
    const float offset = uniforms.sliceOffsets[axis];
    if (offset < 0.0f) continue;                       // slice disabled
    const float t = (offset - uniforms.cameraPosition[axis]) * invDir[axis];
    if (t > tEntry && t < tExit)
    {
      planeTs[planeCount++] = t;
    }
  }
  // Sort the (at most 3) plane distances.
  if (planeTs[0] > planeTs[1]) { const float s = planeTs[0]; planeTs[0] = planeTs[1]; planeTs[1] = s; }
  if (planeTs[1] > planeTs[2]) { const float s = planeTs[1]; planeTs[1] = planeTs[2]; planeTs[2] = s; }
  if (planeTs[0] > planeTs[1]) { const float s = planeTs[0]; planeTs[0] = planeTs[1]; planeTs[1] = s; }

  const uint  stepCount = max(uniforms.stepCount, 16u);
  const float stepSize  = (tExit - tEntry) / float(stepCount);

  float4 accum = float4(0.0f);
  int nextPlane = 0;
  float t = tEntry + 0.5f * stepSize;

  for (uint i = 0; i < stepCount; i++)
  {
    // Composite any slice planes crossed before this sample.
    while (nextPlane < 3 && planeTs[nextPlane] < t && accum.a < 0.98f)
    {
      const float3 planePos = uniforms.cameraPosition + planeTs[nextPlane] * direction;
      const float  value    = (uniforms.showPMax != 0)
                                ? pmax.sample(volumeSampler, planePos).r
                                : field.sample(volumeSampler, planePos).r;
      float4 planeSample = kwviz_transfer(value, uniforms.gain, 1.0f, 1.0f, colormap, lutSampler);
      // Zero pressure stays (almost) transparent: opacity follows the signal, with a faint
      // floor so the plane itself remains visible for spatial context.
      planeSample.a = mix(0.05f, 0.92f, planeSample.a);
      kwviz_composite(accum, planeSample);
      nextPlane++;
    }
    if (accum.a >= 0.98f) break;

    // Volume term.
    if (uniforms.density > 0.0f)
    {
      const float3 samplePos = uniforms.cameraPosition + t * direction;
      const float  value     = (uniforms.showPMax != 0)
                                 ? pmax.sample(volumeSampler, samplePos).r
                                 : field.sample(volumeSampler, samplePos).r;
      const float4 volumeSample = kwviz_transfer(value, uniforms.gain, uniforms.gamma,
                                                 uniforms.density * stepSize * 64.0f,
                                                 colormap, lutSampler);
      kwviz_composite(accum, volumeSample);
    }
    t += stepSize;
  }

  // Remaining planes behind the last sample.
  while (nextPlane < 3 && planeTs[nextPlane] < tExit && accum.a < 0.98f)
  {
    const float3 planePos = uniforms.cameraPosition + planeTs[nextPlane] * direction;
    const float  value    = (uniforms.showPMax != 0)
                              ? pmax.sample(volumeSampler, planePos).r
                              : field.sample(volumeSampler, planePos).r;
    float4 planeSample = kwviz_transfer(value, uniforms.gain, 1.0f, 1.0f, colormap, lutSampler);
    planeSample.a = mix(0.05f, 0.92f, planeSample.a);
    kwviz_composite(accum, planeSample);
    nextPlane++;
  }

  return accum;   // premultiplied
}
