//
//  KWSessionBridge.mm
//  The only ObjC++ translation unit in the KWaveKit package: everything Swift-facing goes
//  through the pure-ObjC KWSessionBridge.h in include/. metal-cpp objects are toll-free
//  bridged ObjC objects, so buffer/device handoff is a __bridge cast with no ownership
//  transfer (the session retains everything it vends).
//
//  Must NOT define NS/MTL/CA_PRIVATE_IMPLEMENTATION - VkFftBackend.cpp owns that.
//

#import "KWSessionBridge.h"

#include <exception>
#include <vector>

#include <Metal/Metal.hpp>

#include <KWaveCore/KWaveSession.h>
#include <KWaveCore/SimulationDescription.h>

static NSError *makeError(const std::exception &e)
{
  return [NSError errorWithDomain:@"KWaveSession"
                             code:1
                         userInfo:@{NSLocalizedDescriptionKey :
                                      [NSString stringWithUTF8String:e.what()]}];
}

template <typename T>
static std::vector<T> vectorFromData(NSData *_Nullable data)
{
  if (!data) return {};
  const T *begin = static_cast<const T *>(data.bytes);
  return std::vector<T>(begin, begin + data.length / sizeof(T));
}

@implementation KWSessionConfig
@end

@implementation KWSessionBridge
{
  std::unique_ptr<KWaveSession> mSession;
}

- (nullable instancetype)initWithConfig:(KWSessionConfig *)config
                         accumulatePMax:(BOOL)accumulatePMax
                                  error:(NSError **)error
{
  self = [super init];
  if (!self) return nil;

  SimulationDescription description;
  description.nx = config.nx;
  description.ny = config.ny;
  description.nz = config.nz;
  description.dt = config.dt;
  description.dx = config.dx;
  description.dy = config.dx;
  description.dz = config.dx;
  description.nt = config.nt;

  description.c0Scalar   = config.c0;
  description.rho0Scalar = config.rho0;
  description.absorbing  = config.absorbing;
  description.alphaCoeffScalar = config.alphaCoeff;
  description.alphaPower       = config.alphaPower;
  description.bOnAScalar       = config.bOnA;

  description.c0      = vectorFromData<float>(config.c0Field);
  description.rho0    = vectorFromData<float>(config.rho0Field);
  description.rho0Sgx = vectorFromData<float>(config.rho0SgxField);
  description.rho0Sgy = vectorFromData<float>(config.rho0SgyField);
  description.rho0Sgz = vectorFromData<float>(config.rho0SgzField);
  description.alphaCoeff = vectorFromData<float>(config.alphaField);

  description.p0 = vectorFromData<float>(config.p0Field);

  description.pressureSource.indices = vectorFromData<size_t>(config.pressureSourceIndices);
  description.pressureSource.signal  = vectorFromData<float>(config.pressureSourceSignal);
  description.pressureSource.mode    = config.pressureSourceMode;
  description.pressureSource.many    = config.pressureSourceMany;

  try
  {
    mSession = std::make_unique<KWaveSession>(description, accumulatePMax);
  }
  catch (const std::exception &e)
  {
    if (error) *error = makeError(e);
    return nil;
  }
  return self;
}

- (NSUInteger)stepBy:(NSUInteger)n
{
  try
  {
    return mSession->stepBy(n);
  }
  catch (const std::exception &e)
  {
    NSLog(@"KWaveSession stepBy failed: %s", e.what());
    return 0;
  }
}

- (BOOL)isFinished           { return mSession->isFinished(); }
- (NSUInteger)currentStep    { return mSession->timeIndex(); }
- (float)dt                  { return mSession->dt(); }

- (simd_uint3)gridDims
{
  const DimensionSizes &dims = mSession->dims();
  return simd_make_uint3(uint32_t(dims.nx), uint32_t(dims.ny), uint32_t(dims.nz));
}

- (id<MTLDevice>)device
{
  return (__bridge id<MTLDevice>)(void *)mSession->device();
}

- (id<MTLBuffer>)pressureBuffer
{
  return (__bridge id<MTLBuffer>)(void *)mSession->pressureBuffer();
}

- (nullable id<MTLBuffer>)pMaxBuffer
{
  return (__bridge id<MTLBuffer>)(void *)mSession->pMaxBuffer();
}

- (const float *)pressureHostPointer
{
  return mSession->pressureHostData();
}

- (void)resetPMax
{
  mSession->resetPMax();
}

@end
