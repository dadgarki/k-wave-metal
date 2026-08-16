//
//  KWSessionBridge.h
//  Pure-ObjC facade over the C++ KWaveSession (see KWSessionBridge.mm). This is the only
//  header the Swift side sees; no C++ types may appear here.
//

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

NS_ASSUME_NONNULL_BEGIN

/// Complete simulation setup handed to the solver. Field blobs are tightly-packed arrays
/// with x fastest; heterogeneous fields override the matching scalar when non-nil.
@interface KWSessionConfig : NSObject

@property (nonatomic) uint32_t nx;
@property (nonatomic) uint32_t ny;
@property (nonatomic) uint32_t nz;
@property (nonatomic) float    dt;
@property (nonatomic) float    dx;
@property (nonatomic) uint32_t nt;

@property (nonatomic) float    c0;
@property (nonatomic) float    rho0;
/// 0 = lossless, 1 = power law, 2 = Stokes.
@property (nonatomic) uint32_t absorbing;
@property (nonatomic) float    alphaCoeff;
@property (nonatomic) float    alphaPower;
/// 0 disables nonlinearity.
@property (nonatomic) float    bOnA;

/// Heterogeneous medium fields (float32, nx*ny*nz each). rho0Field requires the staggered
/// variants as well.
@property (nonatomic, strong, nullable) NSData *c0Field;
@property (nonatomic, strong, nullable) NSData *rho0Field;
@property (nonatomic, strong, nullable) NSData *rho0SgxField;
@property (nonatomic, strong, nullable) NSData *rho0SgyField;
@property (nonatomic, strong, nullable) NSData *rho0SgzField;
@property (nonatomic, strong, nullable) NSData *alphaField;

/// Initial pressure (float32, nx*ny*nz), or nil.
@property (nonatomic, strong, nullable) NSData *p0Field;

/// Time-varying pressure source: 1-based uint64 linear indices + a float32 signal. With
/// pressureSourceMany the signal holds one series per source point (point-major per step).
@property (nonatomic, strong, nullable) NSData *pressureSourceIndices;
@property (nonatomic, strong, nullable) NSData *pressureSourceSignal;
/// 0 dirichlet, 1 additive-no-correction, 2 additive.
@property (nonatomic) uint32_t pressureSourceMode;
/// One signal per source point (enables per-point aperture tapering).
@property (nonatomic) BOOL pressureSourceMany;

@end

/// One live simulation. Create at most one at a time; deallocate before creating the next.
/// All methods must be called from a single (background) thread.
@interface KWSessionBridge : NSObject

- (nullable instancetype)initWithConfig:(KWSessionConfig *)config
                         accumulatePMax:(BOOL)accumulatePMax
                                  error:(NSError **)error;

/// Advance up to n steps synchronously; returns the number actually executed.
- (NSUInteger)stepBy:(NSUInteger)n;

@property (readonly) BOOL       isFinished;
@property (readonly) NSUInteger currentStep;
@property (readonly) float      dt;
@property (readonly) simd_uint3 gridDims;

/// The Metal device the solver runs on (share with the renderer).
@property (readonly) id<MTLDevice> device;
/// Live pressure field: shared-storage buffer of nx*ny*nz floats, x fastest.
@property (readonly) id<MTLBuffer> pressureBuffer;
/// Running signed per-voxel pressure maximum, or nil when not accumulating.
@property (readonly, nullable) id<MTLBuffer> pMaxBuffer;
/// Host view of the pressure field; valid whenever stepBy is not executing.
@property (readonly) const float *pressureHostPointer NS_RETURNS_INNER_POINTER;

- (void)resetPMax;

@end

NS_ASSUME_NONNULL_END
