#include "fall.h"
#ifdef __APPLE__
#import <Metal/Metal.h>
static bool bake(const char *source, int pieces, float4 **p, int *bytes) {
    static id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    static id<MTLCommandQueue> queue=[gpu newCommandQueue];
    static id<MTLComputePipelineState> pipe;
    if (!queue) return false;
    if (!pipe) {
        NSError *error=nil;
        auto lib=[gpu newLibraryWithSource:@(source) options:nil error:&error];
        if (lib) pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fall"] error:&error];
        if (!pipe) { fprintf(stderr,"Cloth on CPU. %s\n",error.localizedDescription.UTF8String); return false; }
    }
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    id<MTLBuffer> out=nil;
    for (int i=0;i<8;++i) {
        auto buf=[gpu newBufferWithLength:max(16,bytes[i]) options:MTLResourceStorageModeShared];
        if (!buf) return false;
        if (i==5) out=buf;
        else if (i && bytes[i]) memcpy(buf.contents,p[i],bytes[i]);
        [enc setBuffer:buf offset:0 atIndex:i];
    }
    [enc dispatchThreadgroups:MTLSizeMake(pieces,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) return false;
    memcpy(p[5],out.contents,bytes[5]);
    return true;
}
#endif

extern "C" int drape(const char *source, int pieces, float4 **p, int *bytes) {
#ifdef __APPLE__
    @autoreleasepool { if (bake(source,pieces,p,bytes)) return 1; }
#endif
    for (int i=0;i<pieces;++i) fall(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],i);
    return 0;
}
