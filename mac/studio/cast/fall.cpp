#include "fall.h"
#ifdef __OBJC__
#import <Metal/Metal.h>
static bool bake(const char *source, int rounds, float4 **p, int *bytes) {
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
    for (int i=0;i<6;++i) {
        auto buf=[gpu newBufferWithLength:max(16,bytes[i]) options:MTLResourceStorageModeShared];
        if (!buf) return false;
        if (i==5) out=buf;
        else if (i && bytes[i]) memcpy(buf.contents,p[i],bytes[i]);
        [enc setBuffer:buf offset:0 atIndex:i];
    }
    int n=p[4][0][0]*p[4][0][1], frames=bytes[5]/(16*n), passes=p[4][3][0];
    for (int f=0;f<frames*rounds;++f) for (int j=0;j<=passes;++j) {
        int tick[]={j,f%frames,f ? (f-1)%frames : -1,passes};
        [enc setBytes:tick length:sizeof tick atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    }
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) return false;
    memcpy(p[5],out.contents,bytes[5]);
    return true;
}
#endif

extern "C" int drape(const char *source, int rounds, float4 **p, int *bytes) {
#ifdef __OBJC__
    if (source) @autoreleasepool { if (bake(source,rounds,p,bytes)) return 1; }
#endif
    int n=p[4][0][0]*p[4][0][1], frames=bytes[5]/(16*n), passes=p[4][3][0];
    for (int f=0;f<frames*rounds;++f) for (int j=0;j<=passes;++j) {
        int tick[]={j,f%frames,f ? (f-1)%frames : -1,passes};
        for (int i=0;i<n;++i) fall(p[0],p[1],p[2],p[3],p[4],p[5],tick,i);
    }
    return 0;
}

// A thread can still cross a knee if both ends clear it, especially at a distance.
// Check the faces, edges and the pose halfway to the next key before packing.
static float inner(float4 a,float4 b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

extern "C" float finish_fit(float *points,int frames,int h,int w,float4 *bones,int count,int loop,int closed) {
    int size=h*w;
    auto get=[](float *x)->float4 { return float4{x[0],x[1],x[2],0}; };
    float worst=0;
    for (int pass=0;pass<16;++pass) {
        worst=0;
        for (int f=0;f<frames;++f) for (int mid=0;mid<2;++mid) {
            if (mid && !loop && f+1==frames) continue;
            int g=(f+mid)%frames;
            for (int j=0;j<count;j+=2) {
                float4 a=(bones[f*count+j]+bones[g*count+j])*.5f;
                float4 d=(bones[f*count+j+1]+bones[g*count+j+1])*.5f-a;
                float inv=1.f/max(1.e-10f,inner(d,d));
                for (int y=0;y<h;++y) for (int x=0;x<w-closed;++x) {
                    int i=y*w+x, r=x==w-2 && closed ? y*w : i+1;
                    auto at=[&](int k) { return (get(points+3*(size*f+k))+get(points+3*(size*g+k)))*.5f; };
                    auto check=[&](int u,int v,int z,int n) {
                        float4 p=at(u);
                        if (n>=2) p+=at(v);
                        if (n==3) p+=at(z);
                        float4 ray=p/float(n)-a;
                        ray-=d*min(1.f,max(0.f,inner(ray,d)*inv));
                        float r=-ray[3], len=inner(ray,ray);
                        if (len>=r*r) return;
                        len=sqrt(len+1.e-14f);
                        worst=max(worst,r-len);
                        if (pass==15) return;
                        float4 shift=ray*((r+.002f)/len-1);
                        for (int k=0;k<n;++k) for (int l=0;l<=mid;++l) {
                            int key=l ? g : f, vertex=k==0 ? u : k==1 ? v : z;
                            for (int b=0;b<3;++b) points[3*(key*size+vertex)+b]+=shift[b];
                        }
                    };
                    check(i,i,i,1);
                    if (x<w-1) check(i,r,r,2);
                    if (y==h-1) continue;
                    check(i,i+w,i,2);
                    if (x<w-1) {
                        check(r,i+w,i,2);
                        check(i,r,i+w,3);
                        check(r,i+w,r+w,3);
                    }
                }
            }
        }
        if (!worst) break;
    }
    return worst;
}
