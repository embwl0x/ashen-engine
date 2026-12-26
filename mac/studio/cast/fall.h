// Dispatch the whole cloth between barriers. A workgroup cannot settle a long fold by itself.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
kernel void fall(device float4 *state, device const float4 *lengths, device const float4 *fit,
                 device const float4 *plane, device const float4 *load, device float4 *film,
                 constant int4 &tick, uint i [[thread_position_in_grid]]) {
#else
#include <cmath>
#include <algorithm>
using namespace std;
typedef float float4 __attribute__((vector_size(16)));
#define device
static void fall(float4 *state, const float4 *lengths, const float4 *fit, const float4 *plane,
                 const float4 *load, float4 *film, const int *tick, int i) {
#endif
    int w=load[0][0], h=load[0][1], n=w*h, closed=load[0][2];
    int pass=tick[0], k=tick[1]*n+i, prev=tick[2]*n+i;
    device float4 *src=state+n*(pass%3), *dst=state+n*((pass+1)%3);
    float4 home=fit[k];
    float pin=home[3]; home[3]=0;
    if (!pass) {
        // Carry the displacement, not the world position, round the stride.
        if (prev>=0) home+=(film[prev]-fit[prev])*load[0][3]*(1-pin);
        home[3]=0;
        dst[i]=home;
        return;
    }
    float4 p=src[i], delta=load[1]; delta[3]=0;
    int x=i%w,y=i/w;
    int l=x ? i-1 : closed ? i+w-2 : -1, r=x<w-1 ? i+1 : closed ? i-w+2 : -1;
    int a=y ? i-w : -1, b=y<h-1 ? i+w : -1;
    int to[]={l,r,a,b,l<0||a<0?-1:l-w,r<0||a<0?-1:r-w,l<0||b<0?-1:l+w,r<0||b<0?-1:r+w};
    for (int j=0;j<8;++j) if (to[j]>=0) {
        float4 d=src[to[j]]-p;
        float len=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+1.e-14f);
        float rest=lengths[2*i+j/4][j%4];
        delta+=d*((1-rest/len)*(j<4 ? load[2][0] : load[2][1]));
    }
    // The two slopes of a thread should agree. A free edge has only one.
    if (l>=0 && r>=0) delta+=(src[l]+src[r]-p*2.f)*load[2][2];
    if (a>=0 && b>=0) delta+=(src[a]+src[b]-p*2.f)*load[2][2];
    if (pass>1) delta+=(p-state[n*((pass+2)%3)+i])*.71f;
    float4 q=p+delta+(home-p)*pin;
    float4 normal=plane[k];
    float depth=normal[3]-q[0]*normal[0]-q[1]*normal[1]-q[2]*normal[2];
    normal[3]=0;
    if (depth>0) {
        float4 slide=q-p+normal*depth;
        float len=sqrt(slide[0]*slide[0]+slide[1]*slide[1]+slide[2]*slide[2]+1.e-14f);
        q+=normal*depth-slide*min(.83f,load[2][3]*depth/len);
    }
    q[2]=max(q[2],load[1][3]);
    if (pin>=1) q=home;
    dst[i]=q;
    if (pass==tick[3]) film[k]=q;
}
#ifndef __METAL_VERSION__
#undef device
#endif
