// One workgroup per piece. Seams share particles. The same passes run in order on a CPU.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define SYNC threadgroup_barrier(mem_flags::mem_device)
kernel void fall(device float4 *state, device const float4 *cut, device const float4 *links,
                 device const float4 *body, device const float4 *fit, device float4 *film,
                 device const float4 *sizes, device const float4 *air,
                 uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                 uint lanes [[threads_per_threadgroup]]) {
#else
#include <cmath>
#include <algorithm>
using namespace std;
typedef float float4 __attribute__((vector_size(16)));
#define SYNC
#define device
static void fall(float4 *state, const float4 *cut, const float4 *links, const float4 *body,
                 const float4 *fit, float4 *film, const float4 *sizes, const float4 *air, int g) {
    int lane=0, lanes=1;
#endif
    float4 size=sizes[0], piece=sizes[g+2];
    int count=size[0], frames=size[1], steps=size[2], repeat=size[3];
    int start=piece[0], end=piece[1], first=piece[2], last=piece[3];
    float dt=air[0][3]/steps;
    device float4 *before=state+count, *next=before+count;
    for (int i=start+lane; i<end; i+=lanes) state[i]=before[i]=fit[i];
    SYNC;
    // Compare the same instant on successive rounds. A turbulent hem may never settle.
#ifdef __METAL_VERSION__
    threadgroup atomic_uint moving;
#else
    bool moving;
#endif
    // Give a one-off performance half a second in its opening pose before the shutter opens.
    int firstFrame=repeat ? 1 : -int(.5f/max(.001f,air[0][3]));
    for (int frame=firstFrame; frame<=(repeat ? 8*frames : frames-1); ++frame) {
        int b=max(0,frame)%frames, a=frame>0 ? (frame-1)%frames : 0;
        float4 force=air[b]; force[3]=0;
        for (int sub=1; sub<=steps; ++sub) {
            float u=float(sub)/steps;
            for (int i=start+lane; i<end; i+=lanes) {
                float4 home=fit[a*count+i]*(1-u)+fit[b*count+i]*u;
                float4 p=state[i], v=(p-before[i])*.91f;
                float4 q=p+v+force*(dt*dt);
                before[i]=p;
                state[i]=q+(home-q)*cut[i][0];
            }
            SYNC;
            for (int pass=0;pass<4;++pass) {
                for (int i=start+lane;i<end;i+=lanes) {
                    float4 p=state[i], delta=p*0.f;
                    float4 tether=p*0.f;
                    int lo=cut[i][1], hi=cut[i][2];
                    for (int j=lo;j<hi;++j) {
                        float4 link=links[j], d=state[int(link[0])]-p;
                        float len=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+1.e-12f);
                        if (link[2]<0) tether=d*max(0.f,1-link[1]/len);
                        else delta+=d*((1-link[1]/len)*link[2]+link[3]);
                    }
                    p+=(delta+.78f*tether)*(1-cut[i][0]);
                    if (pass==3 && cut[i][0]<1) {
                        // Signed distance to the moving lining, measured along its normal.
                        float4 plane=fit[(frames+a)*count+i]*(1-u)+fit[(frames+b)*count+i]*u;
                        float depth=plane[3]-p[0]*plane[0]-p[1]*plane[1]-p[2]*plane[2];
                        plane[3]=0;
                        p+=plane*max(0.f,depth);
                        for (int j=first;j<last;j+=2) {
                            int stride=int(sizes[1][2]); // first two entries are reserved for the dimensions
                            float4 x=body[a*stride+j]*(1-u)+body[b*stride+j]*u;
                            float4 y=body[a*stride+j+1]*(1-u)+body[b*stride+j+1]*u;
                            float4 h=y-x, d=p-x;
                            // Support on the side the pattern was put on. A fast knee must
                            // never send two ends of the same thread to opposite sides.
                            if (cut[i][3]<0) d=fit[a*count+i]*(1-u)+fit[b*count+i]*u-x;
                            float t=(d[0]*h[0]+d[1]*h[1]+d[2]*h[2])/(h[0]*h[0]+h[1]*h[1]+h[2]*h[2]+1.e-10f);
                            d-=h*min(1.f,max(0.f,t));
                            float r=abs(cut[i][3])-d[3];
                            float len=sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]+1.e-12f);
                            if (cut[i][3]<0) {
                                float4 shift=p-(fit[a*count+i]*(1-u)+fit[b*count+i]*u);
                                float reach=len+(shift[0]*d[0]+shift[1]*d[1]+shift[2]*d[2])/len;
                                d[3]=0;
                                p+=d*(max(0.f,r-reach)/len);
                            } else if (len<r) { d[3]=0; p+=d*(r/len-1); }
                        }
                        p[2]=max(p[2],sizes[1][0]);
                    }
                    next[i]=p;
                }
                SYNC;
                device float4 *swap=next; next=state; state=swap;
            }
        }
        if (repeat && !b && frame>frames) {
#ifdef __METAL_VERSION__
            if (!lane) atomic_store_explicit(&moving,0,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#else
            moving=false;
#endif
            for (int i=start+lane;i<end;i+=lanes) {
                float4 d=state[i]-film[i];
                if (d[0]*d[0]+d[1]*d[1]+d[2]*d[2]>1.e-6f) {
#ifdef __METAL_VERSION__
                    atomic_store_explicit(&moving,1,memory_order_relaxed);
#else
                    moving=true;
#endif
                }
            }
#ifdef __METAL_VERSION__
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!atomic_load_explicit(&moving,memory_order_relaxed)) break;
#else
            if (!moving) break;
#endif
        }
        if (frame>=0) for (int i=start+lane;i<end;i+=lanes) film[b*count+i]=state[i];
    }
}
#ifndef __METAL_VERSION__
#undef device
#endif
