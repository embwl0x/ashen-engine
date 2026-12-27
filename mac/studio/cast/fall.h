// One small step of cloth, in Metal and in C++. Threads keep their length, bending costs what the cloth says, weight
// pulls, skin pushes and holds. A step is short, so one pass over the threads in each is enough.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define CALL kernel void
#define AT uint i [[thread_position_in_grid]]
#else
#include <cmath>
#include <algorithm>
using namespace std;
typedef float float4 __attribute__((vector_size(16)));
typedef int int4 __attribute__((vector_size(16)));
#define device
#define constant const
#define CALL static void
#define AT int i
#endif
#define SHEET device float4 *state, device const int4 *beside, device const float4 *yarn, device const int4 *seam, \
    device int *at, device const float4 *skin, device const int *ring, device const float4 *home, device float4 *film, \
    constant float4 *load, constant int4 *tick, AT
// load: gravity and wind drag, bend smooth press drag, gap friction floor give, points of the cloth and of the skin, room between folds and the
// square of how close on the table two points still count as one place, and what a change of pace of the place all is measured from does
// tick: offsets of the last, this and next state and the first thread, the two keys and the steps between them,
// what an earlier round came to at those keys and how much of that to follow, in thousandths

inline float dot3(float4 a,float4 b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }

CALL fall(SHEET) {
    int n=load[3][0], P=tick[0][0], C=tick[0][1], N=tick[0][2];
    float4 p=state[C+i], vel=p-state[P+i], mean=vel*0.f, push=mean;
    int sides=0;
    // The first row has the four beside a point, the second those behind them, also across a seam.
    for (int j=0;j<4;j+=2) {
        int l=beside[2*i][j], r=beside[2*i][j+1], ll=beside[2*i+1][j], rr=beside[2*i+1][j+1];
        if (l>=0) { mean+=state[C+l]-state[P+l]; ++sides; }
        if (r>=0) { mean+=state[C+r]-state[P+r]; ++sides; }
        if (l>=0 && r>=0) push+=(state[C+l]+state[C+r]-p*2.f)*2.f;
        if (ll>=0) push-=state[C+ll]+p-state[C+l]*2.f;
        if (rr>=0) push-=state[C+rr]+p-state[C+r]*2.f;
    }
    vel+=(mean/float(max(1,sides))-vel)*load[1][1];
    if (tick[1][2]==1) vel+=load[4];
    float4 fall=load[0], q;
    float drag=load[1][3], limit=load[1][2], bend=load[1][0];
    fall[3]=0;
    // Where cloth lies in several layers it bends less. The fourth number of a point says how much.
    vel=vel*(1-drag)+fall+push*min(.1f,bend*(1+p[3]));
    vel[3]=0;
    float speed=sqrt(dot3(vel,vel)+1.e-20f);
    q=p+vel*min(1.f,limit/speed);
    // Cloth meets itself. Each point keeps an eye on the nearest one that is not beside it on the table. It looks around
    // that one, asks its neighbours for theirs and tries two at random, so a meeting found once spreads along the fold.
    int pace=tick[0][3], own=(1+pace%2)*n, new_=(2-pace%2)*n, mate=at[own+i], best=-1;
    float4 table=home[i], away=vel*0.f;
    float near=1.6e-3f;
    for (int j=0;j<11;++j) {
        int k;
        if (j<1) k=mate;
        else if (j<5) k=mate<0 ? -1 : beside[2*mate][j-1];
        else if (j<9) {
            int b=beside[2*i][j-5];
            k=b<0 ? -1 : at[own+b];
            if (k>=0) k=beside[2*k][(j-5)^1];
        }
        else k=int(((unsigned int)(i)*2654435761u+(unsigned int)(pace*2+j)*1597334677u)>>7)%n;
        if (k<0) continue;
        float4 d=p-state[C+k];
        float r=dot3(d,d);
        if (r>=near) continue;
        float4 t=table-home[k];
        if (dot3(t,t)<load[3][3]) continue;
        near=r; best=k; away=d;
    }
    at[new_+i]=best;
    if (best>=0 && near<load[3][2]*load[3][2]) {
        near=sqrt(near+1.e-14f);
        q+=away*(.3f*(load[3][2]-near)/near);
    }
    q[3]=p[3];
    state[N+i]=q;
}

CALL pull(SHEET) {
    float4 t=yarn[tick[0][3]+i];
    int a=tick[0][2]+int(t[0]), b=tick[0][2]+int(t[1]);
    float4 d=state[b]-state[a];
    d[3]=0;
    float len=sqrt(dot3(d,d)+1.e-14f), rest=t[2], over=len-rest;
    if (over>0) over=max(0.f,over-rest*load[2][3]);
    d*=.5f*t[3]*over/len;
    state[a]+=d;
    state[b]-=d;
}

CALL touch(SHEET) {
    int n=load[3][0], m=load[3][1], N=tick[0][2];
    float u=float(tick[1][2])/float(tick[1][3]);
    device const float4 *A=skin+2*m*tick[1][0], *B=skin+2*m*tick[1][1];
    float4 q=state[N+i], old=state[tick[0][1]+i];
    // The waistband is a ring that sits on the hips. It gives a little when the seat is under strain.
    float4 stay=home[n*tick[1][0]+i], next=home[n*tick[1][1]+i];
    float hold=stay[3];
    if (hold>0) { stay+=(next-stay)*u; stay=(stay-q)*hold; stay[3]=0; q+=stay; }
    if (tick[2][0]>=0) {
        // End the round where it began, without a jump.
        stay=film[tick[2][0]+i]+(film[tick[2][1]+i]-film[tick[2][0]+i])*u;
        stay=(stay-q)*((tick[2][2]+(tick[2][3]-tick[2][2])*u)*.001f);
        stay[3]=0;
        q+=stay;
    }
    // It follows what it is worn on, the head on its own, which a raised shoulder comes close to, and what lies
    // under that, for clothes are soft and may swing open.
    for (int side=0;side<3;++side) {
        int own=side ? (2+side)*n+i : i, s=at[own], close=s;
        if (s<0) continue;
        float4 normal=q*0.f, moved=normal;
        float sum=0, depth=0, best=1.e9f;
        for (int j=-1;j<8;++j) {
            int k=j<0 ? s : ring[8*s+j];
            if (k<0) break;
            float4 d=q-A[2*k]-(B[2*k]-A[2*k])*u;
            float r=dot3(d,d), w=1/((r+4.e-5f)*(r+4.e-5f));
            if (r<best) { best=r; close=k; }
            float4 up=A[2*k+1]+(B[2*k+1]-A[2*k+1])*u;
            sum+=w;
            depth+=w*dot3(d,up);
            normal+=up*w;
            moved+=(B[2*k]-A[2*k])*w;
        }
        at[own]=close;
        if (best>1.6e-3f) continue;
        normal[3]=0;
        normal/=sqrt(dot3(normal,normal)+1.e-14f);
        // Flesh gives way a little, and nothing is thrown out at once.
        depth=min((load[2][0]-depth/sum)*.3f,1.5e-3f);
        if (depth<=0) continue;
        q+=normal*depth;
        float4 slide=q-old-moved/(sum*float(tick[1][3]));
        slide[3]=0;
        // It stops what comes in and throws nothing back: what it had to push out takes no speed along.
        old+=normal*clamp(dot3(slide,normal),0.f,depth);
        slide-=normal*dot3(slide,normal);
        float len=sqrt(dot3(slide,slide)+1.e-16f);
        q-=slide*min(1.f,load[2][1]*(tick[2][0]<0 && tick[2][1] ? .1f : 1.f)*depth/len);
    }
    q[2]=max(q[2],load[2][2]);
    state[N+i]=q;
    state[tick[0][1]+i]=old;
}

CALL sew(SHEET) {
    int N=tick[0][2], many=0;
    int4 s=seam[i];
    float4 mean=load[0]*0.f;
    for (int j=0;j<4;++j) if (s[j]>=0) { mean+=state[N+s[j]]; ++many; }
    for (int j=0;j<4;++j) if (s[j]>=0) state[N+s[j]]=mean/float(many);
}

CALL keep(SHEET) { film[int(load[3][0])*tick[0][3]+i]=state[tick[0][2]+i]; }
#ifndef __METAL_VERSION__
#undef device
#undef constant
#endif
