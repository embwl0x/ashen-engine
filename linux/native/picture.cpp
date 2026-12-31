// Linux port of the portable half of mac/metal/Picture.mm: painting in what a picture hid, and pulling soft edges tight.
// The algorithms and their arithmetic are copied unchanged. Only the Grand Central Dispatch blocks became lambdas run
// through linux/native/dispatch. The Mac's optical flow with Vision (ashen_picture_moved) is worked out here instead, at
// the end of this file. Its first look (ashen_picture_notice) has no counterpart, so mac/studio/place.py reads a picture without it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <dispatch/dispatch.h>

namespace {
struct Dice {                                                            // small, fast and the same every time
    uint32_t s;
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    int below(int n) { return int((uint64_t(next())*uint64_t(n)) >> 32); }
};

// The same bands as on the Mac, so that each band rolls the same dice and the fill comes out the same.
template <class F> void bands(int n, const F &work) {
    const int k = std::max(1, std::min(n/8, 48));
    struct Job { const F *work; int n, k; } job{&work, n, k};
    dispatch_apply_f(size_t(k), DISPATCH_APPLY_AUTO, &job, [](void *c, size_t i) {
        const Job &j = *static_cast<const Job *>(c); (*j.work)(int(j.n*i/j.k), int(j.n*(i+1)/j.k));
    });
}

// ---- painting what was hidden -------------------------------------------------------------------
// Every small patch round a gap looks for the known patch it resembles most. The gap takes the average of what
// those say. From coarse to fine, so that large shapes settle before their texture does.
constexpr int R = 3, SIDE = 2*R+1;

struct Level {
    int w, h;
    std::vector<float> rgb;                                              // four floats a dot
    std::vector<uint8_t> hole, known;
};

Level half(const Level &a) {
    Level b{(a.w+1)/2, (a.h+1)/2, {}, {}, {}};
    b.rgb.assign(size_t(b.w)*b.h*4, 0); b.hole.assign(size_t(b.w)*b.h, 0); b.known.assign(size_t(b.w)*b.h, 1);
    for (int y=0; y<b.h; ++y) for (int x=0; x<b.w; ++x) {
        float sum[3] = {}, all[3] = {}; int n = 0, m = 0; const size_t o = size_t(y)*b.w+x;
        for (int j=0; j<2; ++j) for (int i=0; i<2; ++i) {
            const int u = std::min(a.w-1, 2*x+i), v = std::min(a.h-1, 2*y+j); const size_t q = size_t(v)*a.w+u;
            for (int c=0; c<3; ++c) all[c] += a.rgb[q*4+c];
            ++m;
            if (a.hole[q]) b.hole[o] = 1; else { for (int c=0; c<3; ++c) sum[c] += a.rgb[q*4+c]; ++n; }
            if (!a.known[q]) b.known[o] = 0;
        }
        for (int c=0; c<3; ++c) b.rgb[o*4+c] = n ? sum[c]/n : all[c]/m;
    }
    return b;
}

struct Search {
    Level &l;
    std::vector<int32_t> to;                                             // the known patch each patch likes best
    std::vector<float> cost;
    std::vector<uint8_t> wants, good;
    std::vector<int32_t> pool;
    float level;                                                         // what it costs to look far away, above all higher or lower: a room changes less from side to side

    explicit Search(Level &l_) : l(l_), level(.0001f*9216.f/float(l_.h*l_.h)*float(SIDE*SIDE)) {
        const size_t n = size_t(l.w)*l.h;
        to.assign(n, -1); cost.assign(n, 1e30f);
        std::vector<int> a((size_t(l.w)+1)*(l.h+1), 0), b(a);
        for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
            const size_t o = size_t(y)*l.w+x, q = size_t(y+1)*(l.w+1)+x+1, up = q-(l.w+1);
            a[q] = a[q-1]+a[up]-a[up-1]+l.hole[o]; b[q] = b[q-1]+b[up]-b[up-1]+(l.known[o] ? 0 : 1);
        }
        auto within = [&](const std::vector<int> &s, int x, int y) {
            const int x0 = std::max(0, x-R), y0 = std::max(0, y-R), x1 = std::min(l.w, x+R+1), y1 = std::min(l.h, y+R+1); const size_t k = l.w+1;
            return s[y1*k+x1]-s[y0*k+x1]-s[y1*k+x0]+s[y0*k+x0];
        };
        wants.assign(n, 0); good.assign(n, 0);
        for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
            const size_t o = size_t(y)*l.w+x;
            wants[o] = within(a, x, y) > 0;
            if (x >= R && y >= R && x < l.w-R && y < l.h-R && !within(b, x, y)) { good[o] = 1; pool.push_back(int32_t(o)); }
        }
    }

    float apart(int x, int y, int32_t p, float best) const {
        const int px = p%l.w, py = p/l.w; const float dy = float(py-y), dx = float(px-x); float d = level*(dy*dy+.4f*dx*dx); int n = 0;
        const int x0 = std::max(-R, -x), x1 = std::min(R, l.w-1-x), y0 = std::max(-R, -y), y1 = std::min(R, l.h-1-y);
        const float whole = float(SIDE*SIDE)/float((x1-x0+1)*(y1-y0+1));
        for (int j=y0; j<=y1; ++j) {
            const float *a = &l.rgb[(size_t(y+j)*l.w+x+x0)*4], *b = &l.rgb[(size_t(py+j)*l.w+px+x0)*4]; float s = 0;
            for (int i=0; i<(x1-x0+1)*4; ++i) { const float e = a[i]-b[i]; s += e*e; }
            d += s*whole; if (d >= best) return 1e30f; ++n;
        }
        return d;
    }

    void look(int round) {
        Search *me = this; const bool back = round & 1;
        bands(l.h, [&](int y0, int y1) {
            Search &s = *me; Level &l = s.l; Dice dice{uint32_t(2654435761u*(y0+1)+977u*(round+1)) | 1u}; const int step = back ? -1 : 1;
            for (int yy=0; yy<y1-y0; ++yy) for (int xx=0; xx<l.w; ++xx) {
                const int y = back ? y1-1-yy : y0+yy, x = back ? l.w-1-xx : xx; const size_t o = size_t(y)*l.w+x;
                if (!s.wants[o]) continue;
                int32_t at = s.to[o]; if (at < 0) at = s.pool[dice.below(int(s.pool.size()))];
                float d = s.apart(x, y, at, 1e30f);
                auto ask = [&](int32_t p) { if (p == at || !s.good[p]) return; const float e = s.apart(x, y, p, d); if (e < d) { d = e; at = p; } };
                if (x-step >= 0 && x-step < l.w) { const int32_t q = s.to[o-step]; if (q >= 0) { const int u = q%l.w+step; if (u >= 0 && u < l.w) ask(q+step); } }
                if (y-step >= y0 && y-step < y1) { const int32_t q = s.to[o-step*l.w]; if (q >= 0) { const int v = q/l.w+step; if (v >= 0 && v < l.h) ask(q+step*l.w); } }
                for (int r=std::max(l.w, l.h); r>=1; r/=2) {
                    const int u = at%l.w+dice.below(2*r+1)-r, v = at/l.w+dice.below(2*r+1)-r;
                    if (u >= 0 && v >= 0 && u < l.w && v < l.h) ask(int32_t(size_t(v)*l.w+u));
                }
                s.to[o] = at; s.cost[o] = d;
            }
        });
    }

    void settle(bool last) {
        std::vector<float> some; for (size_t o=0; o<cost.size(); o+=7) if (wants[o]) some.push_back(cost[o]);
        float usual = 1e-3f; if (!some.empty()) { auto m = some.begin()+some.size()*3/4; std::nth_element(some.begin(), m, some.end()); usual = std::max(1e-4f, *m); }
        std::vector<float> out = l.rgb; float *to_ = out.data(); Search *me = this;
        bands(l.h, [&](int y0, int y1) {
            Search &s = *me; Level &l = s.l;
            for (int y=y0; y<y1; ++y) for (int x=0; x<l.w; ++x) {
                const size_t o = size_t(y)*l.w+x; if (!l.hole[o]) continue;
                float sum[3] = {}, all = 0;
                for (int j=-R; j<=R; ++j) for (int i=-R; i<=R; ++i) {
                    const int u = x+i, v = y+j; if (u < 0 || v < 0 || u >= l.w || v >= l.h) continue;
                    const size_t q = size_t(v)*l.w+u; const int32_t p = s.to[q]; if (p < 0) continue;
                    const int px = p%l.w-i, py = p/l.w-j; float w = std::exp(-s.cost[q]/(2.f*usual))+1e-6f;
                    if (last) w *= std::exp(-float(i*i+j*j)/1.4f);
                    const float *c = &l.rgb[(size_t(py)*l.w+px)*4]; for (int k=0; k<3; ++k) sum[k] += w*c[k];
                    all += w;
                }
                if (all > 0) for (int k=0; k<3; ++k) to_[o*4+k] = sum[k]/all;
            }
        });
        l.rgb.swap(out);
    }
};

void spread(Level &l) {                                                  // a smooth first guess, from the rim inwards
    std::vector<uint8_t> todo = l.hole; const int w = l.w, h = l.h;
    for (bool more = true; more;) {
        more = false; std::vector<uint8_t> next = todo;
        for (int y=0; y<h; ++y) for (int x=0; x<w; ++x) {
            const size_t o = size_t(y)*w+x; if (!todo[o]) continue;
            float sum[3] = {}; int n = 0;
            for (int j=-1; j<=1; ++j) for (int i=-1; i<=1; ++i) {
                const int u = x+i, v = y+j; if (u < 0 || v < 0 || u >= w || v >= h) continue;
                const size_t q = size_t(v)*w+u; if (todo[q]) continue;
                for (int c=0; c<3; ++c) sum[c] += l.rgb[q*4+c]; ++n;
            }
            if (n) { for (int c=0; c<3; ++c) l.rgb[o*4+c] = sum[c]/n; next[o] = 0; more = true; }
        }
        todo.swap(next);
    }
}
}

// `rgb` holds four floats a dot, 0 to 1. Dots of `hole` are painted. Dots of `known` may be copied from.
extern "C" int ashen_picture_fill(float *rgb, const uint8_t *hole, const uint8_t *known, int w, int h) try {
    std::vector<Level> levels; levels.push_back({w, h, std::vector<float>(rgb, rgb+size_t(w)*h*4), std::vector<uint8_t>(hole, hole+size_t(w)*h), std::vector<uint8_t>(known, known+size_t(w)*h)});
    for (size_t i=0; i<size_t(w)*h; ++i) levels[0].rgb[i*4+3] = 0;
    while (std::min(levels.back().w, levels.back().h) > 48) {
        Level next = half(levels.back()); Search s(next); if (s.pool.size() < 60) break;
        levels.push_back(std::move(next));
    }
    spread(levels.back()); std::vector<int32_t> old; int ow = 0, oh = 0;
    for (int k=int(levels.size())-1; k>=0; --k) {
        Level &l = levels[k]; Search s(l);
        if (s.pool.empty()) { if (k == int(levels.size())-1 && !k) { std::memcpy(rgb, l.rgb.data(), l.rgb.size()*4); return 0; } }
        if (!s.pool.empty()) {
            if (!old.empty()) for (int y=0; y<l.h; ++y) for (int x=0; x<l.w; ++x) {
                const size_t o = size_t(y)*l.w+x; if (!s.wants[o]) continue;
                const int32_t p = old[size_t(std::min(oh-1, y/2))*ow+std::min(ow-1, x/2)]; if (p < 0) continue;
                const int u = p%ow*2+(x&1), v = p/ow*2+(y&1); if (u < l.w && v < l.h) { const size_t q = size_t(v)*l.w+u; if (s.good[q]) s.to[o] = int32_t(q); }
            }
            if (!old.empty()) s.settle(false);                           // the finer picture, from what the coarser one chose
            const int rounds = std::min(12, 3+2*k);
            for (int r=0; r<rounds; ++r) { s.look(2*r); s.look(2*r+1); s.settle(k == 0 && r == rounds-1); }
            old = s.to; ow = l.w; oh = l.h;
        }
        if (k) {                                                         // hand the colours down
            Level &f = levels[k-1];
            for (int y=0; y<f.h; ++y) for (int x=0; x<f.w; ++x) { const size_t o = size_t(y)*f.w+x; if (f.hole[o]) std::memcpy(&f.rgb[o*4], &l.rgb[(size_t(std::min(l.h-1, y/2))*l.w+std::min(l.w-1, x/2))*4], 12); }
        }
    }
    std::memcpy(rgb, levels[0].rgb.data(), levels[0].rgb.size()*4);
    return 0;
} catch (const std::exception &) { ashen_dispatch::failed() = true; return 0; }

// ---- edges ----------------------------------------------------------------------------------------
namespace {
void blurred(const std::vector<float> &a, std::vector<float> &b, int w, int h, float width) {
    const int n = std::max(1, int(std::ceil(3*width))); std::vector<float> k(2*n+1); float sum = 0;
    for (int i=-n; i<=n; ++i) sum += k[i+n] = std::exp(-.5f*i*i/(width*width));
    for (float &v : k) v /= sum;
    std::vector<float> m(a.size()); const float *A = a.data(), *K = k.data(); float *M = m.data(), *B; b.resize(a.size()); B = b.data();
    bands(h, [&](int y0, int y1) { for (int y=y0; y<y1; ++y) for (int x=0; x<w; ++x) { float s = 0; for (int i=-n; i<=n; ++i) s += K[i+n]*A[size_t(y)*w+std::min(w-1, std::max(0, x+i))]; M[size_t(y)*w+x] = s; } });
    bands(h, [&](int y0, int y1) {
        for (int y=y0; y<y1; ++y) { float *o = B+size_t(y)*w; std::fill(o, o+w, 0.f); for (int i=-n; i<=n; ++i) { const float *r = M+size_t(std::min(h-1, std::max(0, y+i)))*w; const float c = K[i+n]; for (int x=0; x<w; ++x) o[x] += c*r[x]; } }
    });
}
}

// Pull soft edges tight, the way a drawing has them. `light` is brightness, one float a dot, and is changed in place.
extern "C" void ashen_picture_sharpen(float *light, int w, int h, int rounds, float width, float strength) try {
    std::vector<float> g(light, light+size_t(w)*h), s;
    for (int r=0; r<rounds; ++r) {
        blurred(g, s, w, h, width); std::vector<float> out = g; const float *G = g.data(), *S = s.data(); float *O = out.data();
        bands(h, [&](int y0, int y1) {
            for (int y=std::max(1, y0); y<std::min(h-1, y1); ++y) for (int x=1; x<w-1; ++x) {
                const size_t o = size_t(y)*w+x; const float gx = .5f*(S[o+1]-S[o-1]), gy = .5f*(S[o+w]-S[o-w]), xx = S[o+1]-2*S[o]+S[o-1], yy = S[o+w]-2*S[o]+S[o-w], xy = .25f*(S[o+w+1]-S[o+w-1]-S[o-w+1]+S[o-w-1]);
                const float a = std::tanh((yy*gy*gy+2*xy*gx*gy+xx*gx*gx)*strength), hi = std::max({G[o], G[o-1], G[o+1], G[o-w], G[o+w]}), lo = std::min({G[o], G[o-1], G[o+1], G[o-w], G[o+w]});
                O[o] = G[o]+.22f*(a > 0 ? (lo-G[o])*a : (hi-G[o])*-a);
            }
        });
        g.swap(out);
    }
    std::memcpy(light, g.data(), g.size()*4);
} catch (const std::exception &) { ashen_dispatch::failed() = true; }

// ---- where everything went ----------------------------------------------------------------------
// Optical flow, which on the Mac comes from Vision. From coarse to fine, and at every size in two steps, each written from
// the equations of its papers:
// Small patches look for themselves in the other picture, which carries far (Kroeger et al., "Fast Optical Flow using Dense
// Inverse Search", ECCV 2016). Then the whole field is made to fit the pictures and be smooth at once (Zach, Pock and Bischof,
// "A Duality Based Approach for Realtime TV-L1 Optical Flow", DAGM 2007), where gentle slopes of the field cost little, so
// that it may bend (Werlberger et al., "Anisotropic Huber-L1 Optical Flow", BMVC 2009). The steps are those of Chambolle and
// Pock (2011), with a median after each warp (Wedel et al., "An Improved Algorithm for TV-L1 Optical Flow", 2009).
// Every loop writes only its own rows, from what the last loop left, so any number of threads gives the same bits.
namespace {
using Field = std::vector<float>;                                        // one number a dot

struct Grey {
    int w, h;
    Field v;
    float at(float x, float y) const {                                   // between the dots, and the rim goes on outside
        x = std::min(float(w-1), std::max(0.f, x)); y = std::min(float(h-1), std::max(0.f, y));
        const int i = std::min(std::max(0, w-2), int(x)), j = std::min(std::max(0, h-2), int(y)), e = w > 1; const float a = x-i, b = y-j;
        const float *p = &v[size_t(j)*w+i], *q = h > 1 ? p+w : p;
        return (1-b)*((1-a)*p[0]+a*p[e])+b*((1-a)*q[0]+a*q[e]);
    }
};

Grey halved(const Grey &a) {                                             // dot x of the half is dot 2x of the whole
    static constexpr float K[5] = {1/16.f, 4/16.f, 6/16.f, 4/16.f, 1/16.f};
    Grey m{(a.w+1)/2, a.h, {}}, b{(a.w+1)/2, (a.h+1)/2, {}}; m.v.resize(size_t(m.w)*m.h); b.v.resize(size_t(b.w)*b.h);
    bands(m.h, [&](int y0, int y1) { for (int y=y0; y<y1; ++y) for (int x=0; x<m.w; ++x) { float s = 0; for (int i=-2; i<=2; ++i) s += K[i+2]*a.v[size_t(y)*a.w+std::min(a.w-1, std::max(0, 2*x+i))]; m.v[size_t(y)*m.w+x] = s; } });
    bands(b.h, [&](int y0, int y1) { for (int y=y0; y<y1; ++y) for (int x=0; x<b.w; ++x) { float s = 0; for (int i=-2; i<=2; ++i) s += K[i+2]*m.v[size_t(std::min(m.h-1, std::max(0, 2*y+i)))*m.w+x]; b.v[size_t(y)*b.w+x] = s; } });
    return b;
}

void slopes(const Grey &a, Field &gx, Field &gy) {
    gx.resize(a.v.size()); gy.resize(a.v.size());
    bands(a.h, [&](int y0, int y1) {
        for (int y=y0; y<y1; ++y) {
            const float *p = &a.v[size_t(y)*a.w], *up = y ? p-a.w : p, *down = y < a.h-1 ? p+a.w : p; float *X = &gx[size_t(y)*a.w], *Y = &gy[size_t(y)*a.w];
            for (int x=0; x<a.w; ++x) Y[x] = .5f*(down[x]-up[x]);
            for (int x=1; x<a.w-1; ++x) X[x] = .5f*(p[x+1]-p[x-1]);
            X[0] = a.w > 1 ? .5f*(p[1]-p[0]) : 0; X[a.w-1] = a.w > 1 ? .5f*(p[a.w-1]-p[a.w-2]) : 0;
        }
    });
}

void middle(Field &u, int w, int h) {                                    // the median of three by three
    if (w < 3 || h < 3) return;
    Field out(u.size());
    bands(h, [&](int y0, int y1) {
        for (int y=y0; y<y1; ++y) {
            const float *b = &u[size_t(y)*w], *a = y ? b-w : b, *c = y < h-1 ? b+w : b; float *o = &out[size_t(y)*w];
            auto one = [&](int l, int x, int r) {
                float p[9] = {a[l], a[x], a[r], b[l], b[x], b[r], c[l], c[x], c[r]};
                auto sort = [&](int i, int j) { const float s = std::min(p[i], p[j]), t = std::max(p[i], p[j]); p[i] = s; p[j] = t; };
                sort(0, 1); sort(3, 4); sort(6, 7); sort(1, 2); sort(4, 5); sort(7, 8); sort(0, 1); sort(3, 4); sort(6, 7);        // each row, then the largest of the small, the middle of the middle and the smallest of the large
                const float low = std::max({p[0], p[3], p[6]}), high = std::min({p[2], p[5], p[8]}), mid = std::max(std::min(p[1], p[4]), std::min(std::max(p[1], p[4]), p[7]));
                return std::max(std::min(low, mid), std::min(std::max(low, mid), high));
            };
            o[0] = one(0, 0, 1); o[w-1] = one(w-2, w-1, w-1);
            for (int x=1; x<w-1; ++x) o[x] = one(x-1, x, x+1);
        }
    });
    u.swap(out);
}

// Small patches, and where each lies in the other picture.
struct Patches {
    static constexpr int P = 8, STEP = 4;
    const Grey &a, &b; const Field &gx, &gy; int nx, ny;
    Field u, v, cost;

    Patches(const Grey &a_, const Grey &b_, const Field &gx_, const Field &gy_) : a(a_), b(b_), gx(gx_), gy(gy_), nx((a.w-P+STEP-1)/STEP+1), ny((a.h-P+STEP-1)/STEP+1), u(size_t(nx)*ny), v(u), cost(u) {}
    int left(int i) const { return std::min(i*STEP, a.w-P); }
    int top(int j) const { return std::min(j*STEP, a.h-P); }

    struct One {                                                         // a patch without its mean, for light may differ
        float t[P*P], x[P*P], y[P*P], xx = 0, xy = 0, yy = 0;
    };
    One one(int px, int py) const {
        One o; float mt = 0, mx = 0, my = 0;
        for (int j=0; j<P; ++j) for (int i=0; i<P; ++i) { const size_t q = size_t(py+j)*a.w+px+i; const int k = j*P+i; mt += o.t[k] = a.v[q]; mx += o.x[k] = gx[q]; my += o.y[k] = gy[q]; }
        mt /= P*P; mx /= P*P; my /= P*P;
        for (int k=0; k<P*P; ++k) { o.t[k] -= mt; o.x[k] -= mx; o.y[k] -= my; o.xx += o.x[k]*o.x[k]; o.xy += o.x[k]*o.y[k]; o.yy += o.y[k]*o.y[k]; }
        return o;
    }
    // How badly the patch fits where it would come to lie, and by how much it differs there.
    float misfit(const One &o, int px, int py, float du, float dv, float *e) const {
        const float fx = std::floor(du), fy = std::floor(dv), s = du-fx, t = dv-fy; const int x0 = px+int(fx), y0 = py+int(fy); float m = 0, sum = 0;
        const float c0 = (1-s)*(1-t), c1 = s*(1-t), c2 = (1-s)*t, c3 = s*t;
        if (x0 >= 0 && y0 >= 0 && x0+P < b.w && y0+P < b.h) {
            for (int j=0; j<P; ++j) { const float *p = &b.v[size_t(y0+j)*b.w+x0], *q = p+b.w; for (int i=0; i<P; ++i) m += e[j*P+i] = c0*p[i]+c1*p[i+1]+c2*q[i]+c3*q[i+1]; }
        } else for (int j=0; j<P; ++j) for (int i=0; i<P; ++i) m += e[j*P+i] = b.at(float(x0+i)+s, float(y0+j)+t);
        m /= P*P; for (int k=0; k<P*P; ++k) { e[k] -= m+o.t[k]; sum += e[k]*e[k]; }
        return sum;
    }
    // From a first guess downhill: the slopes are those of the patch itself, so they are worked out only once.
    float slide(const One &o, int px, int py, float &du, float &dv, float at) const {
        float e[P*P], best = misfit(o, px, py, du, dv, e); const float u0 = du, v0 = dv, xx = o.xx+at, yy = o.yy+at, det = xx*yy-o.xy*o.xy;
        for (int n=0; n<10; ++n) {
            float bx = 0, by = 0; for (int k=0; k<P*P; ++k) { bx += o.x[k]*e[k]; by += o.y[k]*e[k]; }
            const float su = (yy*bx-o.xy*by)/det, sv = (xx*by-o.xy*bx)/det, nu = du-su, nv = dv-sv;
            if (!(std::fabs(nu-u0) < P*.75f && std::fabs(nv-v0) < P*.75f)) break;
            const float d = misfit(o, px, py, nu, nv, e); if (d >= best) break;
            du = nu; dv = nv; best = d; if (su*su+sv*sv < 1e-4f) break;
        }
        return best;
    }

    // `far` is how far to look everywhere at first, in whole dots.
    void look(const Field &U, const Field &V, int far, int rounds) {
        const float soft = .02f, leash = far ? .05f/float(far*far) : .002f;                // a flat patch stays with what it was told
        bands(ny, [&](int j0, int j1) {
            for (int j=j0; j<j1; ++j) for (int i=0; i<nx; ++i) {
                const int px = left(i), py = top(j); const size_t o = size_t(py+P/2)*a.w+px+P/2, q = size_t(j)*nx+i; const One it = one(px, py); float e[P*P];
                const float u0 = U[o], v0 = V[o]; float bu = u0, bv = v0, best = misfit(it, px, py, bu, bv, e);
                for (int y=-far; y<=far; ++y) for (int x=-far; x<=far; ++x) {
                    if (px+x < -P/2 || py+y < -P/2 || px+x > b.w-P/2 || py+y > b.h-P/2) continue;
                    const float du = float(x), dv = float(y), d = misfit(it, px, py, du, dv, e)+leash*((du-u0)*(du-u0)+(dv-v0)*(dv-v0)); if (d < best) { best = d; bu = du; bv = dv; }
                }
                cost[q] = slide(it, px, py, bu, bv, soft); u[q] = bu; v[q] = bv;
            }
        });
        for (int r=0; r<rounds; ++r) {                                   // what the neighbours found may fit better
            const Field pu = u, pv = v; const int s = r & 1 ? 1 : 2;
            bands(ny, [&](int j0, int j1) {
                for (int j=j0; j<j1; ++j) for (int i=0; i<nx; ++i) {
                    const int px = left(i), py = top(j); const size_t q = size_t(j)*nx+i; const One it = one(px, py); float e[P*P], bu = u[q], bv = v[q], best = cost[q]; bool better = false;
                    for (int m=0; m<4; ++m) {
                        const int k = i+(m == 0 ? -s : m == 1 ? s : 0), l = j+(m == 2 ? -s : m == 3 ? s : 0); if (k < 0 || l < 0 || k >= nx || l >= ny) continue;
                        const float du = pu[size_t(l)*nx+k], dv = pv[size_t(l)*nx+k], d = misfit(it, px, py, du, dv, e); if (d < .9f*best-1e-3f) { best = d; bu = du; bv = dv; better = true; }
                    }
                    if (better) { cost[q] = slide(it, px, py, bu, bv, soft); u[q] = bu; v[q] = bv; }
                }
            });
        }
    }

    void spread(Field &U, Field &V) const {                              // every dot takes from the patches over it, most from those that fit there
        Field nu(U.size()), nv(U.size());
        bands(a.h, [&](int y0, int y1) {
            Field all(static_cast<size_t>(a.w));
            for (int y=y0; y<y1; ++y) {
                float *A = &nu[size_t(y)*a.w], *B = &nv[size_t(y)*a.w]; std::fill(all.begin(), all.end(), 0.f);
                for (int j=std::max(0, (y-P)/STEP); j<ny; ++j) {
                    const int py = top(j); if (py > y) break; if (py+P <= y) continue;
                    for (int i=0; i<nx; ++i) {
                        const int px = left(i); const size_t q = size_t(j)*nx+i; const float du = u[q], dv = v[q], fit = 1.f/(cost[q]+.02f);
                        for (int x=0; x<P; ++x) { const float d = b.at(px+x+du, y+dv)-a.v[size_t(y)*a.w+px+x], k = fit/(d*d+.002f); A[px+x] += k*du; B[px+x] += k*dv; all[px+x] += k; }
                    }
                }
                for (int x=0; x<a.w; ++x) { A[x] /= all[x]; B[x] /= all[x]; }
            }
        });
        U.swap(nu); V.swap(nv);
    }
};

// One row a step on: as smooth as its neighbours pull it, then towards where the pictures agree, by `most` at the most.
void step(int w, float S, float most, const float *du, const float *dv, const float *x, const float *y, const float *r, const float *g, float *__restrict u, float *__restrict v, float *__restrict ub, float *__restrict vb) {
    for (int i=0; i<w; ++i) {
        const float nu = u[i]+S*du[i], nv = v[i]+S*dv[i], t = (r[i]+x[i]*nu+y[i]*nv)*g[i], c = t > most ? most : t, d = c < -most ? -most : c, fu = nu-d*x[i], fv = nv-d*y[i];
        ub[i] = 2*fu-u[i]; vb[i] = 2*fv-v[i]; u[i] = fu; v[i] = fv;
    }
}

// Make the field fit the pictures and be smooth, both at once.
void settled(const Grey &a, const Grey &b, const Field &gx, const Field &gy, const Field &hx, const Field &hy, Field &u, Field &v, int warps, int rounds, float weight) {
    const int w = a.w, h = a.h; const size_t n = a.v.size(); constexpr float S = .35f, BEND = 1.f/(1+S*.05f);        // the length of a step, and how gently the field bends
    Field ix(n), iy(n), r(n), g(n), p[4]; for (Field &f : p) f.assign(n, 0);
    for (int k=0; k<warps; ++k) {
        bands(h, [&](int y0, int y1) {
            for (int y=y0; y<y1; ++y) for (int x=0; x<w; ++x) {
                const size_t o = size_t(y)*w+x; float X = x+u[o], Y = y+v[o]; const bool in = X >= 0 && Y >= 0 && X <= w-1 && Y <= h-1;
                if (!in) { ix[o] = iy[o] = r[o] = 0; g[o] = 1; continue; }       // it left the picture, so only its neighbours know
                const int i = std::min(std::max(0, w-2), int(X)), j = std::min(std::max(0, h-2), int(Y)); const size_t q = size_t(j)*w+i, e = w > 1, d = h > 1 ? w : 0; X -= i; Y -= j;
                const float c0 = (1-X)*(1-Y), c1 = X*(1-Y), c2 = (1-X)*Y, c3 = X*Y; auto of = [&](const float *f) { return c0*f[q]+c1*f[q+e]+c2*f[q+d]+c3*f[q+d+e]; };
                ix[o] = .5f*(gx[o]+of(hx.data())); iy[o] = .5f*(gy[o]+of(hy.data()));
                r[o] = of(b.v.data())-a.v[o]-ix[o]*u[o]-iy[o]*v[o]; g[o] = 1.f/(ix[o]*ix[o]+iy[o]*iy[o]+1e-6f);
            }
        });
        Field ub = u, vb = v;                                            // a step ahead of the field
        for (int m=0; m<rounds; ++m) {
            bands(h, [&](int y0, int y1) {
                for (int y=y0; y<y1; ++y) {
                    const size_t o = size_t(y)*w; const float *U = &ub[o], *V = &vb[o], *Ud = y < h-1 ? U+w : U, *Vd = y < h-1 ? V+w : V; float *__restrict a0 = &p[0][o], *__restrict a1 = &p[1][o], *__restrict b0 = &p[2][o], *__restrict b1 = &p[3][o];
                    auto one = [=](int x, int e) {
                        const float q0 = BEND*(a0[x]+S*(U[x+e]-U[x])), q1 = BEND*(a1[x]+S*(Ud[x]-U[x])), s0 = BEND*(b0[x]+S*(V[x+e]-V[x])), s1 = BEND*(b1[x]+S*(Vd[x]-V[x]));
                        const float c = 1.f/std::sqrt(std::max(1.f, q0*q0+q1*q1+s0*s0+s1*s1)); a0[x] = q0*c; a1[x] = q1*c; b0[x] = s0*c; b1[x] = s1*c;
                    };
                    for (int x=0; x<w-1; ++x) one(x, 1);
                    one(w-1, 0);
                }
            });
            bands(h, [&](int y0, int y1) {
                Field du(static_cast<size_t>(w)), dv(du);
                for (int y=y0; y<y1; ++y) {
                    const size_t o = size_t(y)*w, up = y ? w : 0; const float first = y ? 1.f : 0.f;
                    auto pull = [&](const Field &across, const Field &down, float *d) {
                        const float *c = &across[o], *e = &down[o], *f = e-up; for (int x=1; x<w; ++x) d[x] = c[x]-c[x-1]+e[x]-first*f[x];
                        d[0] = c[0]+e[0]-first*f[0];
                    };
                    pull(p[0], p[1], du.data()); pull(p[2], p[3], dv.data()); step(w, S, S*weight, du.data(), dv.data(), &ix[o], &iy[o], &r[o], &g[o], &u[o], &v[o], &ub[o], &vb[o]);
                }
            });
        }
        middle(u, w, h); middle(v, w, h);
    }
}

Field doubled(const Field &u, int w, int h, int W, int H) {
    Field out(size_t(W)*H); const float *A = u.data();
    bands(H, [&](int y0, int y1) {
        for (int y=y0; y<y1; ++y) for (int x=0; x<W; ++x) {
            const int i = x/2, j = y/2, i1 = std::min(w-1, i+(x&1)), j1 = std::min(h-1, j+(y&1));
            out[size_t(y)*W+x] = .5f*(A[size_t(j)*w+i]+A[size_t(j)*w+i1]+A[size_t(j1)*w+i]+A[size_t(j1)*w+i1]);        // twice the mean
        }
    });
    return out;
}
}

// Where every dot of one picture went in another of the same size: two numbers a dot, across and down. Light should be about
// the same in both. What has no drawing on it goes along with what lies round it.
extern "C" int ashen_picture_moved(const uint8_t *from, const uint8_t *to, int w, int h, float *out) try {
    if (!from || !to || !out || w < 1 || h < 1) return 0;
    auto grey = [&](const uint8_t *p) { Grey g{w, h, Field(size_t(w)*h)}; for (size_t i=0; i<g.v.size(); ++i) g.v[i] = (.299f*p[i*4]+.587f*p[i*4+1]+.114f*p[i*4+2])/255.f; return g; };
    std::vector<Grey> A, B; A.push_back(grey(from)); B.push_back(grey(to));
    while (std::min(A.back().w, A.back().h) >= 32) { A.push_back(halved(A.back())); B.push_back(halved(B.back())); }
    Field u, v;
    for (int k=int(A.size())-1; k>=0; --k) {
        const Grey &a = A[k], &b = B[k];
        if (u.empty()) { u.assign(a.v.size(), 0); v = u; }
        else { const Grey &c = A[k+1]; u = doubled(u, c.w, c.h, a.w, a.h); v = doubled(v, c.w, c.h, a.w, a.h); }
        Field gx, gy, hx, hy; slopes(a, gx, gy); slopes(b, hx, hy);
        const int side = std::max(a.w, a.h);                             // small enough, and every patch looks everywhere within an eighth of the picture
        if (std::min(a.w, a.h) >= 2*Patches::P) { Patches s(a, b, gx, gy); s.look(u, v, side <= 72 ? side/8 : 0, 4); s.spread(u, v); }
        settled(a, b, gx, gy, hx, hy, u, v, k ? 5 : 3, 40, 40);
    }
    for (size_t i=0; i<u.size(); ++i) { out[2*i] = u[i]; out[2*i+1] = v[i]; }
    return 1;
} catch (const std::exception &) { ashen_dispatch::failed() = true; return 0; }
