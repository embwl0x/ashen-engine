// Bones bend a sculpture and its corners are laid out before OpenGL draws it. Translated from coreBend, coreLean, coreHang,
// coreFlow, coreJoined, coreOneSkin and coreFacing in mac/metal/Core.metal, which do the same on the GPU. The Mac also colours
// the cloth where an arm goes over into the trunk, and rounds the crease of a figure whose arms are not whole. Here these keep
// the colour of their own pictures and meet in a crease.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dispatch/dispatch.h>
#include <mutex>
#include <simd/simd.h>
#include <vector>

typedef simd_float3 V;

struct Bind {
    uint16_t weight[4];
    uint16_t bone[4];
    float middle[3], loose;
    uint16_t fall, own;                                                 // half precision, and a number for each lock
};
struct Q { float x, y, z, w; };
struct Bone {
    float now[3][4];
    Q turn;
    float late[3][3][4];
    float swell[4], air[4], round[2][4], shape[4];
};
static_assert(sizeof(Bind) == 36 && sizeof(Bone) == 288, "BIND and the bones of bones.py");

namespace {
inline float clamp1(float x) { return std::min(1.f, std::max(0.f, x)); }
inline float mixf(float a, float b, float t) { return a+(b-a)*t; }
inline V mixv(V a, V b, float t) { return a+(b-a)*t; }
inline V unit(V v) { return v/simd_length(v); }
inline V at(const float *p) { return {p[0], p[1], p[2]}; }
inline void put(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
inline float half(uint16_t h) {
    const int e = h>>10&31, m = h&1023;
    return std::ldexp(float(e ? m+1024 : m), std::max(e, 1)-25)*(h>>15 ? -1.f : 1.f);
}
inline Q unit(Q q) { const float l = std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w); return {q.x/l, q.y/l, q.z/l, q.w/l}; }
inline void add(Q &q, Q t, float w) {
    if (q.x*t.x+q.y*t.y+q.z*t.z+q.w*t.w < 0.f) w = -w;
    q = {q.x+w*t.x, q.y+w*t.y, q.z+w*t.z, q.w+w*t.w};
}
inline V turned(Q q, V v) { const V a = {q.x, q.y, q.z}, t = simd_cross(a, v)*2.f; return v+t*q.w+simd_cross(a, t); }
inline V placed(const float (&m)[3][4], V p) {
    return {simd_dot(at(m[0]), p)+m[0][3], simd_dot(at(m[1]), p)+m[1][3], simd_dot(at(m[2]), p)+m[2][3]};
}

struct Out { V way; float far; };

// The way out of the body around a bone, and how far out a point is. Inside is less than nothing.
inline Out around(const Bone &o, V p) {
    const V flat = {1, o.shape[0], 1}, a = at(o.round[0])*flat, v = at(o.round[1])*flat-a, q = p*flat-a;
    const float t = clamp1(simd_dot(q, v)/std::max(simd_dot(v, v), 1e-12f));
    const V d = q-v*t;
    return {unit(d*flat+V{0, 1e-7f, 0}), (simd_length(d)-mixf(o.round[0][3], o.round[1][3], t))/o.shape[0]};
}

// The same for a point in the pose the body is in.
inline Out beside(const Bone &o, V p) {
    const V d = p-V{o.now[0][3], o.now[1][3], o.now[2][3]};
    const Out here = around(o, at(o.now[0])*d.x+at(o.now[1])*d.y+at(o.now[2])*d.z);
    return {{simd_dot(at(o.now[0]), here.way), simd_dot(at(o.now[1]), here.way), simd_dot(at(o.now[2]), here.way)}, here.far};
}

// The air is never quite still. It moves in soft waves that travel with the wind.
inline V stirred(V p, float t, float own) {
    const V a = V{1.7f, 2.3f, 1.9f}*t+V{6.28f, 3.1f, 4.7f}*own;
    return V{std::sin(a.x+3.1f*p.y+2.f*p.z)+.6f*std::sin(2.1f*a.y+5.f*p.x),
             std::sin(a.y+2.7f*p.z+3.f*p.x)+.6f*std::sin(1.7f*a.z+5.f*p.y),
             .5f*std::sin(a.z+2.9f*p.x+3.f*p.y)}/1.6f;
}

// Where something that hangs is. It is a weight on a string. The string leans as far as gravity, what carries it
// and the air have it, and stays as long as it is. Long hair `flows`: the curtain has taken it along already.
void hang(const Bind &b, const std::vector<Bone> &bodies, V p, Q q, const float *air, float stir, V lag, bool faces, bool flows, V &place, V &n) {
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    // The end of a long one answers the air a little later.
    const V rest = turned(q, {0, 0, -1}), blown = {air[0], air[1], air[2]};
    const float t = air[3]-.35f*std::sqrt(fall), speed = simd_length(blown);
    const V waves = stirred(place-blown*(.6f*t), t*(1.f+.15f*speed), own);
    V wind = blown*(1.f+.4f*waves.y)+waves*(stir+.3f*speed);
    wind *= simd_length(wind)/10.f*fall/(fall+.07f);                    // near what holds it, it is stiff
    const V way = unit((flows ? rest : mixv(rest, {0, 0, -1}, b.loose))+(lag/fall+wind)*b.loose+V{0, 0, -1e-4f});
    V lean = (way-rest)*fall, out = {0, 0, 0};
    // Blown against the body it lies down on it, and hardly slides.
    float room = 1e9f;
    for (const Bone &o : bodies) {
        const Out here = beside(o, place);
        room = std::min(room, here.far-o.shape[2]);
        out += here.way*std::exp(-std::max(here.far-o.shape[2], 0.f)/.03f);
    }
    if (simd_dot(out, out) > 1e-20f) {
        out = unit(out);
        const float into = -simd_dot(lean, out)-.4f*std::max(room, 0.f);
        if (into > 0.f) lean = (lean+out*into)*(1.f-.7f*clamp1(into/simd_length(lean)));
    }
    place += lean;
    const V axis = simd_cross(rest, way);                               // it faces the way it leans
    const float cosine = simd_dot(rest, way);
    if (!faces && cosine > -.99f) n = n*cosine+simd_cross(axis, n)+axis*(simd_dot(axis, n)/(1.f+cosine));
    // What was outside the body stays outside it.
    for (const Bone &o : bodies) {
        const Out here = beside(o, place);
        if (here.far < o.shape[2]) place += here.way*std::max(std::min(around(o, p).far, o.shape[2])-here.far, 0.f);
    }
}

// After the bones may come how far places round the figure at rest shift for the eye that looks at it, a box of them
// three numbers each, and last what the box is: lean.py.
struct Lean {
    const float *box, *shift = nullptr;
    int n[3];

    // `count` is then how many real bones there are.
    Lean(const Bone *bones, int64_t &count) : box(reinterpret_cast<const float *>(bones+count-1)) {
        if (count < 2 || box[0] != 7777.f) return;
        for (int k = 0; k < 3; ++k) n[k] = int(box[1+k]);
        count -= int64_t(box[8])+1;
        shift = reinterpret_cast<const float *>(bones+count);
    }

    V operator()(V p) const {
        int i[3];
        float f[3];
        for (int k = 0; k < 3; ++k) {
            const float a = std::min(std::max((p[k]-box[4+k])*box[7], 0.f), float(n[k])-1.001f);
            i[k] = int(a);
            f[k] = a-float(i[k]);
        }
        V sum = {0, 0, 0};
        for (int c = 0; c < 8; ++c) {
            const int o[3] = {c&1, c>>1&1, c>>2};
            float w = 1;
            for (int k = 0; k < 3; ++k) w *= o[k] ? f[k] : 1.f-f[k];
            sum += at(shift+3*((size_t(i[0]+o[0])*size_t(n[1])+size_t(i[1]+o[1]))*size_t(n[2])+size_t(i[2]+o[2])))*w;
        }
        return p+sum;
    }
};

// An arm and the trunk are two closed things that lie inside each other, as the start of CoreJoin says. For each side the
// joint and its reach, the way a shoulder goes up and the way the arm goes. `bones` are the top of the trunk, the two upper
// arms and whether those are whole.
struct Join { float low[2][4], joint[2][4], lift[2][4], way[2][4]; int32_t size[4], bones[4]; };
static_assert(sizeof(Join) == 160, "what joined in around.py puts first");

inline float smooth(float a, float b, float x) { const float t = clamp1((x-a)/(b-a)); return t*t*(3.f-2.f*t); }
inline V xyz(Q q) { return {q.x, q.y, q.z}; }
inline Q quaternion(V v, float w) { return {v.x, v.y, v.z, w}; }
inline Q after(Q a, Q b) { return quaternion(xyz(b)*a.w+xyz(a)*b.w+simd_cross(xyz(a), xyz(b)), a.w*b.w-simd_dot(xyz(a), xyz(b))); }
inline float nearJoint(V q, const float *joint) { return 1.f-smooth(.2f, 1.f, simd_length(q-at(joint))/joint[3]); }

// A part of a turn.
inline Q part(Q q, float much) {
    if (q.w < 0.f) q = {-q.x, -q.y, -q.z, -q.w};
    const float s = simd_length(xyz(q)), half_ = std::atan2(s, q.w)*much;
    return s < 1e-6f ? Q{0, 0, 0, 1} : quaternion(xyz(q)*(std::sin(half_)/s), std::cos(half_));
}

// How much of the turn of the trunk, as the arm sees it, the cap of the arm takes, for it belongs to the shoulder as well.
inline Q cap(V rest, const float *joint, V way, Q d) {
    const float down = simd_dot(rest-at(joint), way)/joint[3], much = 1.f-smooth(-.1f, 1.f, down), along = simd_dot(xyz(d), way);
    const float size = std::sqrt(along*along*simd_dot(way, way)+d.w*d.w);
    const Q twist = size < 1e-4f ? Q{0, 0, 0, 1} : quaternion(way*(along/size), d.w/size), swing = after(d, quaternion(xyz(twist)*-1.f, twist.w));
    return after(part(swing, much*(1.f-smooth(.3f, 1.3f, 2.f*std::acos(std::min(std::fabs(swing.w), 1.f))))), part(twist, 1.f-smooth(-.1f, 1.7f, down)));
}

// How far a place on the trunk goes along with a shoulder that goes `up`.
inline V drawn(V q, const Join &join, int a, V up) {
    const V J = at(join.joint[a]), side = (J-at(join.joint[1-a]))*.5f;
    const float half_ = std::max(std::hypot(side.x, side.y), 1e-4f), size = join.joint[a][3], slack = .1f*size;
    const float down = (J.z-q.z)/size, out = ((q.x-J.x)*side.x+(q.y-J.y)*side.y)/(half_*half_)+1.f;
    const float close = nearJoint(q, join.joint[a]), along = smooth(-.6f, .5f, down)*clamp1((2.6f-down)/1.6f);
    return up*close+V{0, 0, (1.f-close)*smooth(.3f, 1.f, out)*along*(up.z+slack*(1.f-std::exp(-up.z/slack)))};
}

// The round top of a shoulder lies behind the joint, as the arm looks. It folds flat as the arm goes past level, or it would
// hang out below a hand that reaches for the sky. This gives how much of its height is left.
inline float dome(V way, Q d) {
    const float along = simd_dot(xyz(d), way);
    return 1.f-.72f*smooth(1.4f, 2.7f, 2.f*std::acos(std::min(std::sqrt(along*along+d.w*d.w), 1.f)));
}

// The turn of the trunk as the arm sees it.
inline Q seen(Q b, Q c) {
    Q d = quaternion(xyz(c)*b.w-xyz(b)*c.w-simd_cross(xyz(b), xyz(c)), b.x*c.x+b.y*c.y+b.z*c.z+b.w*c.w);
    if (d.w < 0.f) d = {-d.x, -d.y, -d.z, -d.w};
    return d;
}

// From the frame of a bone at rest into the pose, and back.
inline V posed(const Bone &o, V v) { return {simd_dot(at(o.now[0]), v), simd_dot(at(o.now[1]), v), simd_dot(at(o.now[2]), v)}; }
inline V unposed(const Bone &o, V v) { return at(o.now[0])*v.x+at(o.now[1])*v.y+at(o.now[2])*v.z; }
inline V home(const Bone &o, V p) { return unposed(o, p-V{o.now[0][3], o.now[1][3], o.now[2][3]}); }

// How far outside a shape a point lies. A shape is a box of such distances, `n` of them each way.
inline float outside(const float *grid, const int32_t *n, V place) {
    int i[3];
    float f[3];
    for (int k = 0; k < 3; ++k) {
        const float a = std::min(std::max(0.f, place[k]), float(n[k])-1.001f);    // nought comes first, so what is no number stays inside
        i[k] = int(a);
        f[k] = a-float(i[k]);
    }
    const int y = n[2], x = n[1]*n[2];
    const float *g = grid+i[0]*x+i[1]*y+i[2];
    const float a = mixf(g[0], g[x], f[0]), b = mixf(g[1], g[x+1], f[0]), c = mixf(g[y], g[x+y], f[0]), d = mixf(g[y+1], g[x+y+1], f[0]);
    return mixf(mixf(a, c, f[1]), mixf(b, d, f[1]), f[2]);
}

// Where a place `from_joint` from the joint was before the top of its shoulder folded and its cap turned.
inline V unfolded(V from_joint, V way, float high, float left, Q back) {
    return turned(back, from_joint-way*((1.f/left-1.f)*std::min(std::max(0.f, -simd_dot(from_joint, way)), left*high)));
}

// How far such a place is from the arm. Behind the joint the way out is as much shorter as the top is flatter.
inline float armFar(const float *arm, const int32_t *n, V from, float step, V place, V way, float high, float left, Q back) {
    const float down = -simd_dot(place, way), behind = std::max(0.f, down/std::max(simd_length(place), 1e-6f))*(1.f-smooth(left*high, high, down));
    return outside(arm, n, from+unfolded(place, way, high, left, back)*step)*mixf(1.f, left, behind*behind);
}

// The nearer of two, without a kink where they are as near.
inline float nearer(float a, float b, float soft) { const float h = std::max(soft-std::fabs(a-b), 0.f)/soft; return std::min(a, b)-.25f*soft*h*h; }

// Four places at a time. Each is worked out with the same steps in the same order as `armFar`, `outside` and `nearer` take
// for one, so the sums come out to the same bits and only sooner. std::max and std::min are written out, as they keep
// their first where the two do not compare.
typedef float Four __attribute__((vector_size(16)));
typedef int32_t Whole __attribute__((vector_size(16)));
struct Fours { Four x, y, z; };

inline Four four(float a) { return Four{a, a, a, a}; }

inline Four outside(const float *grid, const int32_t *n, Fours place) {
    Four f[3];
    Whole i[3];
    const Four *p[3] = {&place.x, &place.y, &place.z};
    for (int k = 0; k < 3; ++k) {
        const Four high = four(float(n[k])-1.001f), low = *p[k] > four(0.f) ? *p[k] : four(0.f), a = high < low ? high : low;
        i[k] = __builtin_convertvector(a, Whole);
        f[k] = a-__builtin_convertvector(i[k], Four);
    }
    const int y = n[2], x = n[1]*n[2];
    const Whole from = i[0]*x+i[1]*y+i[2];
    Four g[8];                                                  // the corners of each cell, two that lie side by side at a time
    for (int side = 0; side < 2; ++side) {
        Four row[4];
        for (int j = 0; j < 4; ++j) {
            const float *at_ = grid+from[j]+side*x;
            std::memcpy(&row[j], at_, 8);
            std::memcpy(reinterpret_cast<char *>(&row[j])+8, at_+y, 8);
        }
        for (int k = 0; k < 4; ++k) g[4*side+k] = Four{row[0][k], row[1][k], row[2][k], row[3][k]};
    }
    const Four a = g[0]+(g[4]-g[0])*f[0], b = g[1]+(g[5]-g[1])*f[0], c = g[2]+(g[6]-g[2])*f[0], d = g[3]+(g[7]-g[3])*f[0];
    const Four ac = a+(c-a)*f[1], bd = b+(d-b)*f[1];
    return ac+(bd-ac)*f[2];
}

inline Four armFar(const float *arm, const int32_t *n, V from, float step, Fours place, V way, float high, float left, Q back) {
    const Four down = -(place.x*way.x+place.y*way.y+place.z*way.z), none = four(0.f), one = four(1.f);
    const Four squared = place.x*place.x+place.y*place.y+place.z*place.z, soft = four(left*high);
    Four length = {std::sqrt(squared[0]), std::sqrt(squared[1]), std::sqrt(squared[2]), std::sqrt(squared[3])};
    length = length < four(1e-6f) ? four(1e-6f) : length;
    const Four ratio = down/length, over = (down-left*high)/(high-left*high), raw = none < over ? over : none, t = raw < one ? raw : one;
    const Four behind = (none < ratio ? ratio : none)*(1.f-t*t*(3.f-2.f*t));
    // as `unfolded`
    const Four past = none < down ? down : none, back_by = (1.f/left-1.f)*(soft < past ? soft : past);
    const Fours v = {place.x-way.x*back_by, place.y-way.y*back_by, place.z-way.z*back_by};
    const Fours u = {(back.y*v.z-back.z*v.y)*2.f, (back.z*v.x-back.x*v.z)*2.f, (back.x*v.y-back.y*v.x)*2.f};
    const Fours there = {v.x+u.x*back.w+(back.y*u.z-back.z*u.y), v.y+u.y*back.w+(back.z*u.x-back.x*u.z), v.z+u.z*back.w+(back.x*u.y-back.y*u.x)};
    return outside(arm, n, {from.x+there.x*step, from.y+there.y*step, from.z+there.z*step})*(1.f+(left-1.f)*(behind*behind));
}

inline Four nearer(Four a, Four b, float soft) {
    const Four apart = a-b, left = soft-(apart < four(0.f) ? -apart : apart), h = (left < four(0.f) ? four(0.f) : left)/soft;
    return (b < a ? b : a)-.25f*soft*h*h;
}

// Three shells of even directions.
struct Shells {
    V way[96];
    Fours fours[24];
    Shells() {
        for (int k = 0; k < 96; ++k) {
            const float z = 1.f-(2.f*float(k%32)+1.f)/32.f, turn = 2.39996f*float(k), flat = std::sqrt(1.f-z*z);
            way[k] = {flat*std::cos(turn), flat*std::sin(turn), z};
            fours[k/4].x[k%4] = way[k].x; fours[k/4].y[k%4] = way[k].y; fours[k/4].z[k%4] = way[k].z;
        }
    }
};

// Over a raised arm and the trunk lies one skin, as tight as skin is: it rounds the rim where the arm hung before the
// trunk and fills the corner under the arm. It is the middle, over the breadth of a hand's edge, of how far places are
// from the nearer of the two. What only its own round adds to that is taken off, or the arm would grow thin.
// A place that lay inside the other one stays as much below that skin, so the two never lie on each other.
// This gives how a place moves. `here` and `gt` are where it was for the arm and in the box of the trunk.
V oneSkin(const float *arm, const float *trunk, const int32_t *n, V from, V here, V along, float left, V gt,
          const Bone &A, const Bone &R, Q turn, float step, float reach, float much, bool onTrunk) {
    static const Shells shells;
    const Q back = {-turn.x, -turn.y, -turn.z, turn.w};
    if (!(much > 0.f)) return {0, 0, 0};
    const float wide = .17f*reach*std::sqrt(much), first = onTrunk ? armFar(arm, n, from, step, here, along, .45f*reach, left, back) : outside(trunk, n, gt);
    much = smooth(0.f, .35f, much)*smooth(-.3f*reach, -.16f*reach, first);
    if (!(much > 0.f)) return {0, 0, 0};
    V moved = {0, 0, 0};
    Fours arm_to[24], trunk_to[24];                    // the same from every step, so turned by the bones once
    for (int k = 0; k < 96; ++k) {
        const V o = shells.way[k]*(.7f*float(k/32+1)*wide);
        const V a = unposed(A, o), t = unposed(R, o)*step;
        arm_to[k/4].x[k%4] = a.x; arm_to[k/4].y[k%4] = a.y; arm_to[k/4].z[k%4] = a.z;
        trunk_to[k/4].x[k%4] = t.x; trunk_to[k/4].y[k%4] = t.y; trunk_to[k/4].z[k%4] = t.z;
    }
    for (int go = 0; go < 3; ++go) {
        const V oa = here+unposed(A, moved), ot = gt+unposed(R, moved)*step;
        const float fa = armFar(arm, n, from, step, oa, along, .45f*reach, left, back), ft = outside(trunk, n, ot);
        const float soft = .8f*wide;
        float both = nearer(fa, ft, soft), a_ = fa, t_ = ft, sum = 1.f;
        V slope = {0, 0, 0};
        for (int g = 0; g < 24; ++g) {
            const int shell = g/8;
            const float far = .7f*float(shell+1), w = shell == 0 ? .6f : shell == 1 ? 1.f : .5f;
            const Four xa = armFar(arm, n, from, step, {oa.x+arm_to[g].x, oa.y+arm_to[g].y, oa.z+arm_to[g].z}, along, .45f*reach, left, back);
            const Four xt = outside(trunk, n, {ot.x+trunk_to[g].x, ot.y+trunk_to[g].y, ot.z+trunk_to[g].z});
            const Four x = nearer(xa, xt, soft), weighed = w*x;
            const Fours &way = shells.fours[g];
            const Fours lean = {way.x*weighed/far, way.y*weighed/far, way.z*weighed/far};
            for (int j = 0; j < 4; ++j) {                  // summed one after another, as sums of float depend on their order
                both += weighed[j]; a_ += w*xa[j]; t_ += w*xt[j]; sum += w;
                slope += {lean.x[j], lean.y[j], lean.z[j]};
            }
        }
        const float most = .025f*reach, own = mixf(std::min(std::max(a_/sum-fa, -most), most), std::min(std::max(t_/sum-ft, -most), most), smooth(-wide, wide, fa-ft));
        const float below = .6f*std::min(std::max(0.f, -first), .3f*reach), length = simd_length(slope);
        if (length < 1e-9f) break;
        moved -= slope*(.9f*std::min(std::max(both/sum-own+below, -.12f*reach), .12f*reach))/length;
    }
    return moved*much;
}

// Python lifts an arm that goes up out of its joint. The trunk comes along, and the round top of the shoulder folds flat.
// Over an arm that is whole and the trunk then lies one skin.
void joined(const Join &join, const Bone *bones, V rest, int tag, V &place) {
    const bool whole = join.bones[3] != 0;
    const Bone &trunk = bones[join.bones[0]];
    if (tag == 1) for (int a = 0; a < 2; ++a) {
        const V up = at(join.lift[a])*bones[join.bones[a+1]].swell[2], go = whole ? drawn(rest, join, a, up) : up*nearJoint(rest, join.joint[a]);
        place += posed(trunk, go);
    }
    if (!whole) return;
    const float *grids = reinterpret_cast<const float *>(&join+1);
    const int32_t *n = join.size;
    const size_t many = size_t(n[0])*size_t(n[1])*size_t(n[2]);
    for (int a = 0; a < 2; ++a) {
        if (tag != 1 && tag != a+2) continue;
        const Bone &arm = bones[join.bones[a+1]];
        const Q d = seen(arm.turn, trunk.turn);
        const V way = at(join.way[a]), joint = at(join.joint[a]);
        const float reach = join.joint[a][3];
        if (tag == a+2) {
            const V from = rest-joint, now = turned(cap(rest, join.joint[a], way, d), from);
            place += turned(arm.turn, now-from+way*((1.f-dome(way, d))*std::min(std::max(0.f, -simd_dot(now, way)), .45f*reach)));
        }
        const float raised = arm.swell[3];
        if (!(raised > 0.f)) continue;
        const float step = join.low[a][3];
        const V low = at(join.low[a]), g0 = (rest-low)*step;
        float deep = 1e9f;
        for (int k = 0; k < 3; ++k) deep = std::min(deep, std::min(g0[k], float(n[k])-1.f-g0[k]));
        const float belongs = smooth(0.f, 5.f, deep);                        // a hand on the hip brings the forearm up to the shoulder, and it is none of its cloth
        if (!(belongs > 0.f)) continue;
        const V bent = home(arm, place);
        V qa = bent;
        const float left = dome(way, d);
        for (int t = 0; t < 4; ++t) {
            const Q q = cap(qa, join.joint[a], way, d);
            qa = joint+unfolded(bent-joint, way, .45f*reach, left, {-q.x, -q.y, -q.z, q.w});
        }
        const V up = at(join.lift[a])*arm.swell[2], high = home(trunk, place);
        V qt = high;
        for (int t = 0; t < 4; ++t) qt = high-drawn(qt, join, a, up);
        const V ga = (qa-low)*step, gt = (qt-low)*step;
        float edge = 1e9f;
        for (int k = 0; k < 3; ++k) edge = std::min(edge, std::min(std::min(ga[k], float(n[k])-1.f-ga[k]), std::min(gt[k], float(n[k])-1.f-gt[k])));
        const float inside = belongs*smooth(0.f, 5.f, edge);
        if (!(inside > 0.f)) continue;
        const float much = inside*raised*(1.f-smooth(.7f, 1.25f, simd_length(high-joint-up)/reach));
        place += oneSkin(grids+2*size_t(a)*many, grids+(2*size_t(a)+1)*many, n, (joint-low)*step, bent-joint, way, left, gt,
                         arm, trunk, cap(qa, join.joint[a], way, d), step, reach, much, tag == 1);
    }
}

// All that hangs from a head is a curtain of strings round it. A table says how each part of it, some way round the head and
// some way down, has turned and gone from where the bones alone take it. A lock looks that up by where it is at rest. Some
// locks are still where the others were a moment ago, `own` says how much, so hair opens when it swings: curtain.py.
void flow(const float *rows, V rest, float own, float much, V &place, V &n) {
    const int ways = int(rows[5]), down = int(rows[6]);
    const float a = std::atan2(rest.x-rows[0], rest.y-rows[1])*float(ways)/(2.f*float(M_PI)), d = (rows[2]-rest.z)*rows[3];
    const float i0 = std::rint(a), j0 = std::rint(d), f = a-i0, g = d-j0;
    const float u[3] = {.5f*(.5f-f)*(.5f-f), .75f-f*f, .5f*(.5f+f)*(.5f+f)}, v[3] = {.5f*(.5f-g)*(.5f-g), .75f-g*g, .5f*(.5f+g)*(.5f+g)};
    float m[3][4] = {};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        const int cell = (int(i0)+i-1+ways)%ways*down+std::clamp(int(j0)+j-1, 0, down-1);
        for (int late = 0; late < 2; ++late) {
            const int k = cell+late*ways*down;
            const float *row = rows+72*(1+k/5)+12*(k%5);                     // as wide as a bone, and its last three rows stay empty
            const float w = u[i]*v[j]*much*(late ? own : 1.f-own);
            for (int c = 0; c < 12; ++c) m[c/4][c%4] += w*row[c];
        }
    }
    const V x = at(m[0]), y = at(m[1]), z = at(m[2]);
    place += V{simd_dot(x, place)+m[0][3], simd_dot(y, place)+m[1][3], simd_dot(z, place)+m[2][3]};
    n += V{simd_dot(x, n), simd_dot(y, n), simd_dot(z, n)};
}

// The curtain of long hair lies behind the bones, and its last row says so. After it may come the shifts for an eye: lean.py.
struct Curtain { const float *rows = nullptr; int only = 0; };
Curtain curtain(const Bone *bones, int64_t count) {
    const auto floats = [&](int64_t k) { return reinterpret_cast<const float *>(bones+k); };
    const float *box = floats(count-1);
    if (count > 1 && box[0] == 7777.f) count -= int64_t(box[8])+1;
    const float *last = floats(count-1)+64;
    if (last[0] != 8888.f) return {};
    return {floats(count-int64_t(last[1])), int(last[2])};
}

void bend(const Bind &b, const Bone *bones, const std::vector<Bone> &bodies, const Lean &lean, const Curtain &hair, const Join *join, int tag, V p, bool faces, V &place, V &n) {
    // What turns in a socket leans as the place it has come to, so it stays in there. All else leans as where it was at rest.
    int seat = 0;
    if (lean.shift) {
        for (int k = 0; k < 4; ++k) if (b.weight[k]) seat = std::max(seat, int(bones[b.bone[k]].shape[3]));
        if (!seat) p = lean(p);
    }
    const V middle = at(b.middle);
    const float own = float(b.own)/65535.f, fall = half(b.fall);
    const bool hangs = b.loose > 0.f && fall > 0.f;
    // A long lock swings slowly and a short one fast. What holds it is that far above it.
    const float beat = hangs ? std::clamp(std::log2(std::max(fall*(.75f+.6f*own), 1e-4f)/.07f)/1.6f, 0.f, 2.f) : 0.f;
    const int slow = std::min(int(beat), 1);
    const V held = p+V{0, 0, fall};
    Q q = {0, 0, 0, 0};
    V to = {0, 0, 0}, lag = {0, 0, 0};
    float swell = 0, stir = 0, air[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) {
        const float w = float(b.weight[k])/65535.f;
        if (w == 0.f) continue;
        const Bone &o = bones[b.bone[k]];
        add(q, o.turn, w);
        to += placed(o.now, middle)*w;
        swell += w*o.swell[0];
        if (!hangs) continue;
        lag += mixv(placed(o.late[slow], held), placed(o.late[slow+1], held), beat-float(slow))*w;
        for (int c = 0; c < 4; ++c) air[c] += w*o.air[c];
        stir += w*o.shape[1];
    }
    q = unit(q);
    if (tag == 1 && join->bones[3]) swell *= (1.f-nearJoint(p, join->joint[0]))*(1.f-nearJoint(p, join->joint[1])); // a breath does not lift the chest out of the shoulders
    place = to+turned(q, p-middle)*(1.f+swell);
    n = turned(q, n);
    if (seat) {
        const Bone &o = bones[seat-1];
        const V d = place-V{o.now[0][3], o.now[1][3], o.now[2][3]}, rest = at(o.now[0])*d.x+at(o.now[1])*d.y+at(o.now[2])*d.z;
        place += turned(o.turn, lean(rest)-rest);
    }
    if (hangs) {
        float whole = hair.rows && !hair.only;                              // a figure in one piece says which bone holds its hair, for more may hang from it
        if (hair.rows && hair.only) for (int k = 0; k < 4; ++k) if (b.bone[k]+1 == hair.only) whole += float(b.weight[k])/65535.f;
        const bool flows = whole > .5f;
        if (flows) {
            const float much = clamp1(b.loose/.2f);
            lag = {0, 0, 0}; air[0] = air[1] = air[2] = 0;
            flow(hair.rows, p, own, much*much*(3.f-2.f*much), place, n);
        }
        hang(b, bodies, p, q, air, stir, lag, faces, flows, place, n);
    }
    if (tag) joined(*join, bones, p, tag, place);
}

// Which way the triangles around each point face, added up in their order so every run gives the same. Faces that lie
// back to back have to add up to exactly nothing, or what rounding leaves of them turns the normal. So no product is
// fused into a difference or a sum here, as gcc does on its own on aarch64 and clang within an expression. The cross
// product is written out, so that the rule holds for it too, and the function is never put into one with another rule.
#if defined(__clang__)
__attribute__((noinline))
#else
__attribute__((noinline, optimize("fp-contract=off")))
#endif
std::vector<float> facing(const float *points, int64_t n, const uint32_t *corners, int64_t triangles) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    std::vector<float> sum(size_t(3*n), 0.f);
    for (int64_t i = 0; i < triangles; ++i) {
        const uint32_t *k = corners+3*i;
        const V a = at(points+3*size_t(k[0])), u = at(points+3*size_t(k[1]))-a, v = at(points+3*size_t(k[2]))-a;
        const V face = {(u.y*v.z-u.z*v.y)*1e6f, (u.z*v.x-u.x*v.z)*1e6f, (u.x*v.y-u.y*v.x)*1e6f};
        for (int c = 0; c < 3; ++c) for (int x = 0; x < 3; ++x) sum[3*size_t(k[c])+size_t(x)] += face[x];
    }
    return sum;
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
void restretch(const Bind &b, const Bone *bones, V before, V after, float *normal) {
    const float la = simd_length(before), lb = simd_length(after);
    if (la < 1e-9f || lb < 1e-9f) return;
    Q q = {0, 0, 0, 0};
    for (int k = 0; k < 4; ++k) if (b.weight[k]) add(q, bones[b.bone[k]].turn, float(b.weight[k])/65535.f);
    const V a = turned(unit(q), before/la), to = after/lb;
    const float c = simd_dot(a, to);
    if (c > .99999f || c < -.5f) return;
    const V v = simd_cross(a, to), n = at(normal);
    put(normal, unit(n+simd_cross(v, n)+simd_cross(v, simd_cross(v, n))/(1.f+c)));
}

template <class F> void each(int64_t n, F f) {
    dispatch_apply_f(size_t(n), DISPATCH_APPLY_AUTO, &f, [](void *c, size_t i) { (*static_cast<F *>(c))(int64_t(i)); });
}
template <class F> void blocks(int64_t n, F f) {
    const int64_t K = 4096;
    each((n+K-1)/K, [&](int64_t j) { for (int64_t i = j*K; i < std::min(n, (j+1)*K); ++i) f(i); });
}
}

namespace {
struct P { double x, y, z; };
// What a search keeps in its grid: a face that fits well inside a cell, as its middle and how far its places reach
// from it, or one place of a larger face, which reaches nowhere.
struct Near { double x, y, z; float round; int32_t cell, mesh, face; };
// Also kept, for new memory of this size costs as much as filling it: what each block of faces puts in, which points
// are close, where each cell begins and how far anything in it reaches.
struct Room {
    std::vector<std::vector<Near>> some;
    std::vector<Near> sorted;
    std::vector<uint8_t> close;
    std::vector<int32_t> first, next;
    std::vector<float> round_of;
    int64_t bytes() const {
        size_t n = sorted.capacity()*sizeof(Near)+close.capacity()+(first.capacity()+next.capacity())*sizeof(int32_t)+round_of.capacity()*sizeof(float);
        for (const auto &v : some) n += v.capacity()*sizeof(Near);
        return int64_t(n);
    }
};
Room &kept = *new Room;             // there until the process ends, whoever still searches then
std::mutex door;

// Where a search lays out its points. Taking millions of them as new memory costs more than filling them, so one room is
// kept from call to call, for all threads together. Who finds it taken takes new memory, and gives it back when done. So
// does the kept one, where it has grown past `most` bytes.
struct Bench {
    std::unique_lock<std::mutex> mine{door, std::try_to_lock};
    Room own, &at = mine ? kept : own;
    int64_t most;
    explicit Bench(int64_t most) : most(most) {}
    ~Bench() { if (mine && kept.bytes() > most) kept = Room(); }
};
}

// The bytes that wait for the next search.
extern "C" int64_t ashen_kept() {
    const std::lock_guard<std::mutex> hold(door);
    return kept.bytes();
}

// How far each of some points is from the faces of some meshes, at most `reach`. Faces with a corner inside the box
// (its low corner, then its high one) count, each as the points that `share` of its three corners give, `shares` of them.
// Says whether there are any such points and leaves `away` alone when there are none, or gives -1 when one of them or
// of the eyes is not finite. The nearest one is found in the cells of a grid, the nearest cells first and only as far as
// one can still be nearer, which gives what a tree over all of them would. A small face lies in the grid once and gives
// its points only where one of them can be nearer than what was found. `most` is how many bytes may wait for the next call.
extern "C" int ashen_near(const float *eye, int64_t eyes, const double *box, const float *const *points, const int64_t *count,
                          const uint32_t *const *corners, const int64_t *triangles, int64_t meshes, const double *share, int64_t shares,
                          double reach, float *away, int64_t most) try {
    const Bench bench(most);
    std::vector<std::vector<Near>> &some = bench.at.some;
    std::vector<Near> &sorted = bench.at.sorted;
    std::vector<uint8_t> &close = bench.at.close;
    std::vector<int32_t> &first = bench.at.first, &next = bench.at.next;
    std::vector<float> &round_of = bench.at.round_of;
    const int64_t K = 4096;
    int64_t used = 0;                                   // blocks of `some` this search fills
    for (int64_t m = 0; m < meshes; ++m) used += (triangles[m]+K-1)/K;
    if (int64_t(some.size()) < used) some.resize(size_t(used));
    used = 0;
    // Cells a third of the reach wide, over the box and one reach round it. Nothing farther out can be near enough.
    double low[3], wide = reach/3;
    int64_t dims[3];
    // The points between the corners of a face lie within its own triangle only where no share is below nought.
    bool within = true;
    for (int64_t s = 0; s < shares; ++s)
        within &= share[3*s] >= 0 && share[3*s+1] >= 0 && share[3*s+2] >= 0 && std::abs(share[3*s]+share[3*s+1]+share[3*s+2]-1) < 1e-12;
    const auto place = [&](int64_t m, uint32_t t, int64_t s) {
        const float *p = points[m];
        const uint32_t *c = corners[m]+3*size_t(t);
        double q[3];
        for (int x = 0; x < 3; ++x)
            q[x] = share[3*s]*p[3*size_t(c[0])+x]+share[3*s+1]*p[3*size_t(c[1])+x]+share[3*s+2]*p[3*size_t(c[2])+x];
        return P{q[0], q[1], q[2]};
    };
    for (int64_t m = 0; m < meshes; ++m) {
        const float *p = points[m];
        const uint32_t *c = corners[m];
        close.resize(static_cast<size_t>(count[m]));
        blocks(count[m], [&](int64_t i) {
            bool in = true;
            for (int k = 0; k < 3; ++k) in &= p[3*i+k] > box[k] && p[3*i+k] < box[3+k];
            close[size_t(i)] = in;
        });
        each((triangles[m]+K-1)/K, [&](int64_t j) {
            std::vector<Near> &own = some[size_t(used+j)];
            own.clear();
            for (int64_t t = j*K; t < std::min(triangles[m], (j+1)*K); ++t) {
                if (!(close[c[3*t]] | close[c[3*t+1]] | close[c[3*t+2]])) continue;
                double middle[3], round = 0, sum = 0;
                for (int x = 0; x < 3; ++x) {
                    middle[x] = (double(p[3*size_t(c[3*t])+x])+p[3*size_t(c[3*t+1])+x]+p[3*size_t(c[3*t+2])+x])/3;
                    sum += middle[x];
                }
                for (int k = 0; k < 3; ++k) {
                    double d2 = 0;
                    for (int x = 0; x < 3; ++x) { const double d = double(p[3*size_t(c[3*t+k])+x])-middle[x]; d2 += d*d; }
                    round = std::max(round, d2);
                }
                round = std::sqrt(round);
                // A face with a corner without an end goes in whole, for the check below to find.
                if ((within && round <= wide/2) || !std::isfinite(sum))
                    own.push_back({middle[0], middle[1], middle[2], std::isfinite(sum) ? float(round+1e-9) : 0.f, -1, int32_t(m), int32_t(t)});
                else
                    for (int64_t s = 0; s < shares; ++s) {
                        const P q = place(m, uint32_t(t), s);
                        own.push_back({q.x, q.y, q.z, 0.f, -1, int32_t(m), -1});
                    }
            }
        });
        used += (triangles[m]+K-1)/K;
    }
    size_t items = 0;
    for (int64_t j = 0; j < used; ++j) items += some[size_t(j)].size();
    if (!items) return 0;
    // The search for the size of a cell would never end.
    for (int64_t j = 0; j < used; ++j)
        for (const Near &q : some[size_t(j)]) if (!std::isfinite(q.x+q.y+q.z)) return -1;
    for (int64_t i = 0; i < 3*eyes; ++i) if (!std::isfinite(eye[i])) return -1;
    for (;;) {
        double cells = 1;
        for (int k = 0; k < 3; ++k) {
            low[k] = box[k]-reach;
            const double long_ = std::max(0., box[3+k]+reach-low[k]);
            cells *= std::floor(long_/wide)+1;
        }
        if (cells <= double(1 << 21)) break;
        wide *= 2;
    }
    for (int k = 0; k < 3; ++k) dims[k] = int64_t(std::floor(std::max(0., box[3+k]+reach-low[k])/wide))+1;
    const auto cell = [&](const P &q, int64_t *at) {
        const double v[3] = {q.x, q.y, q.z};
        bool in = true;
        for (int k = 0; k < 3; ++k) {
            const double f = std::floor((v[k]-low[k])/wide);
            in &= f >= -1 && f <= double(dims[k]);
            at[k] = in ? int64_t(f) : 0;
        }
        return in;
    };
    each(used, [&](int64_t j) {
        for (Near &q : some[size_t(j)]) {
            int64_t at[3];
            q.cell = !cell({q.x, q.y, q.z}, at) || at[0] < 0 || at[1] < 0 || at[2] < 0 || at[0] >= dims[0] || at[1] >= dims[1] || at[2] >= dims[2]
                ? -1 : int32_t((at[0]*dims[1]+at[1])*dims[2]+at[2]);
        }
    });
    // How far the points of anything in a cell, and of anything at all, can lie from its place in the grid.
    first.assign(size_t(dims[0]*dims[1]*dims[2])+1, 0);
    round_of.assign(first.size()-1, 0.f);
    float widest_ = 0;
    for (int64_t j = 0; j < used; ++j)
        for (const Near &q : some[size_t(j)])
            if (q.cell >= 0) {
                ++first[size_t(q.cell)+1];
                float &r = round_of[size_t(q.cell)];
                r = std::max(r, q.round);
                widest_ = std::max(widest_, q.round);
            }
    const double widest = widest_;
    for (size_t k = 1; k < first.size(); ++k) first[k] += first[k-1];
    sorted.resize(size_t(first.back()));
    next.assign(first.begin(), first.end()-1);
    for (int64_t j = 0; j < used; ++j)
        for (const Near &q : some[size_t(j)]) if (q.cell >= 0) sorted[size_t(next[size_t(q.cell)]++)] = q;
    // The cells around one, from the nearest, with how near anything in them can be to a point of the middle one.
    struct Step { int64_t x, y, z; double least; };
    std::vector<Step> steps;
    const int64_t R = int64_t(std::ceil((reach+widest)/wide));
    for (int64_t x = -R; x <= R; ++x)
        for (int64_t y = -R; y <= R; ++y)
            for (int64_t z = -R; z <= R; ++z) {
                double least = 0;
                for (const int64_t d : {x, y, z}) { const double gap = double(std::max<int64_t>(0, std::abs(d)-1))*wide; least += gap*gap; }
                if (least < (reach+widest)*(reach+widest)) steps.push_back({x, y, z, least});
            }
    std::stable_sort(steps.begin(), steps.end(), [](const Step &a, const Step &b) { return a.least < b.least; });
    const double slack = 1e-9;      // a point on the side of a cell may land in either
    const int64_t few = 256;        // few points of an eye take long enough for every core to take some
    each((eyes+few-1)/few, [&](int64_t block) {
        for (int64_t i = block*few; i < std::min(eyes, (block+1)*few); ++i) {
            const P e = {eye[3*i], eye[3*i+1], eye[3*i+2]};
            const double v[3] = {e.x, e.y, e.z};
            double best = HUGE_VAL, near_ = reach;     // `near_`: how near a point must be to matter, not squared
            int64_t at[3];
            if (cell(e, at))
                for (const Step &step : steps) {
                    const double outer = near_+widest;
                    if (step.least*(1-1e-9) >= outer*outer) break;
                    const int64_t here[3] = {at[0]+step.x, at[1]+step.y, at[2]+step.z};
                    bool in = true;
                    double least = 0;
                    for (int k = 0; k < 3; ++k) {
                        in &= here[k] >= 0 && here[k] < dims[k];
                        const double side = low[k]+double(here[k])*wide, gap = std::max(0., std::max(side-v[k], v[k]-side-wide)-slack);
                        least += gap*gap;
                    }
                    if (!in) continue;
                    const size_t c = size_t((here[0]*dims[1]+here[1])*dims[2]+here[2]);
                    const double cell_ = near_+round_of[c];
                    if (least >= cell_*cell_) continue;
                    for (int32_t j = first[c]; j < first[c+1]; ++j) {
                        const Near &q = sorted[size_t(j)];
                        const double dx = e.x-q.x, dy = e.y-q.y, dz = e.z-q.z, d2 = dx*dx+dy*dy+dz*dz;
                        if (q.face < 0) {
                            if (d2 < best) { best = d2; near_ = std::min(std::sqrt(best), reach); }
                            continue;
                        }
                        const double any = near_+q.round;
                        if (d2 >= any*any) continue;
                        const double was = best;
                        for (int64_t s = 0; s < shares; ++s) {
                            const P p = place(q.mesh, uint32_t(q.face), s);
                            const double x = e.x-p.x, y = e.y-p.y, z = e.z-p.z;
                            best = std::min(best, x*x+y*y+z*z);
                        }
                        if (best < was) near_ = std::min(std::sqrt(best), reach);
                    }
                }
            away[i] = float(std::min(std::sqrt(best), reach));
        }
    });
    return 1;
} catch (const std::exception &) { ashen_dispatch::failed() = true; return 0; }

// `rest` holds the points before a look or a bend of a joint moved some of them. Triangles are compared with how they lay
// there, so what moved turns its sides too. `join` and `tags`, which say what each point belongs to, are there where the
// arms are things of their own. Without corners, as for hair, only the bones turn the normals.
extern "C" void ashen_bend(const float *rest, const float *points, const float *normals, const Bind *bind, int64_t n, const Bone *bones, int64_t count,
                           const uint32_t *corners, int64_t triangles, const Join *join, const uint8_t *tags, float *bent, float *directions) try {
    const Lean lean(bones, count);
    std::vector<Bone> bodies;
    for (int64_t k = 0; k < count; ++k) if (bones[k].shape[0] > 0.f) bodies.push_back(bones[k]);
    const Curtain hair = curtain(bones, count);
    blocks(n, [&](int64_t i) {
        V place, way = at(normals+3*i);
        bend(bind[i], bones, bodies, lean, hair, join, join ? tags[i]&3 : 0, at(points+3*i), corners != nullptr, place, way);
        put(bent+3*i, place);
        put(directions+3*i, way);
    });
    if (!corners) return;
    std::vector<float> sums[2];
    each(2, [&](int64_t k) { sums[k] = facing(k ? bent : rest, n, corners, triangles); });
    blocks(n, [&](int64_t i) { restretch(bind[i], bones, at(&sums[0][size_t(3*i)]), at(&sums[1][size_t(3*i)]), directions+3*i); });
} catch (const std::exception &) { ashen_dispatch::failed() = true; }

// Which faces meet in each of `points` points: those of point i lie in `met` from start[i] to start[i+1], in their
// order, once for each corner that names it. Every corner has to name one of the points. The card gathers the sums
// of facing() from this, each point its own, so they come out the same every time.
extern "C" void ashen_meet(const uint32_t *corners, int64_t triangles, int64_t points, uint32_t *start /* points+1 */, uint32_t *met /* 3*triangles */) try {
    std::fill(start, start+points+1, 0u);
    for (int64_t i = 0; i < 3*triangles; ++i) ++start[corners[i]+1];
    for (int64_t i = 0; i < points; ++i) start[i+1] += start[i];
    std::vector<uint32_t> next(start, start+points);
    for (int64_t i = 0; i < 3*triangles; ++i) met[next[corners[i]]++] = uint32_t(i/3);
} catch (const std::exception &) { ashen_dispatch::failed() = true; }

inline uint64_t mixed(uint64_t h, uint64_t w) {
    h = (h^w)*0x9E3779B97F4A7C15ull;
    return h^(h>>29);
}

// A print of some bytes, the same on any number of threads. It tells whether they are still what they were.
extern "C" uint64_t ashen_print(const uint8_t *data, int64_t bytes) try {
    const int64_t K = 1 << 18;
    std::vector<uint64_t> some(size_t((bytes+K-1)/K));
    each(int64_t(some.size()), [&](int64_t j) {
        uint64_t h = mixed(0x243F6A8885A308D3ull, uint64_t(j));
        int64_t i = j*K;
        const int64_t end = std::min(bytes, i+K);
        for (uint64_t w; i+8 <= end; i += 8) { std::memcpy(&w, data+i, 8); h = mixed(h, w); }
        for (; i < end; ++i) h = mixed(h, data[i]);
        some[size_t(j)] = h;
    });
    uint64_t h = uint64_t(bytes);
    for (const uint64_t one : some) h = mixed(h, one);
    return h;
} catch (const std::exception &) { ashen_dispatch::failed() = true; return 0; }

// A print of which points have no side, for these get a row for each corner below.
extern "C" uint64_t ashen_sideless(const float *normals, int64_t points) try {
    const int64_t K = 1 << 14;
    std::vector<uint64_t> some(size_t((points+K-1)/K));
    each(int64_t(some.size()), [&](int64_t j) {
        uint64_t h = 0;
        for (int64_t i = j*K; i < std::min(points, (j+1)*K); ++i)
            if (!(simd_length_squared(at(normals+3*i)) > 1e-12f)) h = mixed(h, uint64_t(i)+1);
        some[size_t(j)] = h;
    });
    uint64_t h = uint64_t(points);
    for (const uint64_t one : some) h = mixed(h, one);
    return h;
} catch (const std::exception &) { ashen_dispatch::failed() = true; return 0; }

// Give every point of a sculpture one row, however many corners share it. `from` gets the first corner of each row and
// `index` the row of each corner, counted on from `base`. A point without a side gets a row for each corner, for it takes
// its side from the triangle. Says whether anything in `index` is new.
extern "C" void ashen_share(const float *normals, int64_t points, const uint32_t *corners, int64_t n, int kind, uint32_t base,
                            uint32_t *from, uint32_t *index, int64_t *rows, int *fresh) try {
    const uint32_t none = ~0u;
    std::vector<uint32_t> row(size_t(points), none);
    uint32_t used = 0, other = 0;
    for (int64_t i = 0; i < n; ++i) {
        uint32_t &mine = row[corners[i]];
        if (mine == none || (kind != 11 && !(simd_length_squared(at(normals+3*size_t(corners[i]))) > 1e-12f))) {
            from[used] = uint32_t(i);
            mine = used++;
        }
        other |= index[i]^(base+mine);
        index[i] = base+mine;
    }
    *rows = used;
    *fresh = other != 0;
} catch (const std::exception &) { ashen_dispatch::failed() = true; }

// Lay a sculpture out as flatten.py does, one row for each corner: point, normal, colour and finish, then what its
// material and its copy give all of it, and last the point at rest where the row has room for it. `place` and `turn`
// hold the rows that take points and normals into the scene. With `from` there is a row only for each corner in it. `still` gets what the look of skin and hair needs on top,
// as said in deform.py, and `share` then says how open each point is.
extern "C" void ashen_spread(const float *points, const float *normals, const float *surface, const float *rest, const uint32_t *corners, const uint32_t *from, int64_t n,
                             const float (*place)[4], const float (*turn)[4], const float *row, int64_t wide, float *out, float *still, int kind,
                             const float *share) {
    blocks(n, [&](int64_t i) {
        const int64_t corner = from ? from[i] : i;
        const size_t k = 3*size_t(corners[corner]);
        const V p = at(points+k);
        V way = at(normals+k);
        if (kind != 11 && !(simd_length_squared(way) > 1e-12f)) {       // fewer points can leave one without a side
            const uint32_t *t = corners+corner/3*3;
            const V a = at(points+3*size_t(t[0]));
            way = simd_cross(at(points+3*size_t(t[1]))-a, at(points+3*size_t(t[2]))-a)*1e6f;
            if (!(simd_length_squared(way) > 1e-12f)) way = {0, 0, 1};
        }
        const V facing = {simd_dot(at(turn[0]), way), simd_dot(at(turn[1]), way), simd_dot(at(turn[2]), way)};
        float *o = out+i*wide;
        put(o, {simd_dot(at(place[0]), p)+place[0][3], simd_dot(at(place[1]), p)+place[1][3], simd_dot(at(place[2]), p)+place[2][3]});
        put(o+3, facing);
        std::copy(surface+2*k, surface+2*k+6, o+6);
        std::copy(row+12, row+wide, o+12);
        if (wide%4 == 3) put(o+wide-3, at(rest+k));
        if (!still) return;
        float *s = still+4*i;
        s[0] = s[1] = s[2] = s[3] = 0.f;
        // How open the point is. Hair has a free slot in its finish. The others have one beside their place at rest.
        if (share) (kind == 11 ? o[9] : s[3]) = share[corners[corner]];
        if (kind == 9) put(s, at(rest+k));
        if (kind != 11) return;
        // The normals of hair run along it and finish.y is half its width, as in strandPoint in Core.metal.
        const float half_ = surface[2*k+4];
        const V side = unit(simd_cross(way, std::fabs(way.z) < .95f ? V{0, 0, 1} : V{0, 1, 0})), middle = p-side*half_;
        put(s, {simd_dot(at(place[0]), middle)+place[0][3], simd_dot(at(place[1]), middle)+place[1][3], simd_dot(at(place[2]), middle)+place[2][3]});
        s[3] = half_*simd_length({simd_dot(at(place[0]), side), simd_dot(at(place[1]), side), simd_dot(at(place[2]), side)});
    });
}
