// Cloth and hair for Studio figures. Particles joined by lengths that refuse to
// stretch, stepped many times a frame, pushed by the air and stopped by bodies.
#include <simd/simd.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "Contact.h"

using V = simd_float3;

static inline V load(const float *p) { return {p[0], p[1], p[2]}; }
static inline void store(float *p, V v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

struct ClothStep {
    size_t particles, links, faces, bodies;
    float *position, *velocity;             // xyz per particle, updated in place
    const float *freedom;                   // inverse mass, 0 follows the pins
    const float *pinFrom, *pinTo;           // xyz per particle at either end of the step
    const uint32_t *link;                   // two particles per link
    const float *rest, *give;               // length in metres and compliance
    const uint32_t *face;                   // three particles per triangle, for the air
    const float *bodyFrom, *bodyTo;         // tapered capsules: a, radius, b, radius
    float wind[3];
    float gust, time, seconds, weight, lift, damping, grip, floor;
    int steps;
    ClothTouch *touch;                      // null for a sheet that passes through itself and only knows capsules
};

// Eddies that drift with the air. Two scales are enough to break up a sheet.
static inline V eddy(V p, V wind, float t) {
    const V q = p - wind*t*.55f;
    const V a = {std::sin(q.y*3.1f + t*2.3f) + .5f*std::sin(q.z*7.9f - t*5.1f),
                 std::sin(q.z*3.7f - t*1.9f) + .5f*std::sin(q.x*8.3f + t*4.3f),
                 std::sin(q.x*2.9f + t*2.7f) + .5f*std::sin(q.y*9.1f - t*5.7f)};
    return a;
}

extern "C" void ashen_cloth(const ClothStep *input) {
    const ClothStep &c = *input;
    const float h = c.seconds/c.steps, stiff = 1.f/(h*h);
    const V wind = {c.wind[0], c.wind[1], c.wind[2]};
    const float speed = simd_length(wind);
    std::vector<V> p(c.particles), v(c.particles), old(c.particles), push(c.particles);
    for (size_t i = 0; i < c.particles; ++i) { p[i] = load(c.position+3*i); v[i] = load(c.velocity+3*i); }
    std::unique_ptr<contact::Touching> touching;
    int due = 0;
    if (c.touch) touching = std::make_unique<contact::Touching>(*c.touch, c.particles, c.freedom, c.faces, c.face);
    for (int step = 0; step < c.steps; ++step) {
        const float k = float(step+1)/c.steps, t = c.time + k*c.seconds;
        std::fill(push.begin(), push.end(), V{0, 0, 0});
        if (step % 4 == 0 || c.steps < 8) {
            for (size_t f = 0; f < c.faces; ++f) {
                const uint32_t *id = c.face + 3*f;
                const V cross = simd_cross(p[id[1]]-p[id[0]], p[id[2]]-p[id[0]]);
                const float twice = simd_length(cross);
                if (twice < 1e-9f) continue;
                const V n = cross/twice, centre = (p[id[0]]+p[id[1]]+p[id[2]])/3.f;
                const V air = wind + eddy(centre, wind, t)*(speed*c.gust) - (v[id[0]]+v[id[1]]+v[id[2]])/3.f;
                // Pressure across the sheet, and a little drag along it.
                const float across = simd_dot(air, n);
                const V force = (n*(across*std::fabs(across)*.62f) + air*(simd_length(air)*.02f))*(twice*.5f*c.lift);
                for (int j = 0; j < 3; ++j) push[id[j]] += force/3.f;
            }
        }
        if (touching) {
            if (!due || touching->astray()) { touching->search(p, v, h*c.touch->every, c.seconds); due = c.touch->every; }
            --due;
            touching->move(k);
        }
        const float kick = (c.steps < 8 ? 1.f : 4.f)*h, keep = std::exp(-c.damping*h);
        for (size_t i = 0; i < c.particles; ++i) {
            old[i] = p[i];
            if (c.freedom[i] <= 0) {
                p[i] = load(c.pinFrom+3*i)*(1-k) + load(c.pinTo+3*i)*k;
                continue;
            }
            v[i] = v[i]*keep + push[i]*(kick*c.freedom[i]/c.weight) + V{0, 0, -9.81f*h};
            // Nothing in a coat should outrun the gust that moved it.
            const float fast = simd_length(v[i]);
            if (fast > 30.f) v[i] *= 30.f/fast;
            p[i] += v[i]*h;
        }
        for (size_t j = 0; j < c.links; ++j) {
            const uint32_t a = c.link[2*j], b = c.link[2*j+1];
            const float wa = c.freedom[a], wb = c.freedom[b];
            const V d = p[b]-p[a];
            const float length = simd_length(d), sum = wa + wb + c.give[j]*stiff;
            if (length < 1e-9f || wa + wb <= 0) continue;
            const V move = d*((length-c.rest[j])/(length*sum));
            p[a] += move*wa;
            p[b] -= move*wb;
        }
        for (size_t j = 0; j < c.bodies; ++j) {
            const float *s = c.bodyFrom+8*j, *e = c.bodyTo+8*j;
            const V a = load(s)*(1-k)+load(e)*k, b = load(s+4)*(1-k)+load(e+4)*k, axis = b-a;
            const V was = load(e)-load(s), ends = load(e+4)-load(s+4);
            const float ra = s[3]*(1-k)+e[3]*k, rb = s[7]*(1-k)+e[7]*k, length = std::max(1e-9f, simd_length_squared(axis));
            const V low = simd_min(a-ra, b-rb), high = simd_max(a+ra, b+rb);
            for (size_t i = 0; i < c.particles; ++i) {
                if (c.freedom[i] <= 0 || simd_any(p[i] < low) || simd_any(p[i] > high)) continue;
                const float u = simd_clamp(simd_dot(p[i]-a, axis)/length, 0.f, 1.f);
                const V out = p[i]-(a+axis*u);
                const float r = ra+(rb-ra)*u, d = simd_length(out);
                if (d >= r || d < 1e-7f) continue;
                const V n = out/d;
                p[i] += n*(r-d);
                // Wool holds on to what it lies against.
                const V body = (was*(1-u)+ends*u)/float(c.steps), slip = (p[i]-old[i])-body;
                p[i] -= (slip-n*simd_dot(slip, n))*c.grip;
            }
        }
        if (touching) touching->solve(p, old, h);
        for (size_t i = 0; i < c.particles; ++i) {
            if (c.freedom[i] > 0 && p[i].z < c.floor) {
                p[i].z = c.floor;
                p[i].x += (old[i].x-p[i].x)*.5f;
                p[i].y += (old[i].y-p[i].y)*.5f;
            }
        }
        if (touching) { touching->stay(p); touching->part(p, old); }
        for (size_t i = 0; i < c.particles; ++i) v[i] = (p[i]-old[i])/h;
    }
    if (touching) c.touch->left = touching->left;
    for (size_t i = 0; i < c.particles; ++i) { store(c.position+3*i, p[i]); store(c.velocity+3*i, v[i]); }
}
