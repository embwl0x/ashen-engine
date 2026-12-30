#version 430
// Sculptures bent by their bones and laid out as rows for drawing, on the card. It does what ashen_bend and ashen_spread
// in linux/native/bend.cpp do, which in turn follow coreBend, coreHang and coreFacing in mac/metal/Core.metal.
//
// As it stands it is for hair, one row at a time. What has faces takes two passes, for a normal turns as the faces
// around its point do: with BEND_POINTS every point is bent, then with FACE_ROWS each row gathers those faces.
layout(local_size_x = 64) in;

// A row or point at rest comes in two parts, for shapes can give it new points while the rest of it stays: the point
// and its openness with the normal, and its place on the bones, surface and the point where it is painted.
struct Moving {
    float point[3], open;
    float normal[3], pad;
};
struct Look {
    uint bind[9];                  // BIND of bones.py: weights, bones as 16 bits each, middle, loose, fall and own
    float surface[6], still[3], spare[2];
};
layout(std430, binding = 0) readonly buffer MovingRows { Moving moving[]; };
layout(std430, binding = 7) readonly buffer LookRows { Look look[]; };
layout(std430, binding = 1) readonly buffer Bones { vec4 bones[]; };        // 18 for each bone, as bones.py tells them
#if !defined(BEND_POINTS) && !defined(MIX) && !defined(PICK)
layout(std430, binding = 2) writeonly buffer Rows { float rows_out[]; };
layout(std430, binding = 3) writeonly buffer Still { vec4 still_out[]; };
layout(std430, binding = 4) buffer Ends { int low[3], high[3]; };
#endif
#if defined(MIX)
// Shapes such as a smile, added to a part at rest: each moves some of its points and adds to their normals and colours.
struct Change { uint at; float push[3], tilt[3], tint[3]; };
layout(std430, binding = 5) buffer Mixed { Moving mixed_[]; };
layout(std430, binding = 3) buffer Toned { Look toned[]; };
layout(std430, binding = 6) readonly buffer Changes { Change change[]; };
uniform uint turn_of;      // 0 takes a copy of the part, 1 adds one shape, 2 sets the normals and colours it changed right
uniform float much;
uniform bool pushes, tilts, tints;
#elif defined(PICK)
// Some of the bent points, for this side to look at.
layout(std430, binding = 5) readonly buffer Bent { float bent[]; };
layout(std430, binding = 6) readonly buffer Wanted { uint wanted[]; };
layout(std430, binding = 2) writeonly buffer Picked { float picked[]; };
#elif defined(BEND_POINTS)
layout(std430, binding = 5) writeonly buffer Bent { float bent[]; };        // where each point goes and which way, 6 numbers
#elif defined(FACE_ROWS)
layout(std430, binding = 5) readonly buffer Bent { float bent[]; };
// The corners of the triangles, where the faces of each point begin, those faces and the corner of each row.
layout(std430, binding = 6) readonly buffer Topology { uint topology[]; };
uniform uint starts_at, met_at, firsts_at;
uniform bool shared_open;
uniform bool skin;          // its place at rest goes beside each row, for its pores stay on it
uniform bool lips;          // some points are of lips, as moving_mouth in studio/head.py tells them
#endif

uniform uint count, base;
uniform int bone_count, wide;
uniform vec4 place[3], turn[3];
uniform float material[32];

#if defined(BEND_POINTS) || defined(FACE_ROWS)
const bool faces = true;            // faces turn the normals, so what hangs does not turn them itself
#else
const bool faces = false;
#endif

vec3 unit(vec3 v) { return v/length(v); }
vec3 turned(vec4 q, vec3 v) { vec3 t = cross(q.xyz, v)*2.0; return v+t*q.w+cross(q.xyz, t); }
vec3 placed(int at, vec3 p) {
    return vec3(dot(bones[at].xyz, p)+bones[at].w, dot(bones[at+1].xyz, p)+bones[at+1].w, dot(bones[at+2].xyz, p)+bones[at+2].w);
}

// The way out of the body around a bone, and how far out a point is (w). Inside is less than nothing.
vec4 around(int o, vec3 p) {
    float flatness = bones[o+17].x;
    vec3 squash = vec3(1.0, flatness, 1.0), a = bones[o+15].xyz*squash, v = bones[o+16].xyz*squash-a, q = p*squash-a;
    float t = clamp(dot(q, v)/max(dot(v, v), 1e-12), 0.0, 1.0);
    vec3 d = q-v*t;
    return vec4(unit(d*squash+vec3(0.0, 1e-7, 0.0)), (length(d)-mix(bones[o+15].w, bones[o+16].w, t))/flatness);
}

// The same for a point in the pose the body is in.
vec4 beside(int o, vec3 p) {
    vec3 d = p-vec3(bones[o].w, bones[o+1].w, bones[o+2].w);
    vec4 here = around(o, bones[o].xyz*d.x+bones[o+1].xyz*d.y+bones[o+2].xyz*d.z);
    return vec4(dot(bones[o].xyz, here.xyz), dot(bones[o+1].xyz, here.xyz), dot(bones[o+2].xyz, here.xyz), here.w);
}

// The air is never quite still. It moves in soft waves that travel with the wind.
vec3 stirred(vec3 p, float t, float own) {
    vec3 a = vec3(1.7, 2.3, 1.9)*t+vec3(6.28, 3.1, 4.7)*own;
    return vec3(sin(a.x+3.1*p.y+2.0*p.z)+.6*sin(2.1*a.y+5.0*p.x),
                sin(a.y+2.7*p.z+3.0*p.x)+.6*sin(1.7*a.z+5.0*p.y),
                .5*sin(a.z+2.9*p.x+3.0*p.y))/1.6;
}

// Where something that hangs is. It is a weight on a string that leans as far as gravity, what carries it and the air
// have it. A hair has no faces, so the way it runs turns with it.
void hang(float own, float fall, float loose, vec3 p, vec4 q, vec4 air, float stir, vec3 lag, inout vec3 spot, inout vec3 n) {
    vec3 down = turned(q, vec3(0.0, 0.0, -1.0));
    float t = air.w-.35*sqrt(fall), speed = length(air.xyz);
    vec3 waves = stirred(spot-air.xyz*(.6*t), t*(1.0+.15*speed), own);
    vec3 wind = air.xyz*(1.0+.4*waves.y)+waves*(stir+.3*speed);
    wind *= length(wind)/10.0*fall/(fall+.07);                    // near what holds it, it is stiff
    vec3 way = unit(mix(down, vec3(0.0, 0.0, -1.0), loose)+(lag/fall+wind)*loose+vec3(0.0, 0.0, -1e-4));
    vec3 lean = (way-down)*fall, outward = vec3(0.0);
    // Blown against the body it lies down on it, and hardly slides.
    float room = 1e9;
    for (int k = 0; k < bone_count; ++k) {
        int o = 18*k;
        if (bones[o+17].x <= 0.0) continue;
        vec4 here = beside(o, spot);
        float thick = bones[o+17].z;
        room = min(room, here.w-thick);
        outward += here.xyz*exp(-max(here.w-thick, 0.0)/.03);
    }
    if (dot(outward, outward) > 1e-20) {
        outward = unit(outward);
        float into = -dot(lean, outward)-.4*max(room, 0.0);
        if (into > 0.0) lean = (lean+outward*into)*(1.0-.7*clamp(into/length(lean), 0.0, 1.0));
    }
    spot += lean;
    vec3 axis = cross(down, way);                               // it faces the way it leans
    float cosine = dot(down, way);
    if (!faces && cosine > -.99) n = n*cosine+cross(axis, n)+axis*(dot(axis, n)/(1.0+cosine));
    // What was outside the body stays outside it.
    for (int k = 0; k < bone_count; ++k) {
        int o = 18*k;
        if (bones[o+17].x <= 0.0) continue;
        vec4 here = beside(o, spot);
        float thick = bones[o+17].z;
        if (here.w < thick) spot += here.xyz*max(min(around(o, p).w, thick)-here.w, 0.0);
    }
}

void bend(uint i, vec3 p, out vec3 spot, inout vec3 n) {
    uint b[9] = look[i].bind;
    vec3 middle = vec3(uintBitsToFloat(b[4]), uintBitsToFloat(b[5]), uintBitsToFloat(b[6]));
    float loose = uintBitsToFloat(b[7]), fall = unpackHalf2x16(b[8] & 0xffffu).x, own = float(b[8] >> 16)/65535.0;
    bool hangs = loose > 0.0 && fall > 0.0;
    // A long lock swings slowly and a short one fast. What holds it is that far above it.
    float beat = hangs ? clamp(log2(max(fall*(.75+.6*own), 1e-4)/.07)/1.6, 0.0, 2.0) : 0.0;
    int slow = min(int(beat), 1);
    vec3 held = p+vec3(0.0, 0.0, fall), to = vec3(0.0), lag = vec3(0.0);
    vec4 q = vec4(0.0), air = vec4(0.0);
    float swell = 0.0, stir = 0.0;
    uint weight[4] = uint[4](b[0] & 0xffffu, b[0] >> 16, b[1] & 0xffffu, b[1] >> 16);
    for (int k = 0; k < 4; ++k) {
        float w = float(weight[k])/65535.0;
        if (w == 0.0) continue;
        int o = 18*int((b[2+k/2] >> (16*(k%2))) & 0xffffu);
        vec4 t = bones[o+3];
        q += (dot(q, t) < 0.0 ? -w : w)*t;
        to += placed(o, middle)*w;
        swell += w*bones[o+13].x;
        if (!hangs) continue;
        lag += mix(placed(o+4+3*slow, held), placed(o+4+3*(slow+1), held), beat-float(slow))*w;
        air += w*bones[o+14];
        stir += w*bones[o+17].y;
    }
    q /= length(q);
    spot = to+turned(q, p-middle)*(1.0+swell);
    n = turned(q, n);
    if (hangs) hang(own, fall, loose, p, q, air, stir, lag, spot, n);
}

// Floats as whole numbers that order the same way, for the card can take the least only of whole numbers.
int ordered(float f) { int k = floatBitsToInt(f); return k < 0 ? k ^ 0x7fffffff : k; }

#if defined(MIX)
// As Formed in studio/shapes.py, in the same order. `precise` keeps the card from fusing a product into its sum.
void main() {
    if (gl_GlobalInvocationID.x >= count) return;
    uint i = base+gl_GlobalInvocationID.x;
    if (turn_of == 0u) {
        mixed_[i] = moving[i];
        toned[i] = look[i];
    } else if (turn_of == 1u) {
        uint p = change[i].at;
        for (int k = 0; k < 3; ++k) {
            if (pushes) { precise float step = change[i].push[k]*much; precise float sum = mixed_[p].point[k]+step; mixed_[p].point[k] = sum; }
            if (tilts) { precise float step = change[i].tilt[k]*much; precise float sum = mixed_[p].normal[k]+step; mixed_[p].normal[k] = sum; }
            if (tints) { precise float step = change[i].tint[k]*much; precise float sum = toned[p].surface[k]+step; toned[p].surface[k] = sum; }
        }
        mixed_[p].pad = 1.0;                    // some shape reaches this point
    } else if (mixed_[i].pad != 0.0) {
        vec3 n = vec3(mixed_[i].normal[0], mixed_[i].normal[1], mixed_[i].normal[2]);
        n /= max(length(n), 1e-9);
        for (int k = 0; k < 3; ++k) mixed_[i].normal[k] = n[k];
        if (tints) for (int k = 0; k < 3; ++k) toned[i].surface[k] = clamp(toned[i].surface[k], 0.0, 1.0);
    }
}
#elif defined(PICK)
void main() {
    if (gl_GlobalInvocationID.x >= count) return;
    uint i = base+gl_GlobalInvocationID.x, p = wanted[i];
    for (int k = 0; k < 3; ++k) picked[3u*i+uint(k)] = bent[6u*p+uint(k)];
}
#elif defined(BEND_POINTS)
void main() {
    uint i = base+gl_GlobalInvocationID.x;
    if (gl_GlobalInvocationID.x >= count) return;
    vec3 p = vec3(moving[i].point[0], moving[i].point[1], moving[i].point[2]);
    vec3 n = vec3(moving[i].normal[0], moving[i].normal[1], moving[i].normal[2]), spot;
    bend(i, p, spot, n);
    for (int k = 0; k < 3; ++k) { bent[6u*i+uint(k)] = spot[k]; bent[6u*i+uint(3+k)] = n[k]; }
}
#else

shared ivec3 least[64], most[64];

// Keep the least and the greatest corner of the whole part.
void bounded(uint l, uint i, vec3 at) {
    ivec3 key = ivec3(ordered(at.x), ordered(at.y), ordered(at.z));
    least[l] = key;
    most[l] = key;
}

void gathered(uint l) {
    barrier();
    if (l == 0u) {
        for (uint k = 1u; k < 64u; ++k) { least[0] = min(least[0], least[k]); most[0] = max(most[0], most[k]); }
        for (int k = 0; k < 3; ++k) { atomicMin(low[k], least[0][k]); atomicMax(high[k], most[0][k]); }
    }
}

// Where the point at rest and in the pose lies.
vec3 resting(uint k) { return vec3(moving[k].point[0], moving[k].point[1], moving[k].point[2]); }
#ifdef FACE_ROWS
vec3 posed(uint k) { return vec3(bent[6u*k], bent[6u*k+1u], bent[6u*k+2u]); }

// Which way a triangle faces, with every step rounded as the processor rounds it. `precise` keeps the card from fusing a
// product into a difference, so two faces back to back cancel out as they do there and leave no direction made of rounding.
vec3 facing_of(vec3 a, vec3 b, vec3 c) {
    precise vec3 u = b-a, v = c-a;
    precise vec3 face = (u.yzx*v.zxy-u.zxy*v.yzx)*1e6;
    return face;
}

// Which way the faces around a point face, before and after, added up in their order as facing() in bend.cpp does.
void facing_sums(uint p, out vec3 before, out vec3 after) {
    precise vec3 was = vec3(0.0), now = vec3(0.0);
    for (uint j = topology[starts_at+p]; j < topology[starts_at+p+1u]; ++j) {
        uint t = 3u*topology[met_at+j];
        uint a = topology[t], b = topology[t+1u], c = topology[t+2u];
        was += facing_of(resting(a), resting(b), resting(c));
        now += facing_of(posed(a), posed(b), posed(c));
    }
    before = was;
    after = now;
}

// Skin that stretches over a bend faces another way than its bones alone would turn it.
void restretch(uint i, vec3 before, vec3 after, inout vec3 n) {
    float la = length(before), lb = length(after);
    if (la < 1e-9 || lb < 1e-9 || dot(n, n) == 0.0) return;
    uint b[9] = look[i].bind;
    uint weight[4] = uint[4](b[0] & 0xffffu, b[0] >> 16, b[1] & 0xffffu, b[1] >> 16);
    vec4 q = vec4(0.0);
    for (int k = 0; k < 4; ++k) {
        if (weight[k] == 0u) continue;
        vec4 t = bones[18*int((b[2+k/2] >> (16*(k%2))) & 0xffffu)+3];
        float w = float(weight[k])/65535.0;
        q += (dot(q, t) < 0.0 ? -w : w)*t;
    }
    vec3 a = turned(q/length(q), before/la), to = after/lb;
    float c = dot(a, to);
    if (c > .99999 || c < -.5) return;
    vec3 v = cross(a, to);
    n = unit(n+cross(v, n)+cross(v, cross(v, n))/(1.0+c));
}

void main() {
    uint i = gl_GlobalInvocationID.x, l = gl_LocalInvocationID.x;
    least[l] = ivec3(0x7fffffff);
    most[l] = ivec3(-0x7fffffff-1);
    if (i < count) {
        uint corner = topology[firsts_at+base+i], p = topology[corner];
        vec3 spot = posed(p), n = vec3(bent[6u*p+3u], bent[6u*p+4u], bent[6u*p+5u]), before, after;
        facing_sums(p, before, after);
        restretch(p, before, after, n);
        if (!(dot(n, n) > 1e-12)) {                              // fewer points can leave one without a side
            uint t = corner/3u*3u;
            n = facing_of(posed(topology[t]), posed(topology[t+1u]), posed(topology[t+2u]));
            if (!(dot(n, n) > 1e-12)) n = vec3(0.0, 0.0, 1.0);
        }
        vec3 at = vec3(dot(place[0].xyz, spot)+place[0].w, dot(place[1].xyz, spot)+place[1].w, dot(place[2].xyz, spot)+place[2].w);
        vec3 facing = vec3(dot(turn[0].xyz, n), dot(turn[1].xyz, n), dot(turn[2].xyz, n));
        facing /= sqrt(facing.x*facing.x+facing.y*facing.y+facing.z*facing.z);      // as flatten.py does after the rows
        uint o = i*uint(wide);
        for (int k = 0; k < 3; ++k) { rows_out[o+uint(k)] = at[k]; rows_out[o+uint(3+k)] = facing[k]; }
        for (int k = 0; k < 6; ++k) rows_out[o+uint(6+k)] = look[p].surface[k];
        // How far a lip is open, as held_open in studio/head.py: its two numbers name the points it is measured between.
        float named = look[p].surface[3], other = look[p].surface[4], tone = look[p].surface[5];
        if (lips && named < 0.0 && other < 0.0 && (abs(tone+9.43) < .065 || abs(tone+2.43) < .065)) {
            vec3 a = posed(uint(-1-int(named))), b = posed(uint(-1-int(other)));
            float gap = length(a-b), depth = length(spot-(a+b)*.5);
            rows_out[o+9u] = -1.0;
            rows_out[o+10u] = gap/length(vec2(gap, max(2.0*depth, .00001)));
        }
        for (int k = 12; k < wide; ++k) rows_out[o+uint(k)] = material[k];
        if (wide % 4 == 3) for (int k = 0; k < 3; ++k) rows_out[o+uint(wide-3+k)] = look[p].still[k];
        vec3 kept = skin ? vec3(look[p].still[0], look[p].still[1], look[p].still[2]) : vec3(0.0);
        still_out[i] = vec4(kept, shared_open ? moving[p].open : 0.0);
        bounded(l, i, at);
    }
    gathered(l);
}
#else

void main() {
    uint i = gl_GlobalInvocationID.x, l = gl_LocalInvocationID.x;
    least[l] = ivec3(0x7fffffff);
    most[l] = ivec3(-0x7fffffff-1);
    if (i < count) {
        vec3 p = vec3(moving[i].point[0], moving[i].point[1], moving[i].point[2]);
        vec3 n = vec3(moving[i].normal[0], moving[i].normal[1], moving[i].normal[2]), spot;
        bend(i, p, spot, n);
        vec3 at = vec3(dot(place[0].xyz, spot)+place[0].w, dot(place[1].xyz, spot)+place[1].w, dot(place[2].xyz, spot)+place[2].w);
        vec3 facing = vec3(dot(turn[0].xyz, n), dot(turn[1].xyz, n), dot(turn[2].xyz, n));
        facing /= sqrt(facing.x*facing.x+facing.y*facing.y+facing.z*facing.z);
        uint o = i*uint(wide);
        for (int k = 0; k < 3; ++k) { rows_out[o+uint(k)] = at[k]; rows_out[o+uint(3+k)] = facing[k]; }
        for (int k = 0; k < 6; ++k) rows_out[o+uint(6+k)] = look[i].surface[k];
        for (int k = 12; k < wide; ++k) rows_out[o+uint(k)] = material[k];
        if (wide % 4 == 3) for (int k = 0; k < 3; ++k) rows_out[o+uint(wide-3+k)] = look[i].still[k];
        rows_out[o+9u] = moving[i].open;      // hair has a free slot in its finish
        // The normals of hair run along it and finish.y is half its width, as in strandPoint in Core.metal.
        float half_width = look[i].surface[4];
        vec3 side = unit(cross(n, abs(n.z) < .95 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0))), mid = spot-side*half_width;
        vec3 lies = vec3(dot(place[0].xyz, side), dot(place[1].xyz, side), dot(place[2].xyz, side));
        still_out[i] = vec4(dot(place[0].xyz, mid)+place[0].w, dot(place[1].xyz, mid)+place[1].w, dot(place[2].xyz, mid)+place[2].w,
                            half_width*length(lies));
        bounded(l, i, at);
    }
    gathered(l);
}
#endif
#endif
