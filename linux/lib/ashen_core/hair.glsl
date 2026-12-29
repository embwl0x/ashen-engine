#version 430
// Hair bent by its bones and laid out as rows for drawing, on the card. It does what ashen_bend and ashen_spread in
// linux/native/bend.cpp do for hair, which in turn follow coreBend, coreHang and coreFacing in mac/metal/Core.metal.
layout(local_size_x = 64) in;

// A row at rest: point and openness, normal, its place on the bones, surface and the point where it is painted.
struct Rest {
    float point[3], open;
    float normal[3], pad;
    uint bind[9];                  // BIND of bones.py: weights, bones as 16 bits each, middle, loose, fall and own
    float surface[6], still[3], spare[2];
};
layout(std430, binding = 0) readonly buffer RestRows { Rest rest[]; };
layout(std430, binding = 1) readonly buffer Bones { vec4 bones[]; };        // 18 for each bone, as bones.py tells them
layout(std430, binding = 2) writeonly buffer Rows { float rows_out[]; };
layout(std430, binding = 3) writeonly buffer Still { vec4 still_out[]; };
layout(std430, binding = 4) buffer Ends { int low[3], high[3]; };

uniform uint count;
uniform int bone_count, wide;
uniform vec4 place[3], turn[3];
uniform float material[32];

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
    if (cosine > -.99) n = n*cosine+cross(axis, n)+axis*(dot(axis, n)/(1.0+cosine));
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
    uint b[9] = rest[i].bind;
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

shared ivec3 least[64], most[64];

void main() {
    uint i = gl_GlobalInvocationID.x, l = gl_LocalInvocationID.x;
    least[l] = ivec3(0x7fffffff);
    most[l] = ivec3(-0x7fffffff-1);
    if (i < count) {
        vec3 p = vec3(rest[i].point[0], rest[i].point[1], rest[i].point[2]);
        vec3 n = vec3(rest[i].normal[0], rest[i].normal[1], rest[i].normal[2]), spot;
        bend(i, p, spot, n);
        vec3 at = vec3(dot(place[0].xyz, spot)+place[0].w, dot(place[1].xyz, spot)+place[1].w, dot(place[2].xyz, spot)+place[2].w);
        vec3 facing = vec3(dot(turn[0].xyz, n), dot(turn[1].xyz, n), dot(turn[2].xyz, n));
        facing /= sqrt(facing.x*facing.x+facing.y*facing.y+facing.z*facing.z);
        uint o = i*uint(wide);
        for (int k = 0; k < 3; ++k) { rows_out[o+uint(k)] = at[k]; rows_out[o+uint(3+k)] = facing[k]; }
        for (int k = 0; k < 6; ++k) rows_out[o+uint(6+k)] = rest[i].surface[k];
        for (int k = 12; k < wide; ++k) rows_out[o+uint(k)] = material[k];
        if (wide % 4 == 3) for (int k = 0; k < 3; ++k) rows_out[o+uint(wide-3+k)] = rest[i].still[k];
        rows_out[o+9u] = rest[i].open;      // hair has a free slot in its finish
        // The normals of hair run along it and finish.y is half its width, as in strandPoint in Core.metal.
        float half_width = rest[i].surface[4];
        vec3 side = unit(cross(n, abs(n.z) < .95 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0))), mid = spot-side*half_width;
        vec3 lies = vec3(dot(place[0].xyz, side), dot(place[1].xyz, side), dot(place[2].xyz, side));
        still_out[i] = vec4(dot(place[0].xyz, mid)+place[0].w, dot(place[1].xyz, mid)+place[1].w, dot(place[2].xyz, mid)+place[2].w,
                            half_width*length(lies));
        ivec3 key = ivec3(ordered(at.x), ordered(at.y), ordered(at.z));
        least[l] = key;
        most[l] = key;
    }
    barrier();
    if (l == 0u) {
        for (uint k = 1u; k < 64u; ++k) { least[0] = min(least[0], least[k]); most[0] = max(most[0], most[k]); }
        for (int k = 0; k < 3; ++k) { atomicMin(low[k], least[0][k]); atomicMax(high[k], most[0][k]); }
    }
}
