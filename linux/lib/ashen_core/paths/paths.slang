// Ashen on Linux: light on sculpted people along real paths, with inline ray queries on Vulkan.
//
// Ported from mac/metal/Paths.metal (coreWalk, sends, KEEPS, Dice, grain, rounded, lamp sampling,
// coreSettle), Apache License 2.0, see LICENSE and NOTICE at the root of the project. Changes: Slang
// instead of Metal, buffers instead of textures, one flat list of lamps instead of the tree, the sky
// from the OpenGL panorama, and the Linux surfaces (eyes, cloth, translucent skin) of this port.
//
// OpenGL says what the surfaces of the figures are. `walk` carries one path per dot of them and dispatch. At each
// stop it asks lamps and the sun, then goes on as the surface sends it, and each way of meeting a light counts for
// the share of it that the other leaves. Nothing here fills a shadow. `settle` takes what noise is left out of the
// light alone. All else is drawn by OpenGL, with rays in place of its screen passes (rays.slang).

static const float PI = 3.14159265358979;
static const uint TURNS = 64u;   // surfaces a path may meet

// Kinds of a surface, in where.w of the G-buffer.
static const float K_NONE = 0.0, K_WATER = 0.5, K_THING = 1.0, K_SKIN = 2.0, K_EYE = 3.0, K_CLOTH = 4.0, K_MOUTH = 5.0;
// Instance mask bits.
// FAR: all but the face round an eye. FORE: what of that throws a shadow, such as a hand or the brim of a cap.
static const uint CASTS = 1, SEEN = 2, SKIN = 4, FAR = 8, FORE = 16;

struct Params {
    float3 eye;         // where paths begin, relative to the origin of the G-buffer
    float fine;         // width of a dot per metre of distance
    float3 sun;         // towards the sun
    float sunCap;       // 1 - cos of its angular radius
    float3 beam;        // its light on diffuse white that faces it, zero where there is no sun
    float most;         // one path may light its dot by so much and no more
    float3 fogColor;    // linear colour of the air
    float fog;          // its density per metre
    uint width, height, row, lamps;
    uint pathIndex, pathTotal, envWidth, envHeight;
    uint settleStep, settlePaths;
    uint panelled;      // whether shiny things see studio panels
    float lift;         // how many times stronger the sky lights than it shows, as the shot's ambient says
    float openSky;      // 1: env is the sky of the shot down to below, with no ground in it
};
uniform Params u;

struct Lamp { float4 from; float4 to; float4 energy; float4 aim; }; // as CoreLamp of core.glsl

RaytracingAccelerationStructure scene;
StructuredBuffer<float4> positions;   // xyz relative to the origin
StructuredBuffer<float4> normals;     // xyz, w = kind of the surface
StructuredBuffer<float4> colours;     // linear base colour, a = roughness
StructuredBuffer<float4> others;      // metal, emission, mirror at normal incidence, thinness
StructuredBuffer<uint> indices;       // three for every triangle
StructuredBuffer<Lamp> lampList;
StructuredBuffer<float4> env;         // the sky without the sun's disc, rows from the bottom up
StructuredBuffer<float4> envShiny;    // the same with the studio panels, which only shiny things see

// The G-buffer. w of `gWhere` is the kind.
RWStructuredBuffer<float4> gOwn;      // light of its own, w = share of the rest that shows
RWStructuredBuffer<float4> gWhere;    // place, kind
RWStructuredBuffer<float4> gColour;   // linear base colour, roughness
RWStructuredBuffer<float4> gWays;     // shading normal and face normal, folded
RWStructuredBuffer<float4> gRound;    // normal of the round surface folded (where skin is wrinkled, packed with the normal it would have without), then the sun there (see sunShares) and the water above
RWStructuredBuffer<float4> gShares;   // metal, glass, mirror, thin

RWStructuredBuffer<float4> sums;      // eight layers for every dot
RWStructuredBuffer<float4> from4;     // settle: four layers for every dot
RWStructuredBuffer<float4> to4;
RWStructuredBuffer<float4> image;

// --- small tools

float2 folded(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z < 0.0 ? (1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0)) : n.xy;
}
float3 unfolded(float2 q) {
    float3 n = float3(q, 1.0 - abs(q.x) - abs(q.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0));
    return normalize(n);
}
float3 brushAxis(float3 n) { return normalize(cross(abs(n.z) < 0.98 ? float3(0, 0, 1) : float3(0, 1, 0), n)); }
float2 unpacked(float both) { const float u = floor(both / 2048.0); return float2(u, both - u * 2048.0) / 2047.0 * 2.0 - 1.0; }
float brightness(float3 c) { return dot(c, float3(0.3, 0.59, 0.11)); }
// A bump may not turn from whoever looks at it.
float3 faced(float3 n, float3 v) { return normalize(n + v * max(0.0, 0.08 - dot(n, v))); }

// Pairs of numbers that fill a square evenly however many are taken, in another order for every dot and choice.
struct Dice { uint seed, index, turn; };
uint dealt(uint h) { h ^= h >> 16u; h *= 0x7feb352du; h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u; return h; }
uint woven(uint x, uint seed) {
    x = reversebits(x) + seed;
    x ^= x * 0x5a3c9d6eu; x ^= x * 0x91e4b2dcu; x *= seed | 1u; x ^= x * 0xd2697f14u;
    return reversebits(x);
}
float2 rolled(inout Dice d) {
    d.turn += 1u;
    const uint own = dealt(d.seed + 0x9e3779b9u * d.turn), i = woven(d.index, own);
    uint z = i;
    z ^= (z >> 1u) & 0x55555555u; z ^= (z >> 2u) & 0x33333333u; z ^= (z >> 4u) & 0x0f0f0f0fu; z ^= (z >> 8u) & 0x00ff00ffu; z ^= z >> 16u;
    return min(float2(woven(reversebits(i), dealt(own + 1u)), woven(reversebits(z), dealt(own + 2u))) * (1.0 / 4294967296.0), 0.9999999);
}

// The share of light that one bounce off a rough mirror keeps, straight on and what a slant adds, by roughness and the
// root of the cosine. What it loses comes back after further bounces between its grains.
static const float2 KEEPS[64] = {
    {.0025,.9621},{.0980,.9020},{.3467,.6533},{.6375,.3625},{.8615,.1385},{.9718,.0282},{.9987,.0013},{1.,0.},
    {.2578,.7381},{.2163,.6756},{.3725,.5919},{.6419,.3508},{.8603,.1375},{.9705,.0286},{.9981,.0014},{1.,0.},
    {.5538,.4451},{.5276,.4214},{.5283,.3580},{.6620,.2543},{.8397,.1197},{.9505,.0297},{.9866,.0022},{.9924,0.},
    {.7451,.2540},{.7269,.2396},{.7029,.1997},{.7213,.1422},{.7981,.0774},{.8844,.0253},{.9354,.0031},{.9564,0.},
    {.8511,.1479},{.8275,.1373},{.7896,.1110},{.7627,.0768},{.7623,.0427},{.7881,.0164},{.8234,.0030},{.8547,0.},
    {.9064,.0921},{.8710,.0834},{.8113,.0644},{.7539,.0426},{.7091,.0232},{.6817,.0093},{.6721,.0021},{.6777,0.},
    {.9348,.0629},{.8840,.0549},{.7966,.0400},{.7081,.0248},{.6293,.0129},{.5639,.0051},{.5128,.0013},{.4758,0.},
    {.9496,.0473},{.8808,.0393},{.7626,.0265},{.6425,.0153},{.5349,.0074},{.4435,.0028},{.3681,.0007},{.3068,0.}};
float2 keeps(float rough, float nv) {
    const float2 at = 7.0 * float2(saturate(rough), sqrt(saturate(nv)));
    const int2 k = min(int2(at), int2(6));
    const float2 f = at - float2(k);
    const int i = 8 * k.x + k.y;
    return lerp(lerp(KEEPS[i], KEEPS[i + 1], f.y), lerp(KEEPS[i + 8], KEEPS[i + 9], f.y), f.x);
}

// How a surface sends light on. `wide` is 0 where it mirrors sharply, which no lamp can be asked for.
struct Sends { float3 body, face, more; float wide, thin, f90; };
float shaded(float c, float a) { return 0.5 * sqrt(1.0 + a * a * (1.0 / max(c * c, 1e-8) - 1.0)) - 0.5; }
// To one side: light by its body in `body`, off its face in `face`, and how likely a path goes there.
struct Sent { float3 body, face; float chance; };
Sent sends(Sends s, float3 n, float3 v, float3 l, float mirrors) {
    const float nl = dot(n, l), nv = max(dot(n, v), 1e-4), side = nl > 0.0 ? 1.0 - s.thin : s.thin;
    Sent out_;
    // What comes through a leaf is warmer.
    out_.body = (nl > 0.0 ? s.body : min(s.body * float3(1.28, 1.06, 0.61), float3(1.0))) * (side * abs(nl));
    out_.face = float3(0.0);
    out_.chance = (1.0 - mirrors) * side * abs(nl) / PI;
    if (s.wide > 0.0 && nl > 0.0 && mirrors > 0.0) {
        const float3 h = normalize(v + l);
        const float nh = saturate(dot(n, h)), a2 = s.wide * s.wide, d = nh * nh * (a2 - 1.0) + 1.0, lobe = a2 / (d * d);
        const float own = shaded(nv, s.wide);
        out_.face = (s.face + (s.f90 - s.face) * pow(1.0 - saturate(dot(v, h)), 5.0)) * s.more * (lobe / (4.0 * nv * (1.0 + own + shaded(nl, s.wide))));
        out_.chance += mirrors * lobe / (4.0 * PI * nv * (1.0 + own));
    }
    return out_;
}
// One of the grains of a rough mirror that `v` sees.
float3 grain(float3 n, float3 v, float a, float2 r_) {
    const float3 x = brushAxis(n), y = cross(n, x), w = normalize(float3(a * dot(v, x), a * dot(v, y), max(dot(v, n), 1e-4)));
    const float z = (1.0 - r_.y) * (1.0 + w.z) - w.z, r = sqrt(saturate(1.0 - z * z)), t = 2.0 * PI * r_.x;
    const float3 h = float3(r * cos(t), r * sin(t), z) + w;
    return normalize(a * h.x * x + a * h.y * y + max(1e-6, h.z) * n);
}

// --- rays

struct Met { bool found; float distance; uint triangle; float2 uv; uint group; };

Met meet(float3 from, float3 dir, float far, uint mask) {
    RayDesc ray;
    ray.Origin = from; ray.Direction = dir; ray.TMin = 0.0; ray.TMax = far;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);
    q.Proceed();
    Met m = { false, far, 0u, float2(0.0), 0u };
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        m.found = true;
        m.distance = q.CommittedRayT();
        m.group = q.CommittedInstanceID();
        m.triangle = m.group + q.CommittedPrimitiveIndex();    // the ID of an instance is its first triangle
        m.uv = q.CommittedTriangleBarycentrics();
    }
    return m;
}

bool clear(float3 from, float3 dir, float far, float near = 0.0, uint mask = CASTS) {
    RayDesc ray;
    ray.Origin = from; ray.Direction = dir; ray.TMin = near; ray.TMax = far;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

uint3 corners(uint triangle) { return uint3(indices[3 * triangle], indices[3 * triangle + 1], indices[3 * triangle + 2]); }

// What stands where a path arrives.
struct Stop { float3 base, n, face, round, own; float rough, metal, mirror, thin, kind; };

Stop stopAt(Met met) {
    const uint3 i = corners(met.triangle);
    const float3 w = float3(1.0 - met.uv.x - met.uv.y, met.uv);
    const float3 a = positions[i.x].xyz, b = positions[i.y].xyz, c = positions[i.z].xyz;
    Stop s;
    const float3 given = w.x * normals[i.x].xyz + w.y * normals[i.y].xyz + w.z * normals[i.z].xyz;
    s.face = normalize(cross(b - a, c - a));
    if (!(dot(s.face, s.face) > 0.5)) s.face = float3(0, 0, 1);
    // A strand of hair has no normal of its own here: light meets its flat ribbon.
    s.n = dot(given, given) > 1e-12 ? normalize(given) : s.face;
    if (dot(s.face, s.n) < 0.0) s.face = -s.face;
    s.round = s.n;
    const float4 col = w.x * colours[i.x] + w.y * colours[i.y] + w.z * colours[i.z];
    const float4 oth = w.x * others[i.x] + w.y * others[i.y] + w.z * others[i.z];
    s.base = saturate(col.rgb);
    s.rough = col.a;
    s.metal = oth.x;
    s.own = s.base * oth.y;
    s.mirror = oth.z;
    s.thin = oth.w;
    s.kind = normals[i.x].w;
    return s;
}

// Triangles stand in for round things. Light leaves and reaches the round surface that their corners tell of,
// or every triangle would show where a shadow begins.
float3 rounded(Met met, float3 p, float3 face) {
    const uint3 i = corners(met.triangle);
    const float w[3] = { 1.0 - met.uv.x - met.uv.y, met.uv.x, met.uv.y };
    float3 out_ = float3(0.0);
    for (int k = 0; k < 3; ++k) {
        const uint at = i[k];
        if (!(dot(normals[at].xyz, normals[at].xyz) > 1e-12)) continue;
        float3 n = normalize(normals[at].xyz);
        if (dot(n, face) < 0.0) n = -n;
        out_ -= w[k] * min(0.0, dot(p - positions[at].xyz, n)) * n;
    }
    return p + out_;
}

// --- lamps: a capsule is a cylinder and the two halves of a sphere

float lampArea(Lamp l) {
    const float r = max(l.from.w, 0.001);
    return 2.0 * PI * r * (distance(l.from.xyz, l.to.xyz) + 2.0 * r);
}
float3 lampSkin(Lamp l, float2 r_, out float3 normal) {
    const float3 axis = l.to.xyz - l.from.xyz;
    const float size = length(axis), r = max(l.from.w, 0.001), h = r_.x * (size + 2.0 * r) - r;
    const float3 z = size > 0.0 ? axis / size : float3(0, 0, 1), x = brushAxis(z);
    const float at = clamp(h, 0.0, size), c = (h - at) / r, t = 2.0 * PI * r_.y;
    normal = c * z + sqrt(saturate(1.0 - c * c)) * (cos(t) * x + sin(t) * cross(z, x));
    return l.from.xyz + at * z + r * normal;
}
// A glowing surface that lies in a lamp or on its skin is the bulb of it. That lamp does not light it: from within,
// it would take the whole radiance of the lamp, and a path from anywhere that met the bulb would bring it back as a spark.
bool lampsOwn(Lamp l, float3 p) {
    const float3 axis = l.to.xyz - l.from.xyz, q = p - l.from.xyz;
    const float r = max(l.from.w, 0.001) * 1.02;
    const float3 d = q - axis * saturate(dot(q, axis) / max(1e-20, dot(axis, axis)));
    return dot(d, d) <= r * r;
}
float lampChance(Lamp l, float d2, float cosine) { return d2 / (lampArea(l) * max(1e-9, cosine)); }
// What a lamp gives a place, as lampLight of core.glsl: a lamp with an aim fades out at the edge of its cone.
float3 lampLight(Lamp lamp, float3 way) {
    float inside = 1.0;
    if (lamp.aim.w > -1.0) {
        const float c = -dot(way, lamp.aim.xyz), e = 1.0 - lamp.aim.w;
        inside = smoothstep(lamp.aim.w, lamp.aim.w + 0.45 * e, c) * (0.55 + 0.45 * smoothstep(lamp.aim.w, 1.0, c));
    }
    return lamp.energy.rgb * inside;
}
float3 lampRadiance(Lamp l, float3 dir) { return lampLight(l, dir) * (4.0 * PI / lampArea(l)); }
bool lampInside(Lamp l, float3 p) {
    const float3 axis = l.to.xyz - l.from.xyz, q = p - l.from.xyz;
    const float r = max(l.from.w, 0.001);
    const float3 d = q - axis * saturate(dot(q, axis) / max(1e-20, dot(axis, axis)));
    return dot(d, d) <= r * r;
}
float lampMet(Lamp l, float3 p, float3 d, out float cosine) {
    cosine = 0.0;
    const float3 axis = l.to.xyz - l.from.xyz, a = l.from.xyz - p;
    const float size = length(axis), r = max(l.from.w, 0.001);
    const float3 z = size > 0.0 ? axis / size : float3(0, 0, 1);
    const float3 across = d - z * dot(z, d), off = a - z * dot(z, a);
    const float dd = dot(across, across);
    const float side = lampInside(l, p) ? 1.0 : -1.0;
    if (size > 0.0 && dd > 1e-12) {
        const float mid = dot(off, across) / dd;
        const float3 q = off - mid * across;
        const float h = r * r - dot(q, q);
        if (h > 0.0) {
            const float t = mid + side * sqrt(h / dd), height = dot(t * d - a, z);
            if (t > 0.0 && height >= 0.0 && height <= size) { cosine = sqrt(h * dd) / r; return t; }
        }
    }
    for (int k = 0; k < 2; ++k) {
        const float3 centre = a + float(k) * axis;
        const float mid = dot(centre, d);
        const float3 q = centre - mid * d;
        const float h = r * r - dot(q, q);
        if (h <= 0.0) continue;
        const float t = mid + side * sqrt(h);
        if (t > 0.0 && (size == 0.0 || (k == 1 ? 1.0 : -1.0) * dot(t * d - centre, z) >= 0.0)) { cosine = sqrt(h) / r; return t; }
    }
    return -1.0;
}

// --- sky, sun and air

float3 lookUp(StructuredBuffer<float4> sky, float3 dir) {
    const int w = int(u.envWidth), h = int(u.envHeight);
    const float heading = atan2(dir.y, dir.x), elevation = asin(clamp(dir.z, -1.0, 1.0));
    const float2 at = float2((heading / (2.0 * PI) + 0.5) * w - 0.5, (elevation / PI + 0.5) * h - 0.5);
    const int2 k = int2(floor(at));
    const float2 f = at - floor(at);
    const int x0 = (k.x + w) % w, x1 = (k.x + 1 + w) % w;
    const int y0 = clamp(k.y, 0, h - 1), y1 = clamp(k.y + 1, 0, h - 1);
    return lerp(lerp(sky[y0 * w + x0].rgb, sky[y0 * w + x1].rgb, f.x),
                lerp(sky[y1 * w + x0].rgb, sky[y1 * w + x1].rgb, f.x), f.y);
}
// The sun's light as it comes to the dot that is being walked: u.beam less what clouds and water take there, in the
// colour of the glass it comes through. Clouds and water change over far longer ways than a path goes; glass is taken
// as the dot finds it for all of its path.
static float3 beamHere;

// What of the sun's three colours comes to a dot. Where glass colours it, core.glsl packs them below zero.
float3 sunShares(float stored) {
    if (stored >= 0.0) return float3(stored);
    const uint packed = uint(-1.0 - stored);
    const float3 root = float3(packed & 255u, (packed >> 8) & 255u, packed >> 16) / 255.0;
    return 2.0 * root * root;
}

// The sun's disc, weighed against the chance `chance` had of the sun being asked.
float3 sunDisc(float3 dir, float chance) {
    if (u.sunCap <= 0.0 || !any(beamHere > 0.0) || dot(dir, u.sun) < 1.0 - u.sunCap) return float3(0.0);
    const float asks = 1.0 / (2.0 * PI * u.sunCap);
    return beamHere * (PI * asks) * (chance > 0.0 ? chance / (chance + asks) : 1.0);
}

// An eye mirrors as living() of core.glsl has it: a lamp stands out in it, and the open sky lies over it less than
// over a mirror out in the open, so that the pupil stays deep.
static const float EYE_LAMP = 2.4, EYE_SKY = 0.5;
static const float LID = 0.006, BALL = 0.024;   // how far the lids of an eye reach and how wide its ball is, metres
static const float EYE_SOFT = 0.0025;   // how wide round a dot of an eye the shade of the sun is gathered, metres
static const float EYE_BLUR = 0.16;     // how far the far surroundings are smeared in the clear front, as core.glsl smears them
static const float3 EYE_WRAP = float3(0.30, 0.20, 0.15);   // how far the sun reaches round the white of an eye, as in core.glsl
// What light an eye gets without the sun has mostly touched skin on its way, as core.glsl has it.
float3 warmed(float3 light, bool wet) { return wet ? lerp(light, dot(light, float3(0.3, 0.59, 0.11)) * float3(1.10, 0.97, 0.90), 0.62) : light; }
static const float COAT = 0.13;   // the width of the oil on skin as a mirror, as core.glsl mirrors panels in it

// --- the walk

[shader("compute")]
[numthreads(8, 8, 1)]
void walk(uint3 spot : SV_DispatchThreadID) {
    const uint2 pixel = uint2(spot.x, spot.y + u.row);
    if (pixel.x >= u.width || pixel.y >= u.height) return;
    const uint at_ = pixel.y * u.width + pixel.x;
    const float4 w = gWhere[at_];
    const float4 shown = gOwn[at_];
    float3 lights = shown.rgb, soft = float3(0.0), shine = float3(0.0), tint = float3(0.0), glint = float3(0.0);
    float4 like = float4(0.0);
    float coarse = 0.0, seen = 0.0, through = 0.0;
    if (w.w > 0.0) {
        const float4 ink = gColour[at_], way2 = gWays[at_], last = gRound[at_], share = gShares[at_];
        float3 p = w.xyz;
        Stop s;
        s.base = ink.rgb; s.rough = ink.a; s.n = unfolded(way2.xy); s.face = unfolded(way2.zw); s.round = unfolded(last.x > 1.5 ? unpacked(last.x - 2.0) : last.xy); s.own = float3(0.0);
        s.metal = share.x; s.mirror = abs(share.z); s.thin = share.w; s.kind = w.w;
        beamHere = u.beam * sunShares(last.z) * exp(-last.w * float3(0.21, 0.055, 0.032));      // as coreWaterBeam has it
        const bool oiled = share.z < 0.0;      // skin that mirrors panels in its oil as well
        const float mapped = share.y;          // of an eye or a mouth: how much of the sun the maps of the shot let onto it
        // Skin is no metal and light does not turn through it, so those places hold what glows through it.
        float3 glow = float3(0.0);
        if (s.kind == K_SKIN) {
            glow = float3(share.x, share.y, share.w);
            s.metal = 0.0; s.thin = 0.0;
        }
        Dice dice;
        dice.seed = dealt(pixel.x + dealt(pixel.y + 0x4d2bu));
        dice.index = u.pathIndex / 2u + (u.pathIndex & 1u) * ((u.pathTotal + 1u) / 2u); // each half is even by itself
        dice.turn = 0u;
        float3 way = p - u.eye;
        float far = length(way);
        way /= max(far, 1e-6);
        float spread = u.fine, cone = u.fine * far, run = 0.0, total = 0.0, chance = 0.0;
        float3 origin = p;             // the last place that drew a light
        bool shines = false;           // whether the surface the path stands on shines of itself, as a bulb does
        // `body` and `face` are what the two ways light left the first rough surface still bring. Before there is one, all is in `face`.
        float3 body = float3(0.0), face = float3(shown.a);
        Met at = { false, 0.0, 0u, float2(0.0), 0u };
        bool rested = false, turned = false, eyed = false;     // eyed: on the way from the clear front of an eye
        uint meets = SEEN;                                     // what the way on can meet
        bool had = false;                                      // the way on has its lamps in what it starts from
        bool wet = false;                                      // the path left the body of an eye
        float3 aim = float3(0.0);                              // which way that eye would mirror if it were quite smooth
        like = float4(s.n, far); seen = 1.0;
        for (uint turn = 0u; turn < TURNS; ++turn) {
            const float3 v = -way;
            const float2 pick = rolled(dice);
            const float step = max(0.00005, max(abs(p.x), max(abs(p.y), abs(p.z))) * 4e-7);
            float3 l;
            if (dot(s.face, v) < 0.0) { s.face = -s.face; s.n = -s.n; }
            // From here on it is the round surface that light leaves.
            if (!at.found) {
                const Met hit = meet(p + 2.0 * step * s.face, -s.face, 4.0 * step, SEEN);
                if (hit.found) at = hit;
            }
            float3 lifted = p;
            if (at.found) lifted = rounded(at, p, s.face);
            s.face = dot(s.round, s.face) < 0.0 ? -s.round : s.round;
            s.n = faced(s.n, v);
            const float nv = max(dot(s.n, v), 1e-3);
            const bool skin = s.kind == K_SKIN, mouth = s.kind == K_MOUTH, cloth = s.kind == K_CLOTH;
            const bool flesh = skin || mouth;
            Sends to;
            const float smooth = s.rough * s.rough;
            to.wide = rested ? max(smooth, 0.09) : smooth < 0.01 ? 0.0 : smooth;
            to.thin = s.thin;
            to.face = lerp(float3(s.mirror), s.base, s.metal);
            // What mirrors next to nothing head on, as dull cloth does, mirrors little at a slant too.
            to.f90 = lerp(saturate(50.0 * s.mirror), 1.0, s.metal);
            const float2 kept = keeps(sqrt(max(to.wide, smooth)), nv);
            to.more = 1.0 + to.face * (1.0 / max(0.05, kept.x + kept.y) - 1.0);
            const float3 off = min((to.face * kept.x + kept.y * to.f90) * to.more, float3(1.0));
            to.body = s.base * (1.0 - s.metal) * (1.0 - min((s.mirror * kept.x + kept.y * to.f90) * (1.0 + s.mirror * (1.0 / max(0.05, kept.x + kept.y) - 1.0)), 1.0));
            // core.glsl takes nothing off the body of an eye for what its surface mirrors.
            if (s.kind == K_EYE && !rested) to.body = s.base * (1.0 - s.metal);
            if (cloth) {
                // The fuzz of cloth catches light at the edge, as living() of core.glsl has it.
                const float edge = pow(1.0 - saturate(dot(s.n, v)), 3.0);
                to.body = min(to.body * (1.0 + 0.9 * edge) + 0.05 * edge * sqrt(s.base), float3(1.0));
            }
            float often = brightness(off) / max(1e-6, brightness(off) + brightness(to.body));
            if (often > 0.0 && often < 1.0) often = clamp(often, 0.1, 0.9);
            const float2 which = rolled(dice);
            bool polished = false;
            float3 m = s.n, from = lifted, spreads = float3(1.0);
            // Of the skin that the eye sees, every path asks the lights both for its mirror and for its body, and only
            // where it goes on is one of the two taken. Asking for one at a time, the rarer one counted tenfold, and
            // what a small lamp gave it stood out as a spark and was mostly cut off by `most`.
            const bool both = flesh && !rested && to.wide > 0.0;
            const float3 front = lifted, frontFace = s.face;
            if (to.wide == 0.0 || (flesh && !rested)) {
                // A sharp mirror over a body, or skin: one of the two at a time.
                polished = which.x < often;
                if (!both) {
                    if (polished) { face *= 1.0 / often; body *= 1.0 / often; to.body = float3(0.0); often = 1.0; }
                    else { face *= 1.0 / (1.0 - often); body *= 1.0 / (1.0 - often); to.face = float3(0.0); to.more = float3(0.0); often = 0.0; }
                }
                if (skin && (both || !polished)) {
                    // Light enters skin at one place and leaves at another, red the furthest.
                    const float3 deep = float3(0.00115, 0.00047, 0.00027);
                    const float2 a = rolled(dice), b = rolled(dice);
                    const float d = deep[min(2, int(a.x * 3.0))] * (a.y < 0.25 ? 1.0 : 3.0), r = min(-d * log(max(1e-4, 1.0 - b.x)), 0.022), t = 2.0 * PI * b.y, up = max(r, 0.0015);
                    const float3 x = brushAxis(s.n), y = cross(s.n, x);
                    spreads = 0.25 * exp(-r / deep) / deep + 0.75 * exp(-r / (3.0 * deep)) / (3.0 * deep);
                    spreads /= max(dot(spreads, float3(1.0 / 3.0)), 1e-9);
                    const float3 start = p + (cos(t) * x + sin(t) * y) * r + s.n * up;
                    const Met hit = meet(start, -s.n, 2.5 * up, SKIN);
                    if (r > 0.0004 && hit.found) {
                        const Stop there = stopAt(hit);
                        if (there.kind == K_SKIN && dot(there.n, s.n) > 0.2) {
                            // The folds stay where they are, as FOLDS_STAY of core.glsl keeps them.
                            m = last.x > 1.5 ? normalize(there.n + 0.8 * (unfolded(way2.xy) - unfolded(unpacked(last.y)))) : there.n;
                            s.face = there.n;
                            from = rounded(hit, start - s.n * hit.distance, m);
                        }
                    }
                    if (!both) { face *= spreads; body *= spreads; }
                }
            }
            eyed = false;
            meets = SEEN;
            had = false;
            if (to.wide == 0.0 && polished) {
                eyed = s.kind == K_EYE && !rested;
                aim = reflect(way, s.n);
                face *= off; body *= off;
                l = reflect(way, smooth < 0.0005 ? s.n : grain(s.n, v, smooth, rolled(dice)));
                if (dot(l, s.face) <= 0.0) l = reflect(way, s.face);
                chance = 0.0;
                p += s.face * step;
                turned = true;
                run = 0.0;
            } else {
                p = from + s.face * step;
                const bool first = !rested;
                if (first) {
                    tint = face * (both ? spreads : float3(1.0)) * to.body; glint = face * (to.wide > 0.0 ? off * (often > 0.0 ? 1.0 : 0.0) : float3(0.0));
                    coarse = s.rough;
                    through = turned ? 1.0 : 0.0;
                    like = float4(m, like.w + (turned ? run : 0.0));
                    rested = true;
                }
                const float2 choose = rolled(dice);
                // The same balance weight for every emitter. Of the local draws, test visibility
                // for just one, chosen by brightness, and pay back that choice below.
                for (int way_ = 0; way_ < (both ? 4 : 2); ++way_) {
                    const int ask = way_ & 1;
                    // What lamps give teeth and gums is drawn by core.glsl, and comes in their own light.
                    if (first && ask == 1 && s.kind == K_MOUTH) continue;
                    // With both ways, first the body where light leaves it, then the mirror where the eye sees it.
                    const bool mirrored = both && way_ >= 2;
                    Sends by = to;
                    float3 here = p, on = m, lies = s.face, weighs = face;
                    float mirrors = often;
                    if (mirrored) { by.body = float3(0.0); mirrors = 1.0; here = front + frontFace * step; on = s.n; lies = frontFace; }
                    else if (both) { by.face = float3(0.0); by.more = float3(0.0); mirrors = 0.0; weighs = face * spreads; }
                    float3 toBody = float3(0.0), toFace = float3(0.0), dir = float3(0.0);
                    float away = 20000.0, all_ = 0.0, one = 0.0, die = mirrored ? choose.y : choose.x;
                    // The sun and lamps on the body of an eye reach round the white, a little past where the ball turns
                    // from them, as core.glsl draws it. The lids, which core.glsl paints, are passed by, and what else
                    // of the face stands in the way is gathered from round about the dot. There the eye keeps of the sun
                    // what the maps let onto it: a ray cut the nose across the eyeball with a hard edge, and the flat
                    // triangles of the mesh cut the turning of the ball into jagged shapes. What is held or hangs before
                    // the eye shades it as rays find it.
                    if (first && s.kind == K_EYE) {
                        const uint lights_ = ask == 0 ? (any(beamHere > 0.0) ? 1u : 0u) : u.lamps;
                        for (uint i = 0u; i < lights_; ++i) {
                            const float2 r_ = rolled(dice), q_ = rolled(dice);
                            float3 d = u.sun, falls = beamHere;
                            float reach = 20000.0;
                            if (ask == 0) {
                                const float3 x = brushAxis(u.sun);
                                const float h = u.sunCap * r_.x, t = 2.0 * PI * r_.y;
                                d = (1.0 - h) * u.sun + sqrt(h * (2.0 - h)) * (cos(t) * x + sin(t) * cross(u.sun, x));
                            } else {
                                const Lamp now = lampList[i];
                                if (shines && lampsOwn(now, here)) continue;
                                float3 normal;
                                const float3 delta = lampSkin(now, r_, normal) - here;
                                reach = length(delta);
                                if (reach <= 1e-6) continue;
                                d = delta / reach;
                                const float cosine = lampInside(now, here) ? dot(d, normal) : -dot(d, normal);
                                if (cosine <= 0.0) continue;
                                falls = lampRadiance(now, d) / (PI * lampChance(now, reach * reach, cosine));
                            }
                            const float3 round_ = saturate((dot(on, d) + EYE_WRAP) / (1.0 + EYE_WRAP)) / (1.0 + EYE_WRAP);
                            if (!any(falls * round_ > 0.0)) continue;
                            const float3 a = brushAxis(on), b = cross(on, a);
                            const float3 from_ = here + EYE_SOFT * sqrt(q_.x) * (cos(2.0 * PI * q_.y) * a + sin(2.0 * PI * q_.y) * b);
                            // Where the ball turns from a light the way to it leads through the ball, which is passed too.
                            const float pass_ = LID + BALL * saturate(-dot(on, d));
                            float seen_ = 1.0;
                            if (!clear(from_, d, reach, pass_))
                                seen_ = ask == 0 && clear(from_, d, reach, pass_, FORE) ? mapped : 0.0;
                            soft += weighs * by.body * falls * seen_ * round_;
                        }
                        continue;
                    }
                    const uint draws = ask == 0 ? 1u : u.lamps;
                    for (uint i = 0u; i < draws; ++i) {
                        const float2 r_ = rolled(dice);
                        float3 d, radiance;
                        float reach = 20000.0, asks;
                        if (ask == 0) {
                            if (!any(beamHere > 0.0)) continue;
                            const float3 x = brushAxis(u.sun);
                            const float h = u.sunCap * r_.x, t = 2.0 * PI * r_.y;
                            d = (1.0 - h) * u.sun + sqrt(h * (2.0 - h)) * (cos(t) * x + sin(t) * cross(u.sun, x));
                            asks = 1.0 / (2.0 * PI * u.sunCap);
                            radiance = beamHere * (PI * asks);
                        } else {
                            const Lamp now = lampList[i];
                            if (shines && lampsOwn(now, here)) continue;
                            float3 normal;
                            const float3 delta = lampSkin(now, r_, normal) - here;
                            reach = length(delta);
                            if (reach <= 1e-6) continue;
                            d = delta / reach;
                            const float cosine = lampInside(now, here) ? dot(d, normal) : -dot(d, normal);
                            if (cosine <= 0.0) continue;
                            asks = lampChance(now, reach * reach, cosine);
                            radiance = lampRadiance(now, d);
                        }
                        if (dot(d, on) * dot(d, lies) <= 0.0) continue;
                        const Sent g = sends(by, on, v, d, mirrors);
                        const float3 brings = radiance / (PI * max(1e-12, asks + g.chance));
                        const float weight = brightness((g.body + g.face) * brings);
                        if (!(weight > 0.0)) continue;
                        all_ += weight;
                        if (die * all_ < weight) {
                            die = saturate(die * all_ / weight);
                            toBody = g.body * brings; toFace = g.face * brings;
                            one = weight; dir = d; away = reach;
                        } else die = saturate((die * all_ - weight) / max(1e-12, all_ - weight));
                    }
                    if (one <= 0.0) continue;
                    const float3 start = here - (dot(dir, lies) < 0.0 ? 2.0 * step : 0.0) * lies;
                    float3 gets = float3(clear(start, dir, away) ? all_ / one : 0.0);
                    // The sun on teeth is as core.glsl draws it. Through the parted lips rays threw it onto them in
                    // bright specks, which light all around does not.
                    if (first && ask == 0 && s.kind == K_MOUTH) gets = float3(mapped);
                    // Nor does the sun come to teeth by way of what else their paths meet: it drew thin bright lines between them.
                    // What lamps give there stays.
                    if (!first && ask == 0 && w.w == K_MOUTH) gets = float3(0.0);
                    if (first) { soft += weighs * toBody * gets; shine += weighs * toFace * gets; }
                    else { soft += body * warmed(toBody + toFace, wet) * gets; shine += face * (toBody + toFace) * gets; }
                }
                // The oil on skin is a smoother mirror than skin, which only panels bright and narrow enough can
                // show. core.glsl lays it over skin, and here the way to a panel has to be free.
                if (u.panelled != 0u && oiled && both && first) {
                    const float3 r = reflect(way, grain(s.n, v, COAT, rolled(dice)));
                    const float3 panels = max(lookUp(envShiny, r) - lookUp(env, r), float3(0.0));
                    if (brightness(panels) > 0.0 && dot(r, s.n) > 0.0 && dot(r, frontFace) > 0.0 && clear(front + frontFace * step, r, 20000.0))
                        shine += face * panels * (0.028 + 0.22 * pow(1.0 - saturate(dot(s.n, v)), 5.0));
                }
                // Light through thin flesh from the far side, such as an ear against the sun. Its own short
                // way through the flesh towards the sun tells how thick it is there.
                if (skin && first && any(glow > 0.0)) {
                    // OpenGL knows the colour of it. A ray says whether the sun reaches the far side.
                    const float2 r_ = rolled(dice);
                    const float3 x = brushAxis(u.sun);
                    const float h = u.sunCap * r_.x, t = 2.0 * PI * r_.y;
                    const float3 d = (1.0 - h) * u.sun + sqrt(h * (2.0 - h)) * (cos(t) * x + sin(t) * cross(u.sun, x));
                    const float3 inner = from - s.face * (2.0 * step);
                    const Met hit = meet(inner, d, 0.02, SKIN);
                    if (clear(inner + d * (hit.found ? hit.distance + 4.0 * step : 0.0), d, 20000.0))
                        lights += shown.a * glow;
                }
                // Then on, as the surface sends it.
                if (both) {
                    if (polished) { face *= 1.0 / often; to.body = float3(0.0); often = 1.0; p = front + frontFace * step; from = front; m = s.n; s.face = frontFace; }
                    else { face *= spreads * (1.0 / (1.0 - often)); to.face = float3(0.0); to.more = float3(0.0); often = 0.0; }
                }
                const float2 r_ = rolled(dice);
                if (first && s.kind == K_EYE && which.y >= often) { meets = FAR; wet = true; }     // its light from all around
                had = first && s.kind == K_MOUTH;
                if (which.y < often) {
                    l = reflect(way, grain(m, v, to.wide, r_));
                    if (dot(l, m) <= 0.0) break;
                    spread += 0.25 * to.wide;
                } else {
                    const float3 x = brushAxis(m);
                    const float t = 2.0 * PI * r_.y, side = rolled(dice).x < to.thin ? -1.0 : 1.0;
                    l = side * (m * sqrt(1.0 - r_.x) + sqrt(r_.x) * (cos(t) * x + sin(t) * cross(m, x)));
                    spread = max(spread, 0.05);
                }
                const Sent g = sends(to, m, v, l, often);
                if (!(g.chance > 1e-9)) break;
                chance = g.chance;
                const float3 a = g.body / (PI * chance), b = g.face / (PI * chance);
                if (first) { body = face * a; face = face * b; } else { body *= a + b; face *= a + b; }
                // A bump cannot send light through the face it lies on.
                if (dot(m, l) * dot(l, s.face) <= 0.0) break;
                if (dot(m, l) < 0.0) p -= 2.0 * step * s.face;
                origin = from + s.face * step; run = 0.0; turned = true;
            }
            if (turn > 2u) {
                const float3 both = max(body, face);
                const float stay = min(0.95, max(both.r, max(both.g, both.b)));
                if (!(stay > 0.0) || rolled(dice).x >= stay) break;
                body /= stay; face /= stay;
            }
            way = l;
            Met met = meet(p, way, 20000.0, meets);
            at = met;
            const float along = met.found ? met.distance : 20000.0;
            // Lamps that the path runs into after a bounce or a mirror. What they give the body of an eye is added above,
            // and what they give teeth and gums core.glsl draws.
            if (turned && meets != FAR && !had) for (uint i = 0u; i < u.lamps; ++i) {
                const Lamp now = lampList[i];
                if (shines && lampsOwn(now, p)) continue;
                float cosine;
                const float t = lampMet(now, p, way, cosine);
                if (t > 0.0 && t < along) {
                    const float asks = lampChance(now, (run + t) * (run + t), cosine);
                    float3 light = lampRadiance(now, way) * (chance > 0.0 ? chance / (chance + asks) : 1.0) * (eyed ? EYE_LAMP : 1.0);
                    // What the clear front of an eye mirrors is kept as it comes, noise is never taken out of it. A small
                    // bright lamp that lies off its mirror way is met by a path or two of them all, through the grain,
                    // and would stand out as a dot by the lid. A lamp that the eye truly mirrors stays whole.
                    const float3 back = face * light;
                    float whole = 1.0;
                    if (eyed && !rested) {
                        const float3 to = 0.5 * (now.from.xyz + now.to.xyz) - p;
                        const float wide_ = (max(now.from.w, 0.001) + 0.5 * length(now.to.xyz - now.from.xyz)) / max(length(to), 1e-3);
                        if (dot(aim, normalize(to)) < cos(min(1.5, asin(min(1.0, wide_)) + 0.03)))
                            whole = min(1.0, 0.1 * u.most / max(brightness(back), 1e-6));
                    }
                    soft += body * warmed(light, wet); if (rested) shine += back; else lights += back * whole;
                }
            }
            // The clear front of an eye mirrors what is around it smeared, as core.glsl does, or the edge of a floor
            // cut a line across the pupil and a lid or a nose drew shapes on the white. Lamps and panels stay sharp in
            // it, met above, and the sun is the catch light core.glsl paints.
            if (eyed) {
                if (!met.found) lights += face * max(lookUp(envShiny, way) - lookUp(env, way), float3(0.0)) * EYE_SKY;
                const float2 r_ = rolled(dice);
                const float3 x = brushAxis(way), y = cross(way, x);
                way = normalize(way + EYE_BLUR * sqrt(r_.x) * (cos(2.0 * PI * r_.y) * x + sin(2.0 * PI * r_.y) * y));
                met = meet(p, way, 20000.0, SEEN);
                at = met;
            }
            if (!met.found) {
                if (eyed) { lights += face * lookUp(env, way) * EYE_SKY; break; }
                float3 plain = lookUp(env, way), shiny = lookUp(envShiny, way);
                // Once a path has rested on a surface the sky is its light, and lights by the ambient of the shot, as on
                // the Mac. A ground below it has the ambient already; under the sky of the shot there is none. Studio panels light a portrait by themselves,
                // and the white of an eye would stand out against the face.
                if (rested && u.panelled == 0u && w.w != K_EYE) {
                    const float3 more = plain * (u.lift - 1.0) * lerp(smoothstep(-0.06, 0.06, way.z), 1.0, u.openSky);
                    plain = max(plain + more, float3(0.0)); shiny = max(shiny + more, float3(0.0));
                }
                const float3 disc = sunDisc(way, chance);
                // Teeth and gums mirror the sun and lamps, as core.glsl has them, and not what lies around: in the
                // narrow grooves between teeth that mirror drew bright stripes.
                soft += body * warmed(plain + (wet && turn == 0u ? float3(0.0) : disc), wet); if (rested) shine += face * ((w.w == K_MOUTH ? float3(0.0) : shiny) + disc); else lights += face * (shiny + disc);
                break;
            }
            run += met.distance; total += met.distance;
            cone += spread * met.distance;
            p += way * met.distance;
            s = stopAt(met);
            shines = any(s.own > 0.0);
            const float3 light = s.own; // what glows is met only along paths, so it counts whole
            soft += body * warmed(light, wet); if (rested) shine += face * light; else lights += face * light;
        }
    }
    // A number that is none would stay for ever.
    if (!all(isfinite(soft + shine + lights))) { soft = float3(0.0); shine = float3(0.0); lights = float3(0.0); }
    // One path may light its dot by so much and no more, or it stands out as a spark.
    soft *= min(1.0, u.most / max(brightness(soft), 1e-6)); shine *= min(1.0, u.most / max(brightness(shine), 1e-6));
    const bool begins = u.pathIndex == 0u;
    const float a = brightness(soft), b = brightness(shine);
    const float even = (u.pathIndex & 1u) != 0u ? 0.0 : 1.0;          // half of the paths once more, for settle
    const float4 adds[8] = {
        float4(soft, a * a), float4(shine, b * b), float4(tint, seen), float4(glint, coarse), like,
        float4(lights, 1.0), float4(soft * even, through), float4(shine * even, 0.0) };
    for (uint k = 0u; k < 8u; ++k) sums[at_ * 8u + k] = begins ? adds[k] : sums[at_ * 8u + k] + adds[k];
}

// --- what noise is left is taken out of the light alone. The colours come back afterwards, so no texture is lost.
// The paths are kept as two halves, and each tells which places the other may share light with, so that no noise
// judges itself. Then places ever further off that lie on the same face share their light, and at last all is put
// together. The longer the exposure, the less there is to share. (coreSettle of Paths.metal)

float4 sumAt(int2 q, uint k) { return sums[(uint(q.y) * u.width + uint(q.x)) * 8u + k]; }
float4 fromAt(int2 q, uint k) { return from4[(uint(q.y) * u.width + uint(q.x)) * 4u + k]; }

// The haze between the eye and a surface, laid on the shown values as core.glsl lays it. Laid on the light it
// would lift what is dark far more than without paths.
float3 hazed(float3 light, int2 at, float n) {
    const float seen = sumAt(at, 2).w, far = sumAt(at, 4).w;
    if (!(u.fog > 0.0 && seen > 0.0)) return light;
    const float through = exp(-u.fog * far / seen);
    const float3 shown = pow(max(light, float3(0.0)), float3(1.0 / 2.2)), haze = pow(max(u.fogColor, float3(0.0)), float3(1.0 / 2.2));
    return lerp(light, pow(lerp(haze, shown, through), float3(2.2)), saturate(seen / n));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void settle(uint3 spot : SV_DispatchThreadID) {
    const uint2 pxl = uint2(spot.x, spot.y + u.row);
    if (pxl.x >= u.width || pxl.y >= u.height) return;
    const int2 p = int2(pxl);
    const uint here4 = (pxl.y * u.width + pxl.x) * 4u;
    const float n = float(u.settlePaths), one = ceil(0.5 * n), other = n - one;
    const int2 end = int2(u.width, u.height) - 1;
    const float4 tint = sumAt(p, 2) / n, glint = sumAt(p, 3) / n;
    const float3 inks[2] = { max(tint.rgb, float3(0.02 * brightness(tint.rgb) + 1e-6)), max(glint.rgb, float3(0.02 * brightness(glint.rgb) + 1e-6)) };
    const float much[2] = { brightness(tint.rgb), brightness(glint.rgb) };
    if (u.settleStep == 0u) {
        for (uint k = 0u; k < 2u; ++k) {
            const float4 all_ = sumAt(p, k), half_ = sumAt(p, k + 6u);
            const float mean = brightness(all_.rgb) / n, variance = max(0.0, all_.w / n - mean * mean);
            for (uint h = 0u; h < 2u; ++h) {
                const float count = h != 0u ? other : one;
                const float off = sqrt(variance / max(count, 1.0)) / max(much[k], 1e-5);
                const float3 light = (h != 0u ? all_.rgb - half_.rgb : half_.rgb) / max(count, 1.0);
                // A negative deviation means there was no ink to measure this light by.
                to4[here4 + k + 2u * h] = much[k] > 1e-5 && count > 0.0 ? min(float4(light / inks[k], off), float4(60000.0)) : float4(0, 0, 0, -1);
            }
        }
        return;
    }
    if (u.settleStep == 7u) {
        const float4 light = sumAt(p, 5) / n;
        float3 out_ = light.rgb;
        for (uint k = 0u; k < 2u; ++k)
            // Where a colour is too dark to divide by, what was measured stays.
            out_ += much[k] > 1e-5 && other > 0.0 ? ((one * fromAt(p, k).rgb + other * fromAt(p, k + 2u).rgb) / n) * inks[k] : sumAt(p, k).rgb / n;
        // A dot at the edge of a figure holds the figure's light in part only, the rest of it is left black here.
        // The haze lies on the figure's own light, and what comes after needs the part to take it as the eye does.
        const float seen = tint.w;
        const float3 laid = seen > 0.0 ? hazed(out_ / seen, p, seen * n) * seen : out_;
        image[pxl.y * u.width + pxl.x] = float4(clamp(laid, float3(0.0), float3(65000.0)), saturate(seen));
        return;
    }
    const float4 here = sumAt(p, 4) / n;
    float4 now[4];
    for (uint k = 0u; k < 4u; ++k) now[k] = fromAt(p, k);
    if (here.w <= 0.0) { for (uint k = 0u; k < 4u; ++k) to4[here4 + k] = now[k]; return; }
    const float3 facing = normalize(here.xyz + 1e-9);
    const float via = sumAt(p, 6).w / n;                             // how much of it is seen in a mirror
    float2 slope = float2(0.0);
    // A dot that holds two surfaces is like neither. It may share with whatever is right beside it.
    float mixed = smoothstep(0.1, 0.25, 1.0 - length(here.xyz));
    for (int a = 0; a < 2; ++a) {
        const int2 step = a != 0 ? int2(0, 1) : int2(1, 0);
        const float x = sumAt(min(p + step, end), 4).w / n - here.w, y = here.w - sumAt(max(p - step, int2(0)), 4).w / n;
        slope[a] = abs(x) < abs(y) ? x : y;
        mixed = max(mixed, smoothstep(0.4, 0.8, abs(x - y) / (abs(x) + abs(y) + 1e-9)) * smoothstep(0.002, 0.008, abs(slope[a]) / here.w));
    }
    mixed *= u.settleStep < 3u ? 1.0 : 0.0;
    float4 spread = float4(0.0), bright, mass = float4(0.0);
    const int stride = 1 << (u.settleStep - 1u);
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        const int2 q = clamp(p + int2(x, y), int2(0), end);
        const float w = (x != 0 ? 0.5 : 1.0) * (y != 0 ? 0.5 : 1.0);
        for (uint k = 0u; k < 4u; ++k) {
            const float off = fromAt(q, k).w;
            if (off >= 0.0) { spread[k] += w * off * off; mass[k] += w; }
        }
    }
    spread /= max(mass, float4(1e-6));
    for (uint k = 0u; k < 4u; ++k) bright[k] = brightness(now[k].rgb);
    // The smoother it is, the less of its shine it shares, and the less its face may turn.
    const float coarse = glint.w / max(tint.w, 1e-3), wide = lerp(0.7, 40.0, smoothstep(0.08, 0.5, coarse)), strict = clamp(12.0 / (coarse * coarse * coarse * coarse + 1e-4), 64.0, 4000.0);
    float4 sum[4] = { float4(0.0), float4(0.0), float4(0.0), float4(0.0) }, all_ = float4(0.0);
    const float tap[3] = { 1.0, 0.6666667, 0.1666667 };
    for (int y = -2; y <= 2; ++y) for (int x = -2; x <= 2; ++x) {
        const int2 d = int2(x, y) * stride, q = p + d;
        if (any(q < 0) || any(q > end)) continue;
        const float4 there = sumAt(q, 4) / n;
        if (there.w <= 0.0) continue;
        const float2 t = float2(there.w, sumAt(q, 6).w / n);
        const float off = abs(t.x - here.w - dot(slope, float2(d))) / ((0.004 + 0.1 * via) * here.w + 0.6 * length(slope * float2(d))) * (1.0 - 0.95 * mixed) + 8.0 * abs(t.y - via);
        const float same = tap[abs(x)] * tap[abs(y)] * exp(-off), turned = saturate(dot(facing, normalize(there.xyz + 1e-9)));
        const float2 w = same * pow(float2(turned), float2(64.0, strict) * (1.0 - 0.9 * max(via, mixed))) * float2(1.0, exp(-dot(float2(d), float2(d)) / (2.0 * wide * wide)));
        float4 a[4], farOff;
        for (uint k = 0u; k < 4u; ++k) { a[k] = fromAt(q, k); farOff[k] = brightness(a[k].rgb) - bright[k]; farOff[k] = farOff[k] * farOff[k] / (4.0 * (spread[k] + a[k].w * a[k].w) + 1e-9); }
        // What is likely by one half is let in for the other.
        const float4 share = w.xyxy * exp(-farOff.zwxy) * float2(a[0].w >= 0.0 ? 1.0 : 0.0, a[1].w >= 0.0 ? 1.0 : 0.0).xyxy;
        for (uint k = 0u; k < 4u; ++k) sum[k] += float4(a[k].rgb * share[k], a[k].w * a[k].w * share[k] * share[k]);
        all_ += share;
    }
    for (uint k = 0u; k < 4u; ++k)
        to4[here4 + k] = now[k].w >= 0.0 && all_[k] > 0.0 ? float4(sum[k].rgb / all_[k], sqrt(sum[k].w) / all_[k]) : now[k];
}

// --- the G-buffer as OpenGL packed it, taken apart

struct Taken { uint first, count, moved; float3 shift; };
uniform Taken t;
StructuredBuffer<uint4> drawn;          // its layers one after another
RWStructuredBuffer<uint4> taken;        // one of them, where `walk` reads it

// One layer, bit for bit. With `moved`, the places of surfaces move by `shift`.
[shader("compute")]
[numthreads(64, 1, 1)]
void take(uint3 id : SV_DispatchThreadID) {
    if (id.x >= t.count) return;
    uint4 v = drawn[t.first + id.x];
    if (t.moved != 0u && asfloat(v.w) > 0.0)
        v.xyz = asuint(asfloat(v.xyz) + t.shift);
    taken[id.x] = v;
}
