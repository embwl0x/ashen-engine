// Ashen on Linux: ray queries in place of the screen-space passes of lighting=gi, and soft shadows.
//
// OpenGL draws the picture as it does for gi. For every dot this follows rays through the whole scene, also
// past the edges of the picture and behind the camera, and writes what ao.frag, gi.frag and ssr.frag write,
// with the same sums. compose.frag, the planar water mirror, hooks, fog and the finish stay as they are.
// Where a ray meets something that the picture shows, it takes the colour of the picture. Elsewhere it takes
// the plain colour of the part, lit by the sun, the lamps and the sky. The first surface a ray meets keeps the sky
// light it is drawn with, as with the Mac's traced picture. From there the path goes on to further surfaces and adds
// what the sun, the lamps and glowing parts give them, so that a room is lit by all that bounces in it.

static const float PI = 3.14159265358979;

struct Params {
    float4 local[4];    // rows of the camera, from places about its origin to clip space
    float4 back[4];     // rows of its inverse
    float3 eye;         // about the origin of the camera
    uint width;
    float3 shift;       // from the origin of the camera to the origin of the scene
    uint height;
    float3 sun;         // towards the sun
    float power;        // of the sun
    float3 light;       // its colour
    float ambient;
    uint first;         // number of the first ray of this subframe
    uint rays;          // to all around, for each dot
    float3 area;        // a round lamp that stands in the sun's place, about the origin of the camera
    float radius;       // of it, zero for the sun
    uint lamps, row, mirrored;
    float soft;         // half the width of the sun in the sky, radians
    uint natural;       // the sky is that of a place and time, and lights surfaces as core.glsl has it then:
    float3 ground;      // light off the ground,
    float3 up;          // light of the dome above,
    float3 beam;        // and the sun through the air
    float night;        // how far a town has its lights on, as cityNight of core.glsl has it
    float cloud;        // what its clouds leave of the sun about the place of the shot
    float water;        // the height of the water that the shot is under, zero for none
    float seconds;      // which its waves have run
    float3 world;       // the origin of the camera in the world
    float snow;         // how much lies, as climate.w of core.glsl
    float level;        // of the lowest water with waves, about the origin of the camera, far below all without any
    float trough;       // how far below it the trough of a wave can lie
    float4 along;       // where a river lies: a direction, its middle along it and half its length, about the camera,
    float4 across;      // and the same across. Both hold every place for open water.
    float openSky;      // 1 where the sky of the shot is all the light from around: see engine.open_sky
    float3 horizon;     // its colour level with the eye and below,
    float3 zenith;      // and overhead, both as they show
};
uniform Params u;

struct Lamp { float4 from; float4 to; float4 energy; float4 aim; }; // as CoreLamp of core.glsl

RaytracingAccelerationStructure scene;
StructuredBuffer<float4> positions;   // about the origin of the scene, w = metal, or -1 for water and wet floors
StructuredBuffer<float4> colours;     // linear base colour, w = light of its own
StructuredBuffer<uint> corners;       // three for every triangle
StructuredBuffer<Lamp> lampList;      // about the origin of the camera
StructuredBuffer<float4> drawn;       // four layers of the picture, rows from the bottom up: light without fog and
                                      // depth; normal and roughness; colour and metalness; sky light and mirror
RWStructuredBuffer<uint2> around;     // half floats: bounced light, and how much is open
RWStructuredBuffer<uint2> seen;       // half floats: what a mirror meets, and for what share of rays
RWStructuredBuffer<float> shade;      // the share of the sun, or of the round lamp, that a dot sees

// How many surfaces light from all around is followed over. From the third on, a ray that carries little goes on
// by chance, and carries the more for it.
static const uint BOUNCES = 8u;

// Masks of the two halves of the scene. Every ray meets both, a shadow ray only what casts.
static const uint CASTS = 1u;

uint hashed(uint v) {
    v = v * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

// A pattern of its own for every dot, moved on by each ray of the exposure. The further surfaces of a path move on
// by steps of their own; with those of the first one they would cover only part of all paths, and leave grain.
float2 scattered(uint dot_, uint index, uint use) {
    const uint a = hashed(dot_ ^ hashed(use)), b = hashed(a);
    const float2 step_ = use < 8u ? float2(0.7548777, 0.5698403)
        : frac(sqrt(float2(float(use) - 5.0, float(use) + 7.0)) * 1.6180339);
    return frac(float2(a, b) / 4294967296.0 + float(index) * step_);
}

float4 layer(uint at, uint k) { return drawn[k * u.width * u.height + at]; }

float3 placeAt(float2 dot_, float depth) {
    const float4 q = float4(dot_ / float2(u.width, u.height) * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    const float4 p = float4(dot(u.back[0], q), dot(u.back[1], q), dot(u.back[2], q), dot(u.back[3], q));
    return p.xyz / p.w;
}


struct Met { bool found; float distance; uint triangle; float2 uv; };


// A dot in the trough of a wave lies under the sheet that stands for the water. Rays start from the sheet there, or they
// would see what the water hides. A river hides nothing beside its channel, nor what lies deeper than a trough.
float3 atop(float3 at) {
    const float2 off = abs(float2(dot(u.along.xy, at.xy) - u.along.z, dot(u.across.xy, at.xy) - u.across.z));
    if (u.eye.z <= u.level || u.level - at.z > u.trough || off.x > u.along.w || off.y > u.across.w) return at;
    return float3(at.xy, max(at.z, u.level + 0.002));
}

Met meet(float3 from, float3 dir, float far) {
    RayDesc ray;
    ray.Origin = from + u.shift; ray.Direction = dir; ray.TMin = 0.0; ray.TMax = far;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    q.Proceed();
    Met m = { false, far, 0u, float2(0.0) };
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        m.found = true;
        m.distance = q.CommittedRayT();
        m.triangle = q.CommittedInstanceID() + q.CommittedPrimitiveIndex();    // the ID is the first triangle
        m.uv = q.CommittedTriangleBarycentrics();
    }
    return m;
}

bool clear(float3 from, float3 dir, float far) {
    RayDesc ray;
    ray.Origin = from + u.shift; ray.Direction = dir; ray.TMin = 0.0; ray.TMax = far;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, CASTS, ray);
    q.Proceed();
    return q.CommittedStatus() != COMMITTED_TRIANGLE_HIT;
}

// What of a natural sky's sun reaches a place: clouds shade it, and water above takes of it and gathers it in
// waves, as coreWaterBeam of core.glsl has it. What the picture shows has this already.
float3 sunThere(float3 p) {
    if (u.natural == 0u) return float3(1.0);
    const float3 at = p + u.world;
    if (u.water <= 0.0 || at.z >= u.water) return float3(u.cloud);
    const float deep = u.water - at.z, t = u.seconds;
    const float2 q = at.xy + deep * u.sun.xy + 0.17 * t;
    const float a = sin(4.0 * q.x + sin(5.0 * q.y - t)) + sin(3.7 * q.y + 1.7 * sin(q.x * 3.0 + t));
    return u.cloud * exp(-deep * float3(0.21, 0.055, 0.032)) * (0.64 + 2.2 * exp(-18.0 * a * a));
}

// The sun and the lamps on a place the picture does not show. One lamp is asked, for all of them.
float3 lit(float3 p, float3 n, float pick) {
    float3 sum = float3(0.0);
    float3 way = u.sun, energy = u.power * u.light;
    float far = 1e4;
    if (u.radius > 0.0) {
        const float3 to = u.area - p;
        const float d2 = dot(to, to);
        way = to * rsqrt(max(d2, 1e-10));
        energy /= max(0.01, d2 + u.radius * u.radius);
        far = max(0.0, sqrt(d2) - u.radius);
    } else {
        energy *= sunThere(p);
    }
    const float facing = dot(n, way);
    if (facing > 0.0 && any(energy > 0.0) && clear(p, way, far)) sum += energy * facing;
    if (u.lamps > 0u) {
        const Lamp l = lampList[min(uint(pick * float(u.lamps)), u.lamps - 1u)];
        const float3 to = 0.5 * (l.from.xyz + l.to.xyz) - p;
        const float d2 = dot(to, to), away = sqrt(d2);
        const float3 d = to / max(away, 1e-5);
        float inside = 1.0;
        if (l.aim.w > -1.0) {
            const float c = -dot(d, l.aim.xyz), e = 1.0 - l.aim.w;
            inside = smoothstep(l.aim.w, l.aim.w + 0.45 * e, c) * (0.55 + 0.45 * smoothstep(l.aim.w, 1.0, c));
        }
        const float share = saturate(dot(n, d)) * inside;
        if (share > 0.0 && clear(p, d, max(0.0, away - l.from.w - 0.002)))
            sum += l.energy.rgb * (share * float(u.lamps) / max(0.01, d2 + l.from.w * l.from.w));
    }
    return sum;
}

// What a ray finds where it arrived: the colour it brings, and how a path goes on from there.
struct Found {
    float3 colour;      // lit by the sun, the lamps, the sky light of the place and light of its own
    float3 around;      // of that, the sky light of the place, which the further surfaces of a path leave out
    float3 guess;       // and of that, what stands for the sky of the shot as if nothing closed the place in
    float3 base;        // the share of light from all around that the place sends on
    float3 at, normal;
    float metal;        // below zero: water or a wet floor that the picture does not show
};

// The sky of a shot without the sky of a place, as pathSky of the Mac gives it to a path that has left a surface.
float3 shotSky(float3 dir) {
    const float3 shown = lerp(u.horizon, u.zenith, pow(saturate(dir.z), 0.58));
    return pow(max(shown, float3(0.0)), float3(2.2)) * (u.ambient / 0.39);
}

// About what of that sky reaches a face turned as `n`: the share of the whole dome for one that faces up, of its rim
// for one that faces down.
float3 shotAround(float3 n) {
    return lerp(shotSky(float3(1.0, 0.0, 0.0)), shotSky(float3(0.77, 0.0, 0.64)), 0.5 + 0.5 * n.z);
}

// A ray that meets nothing has the sky of the shot, or else leaves the dot what it was drawn with.
void missed(float3 dir, inout float3 sum, inout float sky) {
    sum += u.openSky * shotSky(dir);
    sky += 1.0 - u.openSky;
}

// Their mirrored view is drawn by OpenGL alone, so water off screen has no colour to give.
Found brought(float3 from, float3 dir, Met met, float pick) {
    const uint3 i = uint3(corners[3 * met.triangle], corners[3 * met.triangle + 1], corners[3 * met.triangle + 2]);
    const float3 w = float3(1.0 - met.uv.x - met.uv.y, met.uv);
    const float metal = w.x * positions[i.x].w + w.y * positions[i.y].w + w.z * positions[i.z].w;
    const float3 q = from + dir * met.distance;
    const float3 a = positions[i.x].xyz, b = positions[i.y].xyz, c = positions[i.z].xyz;
    float3 n = normalize(cross(b - a, c - a));
    if (!(dot(n, n) > 0.5)) n = -dir;
    if (dot(n, dir) > 0.0) n = -n;
    Found f = { float3(0.0), float3(0.0), float3(0.0), float3(0.0), q, n, max(metal, 0.0) };
    // What the picture shows there has its patterns, its own light and its shadows.
    // A sheet of water stands for waves, which the picture has higher or lower than the sheet: there the ray is
    // followed on to the height of what the picture shows.
    const bool water = metal < -1.5;
    float3 s = q;
    // Snow lies on what faces up: the picture shows it there, a little above the surface rays meet.
    const float lying = !water && u.snow > 0.01 ? smoothstep(0.08, 0.52, n.z) * min(u.snow, 1.45) : 0.0;
    if (lying > 0.0) s = dir.z < -0.05 ? q + dir * (0.052 * lying / dir.z) : q + float3(0.0, 0.0, 0.052 * lying);
    for (uint step_ = 0u; step_ < (water ? 4u : 1u); ++step_) {
        const float4 h = float4(s, 1.0);
        const float4 clip = float4(dot(u.local[0], h), dot(u.local[1], h), dot(u.local[2], h), dot(u.local[3], h));
        if (!(clip.w > 0.0)) break;
        const float2 uv = clip.xy / clip.w * 0.5 + 0.5;
        if (!(all(uv >= 0.0) && all(uv < 1.0))) break;
        const int2 k = int2(uv * float2(u.width, u.height));
        const uint at = uint(k.y) * u.width + uint(k.x);
        const float depth = layer(at, 0).w;
        if (!(depth < 1.0)) break;
        const float3 shown = placeAt(float2(k) + 0.5, depth);
        if (length(shown - s) < (water ? 4.0 : 1.0) * (0.004 + 0.008 * length(s - u.eye)) + 0.02 * lying) {
            const float4 drawnColour = layer(at, 2);
            // A rare dot of a figure's surface comes out far below nothing. A ray must not carry that on.
            f.colour = max(layer(at, 0).rgb, float3(0.0));
            f.around = clamp(layer(at, 3).rgb, float3(0.0), f.colour);
            f.base = saturate(drawnColour.rgb * (1.0 - drawnColour.a));
            // The fill it was drawn with does not know the sky of the shot. It gives way to what that sky gives, as
            // off screen, or a mirror shows another floor than the one beside it. Water has no such fill: what it shows
            // is the sky it mirrors.
            if (u.openSky > 0.0 && !water) {
                f.colour -= f.around;
                f.around = f.guess = f.base * shotAround(n);
                f.colour += f.around;
            }
            return f;
        }
        if (!water || !(dir.z < -0.01)) break;
        const float far = (shown.z - from.z) / dir.z;
        if (!(far > 0.0)) break;
        s = from + dir * far;
    }
    if (metal < 0.0) { f.metal = -1.0; return f; }
    float4 colour = w.x * colours[i.x] + w.y * colours[i.y] + w.z * colours[i.z];
    // Off screen it is as white as core.glsl makes what snow covers.
    if (lying > 0.0) colour.rgb = lerp(colour.rgb, float3(0.70, 0.74, 0.80), smoothstep(0.0, 0.4, u.snow) * smoothstep(0.33, 0.68, n.z));
    const float3 sky = lerp(float3(0.50, 0.43, 0.39), float3(0.81, 0.94, 1.13), 0.5 + 0.5 * n.z);
    if (u.natural != 0u) {
        const float3 down = 0.17 * (u.up + u.beam * sunThere(q) * saturate(u.sun.z));
        f.around = colour.rgb * (1.0 - max(metal, 0.0)) *
                   (u.ground * (0.5 - 0.5 * n.z) + lerp(down, u.up, 0.5 + 0.5 * n.z) * (u.ambient / 0.39));
    } else {
        f.around = colour.rgb * u.ambient * sky;
        if (u.openSky > 0.0) f.around = f.guess = colour.rgb * shotAround(n);
    }
    const float shines = colour.w < 0.0 ? -colour.w * (0.09 + u.night) : colour.w;      // below zero: by night
    f.colour = f.around + colour.rgb * (lit(q + n * (0.001 + 0.001 * met.distance), n, pick) + shines);
    f.base = saturate(colour.rgb * (1.0 - metal));
    return f;
}

void brush(float3 n, out float3 x, out float3 y) {
    x = normalize(cross(abs(n.z) < 0.9 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0), n));
    y = cross(n, x);
}

// A way over a surface, the more often the nearer to straight out of it.
float3 over(float3 n, float2 two) {
    float3 x, y;
    brush(n, x, y);
    const float r = sqrt(two.x), a = 2.0 * PI * two.y;
    return x * (r * cos(a)) + y * (r * sin(a)) + n * sqrt(max(0.0, 1.0 - two.x));
}

uint2 halves(float4 v) {
    const uint4 h = f32tof16(min(v, float4(65000.0)));
    return uint2(h.x | (h.y << 16), h.z | (h.w << 16));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void walk(uint3 spot : SV_DispatchThreadID) {
    const uint2 pixel = uint2(spot.x, spot.y + u.row);
    if (pixel.x >= u.width || pixel.y >= u.height) return;
    const uint at = pixel.y * u.width + pixel.x;
    around[at] = halves(float4(0.0, 0.0, 0.0, 1.0));
    seen[at] = halves(float4(0.0));
    const float depth = layer(at, 0).w;
    const float4 normal = layer(at, 1);
    if (depth >= 1.0 || normal.w < 0.0) return;
    const float3 p = placeAt(float2(pixel) + 0.5, depth);
    const float3 n = normalize(normal.xyz);
    const float3 v = normalize(u.eye - p);
    const float distance = length(u.eye - p);
    const float off = 0.0002 + 0.001 * distance;
    float3 x, y;
    brush(n, x, y);
    // Light from all around. The rays themselves find what closes the sky, so nothing is darkened for it a second
    // time, as ambient occlusion beside them would.
    float3 sum = float3(0.0);
    float sky = 0.0;
    for (uint i = 0u; i < u.rays; ++i) {
        const float2 two = scattered(at, u.first + i, 1u), other = scattered(at, u.first + i, 2u);
        const float3 d = over(n, two);
        Met met = meet(atop(p + n * off), d, 1e4);
        if (!met.found) { missed(d, sum, sky); continue; }
        Found found = brought(atop(p + n * off), d, met, other.y);
        if (found.metal < 0.0) { missed(d, sum, sky); continue; }
        // Metal sends light one way, so little of it comes from there.
        float3 got = float3(0.0), part = float3(1.0 - 0.82 * found.metal);
        for (uint deep = 1u;; ++deep) {
            got += part * (found.colour - (deep == 1u ? found.guess : found.around));
            if (deep >= BOUNCES || max(found.base.r, max(found.base.g, found.base.b)) <= 0.0) break;
            part *= found.base;
            const float2 next = scattered(at, u.first + i, 8u + 2u * deep), chance = scattered(at, u.first + i, 9u + 2u * deep);
            if (deep >= 2u) {
                const float go = min(1.0, max(part.r, max(part.g, part.b)));
                if (chance.x >= go) break;
                part /= go;
            }
            const float3 from = found.at + found.normal * (0.001 + 0.001 * met.distance), way = over(found.normal, next);
            met = meet(from, way, 1e4);
            if (met.found) found = brought(from, way, met, chance.y);
            if (!met.found || found.metal < 0.0) {
                // The sky of the shot comes by the path itself, as on the Mac: what a hit is drawn with knows nothing
                // of what closes it in.
                got += part * u.openSky * shotSky(way);
                break;
            }
        }
        // A single bright dot would stay as grain.
        sum += got * min(1.0, 6.0 / max(max(got.r, max(got.g, got.b)), 1e-4));
    }
    // Under a sky of a place or panels, where a ray finds no surface the dot keeps the sky light it was drawn with, so
    // that in the open the picture is that of the raster. compose.frag takes 0.82 of that light away and puts the colour times this in its place.
    const float4 colour = layer(at, 2);
    const float3 takes = max(colour.rgb * (1.0 - colour.a), float3(0.004));
    // Under the sky of the shot the rays have the sky itself, and nothing of the drawn fill stays, the small floor
    // neither.
    const float3 kept = layer(at, 3).rgb * (0.82 * (sky / float(max(u.rays, 1u))) - 0.18 * u.openSky) / takes;
    // compose.frag multiplies by the colour. No surface throws back more light than reaches it, though the paint of a
    // town under snow says so: there its colour goes above one.
    around[at] = halves(float4(sum / float(max(u.rays, 1u)) / max(takes, float3(1.0)) + kept, 1.0));

    // What a mirror meets, for the surfaces that compose.frag asks it for.
    const float rough = normal.w;
    if (rough > 0.75 || layer(at, 3).w <= 0.0) return;
    const float wide = rough * rough;
    const uint count = wide < 0.01 ? 1u : clamp(u.mirrored, 1u, 64u);
    float3 got = float3(0.0);
    float hits = 0.0;
    for (uint i = 0u; i < count; ++i) {
        // The first ray of each subframe goes through another place of the spread.
        const float2 two = scattered(at, u.first / max(u.rays, 1u) * count + i, 3u);
        const float cosT = sqrt((1.0 - 0.96 * two.x) / (1.0 + (wide * wide - 1.0) * 0.96 * two.x));
        const float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        const float3 h = normalize(x * (sinT * cos(2.0 * PI * two.y)) + y * (sinT * sin(2.0 * PI * two.y)) + n * cosT);
        float3 d = reflect(-v, h);
        if (dot(d, n) <= 0.0) d = reflect(-v, n);
        const Met met = meet(atop(p + n * off), d, 1e4);
        if (!met.found) continue;
        const Found found = brought(atop(p + n * off), d, met, scattered(at, u.first + i, 4u).x);
        if (found.metal < 0.0) continue;    // compose.frag puts the sky or the ground there, as for gi
        got += found.colour;
        // What stands for the sky there knows nothing of what closes the place in: one more ray looks for a way out.
        if (any(found.guess > 0.0) && meet(found.at + found.normal * (0.001 + 0.001 * met.distance),
                                           over(found.normal, scattered(at, u.first + i, 6u)), 1e4).found)
            got -= found.guess;
        hits += 1.0;
    }
    seen[at] = halves(float4(got, hits) / float(count));
}

// The share of the sun's disc, or of the round lamp in its place, that each dot sees. core.glsl lights the
// dot with it where it would have looked into its shadow maps.
[shader("compute")]
[numthreads(8, 8, 1)]
void shadows(uint3 spot : SV_DispatchThreadID) {
    const uint2 pixel = uint2(spot.x, spot.y + u.row);
    if (pixel.x >= u.width || pixel.y >= u.height) return;
    const uint at = pixel.y * u.width + pixel.x;
    shade[at] = 1.0;
    const float depth = layer(at, 0).w;
    const float4 normal = layer(at, 1);
    if (depth >= 1.0 || normal.w < 0.0) return;
    const float3 p = placeAt(float2(pixel) + 0.5, depth);
    const float3 n = normalize(normal.xyz);
    const float off = 0.0002 + 0.001 * length(u.eye - p);
    const float3 from = p + n * off;
    const bool lamp = u.radius > 0.0;
    float3 way = u.sun;
    if (lamp) way = normalize(u.area - p);
    float3 x, y;
    brush(way, x, y);
    const float narrow = 1.0 - cos(u.soft);
    // Where the surface turns part of the light away, the angle of the light has already said so: the share is that of
    // the part above it, and every ray asks there. Seen along `way` the light is a disc, a lamp of its own radius and
    // the sun of the tangent of its softness, and the surface cuts it along a line `cut` from its middle towards `up`.
    const float rise = dot(way, n);
    const float3 lean = n - way * rise;
    const float across = length(lean);
    const float3 up = across > 1e-5 ? lean / across : x, side = cross(way, up);
    const float disc = lamp ? u.radius : tan(u.soft);
    const float height = lamp ? dot(u.area - from, n) : rise;
    const float cut = across > 1e-5 ? -height / across : height > 0.0 ? -disc : disc;
    const bool whole = cut <= -disc, none = !whole && cut >= disc;
    const float arc = whole || none ? 0.0 : acos(cut / disc);
    float sum = 0.0, over = 0.0, under = 0.0;
    for (uint i = 0u; i < u.rays; ++i) {
        const float2 two = scattered(at, u.first + i, 5u);
        const float a = 2.0 * PI * two.y;
        // A place on the part of the disc above the surface, every bit of it as likely as another.
        float2 q = float2(0.0);
        if (!whole && !none) {
            float low = 0.0, high = arc;
            const float share = two.x * (arc - sin(arc) * cos(arc));
            for (int k = 0; k < 20; ++k) {
                const float mid = 0.5 * (low + high);
                if (mid - sin(mid) * cos(mid) < share) low = mid;
                else high = mid;
            }
            q = disc * float2(cos(low), sin(low) * (2.0 * two.y - 1.0));
        }
        float3 d;
        float far = 1e4, part = 1.0;        // how much of the light this ray speaks for
        if (lamp) {
            const float3 spot = whole || none ? u.area + (x * cos(a) + y * sin(a)) * (u.radius * sqrt(two.x))
                                              : u.area + up * q.x + side * q.y;
            const float3 to = spot - from;
            const float away = length(to);
            d = to / max(away, 1e-5);
            far = max(0.0, away - 0.002);
        } else if (whole || none) {
            const float cosT = 1.0 - two.x * narrow, sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            d = way * cosT + (x * cos(a) + y * sin(a)) * sinT;
        } else {
            d = way + up * q.x + side * q.y;
            part = pow(1.0 + dot(q, q), -1.5);        // a place of the flat disc holds less sky towards its rim
            d = normalize(d);
        }
        // Where none of the light is above, rays ask from the far side whether anything stands there.
        if (!none) {
            over += part;
            if (clear(from, d, far)) sum += part;
        } else if (clear(p + d * off, d, far)) under += 1.0;
    }
    shade[at] = over > 0.0 ? sum / over : under / float(max(u.rays, 1u));
}
