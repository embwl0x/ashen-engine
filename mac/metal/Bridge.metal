// Ashen Reach 0.1.0rc6, Copyright 2026 Nick, Apache-2.0.
// Metal adaptation of Bridge/reach/shaders, ambient.py and passes.py.
// Shadow, colour and effect targets share the original bottom-up coordinate
// system. Only the final packed RGB image has its first row at the top.
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float4x4 vp, invVP;
    float4 eyeTime;
    float4x4 lightFar, lightNear;
    float4 sunCount;
    float4 fires[24];
    float4 screen;  // width, height, reciprocal width, reciprocal height
};

struct Plume { float4 source, extra; };
struct Hemisphere { float4x4 light; float4 direction; };
struct Vertex {
    packed_float3 position, normal;
    float2 uv;
    float material;
    packed_float3 tint;
};
struct Leaf {
    packed_float3 position;
    packed_float2 uv;
    float material;
};
struct Spark { float4 spawn, param; };

constexpr sampler stoneFilter(address::repeat, filter::linear, mip_filter::linear, max_anisotropy(8));
constexpr sampler leafFilter(address::repeat, filter::linear, mip_filter::linear, max_anisotropy(4));
constexpr sampler fieldFilter(address::repeat, filter::linear);
constexpr sampler shadowFilter(address::clamp_to_edge, filter::nearest);
constexpr sampler depthFilter(address::clamp_to_edge, filter::linear);
constexpr sampler bloomFilter(address::clamp_to_edge, filter::linear, mip_filter::linear);

inline float4 clipPosition(float4 p) {
    return float4(p.x, -p.y, (p.z + p.w) * 0.5f, p.w);
}

vertex float4 depthVS(uint id [[vertex_id]],
                      device const packed_float3 *positions [[buffer(0)]],
                      constant float4x4 &light [[buffer(1)]]) {
    return clipPosition(light * float4(float3(positions[id]), 1));
}

struct LeafOut {
    float4 position [[position]];
    float2 uv;
    int index [[flat]];
};

vertex LeafOut leafVS(uint id [[vertex_id]], device const Leaf *leaf [[buffer(0)]],
                      constant float4x4 &light [[buffer(1)]]) {
    LeafOut out;
    out.position = clipPosition(light * float4(float3(leaf[id].position), 1));
    out.uv = float2(leaf[id].uv);
    out.index = int(leaf[id].material + 0.5f) - 21;
    return out;
}

inline float2 leafCell(int index) {
    return float2(float(index % 2), index < 2 ? 1.f : 0.f);
}

fragment void leafFS(LeafOut v [[stage_in]], texture2d<float> leaves [[texture(10)]]) {
    if (leaves.sample(leafFilter, (leafCell(v.index) + v.uv) * 0.5f).a < 0.35f)
        discard_fragment();
}

// One dispatch per hemisphere direction. The first direction starts a fresh
// sum, so the visibility buffer never needs a CPU clear or a readback.
kernel void bakeAO(device const Vertex *mesh [[buffer(0)]],
                   constant Hemisphere &hemi [[buffer(1)]],
                   device float2 *sums [[buffer(2)]],
                   depth2d<float> shadow [[texture(0)]],
                   uint id [[thread_position_in_grid]]) {
    float3 n = float3(mesh[id].normal);
    float3 d = hemi.direction.xyz;
    float cosine = max(0.f, dot(n, d));
    float3 p = float3(mesh[id].position) + n * .095f + d * .035f;
    float3 uv = (hemi.light * float4(p, 1)).xyz * .5f + .5f;
    float visible = 1.f;
    if (all(uv > .002f) && all(uv < .998f))
        visible = step(uv.z - .00024f, shadow.sample(shadowFilter, uv.xy, level(0.f)));
    float2 term = float2(cosine * visible, cosine);
    sums[id] = hemi.direction.w == 0.f ? term : sums[id] + term;
}

struct ScreenOut {
    float4 position [[position]];
    float2 st;
};

vertex ScreenOut screenVS(uint id [[vertex_id]]) {
    float2 p = float2(float((id << 1) & 2), float(id & 2));
    return {clipPosition(float4(p * 2.f - 1.f, 0, 1)), p};
}

inline float2 skyUV(float3 d, float time) {
    float u = .50f + atan2(d.x, d.y) / 2.4f + time * .00052f;
    float v = clamp(.15f + asin(clamp(d.z, -1.f, 1.f)) / .99f, .018f, .985f);
    return float2(1.f - abs(fract(u * .5f) * 2.f - 1.f), v);
}

inline float3 eyeRay(float2 st, constant Uniforms &u) {
    float4 h = u.invVP * float4(st * 2.f - 1.f, .7f, 1);
    return normalize(h.xyz / h.w - u.eyeTime.xyz);
}

fragment float4 skyFS(ScreenOut v [[stage_in]], constant Uniforms &u [[buffer(1)]],
                      texture2d<float> sky [[texture(3)]]) {
    float3 d = eyeRay(v.st, u);
    float3 c = sky.sample(stoneFilter, skyUV(d, u.eyeTime.w)).rgb;
    float lum = dot(c, float3(.2126f, .7152f, .0722f));
    c = mix(float3(lum), c, .80f);
    return float4(pow(c, float3(2.27f)) * mix(1.12f, .83f, smoothstep(.12f, .68f, d.z)), 1);
}

struct WorldOut {
    float4 position [[position]];
    float3 pos, nrm, tint;
    float2 uv;
    float skyVisibility;
    int material [[flat]];
};

vertex WorldOut worldVS(uint id [[vertex_id]], device const Vertex *mesh [[buffer(0)]],
                        constant Uniforms &u [[buffer(1)]], device const float2 *ao [[buffer(2)]]) {
    WorldOut out;
    float3 pos = float3(mesh[id].position);
    float2 uv = mesh[id].uv;
    int m = int(mesh[id].material + .5f);
    float time = u.eyeTime.w;
    out.skyVisibility = 0.f;
    if (m == 15) {
        float t = uv.y;
        pos.x += t*t*(1.3f + .8f*sin(t*15.f + time*2.1f + pos.y*.3f))
                 + .14f*t*sin(uv.x*9.f + t*28.f - time*3.4f);
        pos.y += .14f*t*sin(t*22.f - time*2.8f);
    } else {
        float2 visibility = ao[id] + .35f;
        out.skyVisibility = clamp(visibility.x / visibility.y, .09f, 1.f);
        if (m >= 21) pos.x += uv.y*.058f*sin(time*1.29f + pos.y*.37f + pos.x*.29f);
        if (m == 20) {
            pos.y += uv.y*.37f*sin(time*2.7f + uv.y*6.8f + pos.x*1.7f);
            pos.x += uv.y*.18f*sin(time*3.1f + uv.y*7.f);
        }
        if (m == 13 || m == 19) pos.x += .044f*sin(time*1.6f + pos.y*.29f + pos.z*1.5f);
    }
    out.pos = pos;
    out.nrm = float3(mesh[id].normal);
    out.tint = float3(mesh[id].tint);
    out.uv = uv;
    out.material = m;
    out.position = clipPosition(u.vp * float4(pos, 1));
    return out;
}

inline float noise3(texture3d<float> field, float3 p) {
    return field.sample(fieldFilter, p * (1.f/64.f), level(0.f)).r;
}

inline float shadowPCF(depth2d<float> sm, float4 light, float bias, float softness) {
    float3 p = light.xyz / light.w * .5f + .5f;
    if (any(p < .001f) || any(p > .999f)) return 1.f;
    float2 texel = softness / float2(float(sm.get_width()), float(sm.get_height()));
    float sum = 0.f;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i)
            sum += step(p.z - bias, sm.sample(shadowFilter, p.xy + float2(float(i), float(j))*texel));
    return sum / 9.f;
}

inline float3 triMap(texture2d<float> tex, float3 p, float3 n) {
    float3 w = abs(n);
    w *= w*w*w*w;
    w /= max(.001f, w.x+w.y+w.z);
    return tex.sample(stoneFilter,p.yz).rgb*w.x + tex.sample(stoneFilter,p.xz).rgb*w.y
         + tex.sample(stoneFilter,p.xy).rgb*w.z;
}

fragment float4 worldFS(WorldOut v [[stage_in]], constant Uniforms &u [[buffer(1)]],
                        texture2d<float> masonry [[texture(0)]],
                        texture2d<float> cliff [[texture(1)]],
                        texture2d<float> facades [[texture(2)]],
                        texture2d<float> sky [[texture(3)]],
                        depth2d<float> shadowFar [[texture(4)]],
                        depth2d<float> shadowNear [[texture(5)]],
                        texture3d<float> field [[texture(6)]],
                        texture2d<float> slates [[texture(8)]],
                        texture2d<float> paving [[texture(9)]],
                        texture2d<float> leaves [[texture(10)]]) {
    float3 eye = u.eyeTime.xyz, sun = u.sunCount.xyz, pos = v.pos;
    float time = u.eyeTime.w;
    int fireCount = int(u.sunCount.w);
    float2 uv = v.uv;
    float3 V = normalize(eye-pos), N = normalize(v.nrm);
    if (dot(N,V) < 0.f) N = -N;
    float dist = length(eye-pos);
    float mottle = noise3(field,pos*.18f)*.7f + noise3(field,pos*.72f)*.3f;
    float3 tex;
    int m = v.material;
    float spec = 0.f;
    if (m == 0 || m == 1 || m == 16) {
        if (m == 16 || (m == 0 && N.z > .95f && pos.y < .4f && abs(pos.z-54.f) < .04f)) {
            tex = paving.sample(stoneFilter, pos.xy/4.6f).rgb*.87f;
        } else {
            tex = triMap(masonry,pos/(m == 1 ? 2.4f : 4.4f),N);
            tex *= m == 1 ? float3(1.19f,1.12f,.98f) : float3(1.02f,.99f,.97f);
            if (m == 1) tex = mix(tex,float3(dot(tex,float3(.27f,.52f,.21f))),.39f)*.92f;
        }
    } else if (m >= 8 && m <= 11) {
        float2 cell = float2((m == 9 || m == 11) ? 1.f : 0.f, m <= 9 ? 1.f : 0.f);
        tex = facades.sample(stoneFilter,(cell+clamp(uv,.006f,.994f))*.5f).rgb;
        tex *= float3(1.04f,1.f,.94f);
    } else if (m == 2) {
        float2 st = abs(N.y) > abs(N.x) ? pos.xz : pos.yz;
        tex = slates.sample(stoneFilter,st/float2(4.8f,3.6f)).rgb*float3(.69f,.74f,.82f);
        spec = .065f;
    } else if (m == 3 || m == 12 || m == 4) {
        float3 a = triMap(cliff,pos/(m == 12 ? 33.f : 9.6f),N);
        float3 b = triMap(cliff,pos*.032f+float3(.36f,1.1f,.04f),N);
        tex = a*(.65f+.61f*b)*(m == 12 ? float3(.94f,.99f,1.04f) : float3(.86f,.89f,.90f));
        float patches = noise3(field,pos*.085f)*.59f + noise3(field,pos*.31f)*.29f
                      + noise3(field,pos*1.3f)*.12f;
        float moss = smoothstep(.29f,.68f,N.z+patches*.53f-.26f)*smoothstep(.36f,.58f,patches);
        tex = mix(tex,tex*float3(.83f,.82f,.46f),moss*.84f);
        if (m == 4) tex = mix(tex,float3(.34f,.325f,.205f)*(.52f+patches*.94f),.50f);
        if (m == 12) {
            float snow = smoothstep(140.f,247.f,pos.z+noise3(field,pos*.09f)*26.f+N.z*36.f)
                       * smoothstep(.05f,.72f,N.z+(patches-.51f)*2.8f);
            tex = mix(tex,float3(.81f,.83f,.83f),snow*.88f);
        }
    } else if (m == 5) {
        tex = float3(.23f,.162f,.102f)*(.8f+.3f*mottle);
    } else if (m == 6) {
        tex = float3(.57f,.405f,.202f);
        spec = .39f;
    } else if (m == 7) {
        tex = float3(.070f,.078f,.074f);
    } else if (m == 13 || m == 19) {
        tex = (m == 13 ? float3(.14f,.215f,.175f) : float3(.35f,.329f,.196f))*(.66f+.6f*mottle);
    } else if (m == 14) {
        float rip = noise3(field,pos*float3(.22f,.9f,1)+float3(0,time*.3f,0));
        float3 wn = normalize(float3((rip-.5f)*.19f,(noise3(field,pos*.38f+time*.38f)-.5f)*.21f,1));
        float2 coord = skyUV(reflect(-V,wn),time);
        float3 refl = pow(sky.sample(stoneFilter,coord).rgb,float3(2.2f))*1.35f;
        float f = 1.f-saturate(dot(wn,V));
        float3 water = mix(float3(.028f,.072f,.088f),refl,.07f+.24f*f*f*f);
        return float4(mix(water,float3(.14f,.19f,.23f),1.f-exp(-dist*.006f)),1);
    } else if (m == 15) {
        float a = noise3(field,float3(uv.x*24.f,uv.y*5.f-time*3.9f,pos.x*.17f))*.66f
                + noise3(field,float3(uv.x*69.f,uv.y*13.f-time*7.5f,pos.y*.2f))*.34f;
        float edge = smoothstep(0.f,.20f,min(uv.x,1.f-uv.x)+(a-.5f)*.18f);
        if (edge < .008f) discard_fragment();
        tex = mix(float3(.40f,.53f,.55f),float3(.83f,.86f,.82f),smoothstep(.34f,.69f,a)*edge);
    } else if (m >= 21) {
        int index = m-21;
        float2 lu = clamp(uv,float2(.006f,.012f),float2(.994f,.985f));
        if (index < 2) lu.y = lu.y*1.043f-.046f;
        float4 leaf = leaves.sample(leafFilter,(leafCell(index)+lu)*.5f);
        if (leaf.a < .38f) discard_fragment();
        tex = leaf.rgb*float3(.87f,.91f,.92f);
        N = normalize(float3(N.xy*.50f,.67f));
    } else if (m == 20) {
        tex = float3(.30f,.082f,.054f)*(.73f+.4f*mottle);
    } else {
        tex = float3(.73f,.47f,.22f);
    }

    bool walls = m <= 2 || (m >= 8 && m <= 11);
    if ((walls || m == 16) && pos.y < 0.f && pos.z > 34.f) {
        float stain = 0.f;
        for (int k = 0; k < fireCount; ++k) {
            float3 q = pos-u.fires[k].xyz;
            if (q.z > -.8f)
                stain = max(stain,exp(-length(q.xy)/(2.2f+max(q.z,0.f)*.12f))*exp(-max(q.z,0.f)*.059f));
        }
        tex *= mix(float3(1),float3(.14f,.11f,.10f),clamp(stain*(.52f+mottle),0.f,.96f));
    }
    if (walls && m != 2) {
        float mottled = noise3(field,pos*.31f)+.56f*noise3(field,pos*.083f);
        tex *= mix(float3(.70f,.72f,.70f),float3(1.08f,1.03f,.93f),smoothstep(.35f,1.08f,mottled));
    }
    if (m < 21 && m != 15 && m != 13 && m != 19) {
        float3 px = dfdx(pos), py = dfdy(pos);
        float3 rx = cross(py,N), ry = cross(N,px);
        float det = dot(px,rx);
        float height = dot(tex,float3(.3f,.5f,.2f))*(m == 3 ? .19f : (m == 12 ? .95f : .045f));
        float3 grad = sign(det)*(dfdx(height)*rx+dfdy(height)*ry)/max(abs(det),.00001f);
        N = normalize(N-clamp(grad,-.29f,.29f));
    }
    float lam = max(dot(N,sun),0.f);
    float bias = .00025f+.00055f*(1.f-lam);
    float4 closeL = u.lightNear*float4(pos,1);
    float shadow = all(abs(closeL.xy/closeL.w) < .96f)
        ? shadowPCF(shadowNear,closeL,bias*.61f,1.24f)
        : shadowPCF(shadowFar,u.lightFar*float4(pos,1),bias,.98f);
    shadow = mix(.045f,1.f,shadow);
    float cloud = mix(.39f,1.f,smoothstep(0.f,82.f,pos.y))
                + smoothstep(-.15f,.48f,noise3(field,float3(pos.xy*.034f+time*.007f,3.f))-.52f)*.16f;
    shadow *= min(cloud,1.f);
    float ambient = .60f+.40f*saturate(N.z*.72f+.37f);
    float3 stainTint = mix(float3(dot(v.tint,float3(.27f,.52f,.21f))),v.tint,.37f);
    float3 base = pow(max(tex*stainTint,.001f),float3(2.2f));
    float3 skyfill = float3(.28f,.34f,.435f)*ambient*mix(.18f,1.f,v.skyVisibility);
    float3 lit = base*(skyfill + float3(2.72f,1.76f,.91f)*lam*shadow);
    lit += spec*float3(.80f,.65f,.45f)*pow(max(dot(reflect(-sun,N),V),0.f),19.f)*shadow;
    if (m == 15) lit = mix(lit,pow(tex,float3(2.2f))*.96f,.70f);

    for (int k = 0; k < fireCount; ++k) {
        float3 d = u.fires[k].xyz+float3(0,0,2.3f)-pos;
        float r = length(d), falloff = u.fires[k].w;
        if (r < falloff*20.f) {
            lit += base*float3(5.3f,1.26f,.19f)*max(.12f,dot(N,normalize(d)))
                 * exp(-r/(3.9f*falloff))*(.88f+.14f*sin(time*5.f+float(k)));
        }
    }
    float haze = 1.f-exp(-max(0.f,dist-75.f)*.00096f);
    float low = exp(-max(pos.z+49.f,0.f)*.039f);
    haze = 1.f-(1.f-haze)*exp(-low*dist*.010f);
    float3 air = mix(float3(.155f,.190f,.224f),float3(.40f,.318f,.223f),
                     smoothstep(.08f,.81f,dot(normalize(pos-eye),sun))*.67f);
    float alpha = 1.f;
    if (m == 15) {
        float freq = noise3(field,float3(uv.x*36.f+.67f*sin(uv.y*26.f-time*2.9f),
                                        uv.y*11.f-time*3.75f,pos.x*.07f));
        float curl = noise3(field,float3(uv.x*9.f,uv.y*12.f-time*1.5f,pos.x*.07f))-.5f;
        alpha = smoothstep(.015f,.29f,min(uv.x,1.f-uv.x)+curl*.34f)*smoothstep(.19f,.78f,freq)
              * (.30f+.48f*freq)*(1.f-.70f*smoothstep(.54f,1.f,uv.y));
    }
    return float4(mix(lit,air,min(.93f,haze)),alpha);
}

inline float fbm(texture3d<float> field, float3 p) {
    return noise3(field,p)*.51f + noise3(field,p*2.12f+12.f)*.27f
         + noise3(field,p*4.33f-7.f)*.15f + noise3(field,p*8.81f+3.f)*.07f;
}

inline float3 unproject(float2 st, float depth, constant Uniforms &u) {
    float4 p = u.invVP*float4(st*2.f-1.f,depth*2.f-1.f,1);
    return p.xyz/p.w-u.eyeTime.xyz;
}

fragment float4 volumeFS(ScreenOut v [[stage_in]], constant Uniforms &u [[buffer(1)]],
                         constant Plume &plume [[buffer(2)]],
                         texture3d<float> field [[texture(6)]],
                         depth2d<float> sceneDepth [[texture(7)]]) {
    float3 ray = eyeRay(v.st,u);
    float3 eye = u.eyeTime.xyz;
    float4 source = plume.source;
    float time = u.eyeTime.w, seed = plume.extra.x;
    float zmax = length(unproject(v.st,sceneDepth.sample(depthFilter,v.st),u));
    bool mist = source.w < 0.f;
    float sc = abs(source.w), top = mist ? 12.f : 49.f;
    float3 origin = (eye-source.xyz)/sc;
    float3 lo = mist ? float3(-13,-8,-2) : float3(-6,-7,-2);
    float3 hi = mist ? float3(17,8,top) : float3(29,12,top);
    float3 aa = (lo-origin)/ray, bb = (hi-origin)/ray;
    float3 ne = min(aa,bb), fa = max(aa,bb);
    float t0 = max(0.f,max(ne.x,max(ne.y,ne.z)));
    float t1 = min(zmax/sc,min(fa.x,min(fa.y,fa.z)));
    if (t1 <= t0) return float4(0);  // premultiplied alpha
    int steps = int(clamp((t1-t0)*2.9f,15.f,92.f));
    float stride = (t1-t0)/float(steps);
    float jitter = fract(dot(v.position.xy,float2(.75487766f,.56984030f)));
    float3 integral = float3(0);
    float trans = 1.f;
    for (int i = 0; i < steps && trans >= .014f; ++i) {
        float3 p = origin+ray*(t0+(float(i)+jitter)*stride);
        float y = p.z, height = saturate(y/top);
        if (mist) {
            float3 q = (p-float3(2.2f,0,2.f))/float3(12,6,4.8f);
            float d = max(0.f,1.f-dot(q,q)+1.45f*(fbm(field,p*.32f-float3(time*.32f,0,time*.21f))-.53f));
            float alpha = 1.f-exp(-d*.103f*stride);
            integral += trans*alpha*float3(.46f,.54f,.57f);
            trans *= 1.f-alpha;
            continue;
        }
        float radius = 2.35f+.14f*max(y,0.f)+1.35f*height*height;
        float2 path = float2(.085f*y+.007f*y*y,.08f*y)
                    + float2(sin(y*.20f+seed-time*.35f)*.79f,sin(y*.18f+seed*2.f)*.64f)*smoothstep(0.f,5.f,y);
        float3 adv = p-float3(time*.47f,0,time*(1.94f+fract(seed)*.9f));
        adv.xy += float2(.99f*sin(y*.27f+seed-time*.54f),.73f*cos(y*.18f-time*.5f));
        float3 q = adv*(.32f/(1.f+height*1.2f))+float3(seed*2.71f,seed,0);
        float smokeNoise = fbm(field,q);
        float radial = length((p.xy-path)*float2(.91f,1.14f))/radius;
        float dens = max(0.f,1.f-radial+(smokeNoise-.51f)*2.85f)
                   * smoothstep(-1.5f,1.5f,y)*(1.f-smoothstep(.66f,1.f,height));
        float flame = 0.f, heat = 0.f;
        if (y < 11.f && y > -1.7f) {
            float3 fq = float3(p.xy*.90f,(y-time*4.2f)*.54f)+float3(seed,seed*.55f,0);
            float fl = fbm(field,fq+float3(noise3(field,fq*.47f+time*.3f)-.5f,noise3(field,fq*.41f)-.5f,0)*1.8f);
            float2 flameP = (p.xy-path)*float2(.74f,1.27f);
            float body = 1.f-length(flameP)/3.65f-max(y,0.f)*.107f+(fl-.49f)*2.66f;
            heat = saturate(body*1.43f+.10f);
            flame = max(0.f,body)*smoothstep(-1.7f,-.53f,y);
        }
        float extinction = .38f*dens+flame*.97f;
        if (extinction < .009f) continue;
        float alpha = 1.f-exp(-extinction*stride);
        float sunward = saturate(.49f-(p.x-path.x)/radius*.27f+(smokeNoise-.45f)*.9f
                               + (fbm(field,q+float3(-.59f,-.15f,.40f))-smokeNoise)*1.9f);
        float3 smoke = mix(float3(.012f,.016f,.022f),float3(.132f,.109f,.088f),sunward*sunward);
        smoke += float3(.47f,.102f,.018f)*exp(-max(y,0.f)*.28f);
        smoke = mix(smoke,float3(.145f,.166f,.181f),min(.38f,length(eye-source.xyz)*.00085f));
        float3 hot = mix(float3(1.7f,.061f,.002f),float3(5.2f,1.18f,.032f),heat);
        hot = mix(hot,float3(7.2f,3.6f,.33f),smoothstep(.76f,.99f,heat)*.74f);
        integral += trans*alpha*mix(smoke,hot,saturate(flame*1.61f));
        trans *= 1.f-alpha;
    }
    return 1.f-trans < .002f ? float4(0) : float4(integral,1.f-trans);
}

inline float gaussian(float x) { return exp(-x*x); }

fragment float4 airFS(ScreenOut v [[stage_in]], constant Uniforms &u [[buffer(1)]],
                      texture3d<float> field [[texture(6)]],
                      depth2d<float> sceneDepth [[texture(7)]]) {
    float3 delta = unproject(v.st,sceneDepth.sample(depthFilter,v.st),u);
    float time = u.eyeTime.w;
    float3 ray = normalize(delta);
    float stride = min(length(delta),420.f)/30.f;
    float jitter = fract(dot(v.position.xy,float2(.324717957f,.75487766f)));
    float3 sum = float3(0);
    float tr = 1.f;
    for (int i = 0; i < 30; ++i) {
        float3 p = u.eyeTime.xyz + ray*(float(i)+jitter)*stride;
        float layer = noise3(field,p*float3(.030f,.022f,.060f)+float3(-time*.165f,0,0));
        float curl = .55f*layer+.30f*noise3(field,p*float3(.066f,.049f,.116f)+float3(-time*.26f,0,.2f))
                   + .15f*noise3(field,p*.122f);
        float bank = gaussian((p.z+17.f-13.f*layer)/18.f)*.014f*smoothstep(.36f,.68f,curl);
        float lowBank = gaussian((p.z-15.f-8.f*layer)/10.f)*.005f*smoothstep(.41f,.72f,curl);
        float veil = gaussian((p.z-49.f)/19.f)*.0011f*smoothstep(.38f,.65f,curl);
        float2 castXY = float2(p.x+2.31f*p.z,p.y+.82f*p.z);
        float shaft = smoothstep(.48f,.69f,noise3(field,float3(castXY*.024f+time*.004f,12.f))*.73f
                                          +noise3(field,float3(castXY*.049f,21.f))*.27f);
        float a = 1.f-exp(-stride*(bank+lowBank+veil)*(.66f+.78f*shaft));
        float3 fog = mix(float3(.162f,.218f,.267f),float3(.50f,.39f,.278f),shaft*.61f);
        sum += tr*a*fog;
        tr *= 1.f-a;
    }
    return float4(sum,1.f-tr);
}

struct EmberOut {
    float4 position [[position]];
    float size [[point_size]];
    float opacity, heat;
};

vertex EmberOut emberVS(uint id [[vertex_id]], device const Spark *embers [[buffer(0)]],
                        constant Uniforms &u [[buffer(1)]]) {
    float4 spawn = embers[id].spawn, param = embers[id].param;
    float time = u.eyeTime.w;
    float life = fract(time*param.y+param.x);
    float a = param.z+life*3.7f;
    float3 p = spawn.xyz+spawn.w*float3(life*life*7.f+sin(a)*1.63f,cos(a*1.3f)*1.4f,life*(9.f+5.f*param.w));
    EmberOut out;
    out.position = clipPosition(u.vp*float4(p,1));
    out.size = clamp(u.screen.y*(.035f+.050f*param.w)*spawn.w/max(1.f,out.position.w),1.f,4.6f);
    out.opacity = sin(life*3.14159f)*(.68f+.32f*sin(time*11.f+param.z));
    out.heat = param.w;
    return out;
}

fragment float4 emberFS(EmberOut v [[stage_in]], float2 coord [[point_coord]]) {
    float a = max(0.f,1.f-length(coord*2.f-1.f))*v.opacity;
    return float4(float3(3.4f,1.1f+.7f*v.heat,.12f)*a,a);
}

inline float linearDepth(depth2d<float> sceneDepth, float2 uv) {
    float z = sceneDepth.sample(depthFilter,uv)*2.f-1.f;
    return 2.f*.14f*2700.f/(2700.f+.14f-z*(2700.f-.14f));
}

fragment float4 postFS(ScreenOut v [[stage_in]], constant Uniforms &u [[buffer(1)]],
                       depth2d<float> sceneDepth [[texture(7)]],
                       texture2d<float> hdr [[texture(11)]]) {
    float2 st = v.st;
    float3 c = hdr.sample(bloomFilter,st,level(0.f)).rgb;
    float d = linearDepth(sceneDepth,st);
    float occ = 0.f;
    for (int i = 0; i < 12; ++i) {
        float theta = float(i)*2.3999632f;
        float2 off = float2(cos(theta),sin(theta));
        float r = mix(2.2f,13.f,fract(float(i)*.618f+.1f));
        float delta = d-linearDepth(sceneDepth,st+off*r*u.screen.zw);
        occ += smoothstep(.007f*d,.035f*d,delta)*(1.f-smoothstep(.045f*d,.17f*d,delta));
    }
    c *= 1.f-.48f*occ/12.f;
    float3 b = hdr.sample(bloomFilter,st,level(4.2f)).rgb*.48f
             + hdr.sample(bloomFilter,st,level(6.f)).rgb*.36f
             + hdr.sample(bloomFilter,st,level(7.3f)).rgb*.16f;
    c += max(float3(0),b-.45f)*.13f+b*.017f;
    float2 vignette = (st-.5f)*float2(1.12f,.90f);
    c *= .97f*(1.f-.48f*dot(vignette,vignette));
    c = max(float3(0),c-.004f);
    float3 f = (c*(2.02f*c+.038f))/(c*(1.92f*c+.53f)+.132f);
    f = pow(saturate(f),float3(.489f));
    float l = dot(f,float3(.22f,.68f,.10f));
    f = mix(float3(l),f,.87f);
    float gr = fract(52.9829189f*fract(dot(v.position.xy+floor(u.eyeTime.w*30.f)*.73f,
                                         float2(.06711056f,.00583715f))))-.5f;
    return float4(saturate(f+gr*.0052f),1.f);
}

// Average the *quantized* output of each temporal sample. Rounding once at
// the end reproduces the original CPU accumulation rather than HDR blending.
kernel void resolveRGB(texture2d_array<float, access::read> samples [[texture(0)]],
                       device uchar *rgb [[buffer(0)]],
                       uint2 pixel [[thread_position_in_grid]]) {
    uint count = samples.get_array_size();
    uint3 sum = uint3(count/2);
    for (uint i = 0; i < count; ++i)
        sum += uint3(samples.read(pixel,i).rgb*255.f+.5f);
    uint dst = ((samples.get_height()-1-pixel.y)*samples.get_width()+pixel.x)*3;
    uchar3 color = uchar3(sum/count);
    rgb[dst] = color.r;
    rgb[dst+1] = color.g;
    rgb[dst+2] = color.b;
}
