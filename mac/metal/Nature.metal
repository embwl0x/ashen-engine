// GPU volumes (fire, smoke, steam, dust, fog, falls), water (waves, sectional surf,
// rock parting, wakes, ripples) and weather (rain, snow, lightning, wet glass, snow thickness).
// Shared by Mac Metal and Linux OpenGL; compiled only when ASHEN_NATURE is 1.
#if ASHEN_NATURE

// BEGIN NATURE_COMMON
inline int natBase(constant CoreView &view) {
    return 3*int(view.sky.x+.5f)+2*int(view.sky.y+.5f)+int(view.adaptation.x+.5f);
}

inline float4 natRow(constant CoreView &view, int k) {
    return skyRow(view, natBase(view)+k);
}

// White-spectrum 32-bit integer hash per pixel and sample: avoids the diagonal weave of screen patterns in dark volumes.
inline float natNoise(float2 pixel, float turn) {
    uint2 q = uint2(max(pixel, float2(0.f)));
    uint h = q.x*0x9e3779b9u ^ q.y*0x85ebca6bu ^ uint(max(turn, 0.f)*131.f+1.f)*0xc2b2ae35u;
    h ^= h >> 16u; h *= 0x7feb352du;
    h ^= h >> 15u; h *= 0x846ca68bu;
    h ^= h >> 16u;
    return float(h)*(1.f/4294967296.f);
}

inline float natZig(float x, float seed) {
    float i = floor(x);
    return mix(studioHash(float3(i, seed, 1.7f))-.5f, studioHash(float3(i+1.f, seed, 1.7f))-.5f, x-i);
}

inline float natBathyAt(float2 xy, constant CoreView &view, int bStart, float4 bBox) {
    float2 g = (xy-bBox.xy)*bBox.z;
    if (g.x<=0.f || g.y<=0.f || g.x>=31.f || g.y>=31.f) return bBox.w;
    int2 c = int2(floor(g));
    float2 f = g-float2(c);
    int i00 = c.y*32+c.x, i10 = i00+1, i01 = i00+32, i11 = i01+1;
    float d00 = natRow(view, bStart+(i00>>2))[i00&3];
    float d10 = natRow(view, bStart+(i10>>2))[i10&3];
    float d01 = natRow(view, bStart+(i01>>2))[i01&3];
    float d11 = natRow(view, bStart+(i11>>2))[i11&3];
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// Local water depth (positive underwater, negative on land/rocks) and its horizontal gradient.
inline float natDepth(float2 xy, constant CoreView &view, thread float2 &gradD) {
    float4 hdr = natRow(view, 0);
    gradD = float2(0.f);
    if (hdr.w<.5f) return 30.f;
    float4 bBox = natRow(view, 3);
    int bStart = 8+int(hdr.y+.5f)+4*int(hdr.z+.5f);
    float d = natBathyAt(xy, view, bStart, bBox);
    float eps = max(.75f, .5f/max(bBox.z, 1e-4f));
    float dx = natBathyAt(xy+float2(eps, 0.f), view, bStart, bBox)-natBathyAt(xy-float2(eps, 0.f), view, bStart, bBox);
    float dy = natBathyAt(xy+float2(0.f, eps), view, bStart, bBox)-natBathyAt(xy-float2(0.f, eps), view, bStart, bBox);
    gradD = float2(dx, dy)/max(2.f*eps, 1e-4f);
    return d;
}

// Continuous GPU water surface: 6 directional Gerstner swells, bathymetry shoaling and sectional
// breaking, rock wave-parting with leeward V-shadow, Kelvin wakes, dispersive ripples and shore wash.
inline float3 natWaterDisplace(float3 p0, float t, float foot, constant CoreView &view,
                               thread float3 &outNormal, thread float &outFoam, thread float &outCrest, thread float &outDepth) {
    float4 hdr = natRow(view, 0), w0 = natRow(view, 1), w1 = natRow(view, 2);
    float hs = hdr.x, chop = w0.x, z0 = w0.y, grav = max(w0.z, .2f), foamScale = w0.w;
    float2 flow = w1.xy; float chanHW = w1.z, clarity = w1.w;
    bool hasChan = chanHW>.5f;
    int nWakes = min(int(hdr.y+.5f), 8);
    float fl = length(flow);
    float2 ahead = fl>1e-4f ? flow/fl : float2(0.f, -1.f);
    float2 right = float2(-ahead.y, ahead.x);
    float2 dirs[6] = {float2(-.38f,.925f), float2(.26f,.966f), float2(-.16f,.987f), float2(.48f,.877f), float2(-.62f,.785f), float2(.11f,.994f)};
    float wlens[6] = {34.f, 21.f, 13.5f, 8.2f, 4.9f, 2.8f};
    float wts[6]   = {.34f, .25f, .17f, .11f, .08f, .05f};
    float lscale = max(.45f, sqrt(max(.25f, hs)));

    float2 gradD = float2(0.f);
    float depth = hasChan ? 2.2f : natDepth(p0.xy, view, gradD);
    outDepth = max(0.f, depth);
    float gLen = length(gradD);
    bool nearBed = !hasChan && hdr.w>.5f && depth<max(4.5f*hs, 2.2f);
    float2 shoreDir = gLen>1e-4f ? -gradD/gLen : ahead; // upslope toward shallow ground or bank
    float2 alongShore = float2(-shoreDir.y, shoreDir.x);

    // Rock wave-parting: accumulate crest deflection, phase bend, leeward wave shadow and bow surge.
    float rockShadow = 1.f, rockPhase = 0.f, rockFoam = 0.f;
    float2 rockDeflect = float2(0.f);
    float3 disp = float3(0.f);
    float2 grad = float2(0.f);
    for (int i=0; i<nWakes; ++i) {
        float4 wk = natRow(view, 8+i);
        if (wk.z<=0.f || wk.w<=0.f) continue;
        float2 rel = p0.xy-wk.xy;
        float r = length(rel), R = wk.z, dr = r-R;
        if (dr>-.4f && dr<7.f*R+5.f*hs+2.f) {
            float2 rdir = r>1e-3f ? rel/r : float2(0.f, 1.f);
            float down = dot(rel, ahead), lat = dot(rel, right), alat = abs(lat);
            // Incoming crest parts smoothly around left and right flanks of the rock.
            float wrap = exp(-pow(max(dr, 0.f)/max(1.8f*R+1.2f*hs, .55f), 2.f));
            float flank = smoothstep(-.4f*R, .6f*R, down+R);
            rockPhase += wrap*1.45f*(1.f-.45f*saturate(abs(dot(rdir, right))));
            float sLat = lat>=0.f ? 1.f : -1.f;
            rockDeflect += right*(sLat*wrap*.85f*exp(-pow((down+.25f*R)/max(1.6f*R, .5f), 2.f)));
            // Sheltered V-wake in the lee of the rock where primary swell parts and drops.
            if (down>-.15f*R) {
                float leeW = R*(.92f+.22f*max(down, 0.f)/max(R, .3f));
                float inLee = exp(-pow(alat/max(leeW, .25f), 2.f))*exp(-max(down, 0.f)/max(4.8f*R+2.5f*hs, 1.5f))*smoothstep(-.15f*R, .35f*R, down);
                rockShadow *= (1.f-.72f*inLee*min(wk.w, 1.f));
                // Twin parted shear arms of aerated whitewater trailing past the rock shoulders.
                float c1 = coreGrain(float3(p0.xy*2.4f-ahead*1.1f*t, .55f*t));
                float arm = exp(-pow((alat-.88f*leeW)/max(.24f*R+.07f*max(down, 0.f), .16f), 2.f))*exp(-max(down, 0.f)/max(4.6f*R+2.f*hs, 1.5f))*smoothstep(-.05f*R, .35f*R, down);
                rockFoam = max(rockFoam, smoothstep(.24f, .68f, arm*(.45f+.95f*c1)*wk.w));
                grad += right*(sLat*arm*.18f*sin(4.8f*alat/max(R, .3f)-4.2f*t));
            }
            // Windward bow impact surge and cellular spray collar on the up-wave rock face.
            float upFace = saturate(.58f-.42f*dot(rdir, ahead));
            float c2 = coreGrain(float3(p0.xy*3.4f-ahead*1.3f*t+5.f, .75f*t));
            float collar = exp(-max(dr, 0.f)/max((.22f+.42f*hs)*(.45f+.85f*upFace), .12f))*wk.w*(.45f+.80f*upFace);
            float surge = exp(-max(dr, 0.f)/(.50f+.55f*hs))*wk.w*upFace;
            disp.z += surge*(.06f+.19f*hs)*(.6f+.4f*sin(2.5f*t-2.1f*max(dr, 0.f)))*flank;
            grad += rdir*(-surge*(.14f+.24f*hs));
            rockFoam = max(rockFoam, smoothstep(.32f, .74f, collar*(.48f+.85f*c2))*smoothstep(-.22f, .04f, dr));
        }
    }

    // Bathymetry shoaling, sectional wave-group breaking, and smooth hand-off to ground shore wash (tide < 0.17 m).
    float shoal = 1.f, curl = 0.f, bankFoam = 0.f, shoreTap = 1.f;
    if (hasChan) {
        float hw = max(chanHW, 1.5f), edge = abs(p0.y)/hw;
        shoal = 1.f-.45f*smoothstep(.65f, 1.f, edge);
        outDepth = 2.2f*(1.f-.82f*edge*edge);
        bankFoam = .48f*smoothstep(.88f, .995f, edge);
    } else if (nearBed) {
        shoreTap = smoothstep(-.03f, .28f, depth);
        float dEff = max(depth, .14f);
        shoal = depth>0.f ? clamp(pow(1.95f*hs/dEff, .34f), 1.f, 2.15f)*smoothstep(0.f, .24f, depth) : 0.f;
        // Crossing along-shore wave groups break the surf into peeling 8..22 m sections instead of one straight line.
        float sAlong = dot(p0.xy, alongShore);
        float section = .54f+.28f*sin(sAlong*.21f+.48f*t+.8f*sin(sAlong*.07f))+.18f*cos(sAlong*.11f-.33f*t+1.4f);
        float hLoc = hs*max(shoal, .85f)*(.72f+.56f*section);
        // Break where ground depth drops near the Miche depth limit (~0.85 * H_local), further parted by rockShadow.
        curl = smoothstep(.04f, .25f, depth)*exp(-pow((depth-.88f*hLoc)/max(.38f*hs, .16f), 2.f))*smoothstep(.42f, .82f, section)*rockShadow;
        // Synchronised thin swash edge meeting deposits() foam at tide = 0..0.17 m.
        float swashK = smoothstep(.16f, .46f, hs);
        if (swashK>.01f && depth<.32f && depth>-.12f) {
            float ph = t*2.7f+coreGrain(float3(p0.xy*1.4f, 1.f))*1.6f+.31f*sin(t*4.7f+p0.y);
            float wash = (.024f+.020f*sin(ph))*swashK;
            disp.z += wash*(1.f-shoreTap)*smoothstep(-.12f, .02f, depth);
            float laceN = coreGrain(float3(p0.xy*4.2f, .6f*t))*.65f+coreGrain(float3(p0.xy*9.5f+7.f, .9f*t))*.35f;
            float rim = exp(-pow((depth-.04f)/.085f, 2.f))*smoothstep(.34f, .76f, laceN)*swashK;
            bankFoam = max(bankFoam, saturate(rim*.92f*smoothstep(-.06f, .02f, depth)));
        }
    }

    float jacobian = 0.f;
    float2 refractDir = normalize(ahead+rockDeflect+float2(1e-6f, 0.f));
    for (int i=0; i<6; ++i) {
        float2 kd = dirs[i].x*right+dirs[i].y*refractDir;
        if (nearBed) kd = normalize(mix(kd, shoreDir, .74f*saturate(1.f-outDepth/max(3.6f*hs, 1.2f))));
        float k = 6.2831853f/(wlens[i]*lscale);
        float filt = 1.f/(1.f+1.9f*(k*foot)*(k*foot));
        float amp = .52f*hs*wts[i]*shoal*filt*mix(rockShadow, 1.f, .25f*float(i)/5.f);
        float om = sqrt(grav*k);
        float shallowLag = nearBed ? 2.2f*log(1.f+max(0.f, 2.8f*hs-outDepth)) : 0.f;
        float ph = k*dot(kd, p0.xy)-om*t+float(i)*1.71f-shallowLag-rockPhase;
        float sn = sin(ph), cs = cos(ph);
        float q = min(.86f, chop*(.40f+.32f*curl)/max(k*amp*5.6f, .18f));
        disp.xy -= kd*(q*amp*sn)*shoreTap;
        disp.z += amp*cs;
        if (i<2 && curl>.02f) {
            float crestPush = max(0.f, cs), faceSteep = saturate(cs*.65f+.35f);
            disp.xy += shoreDir*(curl*hs*(.56f-.16f*float(i))*crestPush*crestPush);
            disp.z += curl*amp*.48f*cs*faceSteep;
            grad -= shoreDir*(curl*amp*k*.85f*crestPush*smoothstep(0.f, .7f, -sn));
        }
        grad -= kd*(amp*k*sn);
        jacobian += q*amp*k*cs;
    }
    if (hasChan) {
        float2 rq = p0.xy*.95f-flow*(.8f*t);
        float rf = (coreGrain(float3(rq, .35f*t))-.5f)*(hs*.75f)/(1.f+2.5f*foot*foot);
        disp.z += rf;
        grad += float2(coreGrain(float3(rq+float2(.2f,0.f), .35f*t))-coreGrain(float3(rq-float2(.2f,0.f), .35f*t)),
                       coreGrain(float3(rq+float2(0.f,.2f), .35f*t))-coreGrain(float3(rq-float2(0.f,.2f), .35f*t)))*(1.8f*hs/(1.f+3.f*foot*foot));
    }

    // Boat Kelvin V-wakes and dispersive capillary-gravity ripples.
    float wakeFoam = rockFoam;
    for (int i=0; i<nWakes; ++i) {
        float4 wk = natRow(view, 8+i);
        if (wk.z>0.f && wk.w>0.f) continue;
        float2 rel = p0.xy-wk.xy;
        if (wk.w<0.f) {
            float spd = -wk.w;
            float2 hdir = float2(cos(wk.z), sin(wk.z)), hside = float2(-hdir.y, hdir.x);
            float behind = -dot(rel-hdir*1.45f, hdir), across = dot(rel, hside);
            if (behind>0.f && behind<90.f) {
                float u = behind+.25f, ratio = abs(across)/(u+.45f);
                if (ratio<.50f) {
                    float cusp = exp(-pow((ratio-.34f)/.078f, 2.f))*smoothstep(0.f, 1.5f, behind);
                    float decay = exp(-u*.024f)/(1.f+3.f*foot*foot);
                    float kw = clamp(9.81f/max(spd*spd, 1.6f), 1.3f, 5.2f);
                    float phW = kw*(1.45f*u-2.6f*abs(across))-3.6f*t;
                    float feather = sin(phW), transW = cos(kw*1.15f*u-2.f*t)*exp(-ratio*ratio*12.f);
                    float ampW = min(.22f, .026f*spd)*decay;
                    disp.z += ampW*(cusp*feather+.42f*transW);
                    float sA = across>=0.f ? 1.f : -1.f;
                    grad += (hside*(sA*-2.6f*kw*cusp)+hdir*(-1.45f*kw*cusp))*(ampW*.85f*cos(phW));
                    float sternU = behind-2.4f;
                    float propWash = sternU>-.3f ? exp(-pow(across/(.34f+.042f*max(sternU,0.f)),2.f))*exp(-max(sternU,0.f)*.05f)*smoothstep(-.3f,.6f,sternU) : 0.f;
                    wakeFoam = max(wakeFoam, saturate(propWash*.92f+cusp*exp(-u*.042f)*.62f*smoothstep(.15f,.85f,feather)));
                }
            }
        } else {
            float r = length(rel);
            float tau = wk.z<-500.f ? (t+fract(wk.x*.17f+wk.y*.31f)*2.8f - 2.8f*floor((t+fract(wk.x*.17f+wk.y*.31f)*2.8f)/2.8f)) : (t+wk.z);
            if (tau>0.f && r<22.f) {
                float front = 1.35f*tau;
                float env = exp(-pow((r-front*.82f)/(.34f+.22f*tau),2.f))*smoothstep(front+.25f,front-.12f,r)*exp(-tau*.36f)/(1.f+.45f*r+10.f*foot*foot);
                float kr = 24.f/(1.f+.18f*tau), ph = kr*(r-front)-5.5f*tau;
                disp.z += .016f*wk.w*env*sin(ph);
                if (r>1e-3f) grad += (rel/r)*(.016f*wk.w*env*kr*cos(ph));
            }
        }
    }

    if (nearBed && depth<.24f) disp.z *= smoothstep(-.02f, .24f, depth);
    else if (nearBed && depth<.48f) disp.z = max(disp.z, -.22f*max(depth, 0.f));
    outCrest = (hs>.22f && clarity>.01f) ? clarity*saturate((disp.z-.10f*min(hs,1.f))/max(.40f*hs,.16f)*.72f+.28f*max(jacobian,0.f)) : 0.f;
    float whitecap = 0.f;
    if (hs>.28f && foamScale>.01f) {
        float2 wuv = float2(dot(p0.xy, right)*.75f, dot(p0.xy, ahead)*.16f-.42f*t);
        wuv += (float2(coreGrain(float3(p0.xy*.28f, .1f*t)), coreGrain(float3(p0.xy*.28f+19.f, .1f*t)))-.5f)*1.9f;
        float spume = smoothstep(.62f, .88f, .6f*coreGrain(float3(wuv*2.8f,.2f*t))+.4f*coreGrain(float3(wuv*6.5f+5.f,.35f*t)))*smoothstep(.55f,1.7f,hs)*.48f;
        float crestBreak = (disp.z/max(hs,.2f))*(.75f+.55f*coreGrain(float3(p0.xy*.45f-ahead*.5f*t,.25f*t)));
        whitecap = max(smoothstep(.24f, .66f, jacobian*(.85f+.55f*chop)+.42f*crestBreak), spume*saturate(.35f+.65f*disp.z/hs));
    }
    float lipCascade = .65f+.55f*coreGrain(float3(p0.x*1.9f, p0.y*.7f+1.8f*t, .4f*t));
    float breakerFoam = curl*smoothstep(.12f, .52f, (disp.z/max(hs,.1f))*lipCascade+.22f*jacobian+.18f);
    outFoam = saturate(foamScale*max(max(whitecap, breakerFoam), max(wakeFoam, bankFoam)));
    outNormal = normalize(float3(-grad.x, -grad.y, 1.f));
    return p0+disp;
}

inline float natSnowLift(float3 at, float3 n, constant CoreView &view) {
    float snow = view.climate.w;
    if (snow<=.01f || n.z<.12f) return 0.f;
    float drift = .65f*coreGrain(at*1.15f+float3(3.7f,1.9f,0.f))+.35f*coreGrain(at*3.4f+9.1f);
    // Keep fire clearings flat and un-drifted.
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), nVols = min(int(hdr.z+.5f), 16);
    float keep = 1.f;
    for (int vi=0; vi<nVols; ++vi) {
        float4 v0 = natRow(view, vStart+4*vi), v2 = natRow(view, vStart+4*vi+2);
        if (v2.y>.05f) {
            float rM = v0.w*(2.4f+1.35f*v2.y);
            keep *= smoothstep(rM*.6f, rM*1.15f, length(at-v0.xyz));
        }
    }
    return (.036f+.044f*drift)*min(snow, 1.45f)*smoothstep(.08f, .52f, n.z)*keep;
}
// END NATURE_COMMON

// BEGIN NATURE_SKY
inline float3 natLightningBolt(float3 ray, constant CoreView &view) {
    float4 bolt = natRow(view, 7);
    float flash = bolt.w;
    if (flash<=.01f || ray.z<-.02f) return float3(0.f);
    float3 bDir = normalize(bolt.xyz+float3(0.f, 0.f, 1e-5f));
    float fwd = dot(ray, bDir);
    if (fwd<.42f) return float3(0.f);
    float3 rightB = normalize(cross(bDir, float3(0.f, 0.f, 1.f)));
    float u = dot(ray, rightB)/max(fwd, .2f), h = ray.z, top = bDir.z+.07f;
    if (h>top+.05f) return float3(0.f);
    float seed = floor(view.zenithAndTime.w/1.9f)*7.13f+3.5f;
    float y = saturate((top-h)/max(top+.01f, .08f));
    float jag = .046f*natZig(y*6.5f,seed)+.022f*natZig(y*17.f,seed+5.3f)+.010f*natZig(y*43.f,seed+11.7f)+.0045f*natZig(y*97.f,seed+23.1f);
    float uMain = jag*smoothstep(0.f, .08f, y), d0 = abs(u-uMain);
    float core = exp(-d0*d0/1.5e-6f)+.30f*exp(-d0/.0045f);
    for (int b=0; b<3; ++b) {
        float ySplit = b==0 ? .18f : (b==1 ? .41f : .62f), yEnd = min(.96f, ySplit+.44f);
        if (y>ySplit && y<yEnd) {
            float by = (y-ySplit)/(yEnd-ySplit);
            float sgn = (studioHash(float3(seed, float(b), 9.1f))>.5f ? 1.f : -1.f)*(b==1 ? -1.f : 1.f);
            float uSplit = (.046f*natZig(ySplit*6.5f,seed)+.022f*natZig(ySplit*17.f,seed+5.3f)+.010f*natZig(ySplit*43.f,seed+11.7f))*smoothstep(0.f,.08f,ySplit);
            float bJag = .024f*natZig(by*13.f,seed+17.f*float(b+1))+.010f*natZig(by*34.f,seed+29.f*float(b+1));
            float db = abs(u-(uSplit+sgn*(.022f+.062f*by)*pow(by,.88f)+bJag*smoothstep(0.f,.2f,by)));
            core += (1.f-.78f*by)*(.58f*exp(-db*db/1.0e-6f)+.18f*exp(-db/.0034f));
        }
    }
    float vert = smoothstep(top+.035f, top-.025f, h)*smoothstep(-.015f, .018f, h);
    return flash*(float3(1.65f,1.75f,2.05f)*core*vert+float3(.34f,.48f,.92f)*(.12f*exp(-d0/.032f)*vert));
}

inline void natureSky(float3 ray, constant CoreView &view, thread float3 &sky, thread bool &under) {
    under = false;
    float4 hdr = natRow(view, 0), w0 = natRow(view, 1);
    // Submerged camera looking horizontally/downward sees deep Beer-Lambert ocean scatter, never dry sky.
    if (view.viewportAndFlags.w>=0.f && hdr.x>0.f && view.eyeAndPlane.z<w0.y-.005f) {
        float depth = w0.y-view.eyeAndPlane.z;
        float3 sunTint = view.sunlightAndAmbient.xyz*min(1.5f, view.directionAndPower.w*.42f)+view.sunlightAndAmbient.w*.55f;
        float3 deepCol = float3(.009f,.062f,.098f)*sunTint*exp(-float3(.32f,.085f,.052f)*min(depth,18.f))*(.35f+.65f*saturate(ray.z+.55f));
        sky = pow(max(deepCol, float3(0.f)), float3(1.f/2.2f));
        under = true;
        return;
    }
    float4 bolt = natRow(view, 7);
    if (bolt.w>.01f) {
        float3 bDir = normalize(bolt.xyz+float3(0.f, 0.f, 1e-5f));
        float bCos = saturate(dot(ray, bDir));
        float cloudGlow = .10f+.44f*pow(bCos, 4.5f)+.85f*pow(bCos, 16.f)*view.weather.x;
        sky += float3(.24f,.33f,.58f)*(bolt.w*cloudGlow*smoothstep(-.04f,.32f,ray.z));
        if (view.viewportAndFlags.w>=0.f) sky += natLightningBolt(ray, view);
    }
}
// END NATURE_SKY

// BEGIN NATURE_VERT
#if !ASHEN_GL
inline float3 natureVertex(const device CoreObject &o, float3 at, thread float3 &normal, float4 data, constant CoreView &view) {
    float4 hdr = natRow(view, 0);
    if (hdr.x>0.f && data.w<-13.8f && data.w>-14.2f) {
        float dist = length(view.eyeAndPlane.xyz-at);
        float vFoot = max(.08f, dist*1.6f/max(view.viewportAndFlags.y, 360.f));
        float fFoam, fCrest, fDep;
        return natWaterDisplace(at, view.zenithAndTime.w, vFoot, view, normal, fFoam, fCrest, fDep);
    }
    // Give roofs, rocks, edges and solid branches real 3D snow pillow thickness when snow settles;
    // skip alpha-cutout leaf/needle cards (o.finish.z < 0.25 under ASHEN_GROW) so they never detach from stems.
    bool eligible = o.finish.z>=0.f && !o.smoke && (coreOptics(o.albedo.w).x<.05f) && !(data.w<-13.5f);
#if ASHEN_GROW
    eligible = eligible && o.finish.z>=.25f;
#endif
    if (eligible && view.climate.w>.01f) {
        float lift = natSnowLift(at, normal, view);
#if ASHEN_GROW
        lift *= .55f;
#endif
        at += normalize(float3(0.f, 0.f, 1.f)+.28f*normal)*lift;
    }
    return at;
}
#endif
// END NATURE_VERT

// BEGIN NATURE_VOLS
// Fast 2-octave density probe for secondary sun/fire self-shadowing (4x cheaper than full multi-octave field).
inline float natVolDensityFast(float3 p, float t, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3) {
    if (v3.w<0.f) {
        float3 rel = p-v0.xyz;
        float hz = rel.z/max(v1.w, .15f);
        if (hz<-.2f || hz>1.2f) return 0.f;
        return v2.x*smoothstep(-.2f,.05f,hz)*exp(-max(hz,0.f)*2.3f)*(1.f-smoothstep(.75f,1.2f,hz))*.55f;
    }
    float bits = floor(v3.w+5e-4f);
    float hug = (bits-32.f*floor(bits/32.f))/31.f;
    float dropK = floor(bits/65536.f)/63.f;
    float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f);
    float3 up = v1.xyz/speed;
    float s = dot(p-v0.xyz, up), u = s/H;
    if (u<-.05f || u>1.05f) return 0.f;
    float uc = clamp(u, 0.f, 1.05f);
    float Rs = v0.w+v2.z*pow(max(s,0.f), .78f);
    float3 bend = float3(wind, 0.f)*(max(s,0.f)/speed)*mix(.26f+.74f*pow(uc,.75f), .32f, hug)*(1.f+1.4f*dropK*uc);
    float r = length(p-(v0.xyz+up*s+bend))/max(Rs, 1e-3f);
    if (r>1.65f) return 0.f;
    float3 q = (p-up*(speed*t)-bend*.42f)*(1.65f/max(.55f*Rs+.45f*v0.w, .01f))+floor(v2.w+5e-4f)*float3(17.3f,29.1f,11.7f);
    float n = coreGrain(q);
    return v2.x*smoothstep(.15f,.68f,(1.f-r*.92f)+(n-.46f)*1.3f)*smoothstep(-.05f,.05f,u)*(1.f-smoothstep(.60f,1.02f,u));
}

// Unified continuous volume law: fire, campfire, inferno, smoke (no cone edge), steam, dust, fog, and waterfalls.
inline float natVolumeField(float3 p, float t, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3,
                            thread float3 &emit, thread float3 &albedo, thread float &g) {
    emit = float3(0.f); albedo = v3.xyz;
    if (v3.w<0.f) {
        g = clamp(-v3.w, .02f, .95f);
        float3 rel = p-v0.xyz;
        float ex = v0.w>=400.f ? 1.f : 1.f-smoothstep(.62f, 1.f, abs(rel.x)/max(v0.w, .1f));
        float ey = v2.z>=400.f ? 1.f : 1.f-smoothstep(.62f, 1.f, abs(rel.y)/max(v2.z, .1f));
        float hz = rel.z/max(v1.w, .15f);
        if (ex*ey<=1e-4f || hz<-.25f || hz>1.25f) return 0.f;
        float prof = smoothstep(-.22f,.05f,hz)*exp(-max(hz,0.f)*2.35f)*(1.f-smoothstep(.75f,1.22f,hz));
        float3 q = p*(.85f/max(v1.w,.6f))-float3(wind*(.22f*t)+float2(.06f*t,.03f*t),.03f*t)+floor(v2.w+5e-4f)*13.7f;
        float n = .54f*coreGrain(q)+.30f*coreGrain(q*2.17f+7.1f)+.16f*coreGrain(q*4.63f+19.3f);
        return v2.x*ex*ey*prof*smoothstep(.30f,.78f,n+.18f*(1.f-saturate(hz)));
    }
    g = clamp(fract(v3.w), .02f, .95f);
    float bits = floor(v3.w+5e-4f);
    float hug   = (bits-32.f*floor(bits/32.f))/31.f;
    float tmp1  = floor(bits/32.f);
    float wispK = (tmp1-32.f*floor(tmp1/32.f))/31.f;
    float tmp2  = floor(tmp1/32.f);
    float lipR  = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f);
    float dropK = floor(tmp2/64.f)/63.f;
    float seed  = floor(v2.w+5e-4f), sootK = clamp(fract(v2.w), .02f, .98f);

    float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f);
    float3 up = v1.xyz/speed;
    float s = dot(p-v0.xyz, up), u = s/H;
    if ((hug>.5f && p.z<v0.z-.14f*v0.w) || u<-.06f || u>1.08f) return 0.f;
    float uc = clamp(u, 0.f, 1.05f);
    float3 s1 = brushAxis(up), s2 = cross(up, s1);

    // Waterfalls (dropK > 0, lipR > 1): compact arched sheet at the lip, accelerating straight down under gravity,
    // spreading into falling droplet streaks, and drifting into a billowing mist cloud at the base.
    if (dropK>.01f) {
        // Horizontal lip axis runs perpendicular to flow.xy; gravity plunges along -Z.
        float2 fXY = v1.xy; float fLen = length(fXY);
        float2 fwd2 = fLen>1e-3f ? fXY/fLen : float2(0.f, -1.f);
        float3 fwd = float3(fwd2, 0.f), lat = float3(-fwd2.y, fwd2.x, 0.f);
        float fall = v0.z-p.z; // positive metres dropped below the lip
        float uFall = fall/H;
        if (uFall<-.04f || uFall>1.16f) return 0.f;
        float ucF = clamp(uFall, 0.f, 1.05f);
        // Parabolic free-fall trajectory forward from the lip (x_fwd ~ v_fwd * sqrt(2*fall/g)) + gentle wind drift on atomized spray.
        float tFall = sqrt(max(fall, 0.f)*.204f); // sqrt(2*z/9.81)
        float launch = fLen*tFall*(.72f+.24f*dropK);
        float3 drift = float3(wind, 0.f)*(pow(ucF, 2.0f)*tFall*(.18f+.34f*dropK));
        float3 center = float3(v0.x, v0.y, p.z)+fwd*launch+drift;
        float3 rel = p-center;
        // Compact lip width & thickness at uFall=0, spreading gracefully as entrained air widens the plume.
        float wHalf = v0.w*lipR+v2.z*pow(max(fall,0.f), .82f)*.55f;
        float tHalf = v0.w*(.58f+.38f*smoothstep(0.f,.28f,ucF))+v2.z*pow(max(fall,0.f), .88f)*(.42f+.62f*ucF*dropK);
        float rx = dot(rel, lat)/max(wHalf, 1e-3f);
        float ry = dot(rel, fwd)/max(tHalf, 1e-3f);
        float rLip = sqrt(rx*rx+ry*ry);
        float mistMask = smoothstep(.58f, .94f, ucF)*(1.f-smoothstep(.98f, 1.16f, uFall));
        float3 mistDrift = float3(wind, 0.f)*(.55f*ucF);
        float3 mRel = p-(float3(v0.x,v0.y,v0.z-H)+fwd*(fLen*sqrt(H*.204f))+mistDrift);
        float rMist = length(float3(dot(mRel,lat)/(wHalf*1.65f), dot(mRel,fwd)/(tHalf*2.1f), (mRel.z-.30f*tHalf)/max(.30f*H, 1.35f)));
        if (rLip>1.45f && (mistMask<.01f || rMist>1.0f)) return 0.f;
        float vDown = max(abs(v1.z), 4.0f)+4.2f*dropK*sqrt(max(fall, .05f));
        float stretch = 1.f/(1.f+3.6f*dropK*smoothstep(.02f, .52f, ucF));
        // Curtain ribbons stretched vertically, breaking into fine aerated streams and droplets further down.
        float3 q = float3(dot(rel,lat)/(v0.w*1.15f), dot(rel,fwd)/(v0.w*1.25f), (fall-vDown*t)*stretch/(v0.w*2.6f))+seed*float3(7.1f,13.3f,5.7f);
        float n1 = coreGrain(q), n2 = coreGrain(q*float3(2.8f,2.3f,1.4f)+9.1f), n3 = coreGrain(q*float3(6.2f,4.8f,2.0f)+21.f);
        float breakup = smoothstep(.04f, .68f, ucF)*dropK;
        float ribbon = pow(saturate(1.f-abs(2.f*n1-1.f)), 1.65f)*(.48f+.82f*n2)+.34f*n3;
        float sheetCore = smoothstep(.18f+.38f*breakup, .64f+.18f*breakup, (1.f-rLip*.94f)+(ribbon-.46f)*(.48f+1.55f*breakup));
        // Thin out slightly as water aerates and widens downward so dark wet cliff peeks through the edges.
        float sheetD = sheetCore*(1.f-.38f*breakup)*smoothstep(-.02f, .04f, uFall)*(1.f-smoothstep(.88f, 1.04f, uFall));
        float mistD = 0.f;
        if (mistMask>.01f && rMist<1.0f) {
            float3 qm = (p-mistDrift*.45f-float3(0.f,0.f,.55f*t))*(.90f/max(tHalf, .35f))+seed*11.3f;
            float nm = .56f*coreGrain(qm)+.44f*coreGrain(qm*2.3f+7.f);
            float envM = pow(saturate(1.f-rMist), 1.45f);
            mistD = mistMask*envM*smoothstep(.16f, .74f, nm+.35f*(1.f-rMist))*.48f;
        }
        float dens = max(sheetD, mistD);
        return dens>1e-4f ? v2.x*dens : 0.f;
    }

    // Buoyant plumes (smoke, fire, chimney, steam, dust):
    // Advected 3D macro-vortex centerline wander + puff pinching + deep gulf erosion hide any cone edge.
    float Rs0 = v0.w+v2.z*pow(max(s, 0.f), .78f);
    float puffN = coreGrain(float3(seed*3.7f, uc*3.6f-.85f*t*speed/max(H,.4f), 2.1f));
    float Rs = Rs0*(.72f+.56f*puffN);
    float3 bend = float3(wind, 0.f)*(max(s,0.f)/speed)*mix(.26f+.74f*pow(uc,.75f), .32f, hug);
    float3 cPos = float3(seed*5.3f+1.1f, uc*2.6f-.68f*t*speed/max(H,.35f), seed*2.9f+4.7f);
    float2 wander = (float2(coreGrain(cPos), coreGrain(cPos+float3(19.7f,7.3f,13.1f)))-.5f)*2.f;
    float amp = mix(.22f+.48f*uc, .26f+.62f*uc, wispK)*Rs0;
    float3 rv = p-(v0.xyz+up*s+bend+amp*(wander.x*s1+wander.y*s2));
    rv.z *= (1.f+.52f*hug);
    float dist = length(rv), r = dist/max(Rs, 1e-3f);
    if (r>mix(1.78f, 2.05f, wispK)) return 0.f;

    float3 q = (p-up*(speed*t)-bend*.42f)*(mix(1.55f, 2.60f, wispK)/max(.55f*Rs0+.45f*v0.w, .01f))+seed*float3(17.3f,29.1f,11.7f);
    q += (float3(coreGrain(q*.48f), coreGrain(q*.48f+31.7f), coreGrain(q*.48f+67.3f))-.5f)*mix(1.55f, 2.20f, wispK);
    float lobe = coreGrain(q*.42f+float3(7.3f, 15.1f, 3.9f)); // coarse cauliflower lobes breaking the silhouette
    float g1 = coreGrain(q), g2 = coreGrain(q*2.17f+5.7f), g3 = coreGrain(q*4.53f+13.9f);
    float r1 = 1.f-abs(2.f*g1-1.f), r2 = 1.f-abs(2.f*g2-1.f), r3 = 1.f-abs(2.f*g3-1.f);
    float billow = .52f*r1+.31f*r2+.17f*g3, fbm = .54f*g1+.30f*g2+.16f*g3;
    float axial = smoothstep(mix(-.05f, -.005f, wispK), .05f, u)*(1.f-smoothstep(.54f, 1.02f, u));
    float flameSoot = 1.f;
    if (v2.y>0.f) {
        float ftop = mix(.38f, .52f, sootK), uf = uc/ftop;
        if (uf<1.32f) {
            float3 qf = (p-up*(1.65f*speed*t)-bend*.35f)*(2.55f/max(v0.w,.02f))+seed*23.1f;
            qf += (float3(coreGrain(qf*.55f), coreGrain(qf*.55f+19.3f), coreGrain(qf*.55f+47.1f))-.5f)*1.45f;
            float tongues = .58f*pow(1.f-abs(2.f*coreGrain(qf)-1.f), 1.65f)+.28f*pow(1.f-abs(2.f*coreGrain(qf*2.27f+9.1f)-1.f), 1.45f)+.14f*coreGrain(qf*4.7f+21.7f);
            float rf = dist/max(v0.w*max(.14f, 1.05f-.74f*saturate(uf)), 1e-3f);
            float T = v2.y*(1.f-smoothstep(.04f, 1.18f, uf))*(1.14f-.80f*rf)*(.26f+1.28f*tongues);
            if (T>.25f && u>-.03f) {
                float k = (T-.25f)*1.68f;
                emit = float3(1.55f*k, .47f*k*k, .092f*pow(max(k-.30f,0.f), 3.f))*mix(5.6f, 7.6f, sootK)*smoothstep(.25f,.48f,T)*smoothstep(-.03f,.03f,u);
            }
            flameSoot = mix(.02f, sootK, smoothstep(.82f, .18f, T))*smoothstep(mix(.22f,.04f,sootK), mix(.52f,.24f,sootK), uc);
        } else flameSoot = sootK;
    }
    float turb = mix(.68f*billow+.32f*fbm, .74f*billow+.16f*pow(r3,1.3f)+.10f*fbm, sootK);
    float erosion = (.54f*(lobe-.49f)+.46f*(turb-.47f))*(1.65f+1.15f*uc);
    float plumeD = pow(smoothstep(.02f, .66f, (1.f-r*.86f)+erosion), 1.38f)*flameSoot;
    float ribbon = max(pow(r1,1.75f)*(.46f+.82f*r2), .84f*pow(1.f-abs(2.f*coreGrain(q*1.28f+float3(11.f,4.f,7.f))-1.f), 1.85f));
    float wispD = (1.f-.52f*uc)*smoothstep(.12f,.66f,(1.f-r*.90f)+1.28f*(ribbon-.38f));
    float dens = mix(plumeD, wispD, wispK)*axial;
    return dens>1e-4f ? v2.x*dens : 0.f;
}

inline bool natVolumeHit(float3 eye, float3 way, float limit, float2 wind, float4 v0, float4 v1, float4 v2, float4 v3,
                         thread float &t0, thread float &t1, bool refine) {
    float3 bmin, bmax; bool slab = v3.w<0.f;
    if (slab) { bmin = v0.xyz+float3(-v0.w, -v2.z, -.25f*v1.w); bmax = v0.xyz+float3(v0.w, v2.z, 1.22f*v1.w); }
    else {
        float bits = floor(v3.w+5e-4f);
        float hug = (bits-32.f*floor(bits/32.f))/31.f;
        float tmp1 = floor(bits/32.f), wispK = (tmp1-32.f*floor(tmp1/32.f))/31.f;
        float tmp2 = floor(tmp1/32.f), lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f), dropK = floor(tmp2/64.f)/63.f;
        float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f);
        float3 top = dropK>.01f
            ? float3(v0.x, v0.y, v0.z-H)+float3(v1.xy, 0.f)*sqrt(H*.204f)+float3(wind, 0.f)*(.75f*sqrt(H*.204f))
            : v0.xyz+(v1.xyz/speed)*H+float3(wind,0.f)*(H/speed)*mix(.95f,.35f,hug);
        float rmax = (v0.w*max(lipR, 1.f)+v2.z*pow(H,.82f))*mix(2.05f, 2.55f, wispK)*(dropK>.01f ? 1.85f : 1.f)+.32f*H;
        bmin = min(v0.xyz, top)-rmax; bmax = max(v0.xyz, top)+rmax;
    }
    float3 sw = float3(abs(way.x)<1e-6f ? (way.x<0.f ? -1e-6f : 1e-6f) : way.x,
                       abs(way.y)<1e-6f ? (way.y<0.f ? -1e-6f : 1e-6f) : way.y,
                       abs(way.z)<1e-6f ? (way.z<0.f ? -1e-6f : 1e-6f) : way.z);
    float3 inv = 1.f/sw, a = (bmin-eye)*inv, b = (bmax-eye)*inv, lo = min(a,b), hi = max(a,b);
    t0 = max(max(lo.x, max(lo.y, lo.z)), 0.f); t1 = min(min(hi.x, min(hi.y, hi.z)), limit);
    if (t1<=t0) return false;
    if (!slab && refine) {
        float bits = floor(v3.w+5e-4f);
        float hug = (bits-32.f*floor(bits/32.f))/31.f;
        float tmp1 = floor(bits/32.f), wispK = (tmp1-32.f*floor(tmp1/32.f))/31.f;
        float tmp2 = floor(tmp1/32.f), lipR = 1.f+15.f*((tmp2-64.f*floor(tmp2/64.f))/63.f), dropK = floor(tmp2/64.f)/63.f;
        float speed = max(length(v1.xyz), .25f), H = max(v1.w, .05f), reach = mix(2.05f, 2.55f, wispK)*(dropK>.01f ? 1.85f : 1.f);
        float3 up = dropK>.01f ? float3(0.f, 0.f, -1.f) : v1.xyz/speed;
        float n0 = t1, n1 = t0, stepSpan = (t1-t0)/11.f;
        for (int k=0; k<=11; ++k) {
            float tk = mix(t0, t1, float(k)/11.f);
            float3 pk = eye+way*tk;
            float s = dot(pk-v0.xyz, up), u = s/H, uc = clamp(u, 0.f, 1.05f);
            if (u<-.08f || u>1.20f) continue;
            float3 bend = dropK>.01f
                ? float3(v1.xy, 0.f)*sqrt(max(s,0.f)*.204f)+float3(wind,0.f)*(.65f*uc)
                : float3(wind,0.f)*(max(s,0.f)/speed)*mix(.26f+.74f*pow(uc,.75f),.32f,hug);
            float rLim = (v0.w*max(lipR,1.f)+v2.z*pow(max(s,0.f),.82f))*reach+(dropK>.01f ? .30f*H*smoothstep(.55f,1.f,uc) : 0.f)+.65f*stepSpan;
            if (length(pk-(v0.xyz+up*s+bend))<=rLim) { n0 = min(n0, tk); n1 = max(n1, tk); }
        }
        if (n1<n0) return false;
        float pad = max(1.4f*v0.w, .9f*stepSpan); t0 = max(t0, n0-pad); t1 = min(t1, n1+pad);
    }
    return t1>t0;
}

inline float natureVolumeShadow(float3 p, float3 sunDir, constant CoreView &view) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0) return 1.f;
    float t = view.zenithAndTime.w; float2 wind = view.climate.xy; float tau = 0.f;
    for (int i=0; i<count && tau<3.5f; ++i) {
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        float t0, t1;
        if (v3.w<0.f || !natVolumeHit(p, sunDir, 400.f, wind, v0, v1, v2, v3, t0, t1, false)) continue;
        float dt = (t1-t0)*(1.f/5.f);
        for (int k=0; k<5; ++k) tau += natVolDensityFast(p+sunDir*(t0+(float(k)+.5f)*dt), t, wind, v0, v1, v2, v3)*dt;
    }
    return exp(-tau*.65f);
}

inline float3 natAmbientLight(float3 p, constant CoreView &view) {
    float4 bolt = natRow(view, 7);
    float3 amb = view.sunlightAndAmbient.w*mix(pow(max(view.horizonAndFog.xyz,float3(0.f)),float3(2.2f))*.48f+.14f, float3(.72f,.84f,1.04f), .5f);
#if ASHEN_GL
    if (view.daylight.x>0.f) amb = coreDaylight(p, float3(0.f,0.f,1.f), 0.f);
#else
    if (ASHEN_SOLAR) amb = coreDaylight(p, float3(0.f,0.f,1.f), 0.f, view);
#endif
    return amb+float3(.45f,.58f,.92f)*(bolt.w*.45f);
}

inline void natVolumesMarch(float3 eye, float3 way, float away, float2 pixel, float turn, bool mirrored,
                            constant CoreView &view
#if !ASHEN_GL
                            , CoreShadow shadow
#if ASHEN_RT
                            , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                            , thread float3 &scatter, thread float &trans) {
    float4 hdr = natRow(view, 0);
    int vStart = 8+int(hdr.y+.5f), count = min(int(hdr.z+.5f), 16);
    if (count<=0) return;
    float t = view.zenithAndTime.w, cap = min(away, 2500.f);
    float2 wind = view.climate.xy;
    int plumeIds[16], nPlumes = 0, slabIds[16], nSlabs = 0;
    float pT0[16], pT1[16], sT0[16], sT1[16];
    for (int i=0; i<count; ++i) {
        float t0, t1;
        float4 v0 = natRow(view, vStart+4*i), v1 = natRow(view, vStart+4*i+1), v2 = natRow(view, vStart+4*i+2), v3 = natRow(view, vStart+4*i+3);
        if (natVolumeHit(eye, way, cap, wind, v0, v1, v2, v3, t0, t1, true)) {
            if (v3.w<0.f) { slabIds[nSlabs] = i; sT0[nSlabs] = t0; sT1[nSlabs] = min(t1, t0+140.f); ++nSlabs; }
            else { plumeIds[nPlumes] = i; pT0[nPlumes] = t0; pT1[nPlumes] = t1; ++nPlumes; }
        }
    }
    if (nPlumes==0 && nSlabs==0) return;
    for (int a=0; a<nPlumes-1; ++a) for (int b=a+1; b<nPlumes; ++b) if (pT0[b]<pT0[a]) {
        int ti = plumeIds[a]; plumeIds[a] = plumeIds[b]; plumeIds[b] = ti;
        float f0 = pT0[a]; pT0[a] = pT0[b]; pT0[b] = f0; float f1 = pT1[a]; pT1[a] = pT1[b]; pT1[b] = f1;
    }
    int baseSteps = mirrored ? 8 : (view.shutter.w>2.f ? 16 : 26), nLamps = int(view.room.x);
    float jitter = natNoise(pixel, turn);

    int grpStart = 0;
    while (grpStart<nPlumes && trans>.02f) {
        float seg0 = pT0[grpStart], seg1 = pT1[grpStart], minR = natRow(view, vStart+4*plumeIds[grpStart]).w;
        int grpEnd = grpStart+1;
        while (grpEnd<nPlumes && pT0[grpEnd]<=seg1) {
            seg1 = max(seg1, pT1[grpEnd]);
            minR = min(minR, natRow(view, vStart+4*plumeIds[grpEnd]).w);
            ++grpEnd;
        }
        float span = seg1-seg0;
        if (span>1e-4f) {
            int steps = min(28, max(baseSteps, int(ceil(span/max(.18f, .65f*minR)))));
            float dt = span/float(steps);
            for (int s=0; s<steps && trans>.02f; ++s) {
                float cur = seg0+(float(s)+jitter)*dt;
                float3 p = eye+way*cur;
                float sigTot = 0.f; float3 scatterStep = float3(0.f), emitTot = float3(0.f);
                for (int m=grpStart; m<grpEnd; ++m) {
                    if (cur<pT0[m] || cur>pT1[m]) continue;
                    int idx = plumeIds[m];
                    float4 v0 = natRow(view, vStart+4*idx), v1 = natRow(view, vStart+4*idx+1), v2 = natRow(view, vStart+4*idx+2), v3 = natRow(view, vStart+4*idx+3);
                    float3 emit, alb; float g;
                    float sig = natVolumeField(p, t, wind, v0, v1, v2, v3, emit, alb, g);
                    if (sig<=1e-4f && max(emit.r, max(emit.g, emit.b))<=1e-4f) continue;
                    emitTot += emit;
                    if (sig>1e-4f) {
                        float probe = max(.024f, .50f*v0.w);
                        float3 inLight = natAmbientLight(p, view)*(.52f+.48f*saturate((p.z-v0.z)/max(v1.w,.2f)));
#if ASHEN_GL
                        CoreEmitter src = coreEmitter(p-view.cameraOrigin.xyz);
#else
                        CoreEmitter src = coreEmitter(p, view);
#endif
                        if (max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f) {
#if ASHEN_GL
                            float vis = corePlainSun(p-view.cameraOrigin.xyz);
                            float3 thru = vis>0.f ? sunThrough(p-view.cameraOrigin.xyz) : float3(0.f);
#else
                            float vis = corePlainSun(p, view, shadow);
#if ASHEN_RT
                            float3 thru = vis>0.f ? sunThrough(p, view, sceneAS, mesh) : float3(0.f);
#else
                            float3 thru = float3(vis>0.f ? 1.f : 0.f);
#endif
#endif
                            if (vis>0.f) {
                                float tau = natVolDensityFast(p+src.direction*probe, t, wind, v0, v1, v2, v3)*probe;
                                float hg = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, src.direction), 1e-3f), 1.5f);
                                inLight += src.energy*thru*(vis*(1.45f*hg+.08f))*(exp(-tau*.90f)+.28f*alb*exp(-tau*.23f));
                            }
                        }
                        if (v2.y>0.f) {
                            float3 fsrc = v0.xyz+normalize(v1.xyz+float3(1e-5f))*(.16f*v1.w), df = p-fsrc;
                            float selfTau = natVolDensityFast(p-normalize(df+float3(1e-5f))*probe, t, wind, v0, v1, v2, v3)*probe;
                            float curlShade = .36f+.82f*exp(-sig*v0.w*.68f);
                            inLight += float3(1.f,.32f,.055f)*(v2.y*v2.y*mix(3.2f,34.f,clamp(fract(v2.w),0.f,1.f))*v0.w*v0.w/(dot(df,df)+1.15f*v0.w*v0.w))*(exp(-selfTau*1.05f)+.28f*exp(-selfTau*.30f))*curlShade;
                        }
                        if (nLamps>0) {
                            // Importance-stratified lamp evaluation keeps multi-lamp smoke well within 1080p60 budget.
                            int evals = min(nLamps, 2);
                            int startL = nLamps<=2 ? 0 : int(fract(jitter*13.f+float(s)*.618034f)*float(nLamps));
                            for (int li=0; li<evals; ++li) {
                                int pick = (startL+li)%nLamps;
                                CoreLamp L = view.lamps[pick];
                                float far2;
                                float3 q = lampPoint(L, p, fract(jitter*7.f+float(li)*.37f), fract(jitter*11.f), far2);
                                float3 dl = q-p; float d2 = max(dot(dl,dl), .02f); float3 ldir = dl*rsqrt(d2);
                                float3 le = lampLight(L, ldir, max(far2, .02f))*(float(nLamps)/float(evals));
                                if (max(le.r, max(le.g, le.b))>.003f) {
#if !ASHEN_GL && ASHEN_RT
                                    if (!mirrored && d2>.04f) le *= emitterRay(p, q, sceneAS, mesh);
#endif
                                    float hgL = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, ldir), 1e-3f), 1.5f);
                                    inLight += le*(1.45f*hgL+.08f)*exp(-sig*probe*.45f);
                                }
                            }
                        }
                        sigTot += sig;
                        scatterStep += sig*(alb*inLight);
                    }
                }
                if (sigTot>1e-4f) {
                    float stepT = exp(-sigTot*dt);
                    scatter += trans*((scatterStep/sigTot)*(1.f-stepT)+emitTot*dt);
                    trans *= stepT;
                } else if (max(emitTot.r, max(emitTot.g, emitTot.b))>1e-4f) {
                    scatter += trans*emitTot*dt;
                }
            }
        }
        grpStart = grpEnd;
    }

    // Ground fog slabs.
    for (int m=0; m<nSlabs && trans>.02f; ++m) {
        int idx = slabIds[m];
        float4 v0 = natRow(view, vStart+4*idx), v1 = natRow(view, vStart+4*idx+1), v2 = natRow(view, vStart+4*idx+2), v3 = natRow(view, vStart+4*idx+3);
        int steps = mirrored ? 6 : (view.shutter.w>2.f ? 10 : 16);
        float dt = (sT1[m]-sT0[m])/float(steps);
        for (int s=0; s<steps && trans>.02f; ++s) {
            float3 p = eye+way*(sT0[m]+(float(s)+jitter)*dt);
            float3 emit, alb; float g;
            float sig = natVolumeField(p, t, wind, v0, v1, v2, v3, emit, alb, g);
            if (sig<=1e-5f) continue;
            float3 inLight = natAmbientLight(p, view)*.9f;
#if ASHEN_GL
            CoreEmitter src = coreEmitter(p-view.cameraOrigin.xyz);
            float vis = corePlainSun(p-view.cameraOrigin.xyz);
#else
            CoreEmitter src = coreEmitter(p, view);
            float vis = corePlainSun(p, view, shadow);
#endif
            if (vis>0.f && max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f) {
                float hg = .079577f*(1.f-g*g)/pow(max(1.f+g*g-2.f*g*dot(way, src.direction), 1e-3f), 1.5f);
                inLight += src.energy*(vis*(1.15f*hg+.12f));
            }
            for (int li=0; li<min(nLamps, 4); ++li) {
                CoreLamp L = view.lamps[li];
                float3 q = .5f*(L.from.xyz+L.to.xyz), dl = q-p;
                float d2 = max(dot(dl,dl), .05f); float3 ldir = dl*rsqrt(d2);
                inLight += lampLight(L, ldir, d2)*(.5f+.9f*saturate(dot(way, ldir)*.5f+.5f));
            }
            float stepT = exp(-sig*dt);
            scatter += trans*(alb*inLight)*(1.f-stepT);
            trans *= stepT;
        }
    }
}

#if !ASHEN_GL && ASHEN_RT
inline void natureReflect(float3 from, float3 dir, float dist, float dice, constant CoreView &view,
                          CoreShadow shadow, CoreWorld sceneAS, const device CoreObject *mesh, thread float3 &endLight) {
    float4 hdr = natRow(view, 0);
    if (hdr.z<=0.f) return;
    float vTrans = 1.f; float3 vScat = float3(0.f);
    natVolumesMarch(from, dir, dist, float2(dice*512.f, fract(dice*37.f)*512.f), view.shutter.z, true, view, shadow, sceneAS, mesh, vScat, vTrans);
    endLight = endLight*vTrans+vScat;
}
#endif
// END NATURE_VOLS

// BEGIN NATURE_WEATHER
// 3D depth-occluded rain, snow and custom particles: variable Marshall-Palmer streak lengths and
// brightness, inverse-square lamp flashing via engine light calls, and distance fade without a second rain haze.
inline void natWeatherMarch(float3 eye, float3 way, float away, float2 pixel, float turn, bool mirrored,
                            constant CoreView &view
#if !ASHEN_GL
                            , CoreShadow shadow
#if ASHEN_RT
                            , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                            , thread float3 &scatter, thread float &trans) {
    if (mirrored) return;
    float4 pr0 = natRow(view, 4), pr1 = natRow(view, 5), pr2 = natRow(view, 6);
    float amt = pr0.x;
    if (amt<=.001f) return;
    float rBase = max(pr0.y, .0003f), streak = max(pr0.z, 0.f), flutter = max(pr0.w, 0.f);
    float streakK = saturate(streak);
    float3 baseVel = pr1.xyz, tint = pr2.rgb;
    float glow = max(pr1.w, 0.f), seed = floor(pr2.w+5e-4f), t = view.zenithAndTime.w;
    float2 wind = view.climate.xy;
    float pixAng = 2.f/(max(length(float3(view.camera[0][1], view.camera[1][1], view.camera[2][1])), .5f)*max(view.viewportAndFlags.y, 360.f));
    int nLamps = int(view.room.x);
    float3 skyAmb = natAmbientLight(eye+way*6.f, view);

    // Four distance bands to 66 m: keeps 1080p60 storm under 25 ms while rain fades smoothly into the base rain fog.
    float cBase[4] = {.31f, .72f, 1.72f, 4.25f};
    float sStarts[4] = {.40f, 2.3f, 7.4f, 20.0f};
    float sEnds[4] = {3.1f, 9.2f, 24.5f, 66.0f};
    float prob = saturate((.42f+.20f*streakK)*min(amt, 2.2f));
    float3 sw = float3(abs(way.x)<1e-6f ? (way.x<0.f ? -1e-6f : 1e-6f) : way.x,
                       abs(way.y)<1e-6f ? (way.y<0.f ? -1e-6f : 1e-6f) : way.y,
                       abs(way.z)<1e-6f ? (way.z<0.f ? -1e-6f : 1e-6f) : way.z);
    float3 invWay = 1.f/sw;
    int3 stepDir = int3(way.x>=0.f ? 1 : -1, way.y>=0.f ? 1 : -1, way.z>=0.f ? 1 : -1);

    for (int lvl=0; lvl<4 && trans>.03f; ++lvl) {
        float s0 = sStarts[lvl], s1 = min(sEnds[lvl], away);
        if (s1<=s0) continue;
        float cs = cBase[lvl]*(1.f-.14f*streakK);
        float3 cs3 = float3(cs, cs, cs*(1.f+2.4f*streakK));
        float3 vel = float3(baseVel.xy+wind*(.82f+.33f*streakK), baseVel.z*(1.f+.10f*float(lvl)));
        float speed = max(length(vel), .05f);
        float3 uVel = vel/speed;
        float3 off = float3(13.7f*float(lvl)+seed*3.1f, 29.3f*float(lvl)+seed*5.7f, 7.9f*float(lvl));
        float3 gStart = (eye+way*s0-vel*t+off)/cs3, tDelta = abs(cs3*invWay);
        int3 cell = int3(floor(gStart));
        float3 bOff = float3(way.x>=0.f ? 1.f : 0.f, way.y>=0.f ? 1.f : 0.f, way.z>=0.f ? 1.f : 0.f);
        float3 nextB = (float3(cell)+bOff)*cs3-(eye-vel*t+off);
        float3 tMax = s0+max((nextB-way*s0)*invWay, float3(0.f));
        float sCur = s0;

        for (int step=0; step<11 && sCur<s1 && trans>.03f; ++step) {
            float sNext = min(min(tMax.x, min(tMax.y, tMax.z)), s1);
            float3 cf = float3(cell);
            float h0 = studioHash(cf+float3(seed, float(lvl)*19.f, 3.7f));
            if (h0<prob) {
                float h1 = studioHash(cf+float3(7.1f,13.3f,29.7f));
                float h2 = studioHash(cf+float3(19.9f,3.1f,41.3f));
                float h3 = studioHash(cf+float3(37.7f,23.9f,11.1f));
                float h4 = studioHash(cf+float3(53.1f,11.7f,23.3f));
                float3 cLoc = float3(.20f+.60f*h1, .20f+.60f*h2, .24f+.52f*h3);
                if (flutter>1e-4f) {
                    float ph = 6.283185f*h0+2.1f*t;
                    cLoc = clamp(cLoc+flutter*float3(sin(ph), cos(ph*.87f+1.3f), .28f*sin(ph*1.4f)), float3(.08f), float3(.92f));
                }
                float3 cWorld = (cf+cLoc)*cs3+vel*t-off;
                float sHit0 = dot(cWorld-eye, way);
                // Per-drop size distribution drives both physical radius and streak length.
                float sizeVar = .38f+1.45f*h4*h4;
                float rPhys = rBase*sizeVar*(1.f+.42f*float(lvl));
                float rPix = max(sHit0*pixAng*mix(.84f, .58f, streakK), .00055f);
                float rBokeh = (1.f-.88f*streakK)*(sHit0<1.45f ? .015f*saturate((1.45f-sHit0)/1.05f) : 0.f);
                float rEff = max(max(rPhys, rPix), rBokeh);
                float lenVar = .26f+1.55f*h1*h1;
                float hL = rBokeh>rPhys*1.2f ? 0.f : min(.24f*cs3.z, streak*(.072f+.012f*speed)*lenVar*(1.f+.22f*float(lvl)));
                float3 w0 = eye-cWorld;
                float b = dot(way, uVel);
                float uSeg = hL>1e-4f ? clamp((dot(w0,uVel)-b*dot(w0,way))/max(1e-5f, 1.f-b*b), -hL, hL) : 0.f;
                float3 pDrop = cWorld+uVel*uSeg, rel = pDrop-eye;
                float sHit = dot(rel, way);
                float3 miss = rel-way*sHit;
                float alongV = dot(miss, uVel);
                float dPerp = (hL>.02f || rBokeh>rPhys) ? length(miss) : sqrt(max(0.f, dot(miss,miss)-.45f*alongV*alongV));
                float alpha = 0.f;
                if (sHit>.36f && sHit<away && dPerp<rEff) {
                    // Motion-blurred drop has a slightly denser leading head and soft feathered tail.
                    float endTaper = hL>.01f ? (1.f-smoothstep(.28f*hL, hL, abs(uSeg)))*(.72f+.28f*smoothstep(-hL, hL*.4f, uSeg)) : 1.f;
                    float nearFade = smoothstep(.36f+18.f*rBase, .82f+42.f*rBase, sHit);
                    float area2D = min(.92f, 1.35f*saturate((rPhys*rPhys)/max(rEff*rEff, 1e-8f)))*nearFade;
                    float line1D = (.18f+.34f*sizeVar)*saturate(rPhys/rEff)*smoothstep(.38f, 1.7f, sHit);
                    float prof = (rBokeh>rPhys) ? (.35f+.65f*smoothstep(rEff, rEff*.45f, dPerp))*smoothstep(rEff, rEff*.72f, dPerp)
                                                : pow(smoothstep(rEff, rEff*.10f, dPerp), mix(1.f, 1.38f, streakK));
                    // Rain streaks fade with distance into atmospheric haze; snow keeps visibility further out.
                    float distFade = mix(1.f/(1.f+.018f*sHit), exp(-sHit*.040f)/(1.f+.058f*sHit), streakK);
                    alpha = mix(area2D, line1D, streakK)*prof*endTaper*distFade;
                }
                if (alpha>.0025f) {
                    float3 wHit = eye+way*sHit;
                    float shelter = 1.f;
#if !ASHEN_GL && ASHEN_RT
                    if (sHit<14.f && wHit.z<9.f && alpha>.012f) {
                        float reachS = uVel.z<-.05f ? 12.f : min(9.f, max(0.f, wHit.z-.08f));
                        if (reachS>.12f) {
                            float3 roofVis = emitterRay(wHit, wHit-uVel*reachS, sceneAS, mesh);
                            shelter = max(roofVis.r, max(roofVis.g, roofVis.b));
                        }
                    }
#endif
                    if (shelter>.05f) {
                        float bandFade = smoothstep(s0*.85f, s0*1.18f, sHit)*(lvl==3 ? (1.f-smoothstep(48.f, 66.f, sHit)) : (1.f-smoothstep(sEnds[lvl]*.76f, sEnds[lvl], sHit)));
                        alpha *= shelter*bandFade;
                        if (alpha>.002f) {
                            float3 pLight = skyAmb*mix(.92f, .52f, streakK)+glow*2.2f;
#if ASHEN_GL
                            CoreEmitter src = coreEmitter(wHit-view.cameraOrigin.xyz);
#else
                            CoreEmitter src = coreEmitter(wHit, view);
#endif
                            if (max(src.energy.r, max(src.energy.g, src.energy.b))>1e-4f) {
#if ASHEN_GL
                                float vis = corePlainSun(wHit-view.cameraOrigin.xyz);
#else
                                float vis = corePlainSun(wHit, view, shadow);
#endif
                                float cSun = dot(way, src.direction);
                                float phase = mix(.52f+.58f*pow(saturate(cSun*.5f+.5f), 2.5f),
                                                  .20f+1.65f*pow(saturate(cSun*.5f+.5f), 5.f), streakK);
                                pLight += src.energy*(vis*phase);
                            }
                            for (int li=0; li<min(nLamps, 6); ++li) {
                                CoreLamp L = view.lamps[li];
                                float far2;
                                float3 q = lampPoint(L, wHit, .5f, .5f, far2);
                                float3 dl = q-wHit; float d2 = max(dot(dl,dl), .04f);
                                float3 ldir = dl*rsqrt(d2);
                                float3 le = lampLight(L, ldir, max(far2, .04f));
                                // Glint brightening as rain drops pass through a lamp's near field.
                                float nearBoost = mix(1.f, 1.f+2.4f*exp(-d2*.08f), streakK);
                                float lPh = mix(.65f, .35f+2.2f*pow(saturate(dot(way, -ldir)*.5f+.5f), 4.5f), streakK);
                                pLight += le*(lPh*nearBoost);
                            }
                            float brightVar = mix(.82f+.36f*h2, .48f+1.15f*h2*h2, streakK);
                            scatter += trans*alpha*(tint*pLight*brightVar);
                            trans *= (1.f-alpha*mix(.74f, .30f, streakK));
                        }
                    }
                }
            }
            sCur = sNext;
            if (tMax.x<=tMax.y && tMax.x<=tMax.z) { tMax.x += tDelta.x; cell.x += stepDir.x; }
            else if (tMax.y<=tMax.z) { tMax.y += tDelta.y; cell.y += stepDir.y; }
            else { tMax.z += tDelta.z; cell.z += stepDir.z; }
        }
    }
}

inline void natureAir(float3 eye, float3 way, float away, float2 pixel, float turn, constant CoreView &view
#if !ASHEN_GL
                      , CoreShadow shadow
#if ASHEN_RT
                      , CoreWorld sceneAS, const device CoreObject *mesh
#endif
#endif
                      , thread float3 &rgb) {
    float3 scatter = float3(0.f); float trans = 1.f;
#if ASHEN_GL
    natVolumesMarch(eye, way, away, pixel, turn, false, view, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, scatter, trans);
#else
#if ASHEN_RT
    natVolumesMarch(eye, way, away, pixel, turn, false, view, shadow, sceneAS, mesh, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, shadow, sceneAS, mesh, scatter, trans);
#else
    natVolumesMarch(eye, way, away, pixel, turn, false, view, shadow, scatter, trans);
    natWeatherMarch(eye, way, away, pixel, turn, false, view, shadow, scatter, trans);
#endif
#endif
    if (trans<.9999f || max(scatter.r, max(scatter.g, scatter.b))>1e-5f) {
#if ASHEN_LINEAR
        rgb = rgb*trans+scatter;
#else
        float3 lin = -log(max(float3(1.f)-pow(min(rgb, float3(.9999f)), float3(2.2f)), float3(1e-4f)));
        lin = lin*trans+scatter;
        rgb = pow(float3(1.f)-exp(-max(lin, float3(0.f))), float3(1.f/2.2f));
#endif
    }
}

#if !ASHEN_GL
template<typename DepthTex>
inline float3 natureAirPass(DepthTex depth, uint2 at, float2 ndc, float3 eye, constant CoreView &view, CoreShadow shadow
#if ASHEN_RT
                          , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                          , float3 rgb) {
#if ASHEN_MANY
    float zN = depth.read(at, uint(view.shutter.z)%depth.get_num_samples());
#else
    float zN = depth.read(at);
#endif
    float4 eN = view.inverseCamera*float4(ndc, view.room.w>0 ? zN : zN*2.f-1.f, 1.f);
    float3 wN = eN.xyz/eN.w-eye; float dN = length(wN); wN /= max(dN, 1e-6f);
    if (view.room.w>0 ? zN<=0.f : zN>=1.f) dN = 1e4f;
    natureAir(eye, wN, dN, float2(at), view.shutter.z, view, shadow
#if ASHEN_RT
              , sceneAS, mesh
#endif
              , rgb);
    return rgb;
}
#endif
// END NATURE_WEATHER

// BEGIN NATURE_SURF
// Analytical gradient for smooth raindrop impact rings on water and puddles (zero 2x2 quad stair-stepping).
inline float2 natRainRingsGrad(float2 xy, float t, float foot, float amount) {
    if (foot>.26f) return float2(0.f);
    float filt = (1.f-smoothstep(.04f, .24f, foot))*min(1.4f, amount);
    float2 gSum = float2(0.f);
    float scales[2] = {2.1f, 3.6f};
    float rates[2] = {1.35f, 1.95f};
    for (int s=0; s<2; ++s) {
        float2 g = xy*scales[s]+float(s)*17.3f, baseC = floor(g), fg = fract(g);
        int2 qOff = int2(fg.x>=.5f ? 0 : -1, fg.y>=.5f ? 0 : -1);
        for (int j=0; j<=1; ++j) for (int i=0; i<=1; ++i) {
            float2 cell = baseC+float2(float(qOff.x+i), float(qOff.y+j));
            float h0 = studioHash(float3(cell, 3.1f+float(s)*7.f));
            if (h0>.62f*saturate(amount)) continue;
            float2 ctr = cell+.22f+.56f*float2(studioHash(float3(cell,5.7f)), studioHash(float3(cell,9.3f)));
            float2 dxy = (g-ctr)/scales[s];
            float r = length(dxy), life = fract(t*rates[s]+h0*7.13f)/rates[s], front = .72f*life;
            if (r>1e-4f && r<front+.07f && r<.48f) {
                float env = exp(-life*3.6f)*exp(-pow((r-front*.86f)/(.038f+.08f*life),2.f))*smoothstep(front+.045f, front-.025f, r);
                float dhdr = env*cos(62.f*(r-front))*62.f*(.0032f/(1.f+.55f*float(s))) - r*exp(-r*r/.0005f)*exp(-life*16.f)*16.8f;
                gSum += (dxy/r)*dhdr;
            }
        }
    }
    return gSum*filt;
}

// Analytical surface gradient of wet-glass rivulets, daughter beads and contact-angle droplets:
// C1-continuous per-pixel normals so bright lamps refracted behind wet glass never stair-step in 2x2 blocks.
inline float3 natWetGlassNormal(float3 n, float3 p, float t, float foot, float rainWet) {
    float3 gVec = float3(0.f, 0.f, -1.f)-n*(-n.z);
    float3 downG = dot(gVec, gVec)>1e-4f ? normalize(gVec) : brushAxis(n);
    float3 sideG = cross(n, downG);
    float uG = dot(p, sideG), yG = dot(p, downG);
    float2 gradG = float2(0.f);
    float wiped = 0.f;
    float fadeR = 1.f-smoothstep(.02f, .16f, foot*8.f);

    if (fadeR>.005f) {
        for (int rk=0; rk<2; ++rk) {
            float pitch = rk==0 ? .17f : .095f;
            float col = floor(uG/pitch+float(rk)*11.3f);
            float hR = studioHash(float3(col, float(rk), 17.1f));
            if (hR<.68f*saturate(rainWet)) {
                // Smooth sin-sum meander so dzig/dy is analytical too.
                float y1 = yG*5.4f+hR*13.f, y2 = yG*13.2f+hR*29.f;
                float zig = .14f*pitch*(sin(y1)+.42f*sin(y2+1.7f));
                float dzigDy = .14f*pitch*(5.4f*cos(y1)+.42f*13.2f*cos(y2+1.7f));
                float du = (fract(uG/pitch+float(rk)*11.3f)-.5f)*pitch-zig;
                float spd = (.26f+.34f*hR)*(.6f+.4f*saturate(1.f-abs(n.z)));
                float cyc = .48f+.26f*hR;
                float yTravel = spd*t+.028f*sin(6.8f*t+hR*19.f)+hR*3.7f;
                float above = fract((yTravel-yG)/cyc)*cyc; // increases as yG decreases (d(above)/dyG = -1)
                float dy = above-.018f;
                float sy = dy>0.f ? .55f : 1.35f;
                float rad = .0072f, invR2 = 1.f/(rad*rad);
                float q2 = (du*du+(dy*sy)*(dy*sy))*invR2;
                if (q2<1.f) {
                    float dHdq = -1.45f*pow(1.f-q2, .45f)*.0038f*fadeR;
                    float ddu = 2.f*du*invR2;
                    float ddy = 2.f*dy*sy*sy*invR2*(-1.f) - ddu*dzigDy;
                    gradG += float2(dHdq*ddu, dHdq*ddy);
                }
                // Smooth sinusoidal daughter beads along the wake above the teardrop.
                float beadChain = .5f+.5f*sin(yG*115.f+col*7.3f);
                float wTrail = .0038f*(.65f+.48f*beadChain);
                float qT = (du*du)/(wTrail*wTrail);
                float wakeEnv = smoothstep(.82f*cyc, .02f, above)*smoothstep(.004f, .028f, above);
                if (qT<1.f && wakeEnv>.005f) {
                    float hAmp = .0016f*wakeEnv*(.38f+.62f*beadChain)*fadeR;
                    float dhdu = hAmp*(-1.35f*pow(1.f-qT, .35f))*(2.f*du/(wTrail*wTrail));
                    float dhdy = -dhdu*dzigDy + (.0016f*wakeEnv*fadeR*.62f*.5f*115.f*cos(yG*115.f+col*7.3f))*pow(1.f-qT, 1.35f)*.12f;
                    gradG += float2(dhdu, dhdy);
                }
                wiped = max(wiped, exp(-pow(du/.009f, 2.f))*smoothstep(.75f*cyc, .01f, above));
            }
        }
    }

    // Three scales of stationary contact-angle droplets with analytical gradients.
    float scalesG[3] = {26.f, 56.f, 112.f};
    for (int dk=0; dk<3; ++dk) {
        float sc = scalesG[dk];
        float fadeD = 1.f-smoothstep(.01f, .09f, foot*sc*.22f);
        if (fadeD<=.005f) continue;
        float2 guv = float2(uG, yG)*sc+float(dk)*19.7f, dc = floor(guv);
        float hd = studioHash(float3(dc, 41.f+float(dk)*13.f));
        if (hd<(.52f+.10f*float(dk))*saturate(rainWet)*(1.f-.85f*wiped)) {
            float2 ctr = .24f+.52f*float2(studioHash(float3(dc,3.7f)), studioHash(float3(dc,8.9f)));
            float2 d = fract(guv)-ctr;
            float sy = d.y>0.f ? 1.18f : .78f;
            float rad = .17f+.17f*hd, invR2 = 1.f/(rad*rad);
            float r2 = (d.x*d.x+(d.y*sy)*(d.y*sy))*invR2;
            if (r2<1.f) {
                float amp = (.0072f/sc)*(dk==2 ? .48f : 1.f)*fadeD;
                float dH = -1.4f*pow(1.f-r2, .4f)*amp;
                gradG += float2(dH*(2.f*d.x*invR2*sc), dH*(2.f*d.y*sy*sy*invR2*sc));
            }
        }
    }
    if (dot(gradG, gradG)>1e-10f) return normalize(n-gradG.x*sideG-gradG.y*downG);
    return n;
}

inline void natureSurface(float3 p, float3 ground, float3 v, float3 px, float3 py, float foot, float4 data,
                          float3 finishIn, bool figure, bool smoke, float transmission, float mirrorMode, float lies,
                          constant CoreView &view
#if !ASHEN_GL && ASHEN_RT
                          , CoreWorld sceneAS, const device CoreObject *mesh
#endif
                          , thread float3 &n, thread float3 &base, thread float &roughness, thread float &metalness,
                          thread float &refl, thread bool &unlit, thread float &oceanFoam, thread float &oceanCrest, thread bool &isOcean) {
    float4 hdr = natRow(view, 0), w0 = natRow(view, 1), w1 = natRow(view, 2);
    isOcean = hdr.x>0.f && data.w<-13.8f && data.w>-14.2f;
    oceanFoam = 0.f; oceanCrest = 0.f;
    float oceanDepth = 30.f;
    bool underWater = view.viewportAndFlags.w>=0.f && hdr.x>0.f && view.eyeAndPlane.z<w0.y-.005f;

    if (isOcean) {
        float3 wNorm = n;
        if (foot<1.8f) {
            natWaterDisplace(float3(p.xy, w0.y), view.zenithAndTime.w, foot, view, wNorm, oceanFoam, oceanCrest, oceanDepth);
        } else {
            oceanFoam = smoothstep(.85f, 2.2f, hdr.x)*.16f;
        }
        float3 smoothN = normalize(mix(n, wNorm, .88f));
        float t = view.zenithAndTime.w, chopK = .45f+.65f*w0.x;
        float2 wf = w1.xy;
        float f0 = 1.f/(1.f+4.f*foot*foot), f1 = 1.f/(1.f+16.f*foot*foot), f2 = 1.f/(1.f+48.f*foot*foot);
        // Analytical finite-step capillary normal so water facets stay smooth without 2x2 quad stair-steps.
        float e = max(.018f, .45f*foot);
        float2 q0 = p.xy*.75f-wf*.35f*t, q1 = p.xy*2.2f-wf*.55f*t+5.f, q2 = p.xy*6.8f-wf*.85f*t+13.f;
        float wS = min(hdr.x*1.5f, 1.4f)*chopK;
        float hC = f0*.042f*(1.f-abs(2.f*coreGrain(float3(q0,.28f*t))-1.f))*wS + f1*.020f*coreGrain(float3(q1,.48f*t))*chopK + f2*.008f*coreGrain(float3(q2,.92f*t))*chopK;
        float hX = f0*.042f*(1.f-abs(2.f*coreGrain(float3(q0+float2(e*.75f,0.f),.28f*t))-1.f))*wS + f1*.020f*coreGrain(float3(q1+float2(e*2.2f,0.f),.48f*t))*chopK + f2*.008f*coreGrain(float3(q2+float2(e*6.8f,0.f),.92f*t))*chopK;
        float hY = f0*.042f*(1.f-abs(2.f*coreGrain(float3(q0+float2(0.f,e*.75f),.28f*t))-1.f))*wS + f1*.020f*coreGrain(float3(q1+float2(0.f,e*2.2f),.48f*t))*chopK + f2*.008f*coreGrain(float3(q2+float2(0.f,e*6.8f),.92f*t))*chopK;
        n = normalize(smoothN-float3((hX-hC)/e, (hY-hC)/e, 0.f));

        if (underWater) {
            float3 nUp = normalize(float3(n.xy, abs(n.z)));
            float3 refr = refract(-v, -nUp, 1.333f);
            float cosI = saturate(dot(-v, nUp));
            float fTir = (dot(refr,refr)>.5f && refr.z>0.f) ? saturate(.02f+.98f*pow(1.f-cosI,5.f)) : 1.f;
            float3 aboveLin = float3(0.f);
            if (fTir<.999f) {
                float3 envSrgb = mix(view.horizonAndFog.xyz, view.zenithAndTime.xyz, pow(saturate(refr.z), .58f));
#if ASHEN_GL
                if (view.daylight.x>0.f) envSrgb = pow(max(coreDaySky(refr, true), float3(0.f)), float3(1.f/2.2f));
#else
                if (ASHEN_SOLAR) envSrgb = pow(max(coreDaySky(refr, view, true), float3(0.f)), float3(1.f/2.2f));
#endif
                aboveLin = pow(max(envSrgb, float3(0.f)), float3(2.2f));
                float sunG = pow(saturate(dot(refr, view.directionAndPower.xyz)), 180.f);
                aboveLin += view.sunlightAndAmbient.xyz*(view.directionAndPower.w*2.4f*sunG);
            }
            float3 sunAmb = view.sunlightAndAmbient.xyz*min(1.5f, view.directionAndPower.w*.40f)+view.sunlightAndAmbient.w*.55f;
            float3 tirLin = float3(.009f,.064f,.102f)*sunAmb*(.55f+.45f*oceanFoam);
            float surfDist = length(view.eyeAndPlane.xyz-p);
            float3 uwSurf = mix(aboveLin, tirLin, fTir)*exp(-float3(.18f,.052f,.034f)*min(surfDist,32.f))
                          + float3(.008f,.055f,.088f)*sunAmb*(1.f-exp(-.07f*surfDist));
#if ASHEN_GL
            base = onScreen(clamp(uwSurf, float3(0.f), float3(.96f)));
#else
            base = onScreen(clamp(uwSurf, float3(0.f), float3(.96f)), view);
#endif
            unlit = true; refl = 0.f; metalness = 0.f; roughness = 1.f;
            return;
        }
        float3 fq = float3(p.xy*3.0f-wf*.42f*t, .36f*t);
        float c1 = 1.f-abs(2.f*coreGrain(fq)-1.f), c2 = 1.f-abs(2.f*coreGrain(fq*3.1f+7.3f)-1.f);
        float lace = pow(.52f*c1+.48f*c2, 2.25f);
        oceanFoam = saturate(oceanFoam*smoothstep(.26f, .78f, lace+.36f*oceanFoam));
        float bedShare = saturate(w1.w)*(1.f-metalness)*smoothstep(.08f, .35f, hdr.x)*smoothstep(0.f, .18f, oceanDepth);
        if (oceanDepth<3.2f && bedShare>.01f) {
            float3 sandBed = float3(.24f,.185f,.125f)*(.88f+.24f*coreGrain(float3(p.xy*1.6f, 3.f)));
            float3 transW = exp(-float3(.48f,.17f,.13f)*max(oceanDepth, .02f)*1.45f);
            base = mix(base, sandBed, transW*bedShare*(1.f-oceanFoam));
        }
        base = mix(base, float3(.86f,.90f,.93f), oceanFoam);
        float distVar = min(.16f, .016f*w0.x*smoothstep(1.5f, 18.f, foot*12.f));
        roughness = mix(max(finishIn.x, sqrt(distVar)), .62f, oceanFoam);
        refl *= (1.f-.88f*oceanFoam);
    }

    if (unlit || smoke) return;
    float snowCover = view.climate.w, rainWet = view.climate.z;
    float4 pr2 = natRow(view, 6);
    float puddleCov = fract(pr2.w)*2.f;
    float2 wWind = view.climate.xy;

    // Settled snow: thick rounded caps on roofs, ledges, edges and branches, corner drifts, and fire-melt clearings.
    if (snowCover>.001f && !isOcean && !figure && transmission<.05f) {
        float driftN = .54f*coreGrain(p*1.05f+float3(4.1f,2.3f,0.f))+.30f*coreGrain(p*3.2f+11.f)+.16f*coreGrain(p*10.5f+23.f);
        float shelter = 1.f, corner = 0.f, ledgeBank = 0.f;
        float3 driftPush = float3(0.f);
        // Rounded snow cornice roll right at sharp upper edges (roof eaves, box tops, branches).
        float edgeCurv = saturate(length(fwidth(n))*.024f/max(foot, 1e-4f));
#if !ASHEN_GL && ASHEN_RT
        float2 swirl = (float2(driftN, coreGrain(p*1.8f+17.f))-.5f)*.52f;
        float2 wTilt = float2(-.22f*wWind.x, -.22f*wWind.y);
        float3 upA = normalize(float3(wTilt.x+.42f+swirl.x, wTilt.y+.24f+swirl.y, 1.f));
        float3 upB = normalize(float3(wTilt.x-.38f-swirl.y, wTilt.y-.32f+swirl.x, 1.f));
        float3 sVisA = emitterRay(ground+n*.015f, ground+n*.015f+upA*18.f, sceneAS, mesh);
        float3 sVisB = emitterRay(ground+n*.015f, ground+n*.015f+upB*18.f, sceneAS, mesh);
        shelter = .52f*max(sVisA.r, max(sVisA.g, sVisA.b))+.48f*max(sVisB.r, max(sVisB.g, sVisB.b));
        if (n.z>.28f) {
            float2 dirs4[4] = {float2(1.f,0.f), float2(-1.f,0.f), float2(0.f,1.f), float2(0.f,-1.f)};
            float2 wDir = length(wWind)>.05f ? normalize(wWind) : float2(.8f,.2f);
            for (int c=0; c<4; ++c) {
                ray cr; cr.origin = ground+n*.015f+float3(0.f,0.f,.05f);
                cr.direction = float3(dirs4[c], .05f); cr.min_distance = .008f; cr.max_distance = .82f;
                auto ch = coreMeet(cr, sceneAS);
                if (ch.type!=intersection_type::none && coreOptics(mesh[ch.geometry_id].albedo.w).x<.1f) {
                    float nearK = 1.f-ch.distance/.82f;
                    corner += nearK*nearK*(.78f+.42f*dot(dirs4[c], wDir));
                    driftPush -= float3(dirs4[c], 0.f)*(nearK*.38f);
                }
            }
            corner = min(corner, 1.6f);
        } else if (n.z>-.12f) {
            // Snow banked at wall foot + overhanging roof cornice lip on eaves.
            ray dr; dr.origin = ground+n*.035f+float3(0.f,0.f,.01f);
            dr.direction = float3(0.f,0.f,-1.f); dr.min_distance = .005f; dr.max_distance = .30f;
            auto dh = coreMeet(dr, sceneAS);
            if (dh.type!=intersection_type::none && coreOptics(mesh[dh.geometry_id].albedo.w).x<.1f) {
                if (coreHit(mesh[dh.geometry_id], dh.primitive_id, dh.triangle_barycentric_coord).normal.z>.55f) {
                    float bankH = (.15f+.16f*driftN)*min(snowCover, 1.45f);
                    ledgeBank = smoothstep(bankH, bankH*.15f, dh.distance);
                    driftPush = n*.45f;
                }
            }
            if (ledgeBank<.5f && p.z>.8f) {
                float capReach = (.09f+.09f*driftN)*min(snowCover, 1.45f);
                float3 roofProbe = ground-n*.05f+float3(0.f,0.f,capReach);
                ray ur; ur.origin = roofProbe; ur.direction = float3(0.f,0.f,-1.f); ur.min_distance = .002f; ur.max_distance = capReach+.035f;
                auto uh = coreMeet(ur, sceneAS);
                if (uh.type!=intersection_type::none && coreHit(mesh[uh.geometry_id], uh.primitive_id, uh.triangle_barycentric_coord).normal.z>.62f) {
                    float3 openTop = emitterRay(roofProbe+float3(0.f,0.f,.03f), roofProbe+float3(0.f,0.f,16.f), sceneAS, mesh);
                    if (max(openTop.r, max(openTop.g, openTop.b))>.45f) {
                        ledgeBank = max(ledgeBank, smoothstep(capReach, capReach*.20f, capReach-uh.distance+.018f));
                        driftPush = normalize(n+float3(0.f,0.f,.85f))*.55f;
                    }
                }
            }
        }
#endif
        float shelterSoft = smoothstep(.08f, .72f, shelter+.24f*(driftN-.35f));
        float edgeCap = edgeCurv*smoothstep(.05f, .42f, n.z)*.52f;
#if ASHEN_GROW
        // Clump snow on upper boughs and branch tips; never coat whole needle cards via wall-bank probes.
        float bough = .64f*coreGrain(p*1.65f+float3(2.1f,7.3f,4.9f))+.36f*coreGrain(p*4.8f+11.f);
        float snowMask = shelterSoft*smoothstep(.15f, .58f, n.z)*smoothstep(.42f, .72f, bough+.22f*n.z)*saturate(snowCover*1.15f);
#else
        float topSnow = smoothstep(.22f, .48f, n.z+.18f*edgeCurv)*smoothstep(.40f-.14f*min(snowCover,1.4f), .66f-.10f*min(snowCover,1.4f), n.z+.34f*corner+.24f*(driftN-.45f)+edgeCap);
        float snowMask = shelterSoft*max(topSnow, ledgeBank*.92f)*saturate(snowCover*1.15f);
#endif

        // Fire clearings melt snow organically with a dark wet margin.
        float meltWet = 0.f;
        int vStart = 8+int(hdr.y+.5f), nVols = min(int(hdr.z+.5f), 16);
        for (int vi=0; vi<nVols && snowMask>.001f; ++vi) {
            float4 v0 = natRow(view, vStart+4*vi), v2 = natRow(view, vStart+4*vi+2);
            if (v2.y>.05f) {
                float3 warpP = p+(float3(coreGrain(p*1.25f+3.1f), coreGrain(p*1.25f+19.7f), 0.f)-.5f)*(v0.w*1.65f)
                                +(float3(coreGrain(p*3.4f+7.3f), coreGrain(p*3.4f+29.1f), 0.f)-.5f)*(v0.w*.72f);
                float rMelt = v0.w*(2.45f+1.40f*v2.y), df = length(warpP-v0.xyz);
                float keep = smoothstep(rMelt*.62f, rMelt*1.14f, df);
                meltWet = max(meltWet, (1.f-keep)*smoothstep(rMelt*1.28f, rMelt*.72f, df));
                snowMask *= keep;
            }
        }
        if (meltWet>.01f) {
            base *= 1.f-.42f*meltWet*(1.f-metalness);
            roughness = mix(roughness, .14f, .62f*meltWet);
        }
        if (snowMask>.005f) {
            float fine = (coreGrain(p*26.f)-.5f)*(1.f-smoothstep(.04f,.22f,foot*26.f));
            float sparkle = smoothstep(.78f,.96f,coreGrain(p*95.f+v*.4f))*(1.f-smoothstep(.015f,.07f,foot*20.f));
            float3 pillowN = normalize(mix(n, normalize(float3(0.f,0.f,1.f)+driftPush), (.48f+.22f*edgeCurv)*snowMask*saturate(.32f+corner+ledgeBank+edgeCurv)));
            float eS = max(.015f, .4f*foot);
            float dX = coreGrain((p+float3(eS,0.f,0.f))*1.6f)-coreGrain(p*1.6f);
            float dY = coreGrain((p+float3(0.f,eS,0.f))*1.6f)-coreGrain(p*1.6f);
            pillowN = normalize(pillowN-float3(dX,dY,0.f)*(.022f*snowMask/eS));
            n = normalize(mix(n, pillowN, snowMask));
            float3 coatRgb = (pr2.r+pr2.g+pr2.b)>1e-4f ? pr2.rgb : float3(.86f,.91f,.97f);
            base = mix(base, coatRgb*(.95f+.08f*driftN+.22f*sparkle+.04f*fine), snowMask);
            roughness = mix(roughness, max(.22f, .74f-.45f*sparkle), snowMask);
            metalness *= (1.f-snowMask);
            refl *= (1.f-snowMask);
        }
    }

    // Rain wetness, analytical wet glass rivulets/droplets, water impact rings, and puddles.
    if (rainWet>.001f) {
        float t = view.zenithAndTime.w;
        float rainRate = max(view.calendar.w, natRow(view, 4).x);
        if (transmission>.08f) {
            n = natWetGlassNormal(n, p, t, foot, rainWet);
        } else if (isOcean) {
            if (rainRate>.01f) {
                float2 rg = natRainRingsGrad(p.xy, t, foot, rainRate)*(1.f-.8f*oceanFoam);
                n = normalize(n-float3(rg.x, rg.y, 0.f));
            }
        } else {
            float rShelter = 1.f;
#if !ASHEN_GL && ASHEN_RT
            if (n.z>.08f && length(view.eyeAndPlane.xyz-p)<28.f) {
                float3 upRain = normalize(float3(-.12f*wWind.x, -.12f*wWind.y, 1.f));
                float3 rVis = emitterRay(ground+n*.012f, ground+n*.012f+upRain*16.f, sceneAS, mesh);
                rShelter = max(rVis.r, max(rVis.g, rVis.b));
            }
#endif
            float wetS = saturate(rainWet*(.22f+.78f*rShelter)*saturate(n.z*.65f+.65f));
            float porousK = saturate((roughness-.18f)*1.4f)*(1.f-metalness);
            base *= mix(1.f, .44f+.28f*(1.f-porousK), wetS*porousK);
            roughness = mix(roughness, .11f, .68f*wetS);
            if (lies>.5f) refl = max(refl, .22f*wetS);
            if (puddleCov>.01f && n.z>.92f && rShelter>.15f) {
                float pNoise = .56f*coreGrain(float3(p.xy*.22f,5.1f))+.28f*coreGrain(float3(p.xy*.68f+13.f,2.7f))+.16f*coreGrain(float3(p.xy*2.1f,9.3f));
                float thresh = .63f-.22f*min(puddleCov, 1.35f);
                float dampRim = smoothstep(thresh-.08f, thresh, pNoise)*smoothstep(.92f,.985f,n.z)*rShelter;
                float pud = smoothstep(thresh, thresh+.028f, pNoise)*smoothstep(.92f,.985f,n.z)*rShelter;
                if (dampRim>.01f) base *= (1.f-.26f*dampRim*(1.f-pud));
                if (pud>.01f) {
                    float2 rg = rainRate>.01f ? natRainRingsGrad(p.xy, t, foot, rainRate)*1.25f : float2(0.f);
                    n = normalize(mix(n, normalize(float3(-rg.x, -rg.y, 1.f)), pud*.98f));
                    base = mix(base, base*.46f, pud);
                    roughness = mix(roughness, .018f, pud);
                    refl = mix(refl, .91f, pud);
                }
            }
        }
    }
}

inline float3 natureCrestLight(float3 light, float3 v, float3 energy, float lit, float oceanFoam, float oceanCrest) {
    if (oceanCrest<=.01f || oceanFoam>=.92f) return float3(0.f);
    float backLit = pow(saturate(dot(-light, v)*.72f+.35f), 2.8f)*(1.f-oceanFoam);
    return energy*(lit*.5f+.5f)*float3(.018f,.16f,.15f)*oceanCrest*(.14f+.86f*backLit);
}
// END NATURE_SURF

#if !ASHEN_GL
#if ASHEN_RT
#define NAT_REFLECT if (glossy && !inside) natureReflect(from, dir, found ? hit.distance : 2500.f, dice, view, shadow, sceneAS, mesh, endL);
#define NAT_SURFACE float natFoam=0.f, natCrest=0.f; bool natOcean=false; natureSurface(p, ground, v, px, py, footprint, data, in.finish, figure, smoke, transmission, mirrorMode, in.lies, view, sceneAS, mesh, n, base, roughness, metalness, in.reflection, unlit, natFoam, natCrest, natOcean); pool = pool || (mirrorMode>0.f && in.reflection>0.f && in.lies>.5f);
#define NAT_AIR c.rgb = natureAirPass(depth, at, ndc, eye, view, shadow, sceneAS, mesh, c.rgb);
#else
#define NAT_REFLECT
#define NAT_SURFACE float natFoam=0.f, natCrest=0.f; bool natOcean=false; natureSurface(p, p, v, px, py, footprint, data, in.finish, figure, smoke, transmission, mirrorMode, in.lies, view, n, base, roughness, metalness, in.reflection, unlit, natFoam, natCrest, natOcean); pool = pool || (mirrorMode>0.f && in.reflection>0.f && in.lies>.5f);
#define NAT_AIR c.rgb = natureAirPass(depth, at, ndc, eye, view, shadow, c.rgb);
#endif
#define NAT_SHADOW if (!unlit && spread<=0.f && lit>0.f) lit *= natureVolumeShadow(p+n*.01f, light, view);
#define NAT_CREST if (natOcean) radiance += natureCrestLight(light, v, emitter.energy, lit, natFoam, natCrest); const bool water = natOcean ? (natFoam<.35f) : coreWater(roughness);
#define NAT_UP (natOcean ? n : in.normal)
#endif
#else
#define NAT_REFLECT
#define NAT_SURFACE
#define NAT_SHADOW
#define NAT_CREST const bool water = coreWater(roughness);
#define NAT_UP in.normal
#define NAT_AIR
#endif
