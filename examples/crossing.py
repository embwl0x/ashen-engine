"""The Crossing. A tracking shot on a salt flat beneath a binary sunset."""
from math import sin, cos, pi

DURATION = 3.12


def build(s, t):
    u = s.u
    s.light((.62,.85,.28), 3.6, color=(1,.57,.31), ambient=.56, fog=.019,
            horizon=(.85,.52,.38), zenith=(.08,.11,.33))
    walker = s.person(name="walker", seed=2, cut="bun", jaw=-.55, shoulders=.94, hips=1.04,
                      skin="#b87557", hair="#271821", eyes="#728c72", color="#165065",
                      heading=90, motion="walk", look=-15-14*sin(u*pi), nod=4*sin(u*pi), tag=1)
    x = walker.joints["pelvis"][0]
    s.camera((x+1.31-.78*u, -3.8, .69+.2*u), (x+.31,0,.81), 38)
    s.water(color="#3c364e",size=170,tag=2)
    for i in range(3):
        s.add("terrain","#39324a", (0, 17+i*14, -.5), (36, 6, 4+i*2), seed=i+16, shadow=False)
    for i in range(11):
        # Travertine gates and thin copper inlays, partially submerged.
        x0 = (i-5)*4.6
        z0 = -.98+.22*cos(i*.8)
        for r, thick, color, glow in ((2.7,.057,"#251931",0),(2.45,.005,"#ffad5b",2.4)):
            s.add("ring",color,(x0, 7+.23*i, z0), r, (87,0,0), tube=thick,
                  metallic=.85, emission=glow, shadow=False)
    for i in range(9):
        s.add("box","#362839", (i*1.91-7,4.8,-.07), (.055,.055,.96+.6*sin(i*8)),
              shadow=False)
        s.add("sphere","#ff9952", (i*1.91-7,4.8,.94+.6*sin(i*8)), .048, emission=4, shadow=False)


SKY = """
float z = max(0.f,ray.z);
sky = mix(float3(1,.57,.32),float3(.31,.12,.32),smoothstep(.01f,.41f,z));
float2 p = ray.xz / max(.05f,ray.y);
float wisps = coreGrain(float3(p.x*3.f,p.y*42.f,t*.03f));
sky += float3(.16,.12,.1)*wisps;
float d = length(p-float2(.055,.19));
sky += float3(.32,.26,.16)*exp(-6.f*d);
sky = mix(sky,float3(1,.93,.72),1.f-smoothstep(.117f,.118f,d));
float moon = length(p-float2(.223,.238));
sky = mix(sky,float3(1,.85,.69),1.f-smoothstep(.025f,.026f,moon));
"""
SURFACE = """
if (tag==1.f) {
    float facing = clamp(dot(n,v),0.f,1.f);
    float rim = pow(1.f-facing,2.f)*smoothstep(-.2f,.6f,dot(n,light));
    rgb = rgb*float3(.89,.89,1.04)+float3(.95,.42,.2)*rim;
}
"""
POST = """
color *= 1.06f-.53f*dot(uv-.5f,uv-.5f);
color = pow(max(float3(0),color),float3(1.06,1.16,1.12));
color += float3(.017,.003,.028);
"""
