"""Afterglow. A glance across a station platform, built entirely in Ashen."""
from math import sin, pi

DURATION = 3


def ease(t, start, end):
    u = min(1, max(0, (t-start)/(end-start)))
    return u*u*(3-2*u)


def build(s, t):
    turn = ease(t, .56, 2.34)
    eyes = ease(t, .35, .52)
    s.camera((.065-.17*s.u,-.92+.19*s.u,1.643), (.023,-.05,1.605), 28)
    s.light((-.78,-.61,.38), power=2.25, color=(1,.69,.45), ambient=.34,
            fog=0, horizon=(.28,.25,.3), zenith=(.08,.14,.23))
    s.person(name="traveler", seed=2, cut="bun", jaw=-.55, shoulders=.94, hips=1.04,
             skin="#b87557", hair="#271821", eyes="#728c72", color="#165065",
             nod=-6+7*turn, look=37-43*turn, brow=.28*turn,
             gaze=(.14-.7*eyes+.49*turn, -.22+.26*eyes), smile=.03+.72*ease(t,1.6,2.84),
             blink=sin(pi*ease(t,.65,.84))**2)


# Out-of-focus points from distant shop windows, painted by the sky pass.
SKY = """
float2 film = ray.xz / max(.01f,ray.y);
float2 q = film + float2(.012f*t,0);
sky = mix(float3(.03,.07,.12),float3(.05,.25,.3),smoothstep(-.16f,.18f,q.y));
sky += float3(.07,.28,.38)*exp(-8.f*abs(q.x+.32f));
sky += float3(.41,.12,.04)*exp(-10.f*abs(q.x-.35f));
for(int layer=0;layer<3;layer++) {
    float2 uv = q*(4.7f+layer*2.5f)+float2(layer*5.42f,layer*.73f);
    float2 cell = floor(uv);
    float seed = studioHash(float3(cell,layer));
    float2 center = float2(.35f+.3f*seed,.34f+.3f*fract(11.71f*seed));
    float d = length((fract(uv)-center)*float2(1.08f,.91f));
    float3 c = mix(float3(.21,.71,.85),float3(1,.55,.23),step(.45f,fract(seed*9.2f)));
    float radius = .12f+.14f*seed;
    float disc = 1.f-smoothstep(radius-.034f,radius+.026f,d);
    sky += c*(disc*.48f+.26f*exp(-19.f*d*d))*smoothstep(.36f,.98f,seed);
}
"""
SURFACE = """
float edge = pow(1.f-saturate(dot(n,v)),2.5f);
float blue = saturate(dot(n,normalize(float3(.92,.54,.33))));
rgb += edge*blue*float3(.26,.71,.9);
rgb += float3(.018,.045,.089)*saturate(.7f+n.x);
"""
POST = """
float2 film = (uv-.5f)*float2(1.2f,1);
color *= 1.f-.7f*dot(film,film);
color += float3(.007,.012,.022);
color += (studioHash(float3(float2(xy),floor(t*24)))-.5f)*.018f;
"""
