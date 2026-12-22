"""Escapement. Move focus across a mechanical dial with --quality film --aperture 4."""
from math import sin, cos, pi
import numpy as np
from ashen_core import Mesh, box, lathe, ring

DURATION = 3
BRASS, NAVY, STEEL = "#c6934d", "#092132", "#9dadb1"


def radial(mesh, radius, count):
    """Batch a ring of repeated teeth, spokes or tick marks into one mesh."""
    a = np.arange(count)*2*pi/count
    c, s = np.cos(a), np.sin(a)
    zero = np.zeros(count)
    rot = np.array([[c,s,zero],[-s,c,zero],[zero,zero,zero+1]]).transpose(2,0,1)
    p = (mesh.positions+[radius,0,0]) @ rot
    n = mesh.normals @ rot
    return Mesh(p.reshape(-1,3), n.reshape(-1,3))


def wheel(radius, teeth):
    parts = [radial(box(.0072,.004,.012),radius-.0019,teeth),
             radial(box(radius*.80,.006,.009),radius*.49,6),
             ring(radius-.007,.0048,128,8), ring(radius-.012,.0011,100,6)]
    parts[2].positions[:,2] += .006
    parts[3].positions[:,2] += .01
    return Mesh(np.vstack([p.positions for p in parts]),np.vstack([p.normals for p in parts]))


# Equal circular pitch and opposite angular speeds keep the teeth in step.
GEARS = [(wheel(.08,48),-.072,0,34), (wheel(.05,30),.058,6,-54.4)]
DIAL = lathe([(.22,-.038),(.23,-.028),(.23,-.01),(.226,0)],144)
PIN = lathe([(.017,0),(.017,.014),(.016,.016),(.011,.016),(.011,.023),(.01,.025)],64)
CROWN = lathe([(.006,0),(.007,.003),(.004,.005)],24)
MARKS = radial(box(.013,.0014,.003),.188,120)
HOURS = radial(box(.023,.006,.006),.18,12)
BEZELS = [ring(r,w,192,10) for r,w in ((.223,.0075),(.209,.003),(.202,.001),(.16,.002))]
HOOPS = [ring(r,.001,96,6) for r in (.058,.063,.068)]


def build(s,t):
    u = .5-.5*cos(pi*s.u)
    # Keep the sight line fixed as the focus point slides along it.
    eye = np.array([.16-.32*u,-.53+.09*u,.29+.115*u])
    center = np.array([.023-.032*u,0,.018])
    target = eye+(center-eye)*(.90+.155*u)
    s.camera(eye,target,21,near=.02)
    s.light((-.63,.28,.64),1.75,(1,.75,.48),ambient=.26,fog=0)
    s.add("box","#050e1b",(0,0,-.07),(3,3,.02),shadow=False)
    s.add(DIAL,NAVY,tag=2,shadow=False)
    for j,mesh in enumerate(BEZELS):
        s.add(mesh,BRASS if j!=1 else STEEL,(0,0,.011),metallic=.93,tag=1)
    s.add(MARKS,STEEL,(0,0,.001),metallic=.85,tag=1)
    s.add(HOURS,BRASS,(0,0,.003),metallic=.91,tag=1)
    for r in HOOPS:
        s.add(r,"#695639",(0,.017,.002),metallic=.8,tag=1)
    for gear,x,phase,speed in GEARS:
        s.add(gear,BRASS,(x,0,.012),rot=(0,0,phase+t*speed),tag=1,metallic=.9)
        s.add("cylinder",NAVY,(x,0,0),(.024,.024,.012),tag=2)
        s.add(PIN,STEEL,(x,0,.009),metallic=.87,tag=1)
        s.add(CROWN,"#b01531",(x,0,.034),emission=.24,tag=3)
    for j in range(8):
        a = 2*pi*(j+.5)/8
        pos = (.151*cos(a),.151*sin(a),.001)
        s.add(PIN,BRASS,pos,.42,tag=1,metallic=.9)
        s.add("box",NAVY,(*pos[:2],.0116),(.007,.001,.0003),(0,0,24+j*41))
    a = -1.05 - 1.17*u
    s.add("box","#cc291f",(.072*cos(a),.077+.072*sin(a),.043),(.234,.0025,.002),
          rot=(0,0,a*180/pi),emission=.35)
    s.add("cylinder",NAVY,(0,.077,.001),(.028,.028,.03),tag=2)
    s.add(PIN,BRASS,(0,.077,.022),tag=1,metallic=.9)
    s.add(CROWN,"#181419",(0,.077,.047),tag=1,metallic=.7)


SURFACE = """
float3 r = reflect(-v,n);
float strip = exp(-pow(abs(r.x+.34f)*12.f,2.f))+.45f*exp(-pow(abs(r.x-.44f)*6.f,2.f));
float fill = pow(saturate(dot(r,normalize(float3(.0,.9,.62)))),7.f);
if (tag==1.f) {
    float3 tint = mix(float3(1),base,.53f);
    rgb = rgb*.41f + tint*(.06f+strip*1.64f+.69f*fill);
    rgb += float3(.2,.44,.62)*smoothstep(.6f,.92f,r.x);
    rgb *= .94f+.12f*coreGrain(p*2700.f);
} else if (tag==2.f) {
    float line = sin(atan2(p.y,p.x)*440.f + sin(length(p.xy)*424.f)*2.f);
    rgb += float3(.014,.068,.093)*(.64f+line*.31f+fill*.75f);
} else if (tag==3.f) {
    rgb = rgb*.46f+float3(1,.20,.23)*(.12f+strip);
}
"""

POST = """
float2 q = uv-.5f;
color *= 1.02f-1.31f*dot(q,q);
"""
