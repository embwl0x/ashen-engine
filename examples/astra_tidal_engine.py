"""ASTRA 6.3 · The Tidal Engine. All models, optics and sound are procedural.

./run.sh shot examples/astra_tidal_engine.py render --size 4k --fps 60 --quality film --lighting reflections --subframes 4 --aperture 2 --shutter 144 --bloom .12
"""
from math import sin, cos, pi
import numpy as np
from ashen_core import Mesh, box

DURATION = 17.5
GOLD, JADE, INK = "#e6a452", "#6ff5ff", "#101829"


def ease(x):
    u = min(1, max(0, x))
    return u*u*(3-2*u)


# A graduated scale in the XZ plane. Batch hundreds of markings as one draw.
def index_ring(radius, count, length, width, major):
    a = np.arange(count)*2*pi/count
    c, s, z = np.cos(a), np.sin(a), np.zeros_like(a)
    rot = np.array([[c,z,s],[z,z+1,z],[-s,z,c]]).transpose(2,0,1)
    stamp = box(width,.022,length)
    depth = 1+.96*(np.arange(count)%major==0)
    p = stamp.positions * np.column_stack((z+1,z+1,depth))[:,None,:]
    return Mesh(((p+[0,0,radius]) @ rot).reshape(-1,3),
                (stamp.normals @ rot).reshape(-1,3))


TICKS = index_ring(1.05, 192, .048, .010, 8)
VANES = index_ring(1.34, 72, .155, .049, 6)
INNER = index_ring(.565, 120, .026, .007, 10)


def flakes():
    rng = np.random.default_rng(6993)
    count = 2600
    p = rng.uniform([-14,-3,-1],[14,21,1],(count,3))
    p[:,2] = p[:,2]*rng.exponential(.40,count)+.24*p[:,0]-.038*p[:,1]-.51
    scale = rng.uniform(.002,.027,(count,1,1))*(1+4*rng.random((count,1,1))**19)
    v = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1],[0,0,-1]])
    v = v[None,:,:]*rng.uniform(.36,1.4,(count,6,3))+rng.normal(0,.18,(count,6,3))
    f = v[:,[[4,0,1],[4,1,2],[4,2,3],[4,3,0],[5,1,0],[5,2,1],[5,3,2],[5,0,3]]]
    n = np.cross(f[:,:,1]-f[:,:,0],f[:,:,2]-f[:,:,0])
    return Mesh((p[:,None,None,:]+scale[:,None]*f).reshape(-1,3),np.repeat(n.reshape(-1,3),3,0))


ICE = flakes()


def shore(s,t):
    u = t/3.5
    s.camera((1.28*(1-u),-5.8+4.8*u,1.27-.53*u), (0,2+3*u,2.22-.56*u), 48)
    s.light((.4,.9,.26), 3.1, (1,.66,.31), ambient=.23, fog=.001,
            horizon=(.21,.31,.4), zenith=(.03,.09,.13))
    s.person(name="pilot", seed=2, heading=180, motion="walk", tempo=.88,
             color="#713429", trousers="#191921", cut="bun", nod=7+7*u,
             look=-18+16*u, tag=1)
    s.add("box",INK,(0,0,-.34),(2.25,11,.34), metallic=.78, roughness=.12, tag=2)
    for side in (-1,1):
        for i in range(10):
            s.add("box", GOLD, (side*1.035,i-4.2,.001),(.014,.93,.004),
                  tag=3, emission=.22+2.4*ease(t*3.1-i+.7),shadow=False)
        for i in range(3):
            x = side*(5.2+3*i)
            top = 3.5+1.6*i
            s.add("box", INK,(x,9+2*i,-2),(.31,.55,top+2),metallic=.65,tag=4)
            s.add("box", GOLD,(x,8.715+2*i,-1),(.026,.03,top+.86),emission=2,tag=3)
            s.add("sphere",JADE,(x,9+2*i,top+.19),.056,emission=5,tag=3)


def machine(s,t):
    u = t/3
    # A close oblique view pulls out, aligns on the axis, then crosses it.
    pull = ease(u*2.17)
    rush = ease((u-.55)/.5)
    x = .72*(1-pull)
    s.camera((x,-1.51-2.77*pull+3.79*rush,.47*(1-pull)),
             (.48*(1-pull),0,.45*(1-pull)), 42, near=.025)
    s.light((.77,-.17,.68), 2.6, (1,.76,.46), ambient=.28, fog=0,
            horizon=(.28,.42,.59),zenith=(.03,.05,.17))
    sweep = 18*t+15*t*t
    for mesh, angle, offset, color in ((TICKS,sweep,-.10,GOLD),(VANES,-sweep*.4,.14,INK),
                                       (INNER,-sweep*1.2,-.07,JADE)):
        s.add(mesh,color,(0,offset,0),rot=(0,angle,0),metallic=.84,roughness=.16,
              emission=.9 if color==JADE else .04,tag=5)
    for radius,tube,depth,color,power in (
        (1.63,.016,.18,GOLD,.08),(1.55,.009,.16,JADE,2),(1.34,.044,.14,GOLD,.01),
        (1.25,.036,.14,INK,.03),(1.19,.004,.10,GOLD,3),(1.02,.023,-.09,GOLD,.04),
        (.98,.005,-.11,JADE,2),(.67,.039,-.034,GOLD,.08),(.54,.014,-.07,GOLD,3)):
        s.add("ring",color,(0,depth,0),radius,(90,0,0),tube=tube,metallic=.9,
              emission=power,roughness=.11,tag=5)
    for i in range(3):
        angle = 54*sin(t*1.3+i*2.1)*(1-rush)
        r = .74+i*.08
        s.add("ring", GOLD if i!=1 else JADE,scale=r,rot=(90+angle,0,(-1)**i*31*cos(t+i)),
              tube=.018 if i!=1 else .008, metallic=.94,roughness=.1,emission=1.75 if i==1 else 0,tag=5)
    for i in range(8):
        a = i*pi/4+t*.68
        s.add("sphere",GOLD if i%2 else INK,(1.26*cos(a),-.03,1.26*sin(a)),.079 if i%2 else .106,
              metallic=.97,roughness=.07,tag=5)
    s.add("sphere", INK, scale=.405, metallic=.86, roughness=.07, tag=6)


def build(s,t):
    if t < 3.5:
        shore(s,t)
    elif t < 6.5:
        machine(s,t-3.5)
    else:
        age = t-6.5
        s.camera((age*.88,-8+6.2*age,.24*age),(age*.88,32+6.2*age,.24*age),53.130102,near=.05)
        if age < 3:
            s.add(ICE,pos=(0,0,-2.7*max(age-1.62,0)**2),tag=7,shadow=False)


COMMON="""
float2 spin(float2 v,float a){float c=cos(a),s=sin(a); return float2(c*v.x-s*v.y,s*v.x+c*v.y);}
float h2(float2 p){
  float3 q=fract(p.xyx*float3(.1031,.11369,.13787));
  q+=dot(q,q.yzx+19.19);
  return fract((q.x+q.y)*q.z);
}
float noiseF(float2 p){
  float2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);
  return mix(mix(h2(i),h2(i+float2(1,0)),f.x),mix(h2(i+float2(0,1)),h2(i+1.),f.x),f.y);
}
float neb(float2 p){
  float r=0,a=.54;
  for(int k=0;k<7;k++){r+=a*noiseF(p);p=float2(p.x*1.7-p.y*1.22,p.y*1.7+p.x*1.22)+13.37;a*=.477;}
  return r;
}
float starfield(float2 p,float scale,float t){
  p*=scale;
  float2 k=floor(p);
  float h=h2(k), r=.018+.046*pow(h,21.);
  float2 q=fract(p)-.5+.78*(float2(h2(k+8.7),h2(k-26.3))-.5);
  float d=dot(q,q)/(r*r);
  return (.18+.85*pow(h,8.))*(.84+.16*sin(39.*h+t*1.9))*(exp(-d)+.095*exp(-d*.067));
}
float3 spaceDust(float2 p,float t){
  float2 v=spin(p,.47);
  float2 q=v*float2(2.3,4.4);
  float a=neb(q+float2(.011*t,0));
  float b=neb(q*2.1+2.18*a);
  float c=neb(q*4.3-2.7*b);
  float d=pow(saturate(a*.47+b*.63+c*.48-.43),3.);
  float3 col=float3(.003,.007,.023)+mix(float3(.025,.15,.41),float3(.47,.84,1.19),c)*d*1.7;
  col+=float3(.95,.35,.12)*pow(saturate(a+.56*c-.44),4.)*.93;
  col+=float3(.64,.84,1.)*(starfield(p,83.,t)+.58*starfield(p,181.,t)+.24*starfield(p,405.,t));
  return col;
}
float3 rimGlow(float2 d){
  float r=length(d);
  float3 a=float3(1.,.47,.13)*(exp(-r*11.)+.47*exp(-r*4.));
  return a+float3(1.,.84,.49)*(exp(-r*66.)*2.+.54*exp(-abs(d.y)*394.-abs(d.x)*4.5)+.24*exp(-abs(d.x)*590.-abs(d.y)*27.));
}
float3 giant(float3 bg,float2 uv,float t){
  float r=.365+.086*t+.055*t*t;
  float2 p=spin((uv-float2(-.29-.088*t-.152*t*t*t,.03+.042*t))/r,-.29+.06*t);
  float d=length(p), z=sqrt(saturate(1.-d*d));
  float3 L=normalize(float3(1.,-.04,-.48)),blue=float3(.14,.53,1.),gold=float3(1.,.63,.27);
  float inc=.254-.041*t;
  float3 axis=normalize(float3(0,1,inc));
  float3 n=float3(p,z);
  if(d<1.){
    float2 v=float2(atan2(n.x,n.z)*.63+.08*t,asin(clamp(dot(n,axis),-1.,1.)));
    float f=neb(v*5.), g=neb(v*float2(8,39)+2.*f);
    float band=noiseF(float2(v.x*.5,23.*v.y+1.3*g));
    float turb=neb(v*float2(41,187)+f*2.7+g*2.);
    float3 gas=mix(float3(.12,.32,.51),float3(.68,.86,.92),saturate(.68*band+g*.5+.65*turb-.47));
    gas=mix(gas,float3(.99,.68,.39),smoothstep(.62,.91,band+.23*g)*.68);
    float nl=dot(n,L);
    float shadow=1.-.65*smoothstep(1.21,1.3,length(n-L*dot(n,axis)/dot(L,axis)))*(1.-smoothstep(2.,2.4,length(n-L*dot(n,axis)/dot(L,axis))))*step(0.,-dot(n,axis));
    bg=gas*(float3(.033,.063,.124)+pow(saturate(nl),.65)*float3(1.19,1.,.89)*shadow);
    bg+=pow(1.-z,3.3)*(blue*.46+gold*1.55*saturate(nl+.32));
    bg+=blue*.23*exp(-abs(nl)*8.);
  } else {
    bg+=exp(-(d-1.)*27.)*(blue*.32+gold*1.2*pow(saturate(p.x/d),6.));
  }
  float3 rp=float3(p,-p.y/inc);
  float rr=length(rp);
  if(rr>1.19&&rr<2.83&&(d>1.||rp.z>z)){
    float band=neb(float2(rr*63.,10.));
    float a=(.35+.72*band)*(.52+.39*noiseF(float2(rr*417.,12.)));
    a*=smoothstep(1.19,1.40,rr)*(1.-smoothstep(2.33,2.83,rr));
    a*=1.-.93*smoothstep(1.74,1.755,rr)*(1.-smoothstep(1.83,1.84,rr));
    a*=1.-.74*smoothstep(2.19,2.20,rr)*(1.-smoothstep(2.24,2.25,rr));
    float sh=dot(rp,L)<0.?smoothstep(.92,1.08,length(rp-L*dot(rp,L))):1.;
    float3 ice=mix(float3(.22,.46,.75),float3(1.,.81,.60),band);
    bg=mix(bg,ice*(.15+.81*sh)*(.84+.19*rp.x/rr),saturate(1.11*a));
  }
  return bg;
}
float lineD(float2 p,float2 a,float2 b){
    float2 u=b-a;
    return length(p-a-u*saturate(dot(p-a,u)/dot(u,u)));
}
float curveD(float2 p,float2 a,float2 b,float2 c,float2 d){
    float2 old=a;
    float v=10.;
    for(int i=1;i<=18;i++){
        float f=float(i)/18.,g=1.-f;
        float2 pos=a*g*g*g+3.*b*f*g*g+3.*c*f*f*g+d*f*f*f;
        v=min(v,lineD(p,old,pos)); old=pos;
    }
    return v;
}
float astral(float2 p){
    p.x=abs(p.x);
    float stroke=.027;
    float d=lineD(p,float2(.426,-.5),float2(0,.5));
    float star=abs(p.y+.10)+.44*abs(p.x);
    return min(d-stroke,star-.047);
}
float titleD(float2 p){
    float x=p.x,y=p.y;
    if(abs(x)>2.04) return astral(float2(abs(x)-2.72,y));
    if(abs(x)<.68) return min(lineD(p,float2(-.38,.5),float2(.38,.5)),lineD(p,float2(0,.5),float2(0,-.5)))-.026;
    if(x<0.){
        p.x+=1.36;
        float d=min(curveD(p,float2(.30,.38),float2(.14,.61),float2(-.31,.52),float2(-.31,.273)),
                   curveD(p,float2(-.31,.273),float2(-.31,.105),float2(-.198,.061),float2(0,0)));
        p=-p;
        return min(d,min(curveD(p,float2(.30,.38),float2(.14,.61),float2(-.31,.52),float2(-.31,.273)),
                   curveD(p,float2(-.31,.273),float2(-.31,.105),float2(-.198,.061),float2(0,0))))-.027;
    }
    p.x-=1.36;
    float d=lineD(p,float2(-.303,.5),float2(-.303,-.5));
    d=min(d,lineD(p,float2(-.303,.5),float2(.01,.5)));
    d=min(d,curveD(p,float2(.01,.5),float2(.42,.5),float2(.42,-.043),float2(.01,-.043)));
    d=min(d,lineD(p,float2(-.303,-.043),float2(.01,-.043)));
    return min(d,lineD(p,float2(-.017,-.043),float2(.349,-.5)))-.027;
}
float sixThree(float2 p){
    if(abs(p.x)<.31)return length(p-float2(0,-.44))-.063;
    if(p.x<0.){
        p.x+=.72;
        float ring=abs(length(p-float2(0,-.196))-.304);
        return min(ring,curveD(p,float2(-.304,-.196),float2(-.321,.25),float2(-.08,.63),float2(.236,.445)))-.039;
    }
    p.x-=.72;
    float d=curveD(p,float2(-.258,.381),float2(-.076,.623),float2(.28,.489),float2(.259,.261));
    d=min(d,curveD(p,float2(.259,.261),float2(.245,.105),float2(.171,.043),float2(-.055,.016)));
    d=min(d,curveD(p,float2(-.055,.016),float2(.4,.023),float2(.4,-.49),float2(-.005,-.49)));
    return min(d,curveD(p,float2(-.005,-.49),float2(-.18,-.49),float2(-.24,-.426),float2(-.31,-.358)))-.039;
}
float3 tidal(float2 st,float time,bool end){
    float3 ice=float3(.18,.68,.96), fire=float3(1.,.45,.12);
    float2 p=st;
    float z=-min(0.f,p.y);
    if(z>0.){
        float2 w=float2(p.x*.27,1.)/(z+.012);
        float f=neb(w*float2(4.,1.2)+time*.44);
        float v=noiseF(w*float2(9.,5.)-time*.77);
        p.y=z*(.95+.21*(v-.5))+.11*(f-.5)*smoothstep(0.,.088,z);
        p.x+=.19*(f-.48)*smoothstep(0.,.18,z);
    }
    float2 cen=end?float2(0.,-.125-.014*time):float2(.085-.021*time,.263+.01*time);
    float rad=end?.288:.193+.017*time;
    float2 q=p-cen;
    float r=length(q), h=r-rad;
    float2 axis=q/max(.0001f,r);
    float2 gas=spin(p*1.46+float2(.021*time,.0),-.39);
    float3 col=spaceDust(gas+float2(1.85,3.15),time)*float3(.58,1.05,1.);
    float glow=exp(-abs(h)*8.);
    float v=neb(axis*3.9+float2(h*11.,.08*time));
    float flare=neb(axis*14.+float2(time*.42,h*27.)+v*3.);
    float corona=exp(-abs(h)*23./(.35+.88*v))*(.27+pow(v+flare*.63,4.));
    float3 tint=mix(ice,fire,smoothstep(-.68,.33,axis.x-.38*axis.y));
    col+=tint*(.36*glow+corona);
    float2 moon=p-float2(-.42-.018*time,.285+.022*time);
    if(!end){
        float m=length(moon)-.044;
        col=mix(col,float3(.028,.07,.12),1.-smoothstep(-.001,.001,m));
        col+=ice*exp(-abs(m)*450.)*saturate(19.*moon.x+.35);
        float2 path=spin(q,-.34);
        float ring=length(path*float2(1.,7.));
        float bands=noiseF(float2(ring*430.,2.))+.36*noiseF(float2(ring*94.,9.));
        float belt=smoothstep(.282,.315,ring)*(1.-smoothstep(.49,.65,ring));
        if(h>0.||path.y<0.) col+=mix(ice,fire,bands)*bands*belt*.69;
    }
    float3 dark=float3(.009,.017,.038)+ice*.018*neb(p*11.+time*.061);
    dark+=tint*(.34*exp(-abs(h)*50.)+.06*glow);
    col=mix(col,dark,1.-smoothstep(-.0005,.0005,h));
    col+=tint*(exp(-abs(h)*305.)*1.3+.68*exp(-abs(h)*99.));
    float angle=end?1.86-.16*time:-.93+.39*time;
    float2 sun=q-rad*float2(cos(angle),sin(angle));
    col+=rimGlow(sun)*1.43;
    col+=float3(1.,.91,.65)*exp(-abs(sun.y)*650.-abs(sun.x)*3.);
    float dust=neb(p*float2(4.,17.)+float2(.047*time,7.));
    col+=mix(float3(.21,.49,.52),float3(1.2,.52,.19),dust)*exp(-abs(p.y)*11.)*(.28+1.1*dust);
    if(!end){
        for(int j=0;j<3;j++){
            float a=float(j);
            float peak=neb(float2(p.x*(5.+a*2.)+.09*time,11.93*a));
            float mountain=(.18*peak+.045-.028*a)*(.19+.95*smoothstep(.13,.72,abs(p.x)));
            float3 rock=mix(float3(.035,.083,.115),float3(.25,.35,.39),.73-.3*a);
            col=mix(col,rock*(.46+.56*peak),1.-smoothstep(mountain-.001,mountain+.001,p.y));
        }
    }
    if(z>0.){
        float2 wave=float2(p.x,1.)/(z+.017);
        float glints=noiseF(wave*float2(19.,9.)+time*.52);
        col*=float3(.58,.74,.84)*(.58+.72*glints);
        col+=ice*.34*pow(glints,6.)+fire*pow(glints,3.)*exp(-abs(sun.x)*10.);
    }
    return col;
}

// The end credit uses the same distance-field strokes as the main title.
// Local em coordinates are centred on each letter with a cap height of 1.
float creditGlyph(float2 p, int glyph){
    float x=p.x, y=p.y;
    float2 q=abs(p);
    float left=lineD(p,float2(-.33,-.5),float2(-.33,.5));
    float crossbar=lineD(p,float2(-.33,0),float2(.33,0));
    float caps=lineD(q,float2(0,.5),float2(.33,.5));
    float uprights=lineD(q,float2(.33,0),float2(.33,.5));
    if(glyph==0) return min(uprights,lineD(float2(q.x,y),float2(.33,.5),float2(0,-.08))); // M
    if(glyph==1) return min(lineD(float2(q.x,y),float2(.38,-.5),float2(0,.5)),
                            lineD(p,float2(-.25,-.17),float2(.25,-.17))); // A
    if(glyph==2) return min(left,abs(length(float2(max(x+.15,0.f),y))-.5)+max(0.f,-.33-x)); // D
    if(glyph==3) return min(left,min(caps,lineD(p,float2(-.33,0),float2(.22,0)))); // E
    if(glyph==4) return min(lineD(float2(q.x,y),float2(.46,.5),float2(.246,-.5)),
                            lineD(float2(q.x,y),float2(.246,-.5),float2(0,.28))); // W
    if(glyph==5) return lineD(p,float2(0,-.5),float2(0,.5)); // I
    if(glyph==6) return min(lineD(p,float2(0,-.5),float2(0,.5)),
                            lineD(p,float2(-.36,.5),float2(.36,.5))); // T
    if(glyph==7) return min(uprights,crossbar); // H
    if(glyph==8) return titleD(p-float2(1.36,0))+.027; // S
    if(glyph==9) return min(uprights,lineD(p,float2(-.33,.5),float2(.33,-.5))); // N
    float2 a=float2(x,y*.83);
    float arc=abs(length(a)-.414);
    if(x>0. && y>-.028 && y<.269)
        arc=min(length(a-float2(.349,.223)),length(a-float2(.414,-.023)));
    return min(arc,lineD(p,float2(.053,-.028),float2(.414,-.028))); // G
}
float creditInk(float2 q, float aa, bool brand){
    constexpr int made[9]={0,1,2,3,-1,4,5,6,7};
    constexpr int ashen[12]={1,8,7,3,9,-1,3,9,10,5,9,3};
    float height=brand?.039:.024, pitch=brand?1.17:1.32;
    float2 p=q/height;
    p.x+=(brand?5.5:4.)*pitch;
    int i=int(floor(p.x/pitch+.5));
    if(i<0 || i>=(brand?12:9) || abs(p.y)>.68) return 0.f;
    int g=brand?ashen[i]:made[i];
    if(g<0) return 0.f;
    float d=creditGlyph(p-float2(float(i)*pitch,0),g);
    return 1.-smoothstep(.058-aa/height,.058+aa/height,d);
}

// Nested spiral fronts. Dust becomes a field of streaks as the camera falls in.
float3 nursery(float2 p,float time){
    float r=length(p), a=atan2(p.y,p.x), flight=smoothstep(1.55,3.06,time);
    float zoom=.79+time*.16+2.4*flight*flight;
    float x=log(r/zoom+.0008);
    float theta=a-1.48*x-time*.73;
    float2 c=float2(cos(theta),sin(theta));
    float f=neb(c*2.75+float2(.21*time,x*2.));
    float g=neb(c*8.3+float2(x*7.+f*3.,time*.43));
    float b=neb(c*19.+float2(-x*18.,time*.39)+2.*g);
    float cord=abs(sin(theta*1.5+f*1.92+g*.46));
    float filaments=exp(-cord*4.)*pow(max(.0f,g*.86+b*.81),3.);
    float mist=(f*g+.096)*(.36+exp(-cord*2.)*.63);
    float3 gold=float3(1.42,.48,.075), blue=float3(.067,.74,1.24);
    float3 hue=mix(gold,blue,smoothstep(-.5,.55,c.x+.73*c.y));
    float3 col=spaceDust(spin(p/zoom,.33*time),time)*.41;
    col+=hue*(filaments+mist*1.23)*(.42+.9*exp(-r*2.));
    col+=float3(.63,.81,.96)*pow(max(.0f,filaments),2.)*.55;
    float d=r/zoom;
    col+=hue*exp(-abs(d-.103)*47.)*(g+.67);
    col+=float3(1.,.88,.65)*exp(-abs(d-.097)*385.);
    col*=smoothstep(.061,.098,d);
    float2 tunnel=float2(a*98.,x*4.-time*9.);
    float rays=pow(noiseF(tunnel),6.)+pow(noiseF(tunnel*float2(3.36,.82)),5.);
    col+=float3(.37,.82,1.)*rays*flight*(.18+2.8*r);
    col+=float3(.39,.81,1.)*flight*flight*(exp(-abs(p.y)*250.-r*3.)+exp(-r*8.));
    return col;
}
"""

SKY = """
float2 p=in.ndc*float2(.88888889,.5);
if(t<3.5){
    sky=tidal(ray.xz/max(.01f,ray.y),t,false);
} else if(t<6.5){
    float age=t-3.5;
    sky=spaceDust(spin(p*.78+float2(2.,.88),-.12*age),t)*.81;
    sky+=float3(.91,.49,.17)*exp(-length(p-float2(.43,-.02))*4.)*.56;
    sky+=float3(.06,.41,.54)*exp(-length(p+float2(.32,-.21))*5.)*.67;
} else if(t<9.5){
    float age=t-6.5;
    float2 loc=spin(p,-.16+age*.145);
    float2 sun=loc-float2(.51-.186*age,.058);
    sky=spaceDust(loc*.85+float2(age*.064,.17),t)*float3(.95,1.25,1.47);
    sky+=rimGlow(sun)*1.47;
    sky=giant(sky,loc,age*.83);
    sky+=float3(.28,.65,1.)*exp(-abs(sun.y)*516.-abs(sun.x)*3.)*.43;
} else if(t<12.5){
    float age=t-9.5;
    sky=nursery(p-float2(.08*(1.-smoothstep(0.,1.,age)),.0),age);
} else {
    sky=tidal(p+float2(0,.274),t-12.5,true);
}
"""

SURFACE = """
if(tag==1.){
    float rim=pow(1.-saturate(dot(n,v)),3.);
    rgb=rgb*float3(.55,.48,.47)+float3(.99,.47,.12)*rim*saturate(.5+n.x)
        +float3(.13,.54,.85)*rim*saturate(.34-n.x);
} else if(tag==2.){
    float seam=abs(fract(p.y*1.21)-.5);
    rgb=rgb*.32+float3(.024,.054,.068)+float3(.47,.36,.21)*exp(-abs(p.x)*4.)*.27;
    rgb+=float3(.16,.56,.78)*exp(-seam*550.)*.55;
} else if(tag==4.){
    rgb=rgb*.29+float3(.032,.067,.092)*(.31+.84*n.z);
} else if(tag==5. || tag==6.){
    float3 rv=reflect(-v,n);
    float strip=exp(-abs(rv.z-.35)*31.)+.69*exp(-abs(rv.y+.77)*53.);
    float fill=exp(-abs(rv.x+.43)*8.);
    float3 lightbox=float3(1.,.66,.33)*strip+float3(.12,.57,.87)*fill;
    if(tag==5.) {
        rgb=rgb*.81+lightbox*float3(1.28,1.,.81)+float3(.14,.078,.051);
        rgb*=.9+.18*coreGrain(p*750.);
    } else {
        float2 k=spin(n.xy,t*1.18);
        float gas=neb(k*3.+n.z*2.);
        float line=neb(float2(gas*4.+n.x*3.,n.z*12.+gas*2.-t));
        float plasma=pow(saturate(gas*.68+line*.82),4.);
        rgb=.44*rgb+.39*lightbox+float3(.12,.73,1.1)*plasma;
        rgb+=float3(1.,.43,.087)*pow(1.-saturate(dot(n,v)),3.)*1.8;
        rgb+=float3(.27,.71,1.)*exp(-abs(n.z-.23)*170.)*1.33;
    }
} else if(tag==7.){
    float key=pow(saturate(dot(n,normalize(float3(.77,.45,.19)))),2.);
    rgb=float3(.019,.044,.081)+float3(1.,.65,.32)*key+float3(.078,.13,.26)*saturate(n.z);
    if(length(eyeVector)<.47) discard_fragment();
}
"""

POST = """
float2 p=(uv-.5)*float2(1.77777778,-1.);
float d=length(p);
float2 wh=view.viewportAndFlags.xy;
float pulse=.14*exp(-abs(t-3.5)*14.)+1.4*exp(-abs(t-6.5)*11.)
           +.43*exp(-abs(t-9.5)*14.)+1.65*exp(-abs(t-12.5)*7.);
color*=1.045-.56*pow(saturate(d),2.);
color+=pulse*(float3(.61,.83,1.)+1.04*exp(-d*4.));
if(t>=12.5){
    float age=t-12.5;
    float show=smoothstep(.22,1.94,age);
    float2 q=p-float2(0,.105);
    float2 text=q/(.145+.014*show);
    text.x*=1.17-.17*show;
    float aa=.68/wh.y;
    float ink=0.;
    if(abs(text.x)<3.3 && abs(text.y)<.59) ink=1.-smoothstep(-aa,aa,titleD(text)*.159);
    float2 ver=(p-float2(0,-.046))/.048;
    float vv=0;
    if(abs(ver.x)<1.16 && abs(ver.y)<.68) vv=1.-smoothstep(-aa,aa,sixThree(ver)*.048);
    float rules=(1.-smoothstep(.00036,.00036+aa*1.8,abs(p.y+.046)))
               *smoothstep(.076,.094,abs(p.x))*(1.-smoothstep(.126,.26,abs(p.x)));
    float glint=exp(-abs(p.x-((age-1.79)*.53))*18.);
    float3 metal=mix(float3(.64,.81,.92),float3(1.,.96,.84),saturate(text.y+.5))+glint*.57;
    color*=1.-show*.63*exp(-abs(q.y)*4.-abs(p.x)*.7);
    float f=smoothstep(.20,1.48,age-.67*abs(p.x));
    color=mix(color,metal,ink*f);
    color*=1.-.72*show*exp(-pow(abs(p.y+.046)*16.,2.)-pow(abs(p.x)*6.1,2.));
    color=mix(color,float3(1.,.89,.69),max(vv,rules)*smoothstep(1.13,2.1,age));
    color+=float3(.21,.49,.71)*glint*exp(-abs(q.y)*18.)*f*.4;
    float credit=smoothstep(1.22,1.99,age);
    float sea=smoothstep(.274,.362,-p.y);
    color=mix(color,float3(.007,.022,.042),sea*.86*credit);
    if(p.y<-.31){
        float made=creditInk(p+float2(0,.345),aa,false);
        float mark=creditInk(p+float2(0,.405),aa,true);
        float rules2=(1.-smoothstep(.00045,.00045+aa*1.6,abs(p.y+.345)))*
                     smoothstep(.17,.20,abs(p.x))*(1.-smoothstep(.22,.286,abs(p.x)));
        color=mix(color,float3(1.,.81,.55),max(made,.85*rules2)*credit);
        color=mix(color,float3(.94,.97,1.),mark*credit);
    }
}
color+=.011*(studioHash(float3(float2(xy),t))-.5);
color*=smoothstep(0.,.39,t)*(1.-smoothstep(16.64,17.5,t));
"""


# Synthesis against absolute seconds keeps the score continuous across buffers.
def score(t):
    from numpy import maximum, sin, cos, exp, clip
    tau = 2*pi

    def env(start, attack, decay):
        dt = maximum(0, t-start)
        return (1-exp(-dt/attack))*exp(-dt/decay)

    def side(pan):
        bus = np.zeros_like(t)
        # Open fifths, then a descending bass under a sustained high A.
        chords = ((0, (38,45,50,53,57,64)), (3.49, (34,41,50,53,57,60)),
                  (6.48, (29,41,48,52,57,65)), (9.48, (36,43,50,52,55,62)),
                  (12.49, (26,38,45,50,54,57,64)), (14.02, (33,45,52,57,62,66,69)))
        for start, keys in chords:
            dt = maximum(0,t-start)
            for j, note in enumerate(keys):
                hz = 440*2**((note-69)/12)
                x = tau*hz*dt
                mod = .19*sin(3*dt+j+pan*.31)
                a = sin(x+mod)+.36*sin(2.002*x)+.11*sin(3.004*x+mod)
                b = sin(x*(1+pan*.0019)+mod*2+.3*j)
                bus += (.114/(1+j*.38))*(a+.63*b)*env(start,.13+j*.05,3.45)
        # Hammered glass motif bounces between the channels.
        notes = ((.42,74),(1.18,81),(2.45,76),(3.51,77),(4.01,81),(4.51,84),
                 (5.02,89),(5.52,84),(5.77,81),(6.51,93),(7.51,89),(8.48,84),
                 (9.53,79),(10.22,86),(10.97,88),(12.53,90),(13.51,88),(14.04,81),(15.05,86))
        for j,(start,note) in enumerate(notes):
            for k in range(3):
                hit = start+k*.331+pan*.009*(-1)**(j+k)
                x = tau*440*2**((note-69)/12)*(t-hit)
                glass = sin(x)+.26*sin(2.003*x)+.14*sin(4.123*x)
                bus += .077*(.39**k)*env(hit,.006,.87)*glass
        # Differentiate the escapement ticks, the flyby and the low arrival.
        for j in range(12):
            hit = 3.5+.249*j
            dt = maximum(0,t-hit)
            bus += (.041+.033*(j%4==0))*env(hit,.001,.056)*sin(tau*dt*(1732+190*sin(353*dt)))
        for start, gain in ((.11,.32),(3.49,.4),(6.5,.44),(9.5,.31),(12.51,.58),(14.02,.19)):
            dt = maximum(0,t-start)
            bus += gain*env(start,.009,.81)*sin(tau*(36.708*dt+1.82*(1-exp(-23*dt))))
        rng = np.random.default_rng(681+pan)
        for j in range(40):
            hz = rng.uniform(63,846)
            phase = rng.uniform(-pi,pi)
            for at,width,speed in ((3.42,.39,.8),(6.49,.38,1.5),(7.86,.5,-1),(12.3,.77,1.5)):
                q = (t-at-pan*.035)/width
                x = tau*hz*(t+speed*.29*width*np.log(np.cosh(q)))
                bus += .009*sin(x+phase)*exp(-q*q)
        bus *= 1-.94*exp(-((t-12.39)/.105)**2)
        return .9*np.tanh(bus*1.52)*clip(t*8,0,1)*clip((DURATION-t)/1.03,0,1)**1.65
    return np.column_stack((side(-1),side(1)))
