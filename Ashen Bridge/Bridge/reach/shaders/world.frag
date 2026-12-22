#version 330
in float skyVisibility;in vec3 pos,nrm,tint; in vec2 uv; flat in int material;
uniform vec3 eye,sun; uniform float clock;
uniform sampler2D masonry,cliff,facades,sky,shadowFar,shadowNear;
uniform sampler3D field;
uniform sampler2D slates,paving,leaves;
uniform mat4 lightFar,lightNear;
uniform vec4 fires[24]; uniform int fireCount;
out vec4 colour;
float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float n3(vec3 p){return texture(field,p/64.).r;}
vec3 skyCol(vec3 ray){
 float u=.50+atan(ray.x,ray.y)/2.4+clock*.00052;
 float v=clamp(.15+asin(clamp(ray.z,-1.,1.))/.99,.018,.985);
 u=1.-abs(mod(u,2.)-1.);return pow(texture(sky,vec2(u,v)).rgb,vec3(2.2))*1.35;
}
float lookup(sampler2D sm,vec4 l,float bias,float soft){
 vec3 p=l.xyz/l.w*.5+.5; if(any(lessThan(p,vec3(.001)))||any(greaterThan(p,vec3(.999))))return 1.;
 float sum=0.;vec2 texel=soft/vec2(textureSize(sm,0));
 for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)sum+=step(p.z-bias,texture(sm,p.xy+vec2(i,j)*texel).r);
 return sum/9.;
}
vec3 triMap(sampler2D tex,vec3 p,vec3 n){
 vec3 w=pow(abs(n),vec3(5.));w/=max(.001,w.x+w.y+w.z);
 return texture(tex,p.yz).rgb*w.x+texture(tex,p.xz).rgb*w.y+texture(tex,p.xy).rgb*w.z;
}
void main(){
 vec3 V=normalize(eye-pos),N=normalize(nrm);
 if(dot(N,V)<0.)N=-N;
 float dist=length(eye-pos),mottle=n3(pos*.18)*.7+n3(pos*.72)*.3;
 vec3 tex=vec3(.6),light=vec3(1); int m=material;float spec=.0;
 if(m==0||m==1||m==16){
   tex=triMap(masonry,pos/(m==1?2.4:4.4),N);
   tex*=m==1?vec3(1.19,1.12,.98):vec3(1.02,.99,.97);
   if(m==16 || (m==0 && N.z>.95 && pos.y<.4 && abs(pos.z-54.)<.04))tex=texture(paving,pos.xy/4.6).rgb*.87;
   else if(m==1)tex=mix(tex,vec3(dot(tex,vec3(.27,.52,.21))),.39)*.92;
 }else if(m>=8&&m<=11){
   vec2 cell=vec2((m==9||m==11)?1.:0.,m<=9?1.:0.);
   tex=texture(facades,(cell+clamp(uv,.006,.994))*.5).rgb;
   tex*=vec3(1.04,1.0,.94);
 }else if(m==2){
   vec2 st=abs(N.y)>abs(N.x)?pos.xz:pos.yz;
   float row=floor(st.y/.235);vec2 u=vec2(st.x/.46+.5*mod(row,2.),st.y/.235);
   float mm=clamp(max(fwidth(u.x),fwidth(u.y)),0.,1.);
   float edge=smoothstep(.02,.14,fract(u.y))*smoothstep(.01,.09,fract(u.x));
   tex=vec3(.245,.278,.285)*(.78+.29*mottle)*mix((.79+.23*edge)*(.82+.29*hash(floor(u))),1.,mm);
   tex=texture(slates,st/vec2(4.8,3.6)).rgb*vec3(.69,.74,.82);
   spec=.065;
 }else if(m==3||m==12||m==4){
   vec3 a=triMap(cliff,pos/(m==12?33.:9.6),N),b=triMap(cliff,pos*.032+vec3(.36,1.1,.04),N);
   tex=a*(.65+.61*b)*(m==12?vec3(.94,.99,1.04):vec3(.86,.89,.90));
   float patches=n3(pos*.085)*.59+n3(pos*.31)*.29+n3(pos*1.3)*.12;
   float moss=smoothstep(.29,.68,N.z+patches*.53-.26)*smoothstep(.36,.58,patches);
   tex=mix(tex,tex*vec3(.83,.82,.46),moss*.84);
   if(m==4)tex=mix(tex,vec3(.34,.325,.205)*(.52+patches*.94),.50);
   if(m==12){
     float snow=smoothstep(140.,247.,pos.z+n3(pos*.09)*26.+N.z*36.)*smoothstep(.05,.72,N.z+(patches-.51)*2.8);
     tex=mix(tex,vec3(.81,.83,.83),snow*.88);
   }
 }else if(m==5)tex=vec3(.23,.162,.102)*(.8+.3*mottle);
 else if(m==6){tex=vec3(.57,.405,.202);spec=.39;}
 else if(m==7)tex=vec3(.070,.078,.074);
 else if(m==13||m==19){
    tex=(m==13?vec3(.14,.215,.175):vec3(.35,.329,.196))*(.66+.6*mottle);
 }else if(m==14){
   float rip=n3(pos*vec3(.22,.9,1)+vec3(0,clock*.3,0));
   vec3 wn=normalize(vec3((rip-.5)*.19,(n3(pos*.38+clock*.38)-.5)*.21,1));
   vec3 refl=skyCol(reflect(-V,wn));float fr=pow(1.-max(dot(wn,V),0.),3.);
   vec3 water=mix(vec3(.028,.072,.088),refl,.07+.24*fr);
   colour=vec4(mix(water,vec3(.14,.19,.23),1.-exp(-dist*.006)),1);return;
 }else if(m==15){
   float a=n3(vec3(uv.x*24.,uv.y*5.-clock*3.9,pos.x*.17))*.66+n3(vec3(uv.x*69.,uv.y*13.-clock*7.5,pos.y*.2))*.34;
   float edge=smoothstep(0.,.20,min(uv.x,1.-uv.x)+(a-.5)*.18);
   if(edge<.008)discard;
   tex=mix(vec3(.40,.53,.55),vec3(.83,.86,.82),smoothstep(.34,.69,a)*edge);
 }else if(m>=21){
   int id=m-21;vec2 cell=vec2(id%2,id<2?1:0);
   vec2 lu=clamp(uv,vec2(.006,.012),vec2(.994,.985));
   if(id<2)lu.y=lu.y*1.043-.046;
   vec4 leaf=texture(leaves,(cell+lu)*.5);
   if(leaf.a<.38)discard;tex=leaf.rgb*vec3(.87,.91,.92);
   N=normalize(vec3(N.xy*.50,.67));
 }else if(m==20)tex=vec3(.30,.082,.054)*(.73+.4*mottle);
 else tex=vec3(.73,.47,.22);
 if((m<=2 || (m>=8 && m<=11) || m==16) && pos.y<0. && pos.z>34.){
   float stain=0.;
   for(int k=0;k<24;k++){if(k>=fireCount)break; vec3 q=pos-fires[k].xyz;
     if(q.z>-.8)stain=max(stain,exp(-length(q.xy)/(2.2+max(q.z,0.)*.12))*exp(-max(q.z,0.)*.059));}
   tex*=mix(vec3(1),vec3(.14,.11,.10),clamp(stain*(.52+mottle),0.,.96));
 }
 float mottled=n3(pos*.31)+.56*n3(pos*.083);
 if(m==0||m==1||(m>=8&&m<=11))tex*=mix(vec3(.70,.72,.70),vec3(1.08,1.03,.93),smoothstep(.35,1.08,mottled));
 if(m<21 && m!=15 && m!=13 && m!=19){
   vec3 px=dFdx(pos),py=dFdy(pos);vec3 rx=cross(py,N),ry=cross(N,px);float det=dot(px,rx);
   float height=dot(tex,vec3(.3,.5,.2))*(m==3?.19:(m==12?.95:.045));
   vec3 grad=sign(det)*(dFdx(height)*rx+dFdy(height)*ry)/max(abs(det),.00001);
   N=normalize(N-clamp(grad,vec3(-.29),vec3(.29)));
 }
 float lam=max(dot(N,sun),0.);
 float bias=.00025+.00055*(1.-lam);
 float shadow=lookup(shadowFar,lightFar*vec4(pos,1),bias,.98);
 vec4 closeL=lightNear*vec4(pos,1);
 if(all(lessThan(abs(closeL.xy/closeL.w),vec2(.96))))shadow=lookup(shadowNear,closeL,bias*.61,1.24);
 shadow=mix(.045,1.,shadow);
 // High broken cloud shades the outer ward; the far abbey sits in a sunbreak.
 float cloud=mix(.39,1.,smoothstep(0.,82.,pos.y))+smoothstep(-.15,.48,n3(vec3(pos.xy*.034+clock*.007,3.))-.52)*.16;
 shadow*=min(cloud,1.0);
 float ambient=.60+.40*clamp(N.z*.72+.37,0.,1.);
 vec3 stainTint=mix(vec3(dot(tint,vec3(.27,.52,.21))),tint,.37);
 vec3 base=pow(max(tex*stainTint,.001),vec3(2.2));
 vec3 skyfill=vec3(.28,.34,.435)*ambient*mix(.18,1.,skyVisibility);
 vec3 lit=base*(skyfill + vec3(2.72,1.76,.91)*lam*shadow);
 lit+=spec*vec3(.80,.65,.45)*pow(max(dot(reflect(-sun,N),V),0.),19.)*shadow;
 if(m==15)lit=mix(lit,pow(tex,vec3(2.2))*.96,.70);
 for(int k=0;k<24;k++){
   if(k>=fireCount)break;
   vec3 d=fires[k].xyz+vec3(0,0,2.3)-pos;float r=length(d);float falloff=fires[k].w;
   if(r<falloff*20.)lit+=base*vec3(5.3,1.26,.19)*max(.12,dot(N,normalize(d)))*exp(-r/(3.9*falloff))*(.88+.14*sin(clock*5.+k));
 }
 float haze=1.-exp(-max(0.,dist-75.)*.00096);float low=exp(-max(pos.z+49.,0.)*.039);
 haze=1.-(1.-haze)*exp(-low*dist*.010);
 vec3 air=mix(vec3(.155,.190,.224),vec3(.40,.318,.223),smoothstep(.08,.81,dot(normalize(pos-eye),sun))*.67);
 float alpha=1.;
 if(m==15){
   float freq=n3(vec3(uv.x*36.+.67*sin(uv.y*26.-clock*2.9),uv.y*11.-clock*3.75,pos.x*.07));
   float curl=n3(vec3(uv.x*9.,uv.y*12.-clock*1.5,pos.x*.07))-.5;
   alpha=smoothstep(.015,.29,min(uv.x,1.-uv.x)+curl*.34)*smoothstep(.19,.78,freq)*(.30+.48*freq)*(1.-.70*smoothstep(.54,1.,uv.y));
 }
 colour=vec4(mix(lit,air,min(.93,haze)),alpha);
}
