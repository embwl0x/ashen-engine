#version 330
in vec2 st;out vec4 colour;
uniform mat4 invVP;uniform vec3 eye;uniform vec4 source;uniform sampler2D depthTex;
uniform sampler3D field;uniform float clock,seed;
float n(vec3 p){return texture(field,p/64.).r;}
float fb(vec3 p){return n(p)*.51+n(p*2.12+12.)*.27+n(p*4.33-7.)*.15+n(p*8.81+3.)*.07;}
void main(){
 vec4 h=invVP*vec4(st*2.-1.,.7,1.);vec3 ray=normalize(h.xyz/h.w-eye);
 float z=texture(depthTex,st).r;
 vec4 hit=invVP*vec4(st*2.-1.,z*2.-1.,1.);float zmax=length(hit.xyz/hit.w-eye);
 bool mist=source.w<0.;float sc=abs(source.w);float top=mist?12.:49.;
 vec3 origin=(eye-source.xyz)/sc;vec3 lo=mist?vec3(-13,-8,-2):vec3(-6,-7,-2);
 vec3 hi=mist?vec3(17,8,top):vec3(29,12,top);
 vec3 aa=(lo-origin)/ray, bb=(hi-origin)/ray;
 vec3 ne=min(aa,bb),fa=max(aa,bb);
 float t0=max(0.,max(ne.x,max(ne.y,ne.z)));float t1=min(zmax/sc,min(fa.x,min(fa.y,fa.z)));
 if(t1<=t0)discard;
 int steps=int(clamp((t1-t0)*2.9,15.,92.));float stride=(t1-t0)/float(steps);
 float jitter=fract(dot(gl_FragCoord.xy,vec2(.75487766,.56984030)));
 vec3 integral=vec3(0);float trans=1.;
 for(int i=0;i<92;i++){
   if(i>=steps||trans<.014)break;
   vec3 p=origin+ray*(t0+(float(i)+jitter)*stride);
   float y=p.z;float height=clamp(y/top,0.,1.);
   if(mist){
     vec3 q=(p-vec3(2.2,0,2.))/vec3(12,6,4.8);
     float d=max(0.,1.-dot(q,q)+1.45*(fb(p*.32-vec3(clock*.32,0,clock*.21))-.53));
     float alpha=1.-exp(-d*.103*stride);
     integral+=trans*alpha*vec3(.46,.54,.57);trans*=1.-alpha;continue;
   }
   float radius=2.35+.14*max(y,0.)+1.35*height*height;
   vec2 path=vec2(.085*y+.007*y*y, .08*y)+vec2(sin(y*.20+seed-clock*.35)*.79,sin(y*.18+seed*2.)*.64)*smoothstep(0.,5.,y);
   vec3 adv=p-vec3(clock*.47,0,clock*(1.94+fract(seed)*.9));
   adv.xy+=vec2(.99*sin(y*.27+seed-clock*.54),.73*cos(y*.18-clock*.5));
   vec3 q=adv*(.32/(1.+height*1.2))+vec3(seed*2.71,seed,0);
   float v=fb(q);float radial=length((p.xy-path)*vec2(.91,1.14))/radius;
   float dens=max(0.,1.-radial+(v-.51)*2.85)*smoothstep(-1.5,1.5,y)*(1.-smoothstep(.66,1.,height));
   float flame=0.;float heat=0.;
   if(y<11.&&y> -1.7){
     vec3 fq=vec3(p.xy*.90,(y-clock*4.2)*.54)+vec3(seed,seed*.55,0);
     float fl=fb(fq+vec3(n(fq*.47+clock*.3)-.5,n(fq*.41)-.5,0)*1.8);
     vec2 flameP=(p.xy-path)*vec2(.74,1.27);
     float body=1.-length(flameP)/3.65-max(y,0.)*.107+(fl-.49)*2.66;
     heat=clamp(body*1.43+.10,0.,1.);
     flame=max(0.,body)*smoothstep(-1.7,-.53,y);
   }
   float extinction=.38*dens+flame*.97;
   if(extinction<.009)continue;
   float alpha=1.-exp(-extinction*stride);
   float sunward=clamp(.49-(p.x-path.x)/radius*.27+(v-.45)*.9 + (fb(q+vec3(-.59,-.15,.40))-v)*1.9,0.,1.);
   vec3 smoke=mix(vec3(.012,.016,.022),vec3(.132,.109,.088),sunward*sunward);
   smoke+=vec3(.47,.102,.018)*exp(-max(y,0.)*.28);
   smoke=mix(smoke,vec3(.145,.166,.181),min(.38,length(eye-source.xyz)*.00085));
   vec3 hot=mix(vec3(1.7,.061,.002),vec3(5.2,1.18,.032),heat);
   hot=mix(hot,vec3(7.2,3.6,.33),smoothstep(.76,.99,heat)*.74);
   vec3 local=mix(smoke,hot,clamp(flame*1.61,0.,1.));
   integral+=trans*alpha*local;trans*=1.-alpha;
 }
 if(1.-trans<.002)discard;colour=vec4(integral,1.-trans);
}
