#version 330
in vec2 st;out vec4 colour;uniform mat4 invVP;uniform vec3 eye;
uniform sampler2D depthTex;uniform sampler3D field;uniform float clock;
float n(vec3 p){return texture(field,p/64.).r;}
void main(){
 vec4 wh=invVP*vec4(st*2.-1.,texture(depthTex,st).r*2.-1.,1.);
 vec3 delta=wh.xyz/wh.w-eye;float reach=min(length(delta),420.);
 vec3 ray=normalize(delta);float stride=reach/30.;
 float jitter=fract(dot(gl_FragCoord.xy,vec2(.324717957,.75487766)));
 vec3 sum=vec3(0);float tr=1.;
 for(int i=0;i<30;i++){
  vec3 p=eye+ray*(float(i)+jitter)*stride;
  float local=n(p*vec3(.030,.022,.060)+vec3(-clock*.165,0,0));
  float curl=.55*local+.30*n(p*vec3(.066,.049,.116)+vec3(-clock*.26,0,.2))+.15*n(p*.122);
  float bank=exp(-pow((p.z+17.-13.*local)/18.,2.))*.014 * smoothstep(.36,.68,curl);
  float lowBank=exp(-pow((p.z-15.-8.*local)/10.,2.))*.005*smoothstep(.41,.72,curl);
  float veil=exp(-pow((p.z-49.)/19.,2.))*.0011*smoothstep(.38,.65,curl);
  vec2 castXY=vec2(p.x+2.31*p.z,p.y+.82*p.z);
  float shaft=smoothstep(.48,.69,n(vec3(castXY*.024+clock*.004,12.))*.73+n(vec3(castXY*.049,21.))*.27);
  float a=1.-exp(-stride*(bank+lowBank+veil)*(.66+.78*shaft));
  vec3 fog=mix(vec3(.162,.218,.267),vec3(.50,.39,.278),shaft*.61);
  sum+=tr*a*fog;tr*=1.-a;
 }
 colour=vec4(sum,1.-tr);
}
