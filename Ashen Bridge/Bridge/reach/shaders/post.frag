#version 330
in vec2 st;out vec4 colour;uniform sampler2D hdr,depthTex;uniform vec2 pixel;uniform float clock;
float linearD(vec2 uv){float z=texture(depthTex,uv).r*2.-1.;return 2.*.14*2700./(2700.+.14-z*(2700.-.14));}
void main(){
 vec3 c=textureLod(hdr,st,0).rgb;
 float d=linearD(st);float occ=0.;
 for(int i=0;i<12;i++){
   float theta=float(i)*2.3999632;vec2 off=vec2(cos(theta),sin(theta));
   float r=mix(2.2,13.,fract(float(i)*.618+.1));float dd=linearD(st+off*r*pixel);
   float delta=d-dd;
   occ+=smoothstep(.007*d,.035*d,delta)*(1.-smoothstep(.045*d,.17*d,delta));
 }
 c*=1.-.48*occ/12.;
 vec3 b=textureLod(hdr,st,4.2).rgb*.48+textureLod(hdr,st,6.).rgb*.36+textureLod(hdr,st,7.3).rgb*.16;
 c+=max(vec3(0),b-.45)*.13+b*.017;
 float vg=dot((st-.5)*vec2(1.12,.90),(st-.5)*vec2(1.12,.90));
 c*=.97*(1.-.48*vg);
 // Filmic shoulder keeps glowing roofs and pale cloud edges distinct.
 c=max(vec3(0),c-.004);
 vec3 f=(c*(2.02*c+.038))/(c*(1.92*c+.53)+.132);
 f=clamp(f,0.,1.);f=pow(f,vec3(.489));float l=dot(f,vec3(.22,.68,.10)); f=mix(vec3(l),f,.87);
 float gr=fract(52.9829189*fract(dot(gl_FragCoord.xy+floor(clock*30.)*.73,vec2(.06711056,.00583715))))-.5;
 colour=vec4(clamp(f+gr*.0052,0.,1.),1.);
}
