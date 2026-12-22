#version 330
in vec2 st;out vec4 colour;
uniform sampler2D sky;uniform mat4 invVP;uniform vec3 eye;uniform float clock;
void main(){
 vec4 h=invVP*vec4(st*2.-1.,.7,1.);vec3 d=normalize(h.xyz/h.w-eye);
 vec2 p=vec2(.50+atan(d.x,d.y)/2.4+clock*.00052,clamp(.15+asin(clamp(d.z,-1.,1.))/.99,.018,.985));
 p.x=1.-abs(mod(p.x,2.)-1.);vec3 c=texture(sky,p).rgb;float lum=dot(c,vec3(.2126,.7152,.0722));
 c=mix(vec3(lum),c,.80);colour=vec4(pow(c,vec3(2.27))*mix(1.12,.83,smoothstep(.12,.68,d.z)),1);
}
