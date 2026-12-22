#version 330
in float opacity,heat;out vec4 colour;
void main(){float edge=max(0.,1.-length(gl_PointCoord*2.-1.));float a=edge*opacity;colour=vec4(vec3(3.4,1.1+.7*heat,.12)*a,a);}
