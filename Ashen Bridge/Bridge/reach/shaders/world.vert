#version 330
in vec3 in_pos,in_norm,in_tint;
in vec2 in_uv; in float in_mat,in_ao;out float skyVisibility;
uniform mat4 vp; uniform float clock;
out vec3 pos,nrm,tint; out vec2 uv; flat out int material;
void main(){
 skyVisibility=in_ao;pos=in_pos; nrm=in_norm; tint=in_tint; uv=in_uv; material=int(in_mat+.5);
 if(material==15){float t=uv.y;pos.x+=t*t*(1.3+.8*sin(t*15.+clock*2.1+pos.y*.3))+.14*t*sin(uv.x*9.+t*28.-clock*3.4);pos.y+=.14*t*sin(t*22.-clock*2.8);}
 if(material>=21)pos.x+=uv.y*.058*sin(clock*1.29+pos.y*.37+pos.x*.29);
 if(material==20){pos.y+=uv.y*.37*sin(clock*2.7+uv.y*6.8+pos.x*1.7);pos.x+=uv.y*.18*sin(clock*3.1+uv.y*7.);}
 if(material==13||material==19) pos.x+=.044*sin(clock*1.6+pos.y*.29+pos.z*1.5);
 gl_Position=vp*vec4(pos,1.);
}
