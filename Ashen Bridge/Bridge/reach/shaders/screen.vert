#version 330
out vec2 st;
void main(){
 vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 st=p;gl_Position=vec4(p*2.-1.,0,1);
}
