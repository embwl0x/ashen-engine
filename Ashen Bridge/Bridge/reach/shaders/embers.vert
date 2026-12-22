#version 330
in vec4 spawn;in vec4 param;uniform mat4 vp;uniform float clock,pixelH;
out float opacity;out float heat;
void main(){
 float life=fract(clock*param.y+param.x);float a=param.z+life*3.7;
 vec3 p=spawn.xyz+spawn.w*vec3((life*life*7.+sin(a)*1.63),cos(a*1.3)*1.4,life*(9.+5.*param.w));
 gl_Position=vp*vec4(p,1);gl_PointSize=clamp(pixelH*(.035+.050*param.w)*spawn.w/max(1.,gl_Position.w),1.,4.6);
 opacity=sin(life*3.14159)*(.68+.32*sin(clock*11.+param.z));heat=param.w;
}
