#version 330
in vec3 point;
uniform mat4 sun_matrix;
void main() { gl_Position = sun_matrix * vec4(point,1.0); }
