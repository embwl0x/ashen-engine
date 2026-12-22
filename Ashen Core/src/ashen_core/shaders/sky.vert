#version 330
out vec2 screen_pos;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2)*2.0-1.0;
    screen_pos = p;
    gl_Position = vec4(p,0,1);
}
