#version 330
out vec2 caster_slope;

void main() {
    // Window XY is in shadow texels and window Z has the stored depth scale.
    vec2 slope = vec2(dFdx(gl_FragCoord.z), dFdy(gl_FragCoord.z));
    caster_slope = clamp(slope, vec2(-1.0), vec2(1.0));
}
