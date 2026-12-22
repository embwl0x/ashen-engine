#version 330
in vec2 screen_pos;
uniform mat4 inverse_camera;
uniform vec3 eye, horizon, zenith, light_dir;
out vec4 out_color;
void main() {
    vec4 far_point = inverse_camera*vec4(screen_pos,1,1);
    vec3 ray = normalize(far_point.xyz/far_point.w-eye);
    vec3 sky = mix(horizon,zenith,pow(max(0.0,ray.z),.58));
    float sun = max(dot(ray,light_dir),0.0);
    sky += vec3(.25,.17,.08)*pow(sun,24.0)+vec3(.6,.51,.32)*smoothstep(.9994,.99983,sun);
    out_color = vec4(sky,1.0);
}
