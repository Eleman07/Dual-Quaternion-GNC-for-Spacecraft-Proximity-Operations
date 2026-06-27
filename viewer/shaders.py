"""
GLSL shader sources for the DQ-GNC 3-D viewer.

Lighting model: Blinn-Phong with back-fill and gamma correction.
Skybox: equirectangular panorama mapped onto an inverted sphere.
Trail: a polyline rendered with GL_LINE_STRIP.
"""

# ── Main mesh ─────────────────────────────────────────────────────────────────

VERT = """
#version 330 core
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
in vec3 in_position;
in vec3 in_normal;
in vec2 in_texcoord_0;
out vec3 v_normal;
out vec3 v_world_pos;
out vec2 v_uv;
void main() {
    vec4 world = u_model * vec4(in_position, 1.0);
    v_world_pos = world.xyz;
    v_normal    = normalize(u_normal_mat * in_normal);
    v_uv        = in_texcoord_0;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

FRAG = """
#version 330 core
uniform sampler2D u_tex;
uniform bool      u_use_tex;
uniform vec3  u_sun_dir;
uniform vec3  u_sun_color;
uniform float u_sun_intensity;
uniform float u_ambient;
uniform float u_diffuse;
uniform float u_specular;
uniform float u_shininess;
uniform vec3  u_cam_pos;
uniform vec4  u_color;
in vec3 v_normal;
in vec3 v_world_pos;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_sun_dir);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 H = normalize(L + V);
    float diff      = max(dot(N, L), 0.0);
    float spec      = pow(max(dot(N, H), 0.0), u_shininess);
    float back_fill = max(dot(N, -L), 0.0) * 0.12;
    vec3 base_col   = u_use_tex ? texture(u_tex, v_uv).rgb : u_color.rgb;
    vec3 ambient    = u_ambient  * base_col;
    vec3 diffuse    = u_diffuse  * (diff + back_fill) * u_sun_color * u_sun_intensity * base_col;
    vec3 specular   = u_specular * spec  * u_sun_color;
    vec3 result     = ambient + diffuse + specular;
    result = pow(max(result, 0.0), vec3(1.0 / 2.2));
    f_color = vec4(result, u_color.a);
}
"""

# ── Trajectory trail ──────────────────────────────────────────────────────────

TRAIL_VERT = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_position;
void main() {
    gl_Position = u_vp * vec4(in_position, 1.0);
}
"""

TRAIL_FRAG = """
#version 330 core
uniform vec4 u_color;
out vec4 f_color;
void main() {
    f_color = u_color;
}
"""

# ── Skybox (equirectangular) ──────────────────────────────────────────────────

SKYBOX_VERT = """
#version 330 core
uniform mat4 u_vp;
in vec3 in_position;
out vec2 v_uv;
void main() {
    vec3 d = normalize(in_position);
    float u = 0.5 + atan(d.x, -d.z) / 6.283185307;
    float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) / 3.141592654;
    v_uv        = vec2(u, v);
    vec4 pos    = u_vp * vec4(in_position * 0.999, 1.0);
    gl_Position = pos.xyww;
}
"""

SKYBOX_FRAG = """
#version 330 core
uniform sampler2D u_hdri;
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec3 col = texture(u_hdri, v_uv).rgb;
    col      = clamp(col * 1.15, 0.0, 1.0);
    f_color  = vec4(col, 1.0);
}
"""

# ── Axes / gizmo ─────────────────────────────────────────────────────────────

AXIS_VERT = """
#version 330 core
uniform mat4 u_mvp;
in vec3 in_position;
in vec3 in_color;
out vec3 v_color;
void main() {
    v_color     = in_color;
    gl_Position = u_mvp * vec4(in_position, 1.0);
}
"""

AXIS_FRAG = """
#version 330 core
in  vec3 v_color;
out vec4 f_color;
void main() {
    f_color = vec4(v_color, 1.0);
}
"""
