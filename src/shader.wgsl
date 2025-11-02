struct Uniforms {
    transform: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

// Triangle pipeline (per-vertex color)
struct VsInTri {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
};

struct VsOutTri {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_triangle(v: VsInTri) -> VsOutTri {
    var out: VsOutTri;
    out.clip_position = uniforms.transform * vec4<f32>(v.position, 1.0);
    out.color = v.color;
    return out;
}

@fragment
fn fs_triangle(in: VsOutTri) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}

// Lighting uniforms (directional + ambient)
struct Light {
    dir: vec3<f32>, // direction toward light, world space
    _pad0: f32,
    color: vec3<f32>,
    ambient: f32,
};

@group(1) @binding(0)
var<uniform> u_light: Light;

// Cube pipeline with instancing (per-instance model + color)
struct VsInCube {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) i_row0: vec4<f32>,
    @location(3) i_row1: vec4<f32>,
    @location(4) i_row2: vec4<f32>,
    @location(5) i_row3: vec4<f32>,
    @location(6) i_color: vec3<f32>,
};

struct VsOutCube {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
};

@vertex
fn vs_cube(v: VsInCube) -> VsOutCube {
    var out: VsOutCube;
    let model = mat4x4<f32>(v.i_row0, v.i_row1, v.i_row2, v.i_row3);
    let world = model * vec4<f32>(v.position, 1.0);
    // For cubes, uniforms.transform carries View-Projection (VP) only
    out.clip_position = uniforms.transform * world;
    out.world_pos = world.xyz;
    out.uv = v.uv;
    out.color = v.i_color;
    return out;
}

@fragment
fn fs_cube(in: VsOutCube) -> @location(0) vec4<f32> {
    // Base procedural color
    let center = vec2<f32>(0.5, 0.5);
    let d = distance(in.uv, center);
    let r = 0.5 + 0.5 * sin(20.0 * d + 0.0);
    let g = 0.5 + 0.5 * sin(20.0 * d + 2.09439510239);
    let b = 0.5 + 0.5 * sin(20.0 * d + 4.18879020479);
    var col = vec3<f32>(r, g, b) * in.color;

    // Approximate world normal from derivatives
    let dpdx = dpdx(in.world_pos);
    let dpdy = dpdy(in.world_pos);
    let n = normalize(cross(dpdx, dpdy));
    let ndotl = max(dot(n, normalize(u_light.dir)), 0.0);
    let lit = u_light.color * ndotl + vec3<f32>(u_light.ambient);
    col = col * lit;

    return vec4<f32>(col, 1.0);
}

// Solid color fragment with lighting (for axes)
@fragment
fn fs_solid(in: VsOutCube) -> @location(0) vec4<f32> {
    let dpdx = dpdx(in.world_pos);
    let dpdy = dpdy(in.world_pos);
    let n = normalize(cross(dpdx, dpdy));
    let ndotl = max(dot(n, normalize(u_light.dir)), 0.0);
    let lit = u_light.color * ndotl + vec3<f32>(u_light.ambient);
    let col = in.color * lit;
    return vec4<f32>(col, 1.0);
}

// Plane pipeline (checkerboard from local xz)
struct VsInPlane {
    @location(0) position: vec3<f32>,
};

struct VsOutPlane {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_xz: vec2<f32>,
};

@vertex
fn vs_plane(v: VsInPlane) -> VsOutPlane {
    var out: VsOutPlane;
    out.clip_position = uniforms.transform * vec4<f32>(v.position, 1.0);
    out.world_xz = v.position.xz; // model is identity -> world
    return out;
}

@fragment
fn fs_plane(in: VsOutPlane) -> @location(0) vec4<f32> {
    // Anti-aliased checkerboard in world-space
    let scale = 1.0; // 1 unit squares
    let uv = in.world_xz / scale;
    let w = fwidth(uv);
    let fx = fract(uv.x);
    let fy = fract(uv.y);
    let sx = smoothstep(0.5 - 0.5 * w.x, 0.5 + 0.5 * w.x, fx);
    let sy = smoothstep(0.5 - 0.5 * w.y, 0.5 + 0.5 * w.y, fy);
    let c = mix(mix(0.0, 1.0, sx), mix(1.0, 0.0, sx), sy);
    var col = mix(vec3<f32>(0.05), vec3<f32>(0.95), c);

    // Lambert + ambient with upward normal
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let ndotl = max(dot(n, normalize(u_light.dir)), 0.0);
    let lit = u_light.color * ndotl + vec3<f32>(u_light.ambient);
    col = col * lit;

    return vec4<f32>(col, 1.0);
}

// Sky pipeline (full-screen triangle) with simple gradient and pseudo clouds
struct VsOutSky {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> VsOutSky {
    // Full-screen triangle covering entire viewport
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    var out: VsOutSky;
    let p = pos[vi];
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
    return out;
}

fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let a = hash(i);
    let b = hash(i + vec2<f32>(1.0, 0.0));
    let c = hash(i + vec2<f32>(0.0, 1.0));
    let d = hash(i + vec2<f32>(1.0, 1.0));
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fs_sky(in: VsOutSky) -> @location(0) vec4<f32> {
    let y = clamp(in.uv.y, 0.0, 1.0);
    let sky_top = vec3<f32>(0.2, 0.5, 0.9);
    let sky_bottom = vec3<f32>(0.7, 0.85, 1.0);
    var col = mix(sky_bottom, sky_top, y);

    // Simple FBM for clouds
    var p = in.uv * vec2<f32>(6.0, 3.0);
    var n = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < 4; i = i + 1) {
        n = n + noise(p * freq) * amp;
        amp = amp * 0.5;
        freq = freq * 2.0;
    }
    let clouds = smoothstep(0.6, 0.85, n);
    col = mix(col, vec3<f32>(1.0), clouds * 0.7);

    return vec4<f32>(col, 1.0);
}
