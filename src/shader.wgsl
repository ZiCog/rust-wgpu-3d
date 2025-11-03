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

// Lighting uniforms (four directional suns + ambient)
struct Lights {
    dir0: vec3<f32>, // light 0 direction (world)
    _pad0: f32,
    color0: vec3<f32>,
    _padc0: f32,
    dir1: vec3<f32>, // light 1 direction (world)
    _pad1: f32,
    color1: vec3<f32>,
    _padc1: f32,
    dir2: vec3<f32>, // light 2 direction (world)
    _pad2: f32,
    color2: vec3<f32>,
    _padc2: f32,
    dir3: vec3<f32>, // light 3 direction (world)
    _pad3: f32,
    color3: vec3<f32>,
    ambient: f32,
};

@group(1) @binding(0)
var<uniform> u_lights: Lights;

// Cube pipeline with instancing (per-instance model + color)
struct VsInCube {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) i_row0: vec4<f32>,
    @location(3) i_row1: vec4<f32>,
    @location(4) i_row2: vec4<f32>,
    @location(5) i_row3: vec4<f32>,
    @location(6) i_color: vec3<f32>,
    @location(7) i_time: f32,
};

struct VsOutCube {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) world_pos: vec3<f32>,
    @location(3) inst_id: u32,
    @location(4) face_id: u32,
    @location(5) time: f32,
};

@vertex
fn vs_cube(v: VsInCube, @builtin(instance_index) instance_index: u32) -> VsOutCube {
    var out: VsOutCube;
    let model = mat4x4<f32>(v.i_row0, v.i_row1, v.i_row2, v.i_row3);
    let world = model * vec4<f32>(v.position, 1.0);
    // For cubes, uniforms.transform carries View-Projection (VP) only
    out.clip_position = uniforms.transform * world;
    out.world_pos = world.xyz;
    out.uv = v.uv;
    out.color = v.i_color;
    out.time = v.i_time;
    out.inst_id = instance_index;
    // Derive face id from model-space position (axis-aligned cube)
    let ax = abs(v.position.x);
    let ay = abs(v.position.y);
    let az = abs(v.position.z);
    var fid: u32 = 0u;
    if (ax > 0.49 && ax >= ay && ax >= az) {
        fid = select(1u, 0u, v.position.x > 0.0);
    } else if (ay > 0.49 && ay >= ax && ay >= az) {
        fid = select(3u, 2u, v.position.y > 0.0);
    } else {
        fid = select(5u, 4u, v.position.z > 0.0);
    }
    out.face_id = fid;
    return out;
}

fn hash31(p: vec3<f32>) -> f32 {
    return fract(sin(dot(p, vec3<f32>(127.1, 311.7, 74.7))) * 43758.5453);
}

fn hash23(p: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(
        hash31(p),
        hash31(p + vec3<f32>(19.19, 73.73, 37.37)),
    );
}

@fragment
fn fs_cube(in: VsOutCube) -> @location(0) vec4<f32> {
    // Single radial ripple centered on each cube face
    var grad_h = vec2<f32>(0.0);
    let center = vec2<f32>(0.5, 0.5);
    let duv = in.uv - center;
    let d = max(length(duv), 1e-4);
    let k = 48.0;           // wave number (2π / wavelength)
    let speed = 4.0;        // wave speed factor
    let phase = in.time * speed * 4.0;
    let dh_dd = cos(k * d + phase) * k;
    grad_h = dh_dd * (duv / d);

    // Edge falloff: fade bump amplitude to 0 at UV edges to avoid discontinuities
    let s_edge = min(min(in.uv.x, 1.0 - in.uv.x), min(in.uv.y, 1.0 - in.uv.y));
    let t_edge = clamp(s_edge * 2.0, 0.0, 1.0); // 0 at edges, 1 at center
    let edge_p = 2.0; // 1.0 = linear falloff, >1.0 = more exponential-like
    let falloff = pow(t_edge, edge_p);
    grad_h = grad_h * falloff;

    // White cubes; ripples only affect normals for lighting
    var col = vec3<f32>(1.0);

    // Derive dP/du and dP/dv to convert height gradient to normal perturbation
    let dPdx = dpdx(in.world_pos);
    let dPdy = dpdy(in.world_pos);
    let dUdx = dpdx(in.uv).x;
    let dUdy = dpdy(in.uv).x;
    let dVdx = dpdx(in.uv).y;
    let dVdy = dpdy(in.uv).y;
    let det = dUdx * dVdy - dVdx * dUdy;
    var dPdu = dPdx;
    var dPdv = dPdy;
    if (abs(det) > 1e-6) {
        let inv00 = dVdy / det;
        let inv01 = -dVdx / det;
        let inv10 = -dUdy / det;
        let inv11 = dUdx / det;
        dPdu = dPdx * inv00 + dPdy * inv10;
        dPdv = dPdx * inv01 + dPdy * inv11;
    }

    // Base geometric normal
    let n_geom = normalize(cross(dPdx, dPdy));

    // Small-slope tangent-plane bump: preserves sinusoidal variation
    let bump_strength = 0.02;
    let n_pert = normalize(n_geom - bump_strength * (dPdu * grad_h.x + dPdv * grad_h.y));

    // Standard Lambert diffuse
    let l0 = normalize(u_lights.dir0);
    let l1 = normalize(u_lights.dir1);
    let l2 = normalize(u_lights.dir2);
    let l3 = normalize(u_lights.dir3);
    let nd0 = max(dot(n_pert, l0), 0.0);
    let nd1 = max(dot(n_pert, l1), 0.0);
    let nd2 = max(dot(n_pert, l2), 0.0);
    let nd3 = max(dot(n_pert, l3), 0.0);
    let lit = u_lights.color0 * nd0
            + u_lights.color1 * nd1
            + u_lights.color2 * nd2
            + u_lights.color3 * nd3
            + vec3<f32>(u_lights.ambient);
    col = col * lit;

    return vec4<f32>(col, 1.0);
}

// Axis pipeline with per-vertex normals
struct VsInAxis {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) i_row0: vec4<f32>,
    @location(3) i_row1: vec4<f32>,
    @location(4) i_row2: vec4<f32>,
    @location(5) i_row3: vec4<f32>,
    @location(6) i_color: vec3<f32>,
    @location(7) i_time: f32, // unused
};

struct VsOutAxis {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_n: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_axis(v: VsInAxis) -> VsOutAxis {
    var out: VsOutAxis;
    let model = mat4x4<f32>(v.i_row0, v.i_row1, v.i_row2, v.i_row3);
    out.clip_position = uniforms.transform * (model * vec4<f32>(v.position, 1.0));
    out.world_pos = (model * vec4<f32>(v.position, 1.0)).xyz;
    let m3 = mat3x3<f32>(v.i_row0.xyz, v.i_row1.xyz, v.i_row2.xyz);
    // Remove non-uniform scale from columns to approximate a pure rotation matrix
    let c0 = m3[0];
    let c1 = m3[1];
    let c2 = m3[2];
    let rc0 = normalize(c0);
    let rc1 = normalize(c1);
    let rc2 = normalize(c2);
    let r_only = mat3x3<f32>(rc0, rc1, rc2);
    out.world_n = normalize(r_only * v.normal);
    out.color = v.i_color;
    return out;
}

@fragment
fn fs_axis(in: VsOutAxis) -> @location(0) vec4<f32> {
    let n = normalize(in.world_n);
    let nd0 = max(dot(n, normalize(u_lights.dir0)), 0.0);
    let nd1 = max(dot(n, normalize(u_lights.dir1)), 0.0);
    let nd2 = max(dot(n, normalize(u_lights.dir2)), 0.0);
    let nd3 = max(dot(n, normalize(u_lights.dir3)), 0.0);
    let lit = u_lights.color0 * nd0
            + u_lights.color1 * nd1
            + u_lights.color2 * nd2
            + u_lights.color3 * nd3
            + vec3<f32>(u_lights.ambient);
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
    var col = mix(vec3<f32>(0.03), vec3<f32>(0.5), c);

    // Lambert + ambient with upward normal
    let n = vec3<f32>(0.0, 1.0, 0.0);
    let nd0 = max(dot(n, normalize(u_lights.dir0)), 0.0);
    let nd1 = max(dot(n, normalize(u_lights.dir1)), 0.0);
    let nd2 = max(dot(n, normalize(u_lights.dir2)), 0.0);
    let nd3 = max(dot(n, normalize(u_lights.dir3)), 0.0);
    let lit = u_lights.color0 * nd0
            + u_lights.color1 * nd1
            + u_lights.color2 * nd2
            + u_lights.color3 * nd3
            + vec3<f32>(u_lights.ambient);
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
