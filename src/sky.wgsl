struct SkyUniform {
    yaw: f32,
    _pad: vec3<f32>,
};

@group(0) @binding(0)
var<uniform> sky: SkyUniform;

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
    // Offset sky horizontally by yaw
    let two_pi = 6.28318530718;
    let offset = sky.yaw / two_pi; // cycles
    var uv = in.uv;
    uv.x = fract(uv.x + offset);

    // Gradient
    let y = clamp(uv.y, 0.0, 1.0);
    let sky_top = vec3<f32>(0.05, 0.12, 0.22);
    let sky_bottom = vec3<f32>(0.18, 0.24, 0.30);
    var col = mix(sky_bottom, sky_top, y);

    // Simple FBM clouds
    var p = uv * vec2<f32>(6.0, 3.0);
    var n = 0.0;
    var amp = 0.5;
    var freq = 1.0;
    for (var i = 0; i < 4; i = i + 1) {
        n = n + noise(p * freq) * amp;
        amp = amp * 0.5;
        freq = freq * 2.0;
    }
    let clouds = smoothstep(0.6, 0.85, n);
    col = mix(col, vec3<f32>(1.0), clouds * 0.35);

    return vec4<f32>(col, 1.0);
}
