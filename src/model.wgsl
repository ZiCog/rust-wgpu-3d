// Model shader for textured 3D objects with normal mapping

struct ModelUniforms {
    model: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    view_pos: vec3<f32>,
    _pad_v: f32,
}

// Shared lights uniform (matches shader.wgsl)
struct Lights {
    dir0: vec3<f32>,
    _pad0: f32,
    color0: vec3<f32>,
    _padc0: f32,
    dir1: vec3<f32>,
    _pad1: f32,
    color1: vec3<f32>,
    _padc1: f32,
    dir2: vec3<f32>,
    _pad2: f32,
    color2: vec3<f32>,
    _padc2: f32,
    dir3: vec3<f32>,
    _pad3: f32,
    color3: vec3<f32>,
    ambient: f32,
}

@group(0) @binding(0)
var<uniform> u_model: ModelUniforms;

@group(1) @binding(0)
var<uniform> u_lights: Lights;

// Material textures
@group(2) @binding(0)
var t_diffuse: texture_2d<f32>;
@group(2) @binding(1)
var s_diffuse: sampler;
@group(2) @binding(2)
var t_normal: texture_2d<f32>;
@group(2) @binding(3)
var s_normal: sampler;
@group(2) @binding(4)
var t_specular: texture_2d<f32>;
@group(2) @binding(5)
var s_specular: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tex_coords: vec2<f32>,
    @location(3) tangent: vec4<f32>, // xyz=tangent, w=handedness
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) world_bitangent: vec3<f32>,
    @location(4) tex_coords: vec2<f32>,
}

@vertex
fn vs_main(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    // Transform position
    let world_position = u_model.model * vec4<f32>(vertex.position, 1.0);
    out.clip_position = u_model.view_proj * world_position;
    out.world_pos = world_position.xyz;
    
    // Transform normals, tangents, and derive bitangent from handedness
    out.world_normal = normalize((u_model.normal_matrix * vec4<f32>(vertex.normal, 0.0)).xyz);
    let t_world = normalize((u_model.normal_matrix * vec4<f32>(vertex.tangent.xyz, 0.0)).xyz);
    out.world_tangent = t_world;
    let sign = vertex.tangent.w;
    out.world_bitangent = normalize(cross(out.world_normal, t_world)) * sign;
    
    out.tex_coords = vertex.tex_coords;
    
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Sample textures
    let diffuse_color = textureSample(t_diffuse, s_diffuse, in.tex_coords);
    let normal_sample = textureSample(t_normal, s_normal, in.tex_coords).xyz;
    let specular_sample = textureSample(t_specular, s_specular, in.tex_coords).rgb;
    // Convert normal from [0, 1] to [-1, 1]
    let normal_tangent = normal_sample * 2.0 - 1.0;
    // Create TBN matrix
    let tbn = mat3x3<f32>(in.world_tangent, in.world_bitangent, in.world_normal);
    // Transform normal from tangent space to world space
    let normal = normalize(tbn * normal_tangent);

    // View direction from camera position
    let view_dir = normalize(u_model.view_pos - in.world_pos);

    // Directional lights (sum R/G/B/Y)
    let l0 = normalize(u_lights.dir0);
    let l1 = normalize(u_lights.dir1);
    let l2 = normalize(u_lights.dir2);
    let l3 = normalize(u_lights.dir3);

    let nd0 = max(dot(normal, l0), 0.0);
    let nd1 = max(dot(normal, l1), 0.0);
    let nd2 = max(dot(normal, l2), 0.0);
    let nd3 = max(dot(normal, l3), 0.0);
    let diffuse = u_lights.color0 * nd0
                + u_lights.color1 * nd1
                + u_lights.color2 * nd2
                + u_lights.color3 * nd3;

    let h0 = normalize(l0 + view_dir);
    let h1 = normalize(l1 + view_dir);
    let h2 = normalize(l2 + view_dir);
    let h3 = normalize(l3 + view_dir);
    var s0 = pow(max(dot(normal, h0), 0.0), 32.0);
    var s1 = pow(max(dot(normal, h1), 0.0), 32.0);
    var s2 = pow(max(dot(normal, h2), 0.0), 32.0);
    var s3 = pow(max(dot(normal, h3), 0.0), 32.0);
    // Gate specular so lights behind the surface don't contribute
    s0 = select(0.0, s0, nd0 > 0.0);
    s1 = select(0.0, s1, nd1 > 0.0);
    s2 = select(0.0, s2, nd2 > 0.0);
    s3 = select(0.0, s3, nd3 > 0.0);
    let specular = (s0 * u_lights.color0
                  + s1 * u_lights.color1
                  + s2 * u_lights.color2
                  + s3 * u_lights.color3) * specular_sample;

    let ambient = vec3<f32>(u_lights.ambient);

    let final_color = (ambient + diffuse + specular) * diffuse_color.rgb;
    let gamma_corrected = pow(final_color, vec3<f32>(1.0 / 2.2));
    return vec4<f32>(gamma_corrected, diffuse_color.a);
}

// Transparent fragment for cornea; boosted specular and alpha
const CORNEA_ALPHA: f32 = 0.5;
const CORNEA_SPECULAR_SCALE: f32 = 3.5;
const CORNEA_SHININESS: f32 = 256.0;

@fragment
fn fs_transparent(in: VertexOutput) -> @location(0) vec4<f32> {
    let diffuse_color = textureSample(t_diffuse, s_diffuse, in.tex_coords);
    let normal_sample = textureSample(t_normal, s_normal, in.tex_coords).xyz;

    let normal_tangent = normal_sample * 2.0 - 1.0;
    let tbn = mat3x3<f32>(in.world_tangent, in.world_bitangent, in.world_normal);
    let normal = normalize(tbn * normal_tangent);

    let view_dir = normalize(u_model.view_pos - in.world_pos);

    let l0 = normalize(u_lights.dir0);
    let l1 = normalize(u_lights.dir1);
    let l2 = normalize(u_lights.dir2);
    let l3 = normalize(u_lights.dir3);

    let nd0 = max(dot(normal, l0), 0.0);
    let nd1 = max(dot(normal, l1), 0.0);
    let nd2 = max(dot(normal, l2), 0.0);
    let nd3 = max(dot(normal, l3), 0.0);
    let diffuse = u_lights.color0 * nd0
                + u_lights.color1 * nd1
                + u_lights.color2 * nd2
                + u_lights.color3 * nd3;

    let h0 = normalize(l0 + view_dir);
    let h1 = normalize(l1 + view_dir);
    let h2 = normalize(l2 + view_dir);
    let h3 = normalize(l3 + view_dir);
    var s0 = pow(max(dot(normal, h0), 0.0), CORNEA_SHININESS);
    var s1 = pow(max(dot(normal, h1), 0.0), CORNEA_SHININESS);
    var s2 = pow(max(dot(normal, h2), 0.0), CORNEA_SHININESS);
    var s3 = pow(max(dot(normal, h3), 0.0), CORNEA_SHININESS);
    // Gate specular to front-facing light only
    s0 = select(0.0, s0, nd0 > 0.0);
    s1 = select(0.0, s1, nd1 > 0.0);
    s2 = select(0.0, s2, nd2 > 0.0);
    s3 = select(0.0, s3, nd3 > 0.0);
    // Fresnel (Schlick)
    let ndotv = max(dot(normal, view_dir), 0.0);
    let F0 = vec3<f32>(0.04, 0.04, 0.04); // glass-like
    let fresnel = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - ndotv, 5.0);
    let specular = (s0 * u_lights.color0 + s1 * u_lights.color1 + s2 * u_lights.color2 + s3 * u_lights.color3)
                 * fresnel * CORNEA_SPECULAR_SCALE;

    let ambient = vec3<f32>(u_lights.ambient);
    // Minimize diffuse tint for glass; emphasize specular
    let base = (ambient * 0.02 + diffuse * 0.05) * diffuse_color.rgb + specular;
    let gamma_corrected = pow(base, vec3<f32>(1.0 / 2.2));

    // Output premultiplied-alpha color to match pipeline blending
    return vec4<f32>(gamma_corrected * CORNEA_ALPHA, CORNEA_ALPHA);
}

// Additive specular-only pass for cornea highlights
@fragment
fn fs_cornea_spec(in: VertexOutput) -> @location(0) vec4<f32> {
    let normal_sample = textureSample(t_normal, s_normal, in.tex_coords).xyz;
    let normal_tangent = normal_sample * 2.0 - 1.0;
    let tbn = mat3x3<f32>(in.world_tangent, in.world_bitangent, in.world_normal);
    let normal = normalize(tbn * normal_tangent);

    let view_dir = normalize(u_model.view_pos - in.world_pos);

    let l0 = normalize(u_lights.dir0);
    let l1 = normalize(u_lights.dir1);
    let l2 = normalize(u_lights.dir2);
    let l3 = normalize(u_lights.dir3);

    let h0 = normalize(l0 + view_dir);
    let h1 = normalize(l1 + view_dir);
    let h2 = normalize(l2 + view_dir);
    let h3 = normalize(l3 + view_dir);
    var s0 = pow(max(dot(normal, h0), 0.0), CORNEA_SHININESS);
    var s1 = pow(max(dot(normal, h1), 0.0), CORNEA_SHININESS);
    var s2 = pow(max(dot(normal, h2), 0.0), CORNEA_SHININESS);
    var s3 = pow(max(dot(normal, h3), 0.0), CORNEA_SHININESS);
    // Gate specular to front-facing light only
    let nd0 = max(dot(normal, l0), 0.0);
    let nd1 = max(dot(normal, l1), 0.0);
    let nd2 = max(dot(normal, l2), 0.0);
    let nd3 = max(dot(normal, l3), 0.0);
    s0 = select(0.0, s0, nd0 > 0.0);
    s1 = select(0.0, s1, nd1 > 0.0);
    s2 = select(0.0, s2, nd2 > 0.0);
    s3 = select(0.0, s3, nd3 > 0.0);

    let ndotv = max(dot(normal, view_dir), 0.0);
    let F0 = vec3<f32>(0.04, 0.04, 0.04);
    let fresnel = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - ndotv, 5.0);
    let specular = (s0 * u_lights.color0 + s1 * u_lights.color1 + s2 * u_lights.color2 + s3 * u_lights.color3)
                 * fresnel * (CORNEA_SPECULAR_SCALE * 0.7);
    return vec4<f32>(specular, 1.0);
}

// Simple shader version without normal mapping for debugging
@vertex
fn vs_simple(vertex: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    
    let world_position = u_model.model * vec4<f32>(vertex.position, 1.0);
    out.clip_position = u_model.view_proj * world_position;
    out.world_pos = world_position.xyz;
    out.world_normal = normalize((u_model.normal_matrix * vec4<f32>(vertex.normal, 0.0)).xyz);
    let t_world = normalize((u_model.normal_matrix * vec4<f32>(vertex.tangent.xyz, 0.0)).xyz);
    out.world_tangent = t_world;
    out.world_bitangent = normalize(cross(out.world_normal, t_world)) * vertex.tangent.w;
    out.tex_coords = vertex.tex_coords;
    
    return out;
}

@fragment
fn fs_simple(in: VertexOutput) -> @location(0) vec4<f32> {
    let diffuse_color = textureSample(t_diffuse, s_diffuse, in.tex_coords);
    
    // Simple directional light
    let light_dir = normalize(vec3<f32>(1.0, 1.0, -1.0));
    let diffuse_strength = max(dot(in.world_normal, light_dir), 0.0);
    let ambient = 0.2;
    
    let final_color = diffuse_color.rgb * (ambient + diffuse_strength * 0.8);
    
    return vec4<f32>(final_color, diffuse_color.a);
}