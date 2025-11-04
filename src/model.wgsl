// Model shader for textured 3D objects with normal mapping

struct ModelUniforms {
    model: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
}

struct LightUniforms {
    position: vec3<f32>,
    _pad0: f32,
    color: vec3<f32>,
    ambient: f32,
    view_pos: vec3<f32>,
    _pad1: f32,
}

@group(0) @binding(0)
var<uniform> u_model: ModelUniforms;

@group(1) @binding(0)
var<uniform> u_light: LightUniforms;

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
    @location(3) tangent: vec3<f32>,
    @location(4) bitangent: vec3<f32>,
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
    
    // Transform normals, tangents, and bitangents
    out.world_normal = normalize((u_model.normal_matrix * vec4<f32>(vertex.normal, 0.0)).xyz);
    out.world_tangent = normalize((u_model.normal_matrix * vec4<f32>(vertex.tangent, 0.0)).xyz);
    out.world_bitangent = normalize((u_model.normal_matrix * vec4<f32>(vertex.bitangent, 0.0)).xyz);
    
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
    let tbn = mat3x3<f32>(
        in.world_tangent,
        in.world_bitangent,
        in.world_normal
    );
    
    // Transform normal from tangent space to world space
    let normal = normalize(tbn * normal_tangent);
    
    // Calculate lighting
    let light_dir = normalize(u_light.position - in.world_pos);
    let view_dir = normalize(u_light.view_pos - in.world_pos);
    let halfway_dir = normalize(light_dir + view_dir);
    
    // Diffuse lighting
    let diffuse_strength = max(dot(normal, light_dir), 0.0);
    let diffuse = diffuse_strength * u_light.color;
    
    // Specular lighting (Blinn-Phong)
    let specular_strength = pow(max(dot(normal, halfway_dir), 0.0), 32.0);
    let specular = specular_strength * u_light.color * specular_sample;
    
    // Ambient lighting (independent of colored light toggles)
    let ambient = vec3<f32>(u_light.ambient);
    
    // Combine lighting
    let final_color = (ambient + diffuse + specular) * diffuse_color.rgb;
    
    // Gamma correction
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

    let light_dir = normalize(u_light.position - in.world_pos);
    let view_dir = normalize(u_light.view_pos - in.world_pos);
    let halfway_dir = normalize(light_dir + view_dir);

    let diffuse_strength = max(dot(normal, light_dir), 0.0);
    let diffuse = diffuse_strength * u_light.color;

    let specular_strength = pow(max(dot(normal, halfway_dir), 0.0), CORNEA_SHININESS);
    // Fresnel (Schlick)
    let ndotv = max(dot(normal, view_dir), 0.0);
    let F0 = vec3<f32>(0.04, 0.04, 0.04); // glass-like
    let fresnel = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - ndotv, 5.0);
    let specular = specular_strength * u_light.color * fresnel * CORNEA_SPECULAR_SCALE;

    let ambient = vec3<f32>(u_light.ambient);
    // Minimize diffuse tint for glass; emphasize specular
    let base = (ambient * 0.02 + diffuse * 0.05) * diffuse_color.rgb + specular;
    let gamma_corrected = pow(base, vec3<f32>(1.0 / 2.2));

return vec4<f32>(gamma_corrected, CORNEA_ALPHA);
}

// Additive specular-only pass for cornea highlights
@fragment
fn fs_cornea_spec(in: VertexOutput) -> @location(0) vec4<f32> {
    let normal_sample = textureSample(t_normal, s_normal, in.tex_coords).xyz;
    let normal_tangent = normal_sample * 2.0 - 1.0;
    let tbn = mat3x3<f32>(in.world_tangent, in.world_bitangent, in.world_normal);
    let normal = normalize(tbn * normal_tangent);

    let light_dir = normalize(u_light.position - in.world_pos);
    let view_dir = normalize(u_light.view_pos - in.world_pos);
    let halfway_dir = normalize(light_dir + view_dir);

    let specular_strength = pow(max(dot(normal, halfway_dir), 0.0), CORNEA_SHININESS);
    let ndotv = max(dot(normal, view_dir), 0.0);
    let F0 = vec3<f32>(0.04, 0.04, 0.04);
    let fresnel = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - ndotv, 5.0);
    let specular = specular_strength * u_light.color * fresnel * (CORNEA_SPECULAR_SCALE * 0.7);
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
    out.world_tangent = vec3<f32>(0.0);
    out.world_bitangent = vec3<f32>(0.0);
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