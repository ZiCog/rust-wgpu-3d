use anyhow::Result;
use glam::{Mat4, Vec2, Vec3};
use image::{DynamicImage, GenericImageView};
use std::path::{Path, PathBuf};
use wgpu::util::DeviceExt;

#[cfg(target_arch = "wasm32")]
mod embed {
    // Embed eyeball OBJ, MTL and textures for the web build
    pub const EYE_OBJ: &[u8] = include_bytes!("../assets/obj/eyeball/eyeball.obj");
    pub const EYE_MTL: &[u8] = include_bytes!("../assets/obj/eyeball/eyeball.mtl");
    pub const EYE_TEX_D: &[u8] = include_bytes!("../assets/obj/eyeball/textures/Eye_D.jpg");
    pub const EYE_TEX_N: &[u8] = include_bytes!("../assets/obj/eyeball/textures/Eye_N.jpg");
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ModelVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tex_coords: [f32; 2],
    // Tangent with handedness in w (bitangent = sign * cross(N, T))
    pub tangent: [f32; 4],
}

impl ModelVertex {
    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ModelVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                // Position
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // Normal
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // Texture coordinates
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 6]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
                // Tangent (xyz) + handedness (w)
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

pub struct Material {
    pub name: String,
    pub diffuse_texture: Option<Texture>,
    pub normal_texture: Option<Texture>,
    pub specular_texture: Option<Texture>,
    pub bind_group: wgpu::BindGroup,
}

pub struct Mesh {
    pub name: String,
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub num_indices: u32,
    pub material_index: Option<usize>,
    pub transparent: bool,
}

pub struct Model {
    pub meshes: Vec<Mesh>,
    pub materials: Vec<Material>,
}

pub struct Texture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

impl Model {
    pub async fn load<P: AsRef<Path>>(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        path: P,
    ) -> Result<Self> {
        let obj_path = path.as_ref();
        let obj_dir = obj_path.parent().unwrap_or_else(|| Path::new("."));

        // Load the OBJ + MTL (platform-specific: file I/O on native, embedded bytes on web)
        let (models, obj_materials) = load_obj_with_materials(obj_path).await?;

        // Load materials from MTL file based on the original material data
        let mut materials = Vec::new();

        // Create different materials for the different parts of the eyeball
        // IMPORTANT: order must match the MTL newmtl order so material_id lines up
        let material_configs = vec![
            ("EyeBlack", [0, 0, 0, 255]),            // black pupil (index 0)
            ("Eye_Iris", [50, 100, 200, 255]),       // iris (index 1)
            ("Eye_Tranz.001", [255, 255, 255, 255]), // cornea (index 2, transparent)
            ("Eye_white", [255, 255, 255, 255]),     // sclera (index 3)
        ];

        for (mat_name, default_color) in material_configs {
            let diffuse_path = obj_dir.join("textures").join("Eye_D.jpg");
            let normal_path = obj_dir.join("textures").join("Eye_N.jpg");

            // On web, textures are embedded; on native, read from filesystem with fallback defaults
            #[cfg(target_arch = "wasm32")]
            let diffuse = load_texture_srgb(device, queue, &diffuse_path).await?;
            #[cfg(not(target_arch = "wasm32"))]
            let diffuse = if diffuse_path.exists() {
                load_texture_srgb(device, queue, &diffuse_path).await?
            } else {
                create_default_texture_srgb(device, queue, default_color)
            };

            #[cfg(target_arch = "wasm32")]
            let normal = load_texture_linear(device, queue, &normal_path).await?;
            #[cfg(not(target_arch = "wasm32"))]
            let normal = if normal_path.exists() {
                load_texture_linear(device, queue, &normal_path).await?
            } else {
                create_default_texture_linear(device, queue, [128, 128, 255, 255])
            };

            let specular = create_default_texture_linear(device, queue, default_color);

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&diffuse.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&diffuse.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&normal.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&normal.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&specular.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&specular.sampler),
                    },
                ],
                label: Some(&format!("{}_bind_group", mat_name)),
            });

            materials.push(Material {
                name: mat_name.to_string(),
                diffuse_texture: Some(diffuse),
                normal_texture: Some(normal),
                specular_texture: Some(specular),
                bind_group,
            });
        }

        // If no materials, create a default one
        if materials.is_empty() {
            let diffuse = create_default_texture_srgb(device, queue, [255, 255, 255, 255]);
            let normal = create_default_texture_linear(device, queue, [128, 128, 255, 255]);
            let specular = create_default_texture_linear(device, queue, [255, 255, 255, 255]);

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&diffuse.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&diffuse.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&normal.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&normal.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&specular.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&specular.sampler),
                    },
                ],
                label: Some("default_material_bind_group"),
            });

            materials.push(Material {
                name: "default".to_string(),
                diffuse_texture: Some(diffuse),
                normal_texture: Some(normal),
                specular_texture: Some(specular),
                bind_group,
            });
        }

        // Compute a single global center (AABB) across all meshes AFTER coordinate conversion
        let mut global_min = Vec3::splat(f32::INFINITY);
        let mut global_max = Vec3::splat(f32::NEG_INFINITY);
        for model in &models {
            let mesh = &model.mesh;
            for i in 0..mesh.positions.len() / 3 {
                let x = mesh.positions[i * 3];
                let y = mesh.positions[i * 3 + 1];
                let z = mesh.positions[i * 3 + 2];
                let p = Vec3::new(-x, z, y);
                global_min = global_min.min(p);
                global_max = global_max.max(p);
            }
        }
        let global_center = 0.5 * (global_min + global_max);

        // Build a mapping from tobj material index -> our material index and transparency flag
        let mut raw_to_our_index: Vec<usize> = vec![0; obj_materials.len()];
        let mut raw_is_transparent: Vec<bool> = vec![false; obj_materials.len()];
        for (raw_idx, m) in obj_materials.iter().enumerate() {
            let name = m.name.as_str();
            let our_idx = match name {
                "EyeBlack" => 0,
                "Eye_Iris" => 1,
                "Eye_Tranz.001" => 2,
                "Eye_white" => 3,
                _ => 0,
            };
            raw_to_our_index[raw_idx] = our_idx;
            raw_is_transparent[raw_idx] = name == "Eye_Tranz.001";
        }

        // Process meshes
        let mut meshes = Vec::new();
        for model in models {
            let mesh = &model.mesh;

            // Build vertices with coordinate conversion from Blender (Z-up) to wgpu (Y-up)
            let mut vertices = Vec::new();
            let mut positions = Vec::new();
            let mut normals = Vec::new();
            let mut tex_coords = Vec::new();

            for i in 0..mesh.positions.len() / 3 {
                let x = mesh.positions[i * 3];
                let y = mesh.positions[i * 3 + 1];
                let z = mesh.positions[i * 3 + 2];

                // Convert coordinates and apply global recentering so all submeshes stay aligned
                let position = Vec3::new(-x, z, y) - global_center;
                positions.push(position);

                // Get normal (with same coordinate conversion)
                let normal = if !mesh.normals.is_empty() {
                    let nx = mesh.normals[i * 3];
                    let ny = mesh.normals[i * 3 + 1];
                    let nz = mesh.normals[i * 3 + 2];
                    Vec3::new(-nx, nz, ny).normalize()
                } else {
                    Vec3::Y
                };
                normals.push(normal);

                // Get texture coordinates
                let tex_coord = if !mesh.texcoords.is_empty() {
                    Vec2::new(mesh.texcoords[i * 2], 1.0 - mesh.texcoords[i * 2 + 1])
                } else {
                    Vec2::ZERO
                };
                tex_coords.push(tex_coord);
            }

            // Calculate tangents and bitangents for normal mapping
            let mut tangents = vec![Vec3::ZERO; positions.len()];
            let mut bitangents = vec![Vec3::ZERO; positions.len()];

            for i in (0..mesh.indices.len()).step_by(3) {
                let i0 = mesh.indices[i] as usize;
                let i1 = mesh.indices[i + 1] as usize;
                let i2 = mesh.indices[i + 2] as usize;

                let pos0 = positions[i0];
                let pos1 = positions[i1];
                let pos2 = positions[i2];

                let uv0 = tex_coords[i0];
                let uv1 = tex_coords[i1];
                let uv2 = tex_coords[i2];

                let delta_pos1 = pos1 - pos0;
                let delta_pos2 = pos2 - pos0;

                let delta_uv1 = uv1 - uv0;
                let delta_uv2 = uv2 - uv0;

                let f = 1.0 / (delta_uv1.x * delta_uv2.y - delta_uv2.x * delta_uv1.y + 0.0001);

                let tangent = (delta_pos1 * delta_uv2.y - delta_pos2 * delta_uv1.y) * f;
                let bitangent = (delta_pos2 * delta_uv1.x - delta_pos1 * delta_uv2.x) * f;

                tangents[i0] += tangent;
                tangents[i1] += tangent;
                tangents[i2] += tangent;

                bitangents[i0] += bitangent;
                bitangents[i1] += bitangent;
                bitangents[i2] += bitangent;
            }

            // Orthonormalize tangents and compute handedness sign
            let mut tangent4: Vec<glam::Vec4> = vec![glam::Vec4::ZERO; positions.len()];
            for i in 0..positions.len() {
                let n = normals[i].normalize();
                let t = tangents[i].normalize();
                let b_acc = bitangents[i].normalize();
                let t_ortho = (t - n * n.dot(t)).normalize();
                let b_calc = n.cross(t_ortho);
                let sign = if b_calc.dot(b_acc) < 0.0 { -1.0 } else { 1.0 };
                tangent4[i] = glam::Vec4::new(t_ortho.x, t_ortho.y, t_ortho.z, sign);
            }

            // Build final vertices
            for i in 0..positions.len() {
                vertices.push(ModelVertex {
                    position: positions[i].into(),
                    normal: normals[i].into(),
                    tex_coords: tex_coords[i].into(),
                    tangent: tangent4[i].into(),
                });
            }

            // Create buffers
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("Vertex Buffer {}", model.name)),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });

            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("Index Buffer {}", model.name)),
                contents: bytemuck::cast_slice(&mesh.indices),
                usage: wgpu::BufferUsages::INDEX,
            });

            // Map to our material index and transparency
            let (mat_idx_mapped, transparent) = match mesh.material_id {
                Some(raw_idx) if raw_idx < raw_to_our_index.len() => {
                    (Some(raw_to_our_index[raw_idx]), raw_is_transparent[raw_idx])
                }
                _ => (Some(0), false),
            };

            meshes.push(Mesh {
                name: model.name.clone(),
                vertex_buffer,
                index_buffer,
                num_indices: mesh.indices.len() as u32,
                material_index: mat_idx_mapped,
                transparent,
            });
        }

        // Ensure we have at least one material for the pipeline
        if materials.is_empty() {
            log::info!("No materials found, creating default material");
            let white_texture = create_default_texture_srgb(device, queue, [255, 255, 255, 255]);
            let normal_texture = create_default_texture_linear(device, queue, [128, 128, 255, 255]);
            let black_texture = create_default_texture_linear(device, queue, [0, 0, 0, 255]);

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&white_texture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&white_texture.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&normal_texture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&normal_texture.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&black_texture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&black_texture.sampler),
                    },
                ],
                label: Some("default_material_bind_group"),
            });

            materials.push(Material {
                name: "default".to_string(),
                diffuse_texture: Some(white_texture),
                normal_texture: Some(normal_texture),
                specular_texture: Some(black_texture),
                bind_group,
            });
        }

        Ok(Model { meshes, materials })
    }

    pub fn draw<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        for mesh in &self.meshes {
            let material_index = mesh.material_index.unwrap_or(0);
            let material = self
                .materials
                .get(material_index)
                .unwrap_or(&self.materials[0]);
            render_pass.set_bind_group(2, &material.bind_group, &[]);
            render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            render_pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
        }
    }

    pub fn draw_opaque<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        for mesh in &self.meshes {
            if mesh.transparent {
                continue;
            }
            let material_index = mesh.material_index.unwrap_or(0);
            let material = self
                .materials
                .get(material_index)
                .unwrap_or(&self.materials[0]);
            render_pass.set_bind_group(2, &material.bind_group, &[]);
            render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            render_pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
        }
    }

    pub fn draw_transparent<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        for mesh in &self.meshes {
            if !mesh.transparent {
                continue;
            }
            let material_index = mesh.material_index.unwrap_or(0);
            let material = self
                .materials
                .get(material_index)
                .unwrap_or(&self.materials[0]);
            render_pass.set_bind_group(2, &material.bind_group, &[]);
            render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            render_pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
        }
    }

    pub fn draw_transparent_spec<'a>(&'a self, render_pass: &mut wgpu::RenderPass<'a>) {
        // Same geometry subset as transparent; shader decides additive specular
        for mesh in &self.meshes {
            if !mesh.transparent {
                continue;
            }
            let material_index = mesh.material_index.unwrap_or(0);
            let material = self
                .materials
                .get(material_index)
                .unwrap_or(&self.materials[0]);
            render_pass.set_bind_group(2, &material.bind_group, &[]);
            render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            render_pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..mesh.num_indices, 0, 0..1);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_texture_srgb(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
) -> Result<Texture> {
    let img = image::open(path)?;
    Ok(create_texture_from_image(
        device,
        queue,
        &img,
        Some(path.to_str().unwrap()),
        true,
    ))
}

#[cfg(not(target_arch = "wasm32"))]
async fn load_texture_linear(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
) -> Result<Texture> {
    let img = image::open(path)?;
    Ok(create_texture_from_image(
        device,
        queue,
        &img,
        Some(path.to_str().unwrap()),
        false,
    ))
}

#[cfg(target_arch = "wasm32")]
async fn load_texture_srgb(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
) -> Result<Texture> {
    use image::ImageFormat;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let bytes: Option<&'static [u8]> = match name {
        "Eye_D.jpg" => Some(embed::EYE_TEX_D),
        _ => None,
    };
    if let Some(b) = bytes {
        let img = image::load_from_memory_with_format(b, ImageFormat::Jpeg)?;
        Ok(create_texture_from_image(
            device,
            queue,
            &img,
            Some(name),
            true,
        ))
    } else {
        Ok(create_default_texture_srgb(
            device,
            queue,
            [255, 255, 255, 255],
        ))
    }
}

#[cfg(target_arch = "wasm32")]
async fn load_texture_linear(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
) -> Result<Texture> {
    use image::ImageFormat;
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let bytes: Option<&'static [u8]> = match name {
        "Eye_N.jpg" => Some(embed::EYE_TEX_N),
        _ => None,
    };
    if let Some(b) = bytes {
        let img = image::load_from_memory_with_format(b, ImageFormat::Jpeg)?;
        Ok(create_texture_from_image(
            device,
            queue,
            &img,
            Some(name),
            false,
        ))
    } else {
        Ok(create_default_texture_linear(
            device,
            queue,
            [128, 128, 255, 255],
        ))
    }
}

fn resolve_texture_path(base: &Path, p: &str) -> PathBuf {
    // Normalize Windows-style backslashes in MTL paths
    let normalized = p.replace('\\', "/");
    base.join(normalized)
}

// Platform-specific OBJ+MTL loading
#[cfg(not(target_arch = "wasm32"))]
async fn load_obj_with_materials(
    obj_path: &Path,
) -> Result<(Vec<tobj::Model>, Vec<tobj::Material>)> {
    let (models, materials_res) = tobj::load_obj(
        obj_path,
        &tobj::LoadOptions {
            triangulate: true,
            single_index: true,
            ..Default::default()
        },
    )?;
    let materials = materials_res?;
    Ok((models, materials))
}

#[cfg(target_arch = "wasm32")]
async fn load_obj_with_materials(
    _obj_path: &Path,
) -> Result<(Vec<tobj::Model>, Vec<tobj::Material>)> {
    use std::io::{BufReader, Cursor};
    // Read embedded OBJ/MTL bytes
    let mut obj_reader = BufReader::new(Cursor::new(embed::EYE_OBJ));
    let load_opts = tobj::LoadOptions {
        triangulate: true,
        single_index: true,
        ..Default::default()
    };
    let (models, materials_res) = tobj::load_obj_buf_async(
        &mut obj_reader,
        &load_opts,
        |_mtl_path: String| async move {
            let mut mtl_reader = BufReader::new(Cursor::new(embed::EYE_MTL));
            tobj::load_mtl_buf(&mut mtl_reader)
        },
    )
    .await?;
    let materials = materials_res?;
    Ok((models, materials))
}

fn create_texture_from_image(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    img: &DynamicImage,
    label: Option<&str>,
    srgb: bool,
) -> Texture {
    let rgba = img.to_rgba8();
    let dimensions = img.dimensions();

    let size = wgpu::Extent3d {
        width: dimensions.0,
        height: dimensions.1,
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &rgba,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4 * dimensions.0),
            rows_per_image: Some(dimensions.1),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    Texture {
        texture,
        view,
        sampler,
    }
}

fn create_default_texture_srgb(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color: [u8; 4],
) -> Texture {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("default_texture_srgb"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &color,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    Texture {
        texture,
        view,
        sampler,
    }
}

fn create_default_texture_linear(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    color: [u8; 4],
) -> Texture {
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("default_texture_linear"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::ImageCopyTexture {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &color,
        wgpu::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        size,
    );

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    Texture {
        texture,
        view,
        sampler,
    }
}

// Transformation matrix for the model
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ModelUniforms {
    pub model: [[f32; 4]; 4],
    pub view_proj: [[f32; 4]; 4],
    pub normal_matrix: [[f32; 4]; 4],
    pub view_pos: [f32; 3],
    pub _pad2: f32,
}

impl ModelUniforms {
    pub fn new() -> Self {
        Self {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            normal_matrix: Mat4::IDENTITY.to_cols_array_2d(),
            view_pos: [0.0, 0.0, 0.0],
            _pad2: 0.0,
        }
    }

    pub fn update_matrices(&mut self, model: Mat4, view_proj: Mat4, view_pos: Vec3) {
        self.model = model.to_cols_array_2d();
        self.view_proj = view_proj.to_cols_array_2d();

        // Calculate normal matrix (inverse transpose of model matrix)
        let inverse = model.inverse();
        self.normal_matrix = inverse.transpose().to_cols_array_2d();
        self.view_pos = view_pos.to_array();
        self._pad2 = 0.0;
    }
}
