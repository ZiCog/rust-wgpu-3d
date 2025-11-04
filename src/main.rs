use instant::Instant;
use std::iter;

use wgpu::util::DeviceExt;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::EventLoop;
use winit::window::WindowBuilder;

mod obj_loader;
use obj_loader::{Model, ModelUniforms, ModelVertex};

// Text rendering (HUD)
use glyphon::{
    Attrs, Buffer, Cache, Color, FontSystem, Metrics, Resolution, Shaping, SwashCache, TextArea,
    TextAtlas, TextBounds, TextRenderer, Viewport,
};

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    color: [f32; 3],
}

impl Vertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct CubeVertex {
    position: [f32; 3],
    uv: [f32; 2],
}

impl CubeVertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<CubeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        }
    }
}

#[derive(Clone, Debug)]
struct InstanceCPU {
    pos: glam::Vec3,
    scale: f32,
    color: [f32; 3],
    rot_speed: glam::Vec3, // radians per second around x, y, z
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct InstanceRaw {
    model: [[f32; 4]; 4],
    color: [f32; 3],
    _pad: f32,
}

impl InstanceRaw {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        use std::mem::size_of;
        wgpu::VertexBufferLayout {
            array_stride: size_of::<InstanceRaw>() as wgpu::BufferAddress, // 80 bytes
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                // model matrix rows
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                // color (vec3)
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // time (reuse padding float)
                wgpu::VertexAttribute {
                    offset: 76,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct PlaneVertex {
    position: [f32; 3],
}

impl PlaneVertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PlaneVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        }
    }
}

// Axis vertex with per-vertex normals for Phong shading
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct AxisVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

impl AxisVertex {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<AxisVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

const VERTICES: &[Vertex] = &[
    Vertex {
        position: [0.0, 0.5, 0.0],
        color: [1.0, 0.0, 0.0],
    }, // Top - Red
    Vertex {
        position: [-0.5, -0.5, 0.0],
        color: [0.0, 1.0, 0.0],
    }, // Bottom-left - Green
    Vertex {
        position: [0.5, -0.5, 0.0],
        color: [0.0, 0.0, 1.0],
    }, // Bottom-right - Blue
];

const CUBE_VERTICES: &[CubeVertex] = &[
    // Front (+Z)
    CubeVertex {
        position: [-0.5, -0.5, 0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [0.5, -0.5, 0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [0.5, 0.5, 0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [-0.5, 0.5, 0.5],
        uv: [0.0, 1.0],
    },
    // Back (-Z)
    CubeVertex {
        position: [0.5, -0.5, -0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [-0.5, -0.5, -0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [-0.5, 0.5, -0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [0.5, 0.5, -0.5],
        uv: [0.0, 1.0],
    },
    // Left (-X)
    CubeVertex {
        position: [-0.5, -0.5, -0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [-0.5, -0.5, 0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [-0.5, 0.5, 0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [-0.5, 0.5, -0.5],
        uv: [0.0, 1.0],
    },
    // Right (+X)
    CubeVertex {
        position: [0.5, -0.5, 0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [0.5, -0.5, -0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [0.5, 0.5, -0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [0.5, 0.5, 0.5],
        uv: [0.0, 1.0],
    },
    // Top (+Y)
    CubeVertex {
        position: [-0.5, 0.5, 0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [0.5, 0.5, 0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [0.5, 0.5, -0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [-0.5, 0.5, -0.5],
        uv: [0.0, 1.0],
    },
    // Bottom (-Y)
    CubeVertex {
        position: [-0.5, -0.5, -0.5],
        uv: [0.0, 0.0],
    },
    CubeVertex {
        position: [0.5, -0.5, -0.5],
        uv: [1.0, 0.0],
    },
    CubeVertex {
        position: [0.5, -0.5, 0.5],
        uv: [1.0, 1.0],
    },
    CubeVertex {
        position: [-0.5, -0.5, 0.5],
        uv: [0.0, 1.0],
    },
];

const CUBE_INDICES: &[u16] = &[
    0, 1, 2, 0, 2, 3, // front
    4, 5, 6, 4, 6, 7, // back
    8, 9, 10, 8, 10, 11, // left
    12, 13, 14, 12, 14, 15, // right
    16, 17, 18, 16, 18, 19, // top
    20, 21, 22, 20, 22, 23, // bottom
];

const PLANE_VERTICES: &[PlaneVertex] = &[
    PlaneVertex {
        position: [-100.0, -0.5, -100.0],
    },
    PlaneVertex {
        position: [100.0, -0.5, -100.0],
    },
    PlaneVertex {
        position: [100.0, -0.5, 100.0],
    },
    PlaneVertex {
        position: [-100.0, -0.5, 100.0],
    },
];

const PLANE_INDICES: &[u16] = &[0, 1, 2, 0, 2, 3];

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    transform: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyParams {
    yaw: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct LightUniform {
    dir0: [f32; 3],
    _pad0: f32,
    color0: [f32; 3],
    _padc0: f32,
    dir1: [f32; 3],
    _pad1: f32,
    color1: [f32; 3],
    _padc1: f32,
    dir2: [f32; 3],
    _pad2: f32,
    color2: [f32; 3],
    _padc2: f32,
    dir3: [f32; 3],
    _pad3: f32,
    color3: [f32; 3],
    ambient: f32,
}

// Light uniforms for model.wgsl (single point/directional-like light)
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct ModelLightUniform {
    position: [f32; 3],
    _pad0: f32,
    color: [f32; 3],
    ambient: f32,
    view_pos: [f32; 3],
    _pad1: f32,
}

// Convert OpenGL's clip space (z: -1..1) to WebGPU's (z: 0..1)
const OPENGL_TO_WGPU_MATRIX: glam::Mat4 = glam::Mat4::from_cols_array_2d(&[
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5, 1.0],
]);

struct State<'a> {
    size: PhysicalSize<u32>,
    surface: wgpu::Surface<'a>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    clear_color: wgpu::Color,
    // Triangle
    render_pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    // Cube (instanced)
    cube_pipeline: wgpu::RenderPipeline,
    cube_vertex_buffer: wgpu::Buffer,
    cube_index_buffer: wgpu::Buffer,
    uniform_buffer_cube: wgpu::Buffer,
    uniform_bind_group_cube: wgpu::BindGroup,
    cube_instance_buffer: wgpu::Buffer,
    cube_instance_count: u32,
    cube_instances: Vec<InstanceCPU>,
    // Axes (cylinder + cone meshes, instanced for X/Y/Z)
    axis_pipeline: wgpu::RenderPipeline,
    axis_cyl_vertex_buffer: wgpu::Buffer,
    axis_cyl_index_buffer: wgpu::Buffer,
    axis_cone_vertex_buffer: wgpu::Buffer,
    axis_cone_index_buffer: wgpu::Buffer,
    axis_disk_vertex_buffer: wgpu::Buffer,
    axis_disk_index_buffer: wgpu::Buffer,
    axis_cyl_instance_buffer: wgpu::Buffer,
    axis_cone_instance_buffer: wgpu::Buffer,
    axis_disk_instance_buffer: wgpu::Buffer,
    axis_cyl_index_count: u32,
    axis_cone_index_count: u32,
    axis_disk_index_count: u32,
    axis_cyl_instance_count: u32,
    axis_cone_instance_count: u32,
    axis_disk_instance_count: u32,
    axis_uniform_buffer: wgpu::Buffer,
    axis_bind_group: wgpu::BindGroup,
    // Lighting
    light_bind_group: wgpu::BindGroup,
    light_uniform_buffer: wgpu::Buffer,
    light_red_on: bool,
    light_green_on: bool,
    light_blue_on: bool,
    light_yellow_on: bool,
    light_ambient_on: bool,
    ambient_value: f32,
    // Global scale for non-axis objects
    world_scale: f32,
    // Plane
    plane_pipeline: wgpu::RenderPipeline,
    plane_vertex_buffer: wgpu::Buffer,
    plane_index_buffer: wgpu::Buffer,
    uniform_buffer_plane: wgpu::Buffer,
    uniform_bind_group_plane: wgpu::BindGroup,
    show_ground: bool,
    // Sky
    sky_pipeline: wgpu::RenderPipeline,
    sky_uniform_buffer: wgpu::Buffer,
    sky_bind_group: wgpu::BindGroup,
    // Depth
    depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
    depth_format: wgpu::TextureFormat,

    // Model (eyeball)
    model: Option<Model>,
    model_pipeline: Option<wgpu::RenderPipeline>,
    model_transparent_pipeline: Option<wgpu::RenderPipeline>,
    model_cornea_spec_pipeline: Option<wgpu::RenderPipeline>,
    model_uniform_buffer: wgpu::Buffer,
    model_uniform_bind_group: wgpu::BindGroup,
    model_uniform_buffer_b: wgpu::Buffer,
    model_uniform_bind_group_b: wgpu::BindGroup,
    model_uniforms: ModelUniforms,
    model_light_uniform_buffer: wgpu::Buffer,
    model_light_bind_group: wgpu::BindGroup,
    show_model: bool,

    // Camera controls
    camera_yaw: f32,
    camera_pos: glam::Vec3,
    last_cursor_x: f64,
    last_cursor_y: f64,
    rotating: bool,
    // Orbit camera
    camera_orbit_mode: bool,
    orbit_yaw: f32,
    orbit_pitch: f32,
    orbit_radius: f32,

    start_time: Instant,
    rotation_enabled: bool,
    rotation_time: f32,
    last_frame_instant: Instant,

    // HUD / text rendering
    hud_show: bool,
    hud_enabled: bool,
    fps: f32,
    frame_count: u32,
    last_fps_instant: Instant,
    font_system: FontSystem,
    swash_cache: SwashCache,
    text_atlas: TextAtlas,
    text_renderer: TextRenderer,
    text_buffer: Buffer,
    viewport: Viewport,
}

impl<'a> State<'a> {
    async fn new(window: &'a winit::window::Window) -> Self {
        let size = window.inner_size();
        #[cfg(target_arch = "wasm32")]
        {
            if size.width == 0 || size.height == 0 {
                use winit::platform::web::WindowExtWebSys;
                let web_win = web_sys::window().expect("no window");
                let dpr = web_win.device_pixel_ratio();
                let w_css = web_win
                    .inner_width()
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(800.0);
                let h_css = web_win
                    .inner_height()
                    .ok()
                    .and_then(|v| v.as_f64())
                    .unwrap_or(600.0);
                let w_px = (w_css * dpr).round().max(1.0) as u32;
                let h_px = (h_css * dpr).round().max(1.0) as u32;
                if let Some(canvas) = window.canvas() {
                    canvas.set_width(w_px);
                    canvas.set_height(h_px);
                }
                let _ = w_px;
                let _ = h_px; // backing size set on canvas; winit will report new size via events
            }
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: if cfg!(target_arch = "wasm32") {
                wgpu::Backends::GL
            } else {
                wgpu::Backends::PRIMARY
            },
            flags: wgpu::InstanceFlags::default(),
            dx12_shader_compiler: wgpu::Dx12Compiler::default(),
            gles_minor_version: wgpu::Gles3MinorVersion::default(),
        });
        let surface = instance
            .create_surface(window)
            .expect("Failed to create surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("No suitable GPU adapters found on the system!");

        // Work around WebGPU limit name mismatches across browser versions by
        // requesting conservative limits on the web.
        let required_limits = if cfg!(target_arch = "wasm32") {
            wgpu::Limits::downlevel_webgl2_defaults()
        } else {
            wgpu::Limits::default()
        };

        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("Device"),
                    required_features: wgpu::Features::empty(),
                    required_limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .expect("Failed to create device");

        let caps = surface.get_capabilities(&adapter);

        // On web, winit might still report 0 before first layout; fall back to 1x1.
        let init_w = if size.width == 0 { 1 } else { size.width };
        let init_h = if size.height == 0 { 1 } else { size.height };
        let mut config = surface
            .get_default_config(&adapter, init_w, init_h)
            .expect("Surface unsupported by adapter");

        if !config.format.is_srgb()
            && let Some(fmt) = caps.formats.iter().copied().find(|f| f.is_srgb())
        {
            config.format = fmt;
        }

        surface.configure(&device, &config);

        let depth_format = wgpu::TextureFormat::Depth32Float;
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: depth_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Main Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Sky Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("sky.wgsl").into()),
        });

        // Triangle vertex buffer
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triangle Vertex Buffer"),
            contents: bytemuck::cast_slice(VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Cube buffers
        let cube_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Vertex Buffer"),
            contents: bytemuck::cast_slice(CUBE_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let cube_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Index Buffer"),
            contents: bytemuck::cast_slice(CUBE_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Plane buffers
        let plane_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Plane Vertex Buffer"),
            contents: bytemuck::cast_slice(PLANE_VERTICES),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let plane_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Plane Index Buffer"),
            contents: bytemuck::cast_slice(PLANE_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });

        // Uniform buffers and bind groups
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Buffer (Triangle)"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer_cube = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Buffer (Cube)"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Create cube instances (positions, colors, scales, and rotation speeds)
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);

        // Place cubes without collisions using bounding spheres; ensure d(xz) >= r_i + r_j
        let target_cubes = 500usize;
        let mut placed: Vec<(glam::Vec2, f32)> = Vec::with_capacity(target_cubes);
        let mut cube_instances: Vec<InstanceCPU> = Vec::with_capacity(target_cubes);
        while cube_instances.len() < target_cubes {
            let scale = rng.gen_range(0.25..4.0);
            let r = 0.5 * scale * (3.0f32).sqrt(); // bounding sphere radius
            let mut found = None;
            for _ in 0..2000 {
                // Sample uniformly within a circular annulus around the origin.
                // Keep a clear 10-unit radius and cap at 50 units outward.
                let r_inner = 10.0f32 + r; // inset by own radius to avoid intruding into the hole
                let r_outer = 50.0f32 - r; // inset by own radius to keep within outer circle
                if r_outer <= r_inner {
                    break;
                }
                let rsq = rng.gen_range(r_inner * r_inner..r_outer * r_outer);
                let rad = rsq.sqrt();
                let ang = rng.gen_range(0.0f32..std::f32::consts::TAU);
                let p = glam::Vec2::new(rad * ang.cos(), rad * ang.sin());
                let margin = 0.1f32;
                let ok = placed.iter().all(|(q, rq)| {
                    let d2 = (p - *q).length_squared();
                    d2 >= (r + *rq + margin) * (r + *rq + margin)
                });
                if ok {
                    found = Some((p, r));
                    break;
                }
            }
            if let Some((p, r)) = found {
                placed.push((p, r));
                cube_instances.push(InstanceCPU {
                    pos: glam::Vec3::new(p.x, 0.0, p.y),
                    scale,
                    color: {
                        let primary = rng.gen_range(0..3);
                        let mut c = [0.0f32; 3];
                        for (i, ci) in c.iter_mut().enumerate() {
                            *ci = if i == primary {
                                rng.gen_range(0.9..1.0)
                            } else {
                                rng.gen_range(0.1..0.35)
                            };
                        }
                        c
                    },
                    rot_speed: glam::Vec3::new(
                        rng.gen_range(0.2..2.0),
                        rng.gen_range(0.2..2.0),
                        rng.gen_range(0.2..2.0),
                    ),
                });
            }
            // If not found in 2000 tries, loop continues with a new random scale and position
        }
        // Initialize GPU instance buffer with time=0 transforms
        let initial_raw: Vec<InstanceRaw> = cube_instances
            .iter()
            .map(|c| {
                let y0 = -0.5 + 0.5 * c.scale; // identity rotation -> L1(row_y)=1
                let model = glam::Mat4::from_translation(glam::Vec3::new(c.pos.x, y0, c.pos.z))
                    * glam::Mat4::from_scale(glam::Vec3::splat(c.scale));
                InstanceRaw {
                    model: model.to_cols_array_2d(),
                    color: c.color,
                    _pad: 0.0,
                }
            })
            .collect();
        let cube_instance_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Cube Instance Buffer"),
            contents: bytemuck::cast_slice(&initial_raw),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        });
        let cube_instance_count = initial_raw.len() as u32;

        // Axis meshes: 8-sided cylinder and cone oriented along +X
        let sides = 32u32;
        let two_pi = std::f32::consts::TAU;
        // Cylinder: rings at x=0 and x=1
        let mut cyl_vertices: Vec<AxisVertex> = Vec::with_capacity((sides * 2) as usize);
        for i in 0..sides {
            let a = two_pi * (i as f32) / (sides as f32);
            let y = a.cos();
            let z = a.sin();
            let n = [0.0, y, z];
            cyl_vertices.push(AxisVertex {
                position: [0.0, y, z],
                normal: n,
            });
            cyl_vertices.push(AxisVertex {
                position: [1.0, y, z],
                normal: n,
            });
        }
        let mut cyl_indices: Vec<u16> = Vec::with_capacity((sides * 6) as usize);
        for i in 0..sides {
            let i0 = (i * 2) as u16;
            let i1 = ((i * 2 + 2) % (sides * 2)) as u16;
            let j0 = (i * 2 + 1) as u16;
            let j1 = ((i * 2 + 3) % (sides * 2)) as u16;
            cyl_indices.extend_from_slice(&[i0, j0, j1, i0, j1, i1]);
        }
        let axis_cyl_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Axis Cylinder Vertex Buffer"),
            contents: bytemuck::cast_slice(&cyl_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let axis_cyl_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Axis Cylinder Index Buffer"),
            contents: bytemuck::cast_slice(&cyl_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let axis_cyl_index_count = cyl_indices.len() as u32;

        // Cone: base ring at x=0, apex at x=1
        let mut cone_vertices: Vec<AxisVertex> = Vec::with_capacity((sides + 1) as usize);
        for i in 0..sides {
            let a = two_pi * (i as f32) / (sides as f32);
            let y = a.cos();
            let z = a.sin();
            // Cone side normal approximation for base radius 0.2 and length 0.7
            let k = 0.2f32 / 0.7f32; // axis component weight
            let len = (k * k + y * y + z * z).sqrt();
            let nx = k / len;
            let ny = y / len;
            let nz = z / len;
            cone_vertices.push(AxisVertex {
                position: [0.0, y, z],
                normal: [nx, ny, nz],
            });
        }
        let apex_index = cone_vertices.len() as u16;
        cone_vertices.push(AxisVertex {
            position: [1.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        });
        let mut cone_indices: Vec<u16> = Vec::with_capacity((sides * 3) as usize);
        for i in 0..sides {
            let i0 = i as u16;
            let i1 = ((i + 1) % sides) as u16;
            cone_indices.extend_from_slice(&[i0, i1, apex_index]);
        }
        let axis_cone_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Axis Cone Vertex Buffer"),
                contents: bytemuck::cast_slice(&cone_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_cone_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Axis Cone Index Buffer"),
            contents: bytemuck::cast_slice(&cone_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let axis_cone_index_count = cone_indices.len() as u32;

        // Disk (cap) at x=0 plane to close cone bases
        let mut disk_vertices: Vec<AxisVertex> = Vec::with_capacity((sides + 1) as usize);
        disk_vertices.push(AxisVertex {
            position: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        }); // center
        for i in 0..sides {
            let a = two_pi * (i as f32) / (sides as f32);
            let y = a.cos();
            let z = a.sin();
            disk_vertices.push(AxisVertex {
                position: [0.0, y, z],
                normal: [1.0, 0.0, 0.0],
            });
        }
        let mut disk_indices: Vec<u16> = Vec::with_capacity((sides * 3) as usize);
        let center_idx: u16 = 0;
        for i in 0..sides {
            let i0 = 1 + i as u16;
            let i1 = 1 + ((i + 1) % sides) as u16;
            // Use CCW winding facing +X direction
            disk_indices.extend_from_slice(&[center_idx, i1, i0]);
        }
        let axis_disk_vertex_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Axis Disk Vertex Buffer"),
                contents: bytemuck::cast_slice(&disk_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_disk_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Axis Disk Index Buffer"),
            contents: bytemuck::cast_slice(&disk_indices),
            usage: wgpu::BufferUsages::INDEX,
        });
        let axis_disk_index_count = disk_indices.len() as u32;

        // Axis instance transforms
        let shaft_len = 3.0f32;
        let head_len = 0.7f32;
        let shaft_r = 0.06f32;
        let head_r = 0.2f32;
        let world_scale = 1.0f32 / (shaft_len + head_len);
        let s_m = glam::Mat4::from_scale(glam::Vec3::splat(world_scale));
        let rot_y = glam::Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let rot_z = glam::Mat4::from_rotation_y(-std::f32::consts::FRAC_PI_2);

        let axis_cyl_instances = vec![
            // X (red)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::ZERO)
                        * glam::Mat4::IDENTITY
                        * glam::Mat4::from_scale(glam::Vec3::new(shaft_len, shaft_r, shaft_r))))
                .to_cols_array_2d(),
                color: [1.0, 0.0, 0.0],
                _pad: 0.0,
            },
            // Y (green)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::ZERO)
                        * rot_y
                        * glam::Mat4::from_scale(glam::Vec3::new(shaft_len, shaft_r, shaft_r))))
                .to_cols_array_2d(),
                color: [0.0, 1.0, 0.0],
                _pad: 0.0,
            },
            // Z (blue)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::ZERO)
                        * rot_z
                        * glam::Mat4::from_scale(glam::Vec3::new(shaft_len, shaft_r, shaft_r))))
                .to_cols_array_2d(),
                color: [0.0, 0.0, 1.0],
                _pad: 0.0,
            },
        ];
        let axis_cyl_instance_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Axis Cylinder Instance Buffer"),
                contents: bytemuck::cast_slice(&axis_cyl_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_cyl_instance_count = axis_cyl_instances.len() as u32;

        let axis_cone_instances = vec![
            // X (red)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::new(shaft_len, 0.0, 0.0))
                        * glam::Mat4::IDENTITY
                        * glam::Mat4::from_scale(glam::Vec3::new(head_len, head_r, head_r))))
                .to_cols_array_2d(),
                color: [1.0, 0.0, 0.0],
                _pad: 0.0,
            },
            // Y (green)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::new(0.0, shaft_len, 0.0))
                        * rot_y
                        * glam::Mat4::from_scale(glam::Vec3::new(head_len, head_r, head_r))))
                .to_cols_array_2d(),
                color: [0.0, 1.0, 0.0],
                _pad: 0.0,
            },
            // Z (blue)
            InstanceRaw {
                model: (s_m
                    * (glam::Mat4::from_translation(glam::Vec3::new(0.0, 0.0, shaft_len))
                        * rot_z
                        * glam::Mat4::from_scale(glam::Vec3::new(head_len, head_r, head_r))))
                .to_cols_array_2d(),
                color: [0.0, 0.0, 1.0],
                _pad: 0.0,
            },
        ];
        let axis_cone_instance_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Axis Cone Instance Buffer"),
                contents: bytemuck::cast_slice(&axis_cone_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_cone_instance_count = axis_cone_instances.len() as u32;

        // Disk instances match cone transforms (cap at base)
        let axis_disk_instance_buffer =
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Axis Disk Instance Buffer"),
                contents: bytemuck::cast_slice(&axis_cone_instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let axis_disk_instance_count = axis_cone_instances.len() as u32;

        let uniform_buffer_plane = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Uniform Buffer (Plane)"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
                label: Some("uniform_bind_group_layout"),
            });

        // Lighting bind group layout (fragment)
        let light_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
                label: Some("light_bind_group_layout"),
            });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
            label: Some("uniform_bind_group_triangle"),
        });

        let uniform_bind_group_cube = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer_cube.as_entire_binding(),
            }],
            label: Some("uniform_bind_group_cube"),
        });
        let uniform_bind_group_plane = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer_plane.as_entire_binding(),
            }],
            label: Some("uniform_bind_group_plane"),
        });

        // Create light uniform + bind group (four colored lights)
        let sun0 = glam::Vec3::new(0.5, 0.70710677, 0.5).normalize(); // red
        let sun1 = glam::Vec3::new(0.5, 0.70710677, 0.5).normalize(); // blue
        let sun2 = glam::Vec3::new(0.5, 0.70710677, -0.5).normalize(); // green
        let sun3 = glam::Vec3::new(-0.5, 0.70710677, -0.5).normalize(); // yellow
        let light_data = LightUniform {
            dir0: sun0.to_array(),
            _pad0: 0.0,
            color0: [1.0, 0.0, 0.0], // red
            _padc0: 0.0,
            dir1: sun1.to_array(),
            _pad1: 0.0,
            color1: [0.0, 0.0, 1.0], // blue
            _padc1: 0.0,
            dir2: sun2.to_array(),
            _pad2: 0.0,
            color2: [0.0, 1.0, 0.0], // green
            _padc2: 0.0,
            dir3: sun3.to_array(),
            _pad3: 0.0,
            color3: [1.0, 1.0, 0.0], // yellow
            ambient: 0.02,
        };
        let light_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Light Uniform Buffer"),
            size: std::mem::size_of::<LightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &light_uniform_buffer,
            0,
            bytemuck::cast_slice(&[light_data]),
        );
        let light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &light_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: light_uniform_buffer.as_entire_binding(),
            }],
            label: Some("light_bind_group"),
        });

        // Axis uniform (unscaled VP)
        let axis_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Axis Uniform Buffer"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let axis_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: axis_uniform_buffer.as_entire_binding(),
            }],
            label: Some("axis_bind_group"),
        });

        // Pipeline layout (MVP at group 0, Light at group 1)
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Pipeline Layout"),
            bind_group_layouts: &[&uniform_bind_group_layout, &light_bind_group_layout],
            push_constant_ranges: &[],
        });

        // Sky uniform + layout
        let sky_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
                label: Some("sky_bind_group_layout"),
            });
        let sky_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Sky Uniform Buffer"),
            // Allocate with padding to satisfy WGSL/std140-like layout expectations
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sky_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &sky_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_uniform_buffer.as_entire_binding(),
            }],
            label: Some("sky_bind_group"),
        });

        // Triangle pipeline
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Triangle Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_triangle",
                buffers: &[Vertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_triangle",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Cube pipeline
        let cube_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Cube Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_cube",
                // Vertex buffer 0: mesh vertices, 1: per-instance data
                buffers: &[CubeVertex::desc(), InstanceRaw::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_cube",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Axes pipeline (per-vertex normals -> Phong lighting)
        let axis_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Axis Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_axis",
                buffers: &[AxisVertex::desc(), InstanceRaw::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_axis",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Plane pipeline
        let plane_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Plane Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs_plane",
                buffers: &[PlaneVertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs_plane",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Sky pipeline (full-screen triangle)
        let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Sky Pipeline Layout"),
            bind_group_layouts: &[&sky_bind_group_layout],
            push_constant_ranges: &[],
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Sky Pipeline"),
            layout: Some(&sky_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: "vs_sky",
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: "fs_sky",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Model: create bind group layouts
        let model_uniform_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let model_light_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("model_light_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let material_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("material_bgl"),
            entries: &[
                // diffuse
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // normal
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // specular
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Model shader + pipeline
        let model_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Model Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("model.wgsl").into()),
        });
        let model_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Model Pipeline Layout"),
            bind_group_layouts: &[
                &model_uniform_bind_group_layout,
                &model_light_bind_group_layout,
                &material_bind_group_layout,
            ],
            push_constant_ranges: &[],
        });
        let model_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Model Pipeline"),
            layout: Some(&model_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &model_shader,
                entry_point: "vs_main",
                buffers: &[ModelVertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &model_shader,
                entry_point: "fs_main",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Transparent model pipeline (for cornea)
        let model_transparent_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Model Transparent Pipeline"),
            layout: Some(&model_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &model_shader,
                entry_point: "vs_main",
                buffers: &[ModelVertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &model_shader,
                entry_point: "fs_transparent",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false, // don't write depth for transparent
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });

        // Cornea additive specular pipeline
        let model_cornea_spec_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Model Cornea Spec Pipeline"),
            layout: Some(&model_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &model_shader,
                entry_point: "vs_main",
                buffers: &[ModelVertex::desc()],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &model_shader,
                entry_point: "fs_cornea_spec",
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth_format,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });

        // Model uniforms
        let mut model_uniforms = ModelUniforms::new();
        let model_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Model Uniform Buffer"),
            size: std::mem::size_of::<ModelUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let model_uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &model_uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: model_uniform_buffer.as_entire_binding() }],
            label: Some("model_uniform_bind_group"),
        });
        // Second uniform buffer/bind group for a second instance
        let model_uniform_buffer_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Model Uniform Buffer B"),
            size: std::mem::size_of::<ModelUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let model_uniform_bind_group_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &model_uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: model_uniform_buffer_b.as_entire_binding() }],
            label: Some("model_uniform_bind_group_b"),
        });

        // Model light uniform (single light + camera position)
        let cam_init = glam::Vec3::new(0.0, 0.6, -2.5);
        let mlight = ModelLightUniform {
            position: [3.0, 4.0, -2.0],
            _pad0: 0.0,
            color: [1.0, 1.0, 1.0],
            ambient: 0.1,
            view_pos: cam_init.to_array(),
            _pad1: 0.0,
        };
        let model_light_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Model Light Uniform Buffer"),
            size: std::mem::size_of::<ModelLightUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&model_light_uniform_buffer, 0, bytemuck::cast_slice(&[mlight]));
        let model_light_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &model_light_bind_group_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: model_light_uniform_buffer.as_entire_binding() }],
            label: Some("model_light_bind_group"),
        });

        // Load model (OBJ)
        let model = match Model::load(
            &device,
            &queue,
            &material_bind_group_layout,
            std::path::Path::new("assets/obj/eyeball/eyeball.obj"),
        )
        .await
        {
            Ok(m) => Some(m),
            Err(e) => {
                log::warn!("Failed to load model: {:?}", e);
                None
            }
        };

        // HUD text: setup glyphon
        #[cfg(target_arch = "wasm32")]
        let mut font_system = {
            use glyphon::fontdb;
            use std::sync::Arc;
            // Embed a bundled font for WebAssembly builds to avoid missing system fonts
            const WEB_FONT: &[u8] = include_bytes!("../assets/fonts/Inter-Bold.ttf");
            FontSystem::new_with_fonts([fontdb::Source::Binary(Arc::new(WEB_FONT.to_vec()))])
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut font_system = FontSystem::new();
        let swash_cache = SwashCache::new();
        let cache = Cache::new(&device);
        let mut text_atlas = TextAtlas::new(&device, &queue, &cache, config.format);
        let text_renderer = TextRenderer::new(
            &mut text_atlas,
            &device,
            wgpu::MultisampleState::default(),
            None,
        );
        let text_buffer = Buffer::new(&mut font_system, Metrics::new(16.0, 18.0));
        // Setup viewport for text rendering and initialize to the current size
        let mut viewport = Viewport::new(&device, &cache);
        viewport.update(
            &queue,
            Resolution {
                width: config.width,
                height: config.height,
            },
        );

        Self {
            size,
            surface,
            device,
            queue,
            config,
            clear_color: wgpu::Color {
                r: 0.1,
                g: 0.2,
                b: 0.3,
                a: 1.0,
            },
            render_pipeline,
            vertex_buffer,
            uniform_buffer,
            uniform_bind_group,
            // Cube
            cube_pipeline,
            cube_vertex_buffer,
            cube_index_buffer,
            uniform_buffer_cube,
            uniform_bind_group_cube,
            cube_instance_buffer,
            cube_instance_count,
            cube_instances,
            // Axes
            axis_pipeline,
            axis_cyl_vertex_buffer,
            axis_cyl_index_buffer,
            axis_cone_vertex_buffer,
            axis_cone_index_buffer,
            axis_disk_vertex_buffer,
            axis_disk_index_buffer,
            axis_cyl_instance_buffer,
            axis_cone_instance_buffer,
            axis_disk_instance_buffer,
            axis_cyl_index_count,
            axis_cone_index_count,
            axis_disk_index_count,
            axis_cyl_instance_count,
            axis_cone_instance_count,
            axis_disk_instance_count,
            axis_uniform_buffer,
            axis_bind_group,
            light_bind_group,
            light_uniform_buffer,
            light_red_on: true,
            light_green_on: true,
            light_blue_on: true,
            light_yellow_on: true,
            light_ambient_on: true,
            ambient_value: 0.20,
            world_scale,
            // Plane
            plane_pipeline,
            plane_vertex_buffer,
            plane_index_buffer,
            uniform_buffer_plane,
            uniform_bind_group_plane,
            show_ground: false,
            // Sky
            sky_pipeline,
            sky_uniform_buffer,
            sky_bind_group,
            // Depth
            depth_texture,
            depth_view,
            depth_format,

            // Model
            model,
            model_pipeline: Some(model_pipeline),
            model_transparent_pipeline: Some(model_transparent_pipeline),
            model_cornea_spec_pipeline: Some(model_cornea_spec_pipeline),
            model_uniform_buffer,
            model_uniform_bind_group,
            model_uniform_buffer_b,
            model_uniform_bind_group_b,
            model_uniforms,
            model_light_uniform_buffer,
            model_light_bind_group,
            show_model: true,

            // Camera
            camera_yaw: 0.0,
            camera_pos: glam::Vec3::new(0.0, 0.6, -2.5),
            last_cursor_x: 0.0,
            last_cursor_y: 0.0,
            rotating: false,

            // Orbit camera (disabled by default)
            camera_orbit_mode: false,
            orbit_yaw: 0.0,
            orbit_pitch: 0.1,
            orbit_radius: 5.0,

            start_time: Instant::now(),
            rotation_enabled: true,
            rotation_time: 0.0,
            last_frame_instant: Instant::now(),

            // HUD
            hud_show: true,
            hud_enabled: true,
            fps: 0.0,
            frame_count: 0,
            last_fps_instant: Instant::now(),
            font_system,
            swash_cache,
            text_atlas,
            text_renderer,
            text_buffer,
            viewport,
        }
    }

    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);

            // HUD buffer size
            self.viewport.update(
                &self.queue,
                Resolution {
                    width: self.config.width,
                    height: self.config.height,
                },
            );

            // Recreate depth resources
            self.depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Depth Texture"),
                size: wgpu::Extent3d {
                    width: self.config.width,
                    height: self.config.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.depth_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth_view = self
                .depth_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
        }
    }

    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        // Compute per-object transforms and upload
        let elapsed = self.start_time.elapsed().as_secs_f32();
        // Accumulate cube rotation time only when enabled
        let now_frame = Instant::now();
        let frame_dt = (now_frame - self.last_frame_instant).as_secs_f32();
        self.last_frame_instant = now_frame;
        if self.rotation_enabled {
            self.rotation_time += frame_dt;
        }
        let angle = elapsed * std::f32::consts::TAU; // 1 rps
        let aspect = self.config.width as f32 / self.config.height as f32;
        let proj =
            glam::Mat4::perspective_rh(std::f32::consts::FRAC_PI_4, aspect.max(0.001), 0.1, 1000.0);
        // Camera (free vs orbit)
        let (cam_pos_for_hud, view, sky_yaw) = if self.camera_orbit_mode {
            let cy = self.orbit_yaw;
            let cp = self.orbit_pitch.clamp(-1.55, 1.55);
            let r = self.orbit_radius.max(0.5);
            let eye = glam::Vec3::new(
                r * cp.cos() * cy.sin(),
                r * cp.sin(),
                r * cp.cos() * cy.cos(),
            );
            (
                eye,
                glam::Mat4::look_at_rh(eye, glam::Vec3::ZERO, glam::Vec3::Y),
                self.orbit_yaw,
            )
        } else {
            let forward = glam::Vec3::new(self.camera_yaw.sin(), 0.0, self.camera_yaw.cos());
            (
                self.camera_pos,
                glam::Mat4::look_at_rh(self.camera_pos, self.camera_pos + forward, glam::Vec3::Y),
                self.camera_yaw,
            )
        };

        // Triangle on the left (apply world scale)
        let tri_model = glam::Mat4::from_translation(glam::Vec3::new(-0.8, 0.2, 0.0))
            * glam::Mat4::from_rotation_y(angle);
        let s = glam::Mat4::from_scale(glam::Vec3::splat(self.world_scale));
        let tri_mvp = OPENGL_TO_WGPU_MATRIX * proj * view * s * tri_model;
        let tri_uniforms = Uniforms {
            transform: tri_mvp.to_cols_array_2d(),
        };
        self.queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::cast_slice(&[tri_uniforms]),
        );

        // VP matrices
        let vp_unscaled = OPENGL_TO_WGPU_MATRIX * proj * view;
        let vp_scaled = vp_unscaled * s;

        // Axes VP (unscaled)
        let axis_uniforms = Uniforms {
            transform: vp_unscaled.to_cols_array_2d(),
        };
        self.queue.write_buffer(
            &self.axis_uniform_buffer,
            0,
            bytemuck::cast_slice(&[axis_uniforms]),
        );

        // Model uniforms (use scaled VP like cubes)
        let model_mat = glam::Mat4::IDENTITY;
        self.model_uniforms.update_matrices(model_mat, vp_scaled);
        self.queue.write_buffer(
            &self.model_uniform_buffer,
            0,
            bytemuck::cast_slice(&[self.model_uniforms]),
        );
        // Update model light to follow global toggles
        let mut total = glam::Vec3::ZERO;
        if self.light_red_on { total += glam::Vec3::new(1.0, 0.0, 0.0); }
        if self.light_green_on { total += glam::Vec3::new(0.0, 1.0, 0.0); }
        if self.light_blue_on { total += glam::Vec3::new(0.0, 0.0, 1.0); }
        if self.light_yellow_on { total += glam::Vec3::new(1.0, 1.0, 0.0); }
        let total_clamped = total.min(glam::Vec3::splat(1.0));
        let mlight = ModelLightUniform {
            position: [3.0, 4.0, -2.0],
            _pad0: 0.0,
            color: total_clamped.to_array(),
            ambient: if self.light_ambient_on { self.ambient_value } else { 0.0 },
            view_pos: cam_pos_for_hud.to_array(),
            _pad1: 0.0,
        };
        self.queue.write_buffer(
            &self.model_light_uniform_buffer,
            0,
            bytemuck::cast_slice(&[mlight]),
        );

        // Cubes (instanced): use scaled VP; per-instance model is in instance buffer
        let cube_uniforms = Uniforms {
            transform: vp_scaled.to_cols_array_2d(),
        };
        self.queue.write_buffer(
            &self.uniform_buffer_cube,
            0,
            bytemuck::cast_slice(&[cube_uniforms]),
        );

        // Update per-instance model matrices for rotation and scale
        let rot_elapsed = self.rotation_time;
        let raws: Vec<InstanceRaw> = self
            .cube_instances
            .iter()
            .map(|c| {
                let angles = c.rot_speed * rot_elapsed;
                // Build rotation (XYZ Euler)
                let rot3 =
                    glam::Mat3::from_euler(glam::EulerRot::XYZ, angles.x, angles.y, angles.z);
                // L1 norm of second row -> vertical half-extent multiplier
                let l1 = rot3.x_axis.y.abs() + rot3.y_axis.y.abs() + rot3.z_axis.y.abs();
                let y = -0.5 + 0.5 * c.scale * l1;
                let rot4 = glam::Mat4::from_cols(
                    rot3.x_axis.extend(0.0),
                    rot3.y_axis.extend(0.0),
                    rot3.z_axis.extend(0.0),
                    glam::Vec4::new(0.0, 0.0, 0.0, 1.0),
                );
                let model = glam::Mat4::from_translation(glam::Vec3::new(c.pos.x, y, c.pos.z))
                    * rot4
                    * glam::Mat4::from_scale(glam::Vec3::splat(c.scale));
                InstanceRaw {
                    model: model.to_cols_array_2d(),
                    color: c.color,
                    _pad: elapsed,
                }
            })
            .collect();
        self.queue
            .write_buffer(&self.cube_instance_buffer, 0, bytemuck::cast_slice(&raws));

        // Plane (ground) - apply world scale
        let plane_model = glam::Mat4::IDENTITY;
        let plane_mvp = OPENGL_TO_WGPU_MATRIX * proj * view * s * plane_model;
        let plane_uniforms = Uniforms {
            transform: plane_mvp.to_cols_array_2d(),
        };
        self.queue.write_buffer(
            &self.uniform_buffer_plane,
            0,
            bytemuck::cast_slice(&[plane_uniforms]),
        );

        // Sky params (yaw)
        let sky_params = SkyParams {
            yaw: sky_yaw,
            _pad: [0.0; 3],
        };
        self.queue.write_buffer(
            &self.sky_uniform_buffer,
            0,
            bytemuck::cast_slice(&[sky_params]),
        );

        // Update lights (toggles)
        let sun0 = glam::Vec3::new(0.5, 0.70710677, 0.5).normalize(); // red
        let sun1 = glam::Vec3::new(-0.5, 0.70710677, 0.5).normalize(); // blue
        let sun2 = glam::Vec3::new(0.5, 0.70710677, -0.5).normalize(); // green
        let sun3 = glam::Vec3::new(-0.5, 0.70710677, -0.5).normalize(); // yellow
        let ld = LightUniform {
            dir0: sun0.to_array(),
            _pad0: 0.0,
            color0: if self.light_red_on {
                [1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            },
            _padc0: 0.0,
            dir1: sun1.to_array(),
            _pad1: 0.0,
            color1: if self.light_blue_on {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 0.0]
            },
            _padc1: 0.0,
            dir2: sun2.to_array(),
            _pad2: 0.0,
            color2: if self.light_green_on {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            },
            _padc2: 0.0,
            dir3: sun3.to_array(),
            _pad3: 0.0,
            color3: if self.light_yellow_on {
                [1.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            },
            ambient: if self.light_ambient_on {
                self.ambient_value
            } else {
                0.0
            },
        };
        self.queue
            .write_buffer(&self.light_uniform_buffer, 0, bytemuck::cast_slice(&[ld]));

        // FPS calc
        self.frame_count += 1;
        let now = Instant::now();
        let dt = now - self.last_fps_instant;
        if dt.as_secs_f32() >= 1.0 {
            self.fps = self.frame_count as f32 / dt.as_secs_f32();
            self.frame_count = 0;
            self.last_fps_instant = now;
        }

        // HUD: update text
        if self.hud_show && self.hud_enabled {
            let rot_status = if self.rotation_enabled {
                "rotating"
            } else {
                "paused"
            };
            let cam_mode = if self.camera_orbit_mode {
                "orbit"
            } else {
                "free"
            };
            let info = format!(
                "FPS: {:.1}  |  CamMode: {}  |  Cam x: {:+.2}  y: {:+.2}  z: {:+.2}\nCubes: {}\nLights: R={} G={} B={} Y={} A={}\nControls:\n- C: toggle camera (free/orbit)\n- P: toggle ground\n- Mouse wheel: {}\n- Left mouse drag: {}\n- Arrows (free): yaw L/R, move F/B\n- Arrows (orbit): yaw L/R, pitch U/D\n- S: toggle cube rotation\n- R/G/B/Y: toggle red/green/blue/yellow lights\n- A: toggle ambient light\n- Space: toggle HUD",
                self.fps,
                cam_mode,
                cam_pos_for_hud.x,
                cam_pos_for_hud.y,
                cam_pos_for_hud.z,
                rot_status,
                if self.light_red_on { "on" } else { "off" },
                if self.light_green_on { "on" } else { "off" },
                if self.light_blue_on { "on" } else { "off" },
                if self.light_yellow_on { "on" } else { "off" },
                if self.light_ambient_on { "on" } else { "off" },
                if self.camera_orbit_mode {
                    "zoom radius"
                } else {
                    "move forward/back"
                },
                if self.camera_orbit_mode {
                    "orbit yaw/pitch"
                } else {
                    "look + move"
                },
            );
            self.text_buffer.set_text(
                &mut self.font_system,
                &info,
                Attrs::new(),
                Shaping::Advanced,
            );
        }

        let frame = self.surface.get_current_texture()?;
        let color_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(self.clear_color),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                occlusion_query_set: None,
                timestamp_writes: None,
            });

            // Sky (full-screen background)
            rpass.set_pipeline(&self.sky_pipeline);
            rpass.set_bind_group(0, &self.sky_bind_group, &[]);
            rpass.draw(0..3, 0..1);

            // Plane (ground)
            if self.show_ground {
                rpass.set_pipeline(&self.plane_pipeline);
                rpass.set_bind_group(0, &self.uniform_bind_group_plane, &[]);
                rpass.set_bind_group(1, &self.light_bind_group, &[]);
                rpass.set_vertex_buffer(0, self.plane_vertex_buffer.slice(..));
                rpass
                    .set_index_buffer(self.plane_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
                rpass.draw_indexed(0..PLANE_INDICES.len() as u32, 0, 0..1);
            }

            // Axes: cylinders (shafts)
            rpass.set_pipeline(&self.axis_pipeline);
            rpass.set_bind_group(0, &self.axis_bind_group, &[]); // unscaled VP
            rpass.set_bind_group(1, &self.light_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.axis_cyl_vertex_buffer.slice(..));
            rpass.set_vertex_buffer(1, self.axis_cyl_instance_buffer.slice(..));
            rpass.set_index_buffer(
                self.axis_cyl_index_buffer.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            rpass.draw_indexed(
                0..self.axis_cyl_index_count,
                0,
                0..self.axis_cyl_instance_count,
            );

            // Axes: cones (heads)
            rpass.set_bind_group(0, &self.axis_bind_group, &[]);
            rpass.set_bind_group(1, &self.light_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.axis_cone_vertex_buffer.slice(..));
            rpass.set_vertex_buffer(1, self.axis_cone_instance_buffer.slice(..));
            rpass.set_index_buffer(
                self.axis_cone_index_buffer.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            rpass.draw_indexed(
                0..self.axis_cone_index_count,
                0,
                0..self.axis_cone_instance_count,
            );

            // Axes: cone base caps (disks)
            rpass.set_bind_group(0, &self.axis_bind_group, &[]);
            rpass.set_bind_group(1, &self.light_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.axis_disk_vertex_buffer.slice(..));
            rpass.set_vertex_buffer(1, self.axis_disk_instance_buffer.slice(..));
            rpass.set_index_buffer(
                self.axis_disk_index_buffer.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            rpass.draw_indexed(
                0..self.axis_disk_index_count,
                0,
                0..self.axis_disk_instance_count,
            );

            // Eyeball model
            if self.show_model {
                if let (Some(opaque_pipeline), Some(model)) = (&self.model_pipeline, &self.model) {
                    // Two instances 1.2 world units apart along X (convert to model units via world_scale)
                    let half_sep_world = 0.6f32;
                    let half_sep_model = half_sep_world / self.world_scale;
                    let instances = [
                        glam::Vec3::new(-half_sep_model, 0.0, 0.0),
                        glam::Vec3::new(half_sep_model, 0.0, 0.0),
                    ];
                    // Opaque pass for both instances
                    rpass.set_pipeline(opaque_pipeline);
                    let rot_north = glam::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
                    // Left instance -> buffer A
                    let model_mat_a = glam::Mat4::from_translation(instances[0]) * rot_north;
                    self.model_uniforms.update_matrices(model_mat_a, vp_scaled);
                    self.queue.write_buffer(&self.model_uniform_buffer, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                    rpass.set_bind_group(0, &self.model_uniform_bind_group, &[]);
                    rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                    model.draw_opaque(&mut rpass);
                    // Right instance -> buffer B
                    let model_mat_b = glam::Mat4::from_translation(instances[1]) * rot_north;
                    self.model_uniforms.update_matrices(model_mat_b, vp_scaled);
                    self.queue.write_buffer(&self.model_uniform_buffer_b, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                    rpass.set_bind_group(0, &self.model_uniform_bind_group_b, &[]);
                    rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                    model.draw_opaque(&mut rpass);
                    // Transparent pass for both instances
                    if let Some(tp) = &self.model_transparent_pipeline {
                        rpass.set_pipeline(tp);
                        let rot_north = glam::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
                        // Left (A)
                        self.model_uniforms.update_matrices(glam::Mat4::from_translation(instances[0]) * rot_north, vp_scaled);
                        self.queue.write_buffer(&self.model_uniform_buffer, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                        rpass.set_bind_group(0, &self.model_uniform_bind_group, &[]);
                        rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                        model.draw_transparent(&mut rpass);
                        // Right (B)
                        self.model_uniforms.update_matrices(glam::Mat4::from_translation(instances[1]) * rot_north, vp_scaled);
                        self.queue.write_buffer(&self.model_uniform_buffer_b, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                        rpass.set_bind_group(0, &self.model_uniform_bind_group_b, &[]);
                        rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                        model.draw_transparent(&mut rpass);
                    }
                    // Additive cornea specular highlights for both instances
                    if let Some(sp) = &self.model_cornea_spec_pipeline {
                        rpass.set_pipeline(sp);
                        let rot_north = glam::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
                        // Left (A)
                        self.model_uniforms.update_matrices(glam::Mat4::from_translation(instances[0]) * rot_north, vp_scaled);
                        self.queue.write_buffer(&self.model_uniform_buffer, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                        rpass.set_bind_group(0, &self.model_uniform_bind_group, &[]);
                        rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                        model.draw_transparent_spec(&mut rpass);
                        // Right (B)
                        self.model_uniforms.update_matrices(glam::Mat4::from_translation(instances[1]) * rot_north, vp_scaled);
                        self.queue.write_buffer(&self.model_uniform_buffer_b, 0, bytemuck::cast_slice(&[self.model_uniforms]));
                        rpass.set_bind_group(0, &self.model_uniform_bind_group_b, &[]);
                        rpass.set_bind_group(1, &self.model_light_bind_group, &[]);
                        model.draw_transparent_spec(&mut rpass);
                    }
                }
            }

            // Cubes (instanced)
            rpass.set_pipeline(&self.cube_pipeline);
            rpass.set_bind_group(0, &self.uniform_bind_group_cube, &[]);
            rpass.set_bind_group(1, &self.light_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.cube_vertex_buffer.slice(..));
            rpass.set_vertex_buffer(1, self.cube_instance_buffer.slice(..));
            rpass.set_index_buffer(self.cube_index_buffer.slice(..), wgpu::IndexFormat::Uint16);
            rpass.draw_indexed(0..CUBE_INDICES.len() as u32, 0, 0..self.cube_instance_count);

            // Triangle
            rpass.set_pipeline(&self.render_pipeline);
            rpass.set_bind_group(0, &self.uniform_bind_group, &[]);
            rpass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
            rpass.draw(0..3, 0..1);
        }

        // HUD text overlay in a separate pass without depth
        if self.hud_show && self.hud_enabled {
            let _ = self.text_renderer.prepare(
                &self.device,
                &self.queue,
                &mut self.font_system,
                &mut self.text_atlas,
                &self.viewport,
                std::iter::once(TextArea {
                    buffer: &self.text_buffer,
                    left: 12.0,
                    top: 12.0,
                    scale: 1.0,
                    bounds: TextBounds {
                        left: 0,
                        top: 0,
                        right: self.config.width as i32,
                        bottom: self.config.height as i32,
                    },
                    default_color: Color::rgb(255, 255, 255),
                    custom_glyphs: &[],
                }),
                &mut self.swash_cache,
            );
            let mut hud_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("HUD Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                occlusion_query_set: None,
                timestamp_writes: None,
            });
            let _ = self
                .text_renderer
                .render(&self.text_atlas, &self.viewport, &mut hud_pass);
        }

        self.queue.submit(iter::once(encoder.finish()));
        frame.present();
        Ok(())
    }
}

async fn run() {
    #[cfg(not(target_arch = "wasm32"))]
    env_logger::init();

    #[cfg(target_arch = "wasm32")]
    {
        console_error_panic_hook::set_once();
        console_log::init_with_level(log::Level::Debug).ok();
    }

    let event_loop = EventLoop::new().expect("Failed to create event loop");
    let window = WindowBuilder::new()
        .with_title("rust-wgpu-3d")
        .build(&event_loop)
        .expect("Failed to create window");

    // Leak the window to obtain a 'static reference compatible with wgpu Surface lifetime
    let window = Box::leak(Box::new(window));

    let window_ref: &'static winit::window::Window = &*window;

    // On web, ensure the canvas exists in the DOM before wgpu creates the Surface
    #[cfg(target_arch = "wasm32")]
    {
        use winit::platform::web::WindowExtWebSys;
        let canvas = window_ref.canvas().expect("failed to get winit canvas");
        let window = web_sys::window().expect("no global `window`");
        let document = window.document().expect("should have a document");
        let body = document.body().expect("document should have a body");
        // Append the canvas to the document body
        body.append_child(&canvas).expect("append canvas to body");
        // Match canvas backing size to window size for crisp rendering
        let size = window_ref.inner_size();
        canvas.set_width(size.width);
        canvas.set_height(size.height);
    }

    let mut state = State::new(window_ref).await;

    let _ = event_loop.run(move |event, target| {
        match event {
            Event::WindowEvent { window_id, event } if window_id == window_ref.id() => {
                match event {
                    WindowEvent::Resized(size) => {
                        state.resize(size);
                        window_ref.request_redraw();
                    }
                    WindowEvent::MouseWheel { delta, .. } => {
                        let amount = match delta {
                            MouseScrollDelta::LineDelta(_, y) => y * 0.5,
                            MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.005,
                        };
                        if state.camera_orbit_mode {
                            state.orbit_radius = (state.orbit_radius - amount).clamp(0.5, 200.0);
                        } else {
                            let forward = glam::Vec3::new(
                                state.camera_yaw.sin(),
                                0.0,
                                state.camera_yaw.cos(),
                            );
                            state.camera_pos += forward * amount;
                        }
                    }
                    WindowEvent::MouseInput {
                        state: btn_state,
                        button: MouseButton::Left,
                        ..
                    } => {
                        state.rotating = btn_state == ElementState::Pressed;
                    }
                    WindowEvent::CursorMoved { position, .. } => {
                        if state.rotating {
                            let dx = position.x - state.last_cursor_x;
                            let dy = position.y - state.last_cursor_y;
                            if state.camera_orbit_mode {
                                state.orbit_yaw += (dx as f32) * 0.005;
                                state.orbit_pitch =
                                    (state.orbit_pitch - (dy as f32) * 0.005).clamp(-1.55, 1.55);
                            } else {
                                state.camera_yaw += (dx as f32) * 0.005;
                                let forward = glam::Vec3::new(
                                    state.camera_yaw.sin(),
                                    0.0,
                                    state.camera_yaw.cos(),
                                );
                                state.camera_pos += forward * (-(dy as f32) * 0.01);
                            }
                        }
                        state.last_cursor_x = position.x;
                        state.last_cursor_y = position.y;
                    }
                    WindowEvent::KeyboardInput { event, .. } => {
                        use winit::event::ElementState as ES;
                        use winit::keyboard::{KeyCode, PhysicalKey};
                        match (event.state, event.physical_key) {
                            (ES::Pressed, PhysicalKey::Code(KeyCode::Space)) => {
                                state.hud_show = !state.hud_show;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyC)) => {
                                state.camera_orbit_mode = !state.camera_orbit_mode;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::ArrowLeft)) => {
                                if state.camera_orbit_mode {
                                    state.orbit_yaw -= 0.05;
                                } else {
                                    state.camera_yaw -= 0.05;
                                }
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::ArrowRight)) => {
                                if state.camera_orbit_mode {
                                    state.orbit_yaw += 0.05;
                                } else {
                                    state.camera_yaw += 0.05;
                                }
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::ArrowUp)) => {
                                if state.camera_orbit_mode {
                                    state.orbit_pitch =
                                        (state.orbit_pitch + 0.05).clamp(-1.55, 1.55);
                                } else {
                                    let forward = glam::Vec3::new(
                                        state.camera_yaw.sin(),
                                        0.0,
                                        state.camera_yaw.cos(),
                                    );
                                    state.camera_pos += forward * 0.1;
                                }
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::ArrowDown)) => {
                                if state.camera_orbit_mode {
                                    state.orbit_pitch =
                                        (state.orbit_pitch - 0.05).clamp(-1.55, 1.55);
                                } else {
                                    let forward = glam::Vec3::new(
                                        state.camera_yaw.sin(),
                                        0.0,
                                        state.camera_yaw.cos(),
                                    );
                                    state.camera_pos -= forward * 0.1;
                                }
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyS)) => {
                                state.rotation_enabled = !state.rotation_enabled;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyR)) => {
                                state.light_red_on = !state.light_red_on;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyG)) => {
                                state.light_green_on = !state.light_green_on;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyB)) => {
                                state.light_blue_on = !state.light_blue_on;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyY)) => {
                                state.light_yellow_on = !state.light_yellow_on;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyA)) => {
                                state.light_ambient_on = !state.light_ambient_on;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyP)) => {
                                state.show_ground = !state.show_ground;
                            }
                            (ES::Pressed, PhysicalKey::Code(KeyCode::KeyM)) => {
                                state.show_model = !state.show_model;
                            }
                            _ => {}
                        }
                        // Ensure a redraw after handling keyboard input
                        window_ref.request_redraw();
                    }
                    WindowEvent::RedrawRequested => match state.render() {
                        Ok(_) => {}
                        Err(wgpu::SurfaceError::Lost) => state.resize(state.size),
                        Err(wgpu::SurfaceError::OutOfMemory) => target.exit(),
                        Err(e) => log::warn!("render error: {:?}", e),
                    },
                    WindowEvent::CloseRequested => {
                        target.exit();
                    }
                    _ => {}
                }
            }
            Event::AboutToWait => {
                window_ref.request_redraw();
            }
            _ => {}
        }
    });
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    pollster::block_on(run());
}

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(start)]
pub fn wasm_main() {
    wasm_bindgen_futures::spawn_local(async move {
        run().await;
    });
}

// Provide a dummy `main` on wasm to satisfy the binary crate requirement.
#[cfg(target_arch = "wasm32")]
fn main() {}
