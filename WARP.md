# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

Project overview
- Cross-platform Rust sandbox for GPU-accelerated 3D rendering.
- Stack: wgpu, winit, WGSL shaders, glam for math; glyphon for HUD text; tobj + image for OBJ meshes and textures; anyhow for errors.
- Targets: Native (macOS/Linux/Windows) and Web (wasm32 via wasm-bindgen + winit web backend). Web uses WebGL via wgpu’s GL backend for broad compatibility.

Common commands
- Build & run (native)
  ```bash
  cargo run
  cargo run --release
  # Enable logs (env_logger on native)
  RUST_LOG=debug cargo run
  ```
- Check, lint, format
  ```bash
  cargo check
  cargo clippy --all-targets --all-features -D warnings
  cargo fmt --all --check   # CI-style
  cargo fmt --all           # apply formatting
  ```
- Tests
  ```bash
  cargo test                # run all tests
  cargo test <pattern>      # run a single test (by name substring)
  ```
- Web (wasm32) — Trunk dev server
  ```bash
  rustup target add wasm32-unknown-unknown   # one-time
  cargo install trunk                        # one-time
  trunk serve --open                         # auto-reload dev server
  # If artifacts get stale:
  trunk clean
  ```
- Web (wasm32) — production bundle
  ```bash
  trunk build --release   # outputs static files under dist/
  ```

Architecture and structure (big picture)
- Entry points (src/main.rs):
  - Native: `fn main()` blocks on `run()` via pollster.
  - Web: `#[wasm_bindgen(start)] fn wasm_main()` spawns `run()`; `main()` is a no-op to satisfy the binary crate on wasm.
- Initialization flow:
  1) Logging: native uses env_logger; web installs console_error_panic_hook and initializes console_log at Debug level.
  2) Windowing: creates a winit EventLoop + Window. The Window is boxed and leaked to obtain a `'static` reference required by wgpu’s Surface.
  3) Graphics setup (`State::new`):
     - wgpu Instance selects GL backend on wasm, PRIMARY on native; creates the Surface from the Window.
     - Requests Adapter, then Device/Queue with conservative limits on web.
     - Chooses an sRGB surface format when available; configures the Surface.
     - Allocates a Depth32Float depth buffer and view.
- Render pipelines (grouped by purpose):
  - Sky: full-screen triangle background; depth disabled (compare Always). Uniforms carry a simple yaw parameter.
  - Ground plane: optional floor mesh. Uses MVP uniforms (group 0) and a global light uniform (group 1).
  - Axes: three instanced meshes (cylinder shafts, cone heads, disk caps) with per-vertex normals; bind groups mirror plane (group 0 = unscaled VP, group 1 = lights).
  - Cubes: many GPU-instanced cubes. Per-instance transforms/colors in a vertex buffer; MVP in group 0; lights in group 1.
  - Triangle: minimal example pipeline.
  - Model (eyeball): three pipelines
    - Opaque: base pass
    - Transparent (alpha blend): cornea
    - Additive specular: extra highlights for cornea
    Material textures (diffuse/normal/specular) live in a material bind group; per-model uniforms include model/view-proj/normal matrix and view position.
- Frame flow (`State::render`): single main render pass draws Sky → Plane (optional) → Axes (shafts, cones, caps) → Eyeball (opaque, transparent, additive spec) → Cubes → Triangle; then a second pass overlays HUD text via glyphon without depth.
- Text/HUD: glyphon manages a font atlas and text renderer; on web a bundled font (`assets/fonts/Inter-Bold.ttf`) is embedded to avoid relying on system fonts.
- Assets:
  - OBJ model and textures under `assets/obj/eyeball`. On wasm, the OBJ/MTL/textures are embedded and loaded from memory; on native, files are read from the filesystem with sensible default textures when missing.
- Event loop:
  - `WindowEvent::Resized` → reconfigure surface and recreate depth resources.
  - `WindowEvent::RedrawRequested` → render; handles `SurfaceError::Lost` (reconfigure) and `OutOfMemory` (exit). `Event::AboutToWait` requests continuous redraw.

Dependencies of note (from Cargo.toml)
- Core: wgpu 22.1, winit 0.29, glam, pollster, log + env_logger, bytemuck, anyhow, rand, instant.
- Rendering/text: glyphon 0.6.
- Models/textures: tobj 4 (async), image 0.25.
- Web-only: wasm-bindgen, wasm-bindgen-futures, console_error_panic_hook, console_log, web-sys/js-sys, getrandom (wasm features), wgpu features `webgl` + `wgsl`.

Practical notes
- Color space: prefer sRGB surface formats for correct output when available.
- Lifetimes: leaking the Window to obtain a `'static` ref is intentional; required by current wgpu Surface APIs.
