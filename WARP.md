# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

Project overview
- Cross-platform Rust sandbox for GPU-accelerated 3D rendering.
- Stack: wgpu (WebGPU), winit, WGSL shaders (via wgpu), glam for math.
- Targets: Native (macOS/Linux/Windows) and Web (wasm32 via wasm-bindgen + winit web backend). See README.md for short notes.

Common commands
- Build & run (native)
  ```bash
  cargo run
  cargo run --release
  # Enable logs (uses env_logger on native)
  RUST_LOG=debug cargo run
  ```
- Lint & format
  ```bash
  cargo clippy --all-targets --all-features -D warnings
  cargo fmt --all --check   # CI-style
  cargo fmt --all           # apply formatting
  ```
- Tests
  ```bash
  cargo test                # run all tests
  cargo test <pattern>      # run a single test (by name substring)
  ```
- Web (wasm) target (scaffolded)
  ```bash
  rustup target add wasm32-unknown-unknown
  # Use your preferred bundler when ready (e.g., trunk or wasm-pack):
  # trunk serve --open            # if using Trunk
  # wasm-pack build --target web  # if using wasm-pack
  ```

Architecture and structure
- Crate layout: single binary crate; entry at src/main.rs.
- Platform-specific entry:
  - Native: `fn main()` blocks on `run()` via pollster.
  - Web: `#[wasm_bindgen(start)] fn wasm_main()` spawns `run()` on the local executor.
- Runtime flow (big picture):
  1) `run()` initializes logging (native: env_logger; web: console_log + panic hook).
  2) Creates a winit `EventLoop` and `Window`.
     - Window is boxed and leaked to obtain a `'static` reference compatible with wgpu surface lifetime.
  3) `State::new(window)` sets up graphics:
     - Create `wgpu::Instance` and `Surface` for the window.
     - Request a high-performance `Adapter` and then a `Device/Queue`.
     - Query surface capabilities and pick an sRGB `SurfaceConfiguration` when available; configure the surface.
  4) Event loop drives rendering:
     - `WindowEvent::Resized` -> `State::resize()` updates surface config and requests redraw.
     - `WindowEvent::RedrawRequested` -> `State::render()` draws a frame; handles `SurfaceError::Lost` (reconfigure) and `OutOfMemory` (exit); logs other errors.
     - `Event::AboutToWait` requests continuous redraw.
- Rendering path (current):
  - `State::render()` acquires the current frame, creates a view and command encoder, begins a render pass that clears to `clear_color`, submits, then presents. No pipelines/shaders or depth buffer yet.
- Key types held in `State`:
  - `size`, `surface`, `device`, `queue`, `config`, `clear_color`.
- Dependencies of note (Cargo.toml):
  - Core: wgpu 0.19, winit 0.29, glam, pollster, log + env_logger.
  - Web-only: wasm-bindgen, wasm-bindgen-futures, console_error_panic_hook, console_log.

Practical notes
- sRGB: surface config prefers sRGB when available for correct color space.
- Lifetimes: the window is intentionally leaked to obtain a `'static` reference required by wgpu surface APIs; keep this in mind if refactoring window/surface ownership.
