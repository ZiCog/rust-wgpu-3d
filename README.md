# rust-wgpu-3d

Cross-platform Rust sandbox for GPU-accelerated 3D rendering.

Stack
- wgpu (WebGPU) for GPU abstraction across macOS/Windows/Linux/Web
- winit for windowing and event loop
- WGSL shaders (via wgpu)
- glam for math

Targets
- Native: macOS, Linux, Windows
- Web: wasm32 target (uses wasm-bindgen + winit web backend)

Build
- Native: `cargo run`
- Web (scaffolded): add the wasm32 target (`rustup target add wasm32-unknown-unknown`) and use your preferred bundler (e.g., trunk or wasm-pack) when ready.
