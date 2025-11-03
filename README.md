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

## Web (wasm32) — dev server
This repo is configured for Trunk. The web build uses wgpu’s WebGL backend for broad browser compatibility and bundles a HUD font.

Prereqs (one-time):
```bash
rustup target add wasm32-unknown-unknown
cargo install trunk
```

Run the dev server (auto-reload):
```bash
trunk serve --open
```

If you see stale artifacts, clean then restart:
```bash
trunk clean
```

Notes
- Logs appear in the browser’s devtools console (wasm build initializes logging to Debug).
- The canvas is created by winit and injected into the DOM automatically; no manual `<canvas>` tag is needed.
- The web build is set to use WebGL (`wgpu` features `webgl` + `wgsl`) to avoid current browser WebGPU limit issues.
- A font is embedded for HUD text rendering on web, so no system fonts are required.

## Web (wasm32) — production bundle
Build a static bundle into `dist/`:
```bash
trunk build --release
```
Serve the `dist/` directory with any static file server.
