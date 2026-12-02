# Local Image Studio — Android browser feasibility prototype

This repository is a small browser-based experiment for testing whether reference-image editing can run locally in Android Chrome. It is separate from the Footage app.

## Current build

Implemented:
- Reference-photo selection and local preview
- Prompt input for describing an edit
- No text-to-image workflow
- Secure-context and WebGPU API detection
- A real WebGPU adapter request and lightweight device-creation check
- Reports whether the adapter exposes the `shader-f16` feature
- No photo or prompt upload

Not implemented:
- An image-editing model or model weights
- Prompt-guided image-to-image inference
- Model download/cache management
- Output generation, identity preservation or quality controls

The action button is deliberately disabled as a generation action. A successful WebGPU device check is not proof that a diffusion model will fit in memory or run well.

## Run locally

Requirements: Node.js 20.19+ or 22.12+.

```bash
npm install
npm run dev -- --host 0.0.0.0
```

Open the Vite URL on your computer. For Android testing, use the HTTPS tunnel already configured for this repository. WebGPU generally requires a secure context.

## Test on the Galaxy S25 FE

1. Open the HTTPS tunnel URL in Android Chrome.
2. Select a normal photo (start with a 512–1024 px image, not a huge 50 MP original).
3. Enter a short edit prompt. This currently tests the interface only; it does not generate an image.
4. Read the Android GPU Readiness section. Confirm that Secure browser context, WebGPU API, GPU adapter and GPU device creation all pass.
5. Send back the four statuses and the exact Chrome version shown by your phone.

Do not interpret `navigator.deviceMemory` as measured free RAM. It is a coarse browser estimate. The WebGPU readiness check creates and immediately destroys a device; it does not allocate model weights or run inference.

## Current Android result and model investigation

The Galaxy S25 FE test now passes WebGPU adapter discovery, device creation and FP16 after enabling Chrome's experimental **Unsafe WebGPU** flag. This confirms GPU access in that browser session, not model compatibility or free GPU memory. The flag is for feasibility testing only, not a production recommendation.

The first viable full image-to-image candidate is now identified: SD-Turbo ONNX with a VAE encoder, prompt encoder, UNet and decoder, and a documented browser implementation that accepts a reference image plus prompt. Its full asset set is about 2.6 GB. The reference implementation itself describes its built-in diffusion engine as desktop-only, so Android execution on the S25 FE remains unproven and memory-risky. See [Model feasibility notes](docs/MODEL_FEASIBILITY.md) for the asset breakdown, licensing and test sequence.

## Next engineering milestone

Run a controlled SD-Turbo ONNX load and img2img test on the S25 FE before deciding whether this model is viable. Do not auto-download the 2.6 GB asset set. Benchmark:
- model download size and time
- whether weights load without tab termination
- one successful edit, end-to-end latency and output quality
- memory pressure, device temperature and battery impact
- repeatability after the initial download and offline behaviour

Do not assume SD-Turbo or ONNX Runtime Web automatically provides general prompt-guided image-to-image editing. The model architecture, exported graph, scheduler/pipeline, tokenizer/text encoder and image conditioning all need to be supported together. Any model licence must be reviewed before considering use in Footage.

## Build check

```bash
npm run build
```

This validates TypeScript and the Vite production build. It does not validate model inference.
