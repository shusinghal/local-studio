# Model feasibility — Galaxy S25 FE browser test

## 1. Device result

Tested by the user on a Samsung Galaxy S25 FE (SM-S731B), Chrome 159.0.8154.33.

After enabling Chrome's experimental **Unsafe WebGPU** flag:
- Secure context: pass
- WebGPU API: available
- GPU adapter: found
- GPU device creation: passed
- `shader-f16`: available
- Logical CPU cores: 10
- `navigator.deviceMemory`: 8 GB (coarse browser estimate, not free RAM)

This establishes that this Chrome session can create a WebGPU device with FP16 support. It does not establish available GPU memory, model compatibility, successful model loading or usable inference performance.

**Unsafe WebGPU is an experimental flag.** This is a feasibility test, not a production configuration.

## 2. Primary image-to-image candidate: SD-Turbo ONNX

**Model:** Stability AI SD-Turbo, exported to ONNX for ONNX Runtime WebGPU.

- Upstream model: https://huggingface.co/stabilityai/sd-turbo
- Browser ONNX assets: https://huggingface.co/johannes-kaindl/local-image-generator-models
- Working implementation reference: https://github.com/johannes-kaindl/local-image-generator
- Runtime: https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html

The important discovery is that this ONNX asset set includes a **VAE encoder**, not just the text encoder, UNet and VAE decoder. The reference implementation explicitly accepts a reference image plus prompt, encodes the image into latents, adds noise according to a denoising-strength value, runs only the remaining diffusion steps, and decodes the result. This is the required image-to-image path; it is not a text-to-image demo being relabelled.

### Model files and approximate download size

| Component | Approximate size | Role |
|---|---:|---|
| CLIP text encoder | 681 MB | Prompt encoding |
| UNet | 1.73 GB | Denoising |
| VAE decoder | 99 MB | Latent-to-image |
| VAE encoder | 68 MB | Reference-image-to-latent |
| Tokenizer files | 1.6 MB | Prompt tokenization |
| **Total** | **about 2.6 GB** | Full pipeline |

The source implementation reports the model as 512×512 and uses the Stability AI Community License for its SD-Turbo weights. Review the exact licence shipped with the selected asset revision before redistribution or commercial use. Stability AI's current licensing page describes free commercial use for qualifying users below USD 1 million annual revenue, with registration and an enterprise licence required above that threshold; legal review is still required for the exact SD-Turbo release and derivative assets.

### Critical mobile limitation

The reference app's README explicitly describes its built-in diffusion engine as desktop-only; its separate mobile mode is Apple's Image Playground. That means the existence of a working SD-Turbo img2img implementation does **not** prove it will run on the Galaxy S25 FE.

At approximately 2.6 GB of weights, plus ONNX Runtime, GPU allocations, activations and image buffers, this is a high-risk memory test on an 8 GB Android phone. `navigator.deviceMemory = 8` is not a free-memory measurement. Do not assume it will load.

The reference implementation's source code is AGPL-3.0. Its model weights have separate Stability AI licensing. We can use it to understand the pipeline and asset contract, but must not copy its source code into this project without deciding to comply with the AGPL obligations. The Local Image Studio implementation should be independently written or separately licensed.

## 3. Other candidates considered

### Moebius ONNX — lighter, but a different task

- Model: https://huggingface.co/simonw/Moebius-ONNX
- About 1.24 GB total; 0.22B parameters.
- Three ONNX graphs: VAE encoder, UNet and VAE decoder.
- Browser/WebGPU pipeline is documented.
- Apache-2.0 licence.

Moebius is an image-inpainting/object-removal model. Its conditioning is a learned embedding table, not a natural-language text encoder. It is a plausible later experiment for mask-based object removal, but it does **not** meet the current requirement of arbitrary prompt-guided image editing.

### SD-Turbo browser export by gizza-ai

- Model: https://huggingface.co/gizza-ai/sd-turbo-web
- Approximately 4.25 GB across variants.
- The published graphs include text encoder, UNet and VAE decoder, but no VAE encoder.
- Its documented pipeline is text-to-image.

Do not use this asset set for reference-image editing without exporting and validating the missing encoder and image-to-image path.

### Qwen Image 2.1 INT4 ONNX

- Model: https://huggingface.co/linoyts/Qwen-Image-2.1-int4-ONNX
- Text-to-image assets about 7.4 GB; editing adds a 1.2 GB vision encoder.
- Its model card targets desktop Chrome/Edge and an approximately 8 GB GPU.

This is not a realistic first candidate for the phone.

## 4. Decision

**Select SD-Turbo ONNX as the first full img2img integration candidate, but treat Android execution as unproven and high risk.**

It is the only candidate found in this review that has both:
1. a documented prompt + reference-image diffusion pipeline; and
2. a browser-oriented ONNX asset set that includes the VAE encoder required for img2img.

This is a selection for a controlled feasibility test, not a claim that the model will fit on the phone or be production-ready.

## 5. Next implementation sequence

1. Pin an exact model asset revision and record each file's size and SHA-256.
2. Implement an explicit, user-triggered download with total-size warning, per-file progress, cancellation and resumable/cache-aware storage. Never auto-download 2.6 GB on page load.
3. Load ONNX sessions sequentially, beginning with the smallest component; catch WebGPU/device-lost and allocation failures and provide a cleanup path.
4. If all sessions load, run one 512×512 reference-image edit with 1–2 denoising steps and a fixed seed.
5. Record actual download/load/inference time, tab survival, output quality, heat and repeat-run behaviour.
6. If the browser is killed or allocation fails, stop. Do not silently fall back to cloud inference or upload the photo.

Only after the phone completes a real image-to-image run should the Generate action be enabled.
