# Model feasibility notes — Galaxy S25 FE browser test

## Device result

The user tested the prototype on a Samsung Galaxy S25 FE (SM-S731B) in Chrome 159.0.8154.33.

After enabling Chrome's **Unsafe WebGPU** flag, the app reported:
- Secure context: pass
- WebGPU API: available
- GPU adapter: found
- GPU device creation: passed
- `shader-f16`: available
- Logical CPU cores: 10
- `navigator.deviceMemory`: 8 GB (coarse browser estimate, not free RAM)

This establishes that this Chrome session can create a WebGPU device with FP16 support. It does not establish model compatibility, available GPU memory, successful model loading, or usable inference performance.

**Important:** Unsafe WebGPU is an experimental browser flag. This is a feasibility test only; do not treat it as a production deployment requirement.

## Candidate investigation

### ONNX Runtime Web

ONNX Runtime Web documents a WebGPU execution provider and a browser import path:

- Package: `onnxruntime-web`
- WebGPU entry: `onnxruntime-web/webgpu`
- Official documentation: https://onnxruntime.ai/docs/get-started/with-javascript/web.html
- WebGPU execution provider: https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html

The documentation lists WebGPU support for Chrome/Edge on Android, but that general compatibility statement does not certify this particular phone, driver, experimental flag configuration, or a particular diffusion graph.

### SD-Turbo ONNX browser exports

Candidate reference: https://huggingface.co/gizza-ai/sd-turbo-web

This is an ONNX conversion of SD-Turbo intended for ONNX Runtime Web and WebGPU. Its model repository is approximately 4.25 GB across its files. This is a substantial download for a mobile browser and needs a file-by-file asset review before attempting to load anything.

The repository is described as a browser SD-Turbo model; do not assume it already exposes a complete reference-image editing pipeline. A working image-to-image implementation must include the correct image conditioning path, preprocessing, tokenizer/text encoder, denoiser, scheduler and VAE decode. A text-to-image demo alone does not meet the product requirement.

### Bonsai Image Android

Reference: https://huggingface.co/alphastack1/bonsai-image

Its model card describes SD-Turbo through ONNX Runtime WebGPU and says the Android package supports attaching a photo for image-to-image. However:
- The published artifact is an approximately 2.5 GB APK with the model bundled.
- The APK is not a reusable browser model bundle or a documented drop-in web pipeline.
- The model card labels the bundled weights under the Stability AI Non-Commercial Research Community License.

This is evidence that an Android/WebGPU image-to-image experiment exists, not proof that its internal implementation can be reused in this Vite web app.

### Microsoft ONNX Runtime example

Reference: https://github.com/microsoft/onnxruntime-inference-examples/tree/main/js/sd-turbo

This is a useful implementation reference for SD-Turbo text-to-image in a browser using ONNX Runtime WebGPU. It is not, by itself, the required reference-image editing implementation.

## Decision

Do not wire a text-to-image-only demo into the reference-image editing button. Do not download multi-gigabyte weights to the phone until the exact image-to-image graph, asset sizes, model licence and runtime path have been verified.

## Next implementation gate

Before adding model weights or a model runtime to this app:

1. Identify a distributable ONNX image-to-image pipeline with documented inputs and outputs.
2. Verify that the pipeline accepts both a reference image and a text prompt.
3. Confirm licence terms for the intended use.
4. Calculate total weight size and peak memory needs, including intermediate tensors.
5. Build a model-load-only test, then a single 512px inference test.
6. Measure download/load time, inference time, tab stability, heat and repeat-run behaviour on the S25 FE.

Only after those checks should the UI expose a real Generate action.
