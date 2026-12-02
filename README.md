# Local Image Studio — Android browser prototype

This ZIP contains a runnable PWA shell for an Android-first, browser-based image studio.

## Important: what is and is not implemented

Implemented:
- React + Vite PWA foundation
- Mobile-first interface with two workflows: text prompt and reference image
- Local file selection and preview (the image is not uploaded)
- Basic browser capability checks for WebGPU, secure context, CPU cores and approximate device memory
- Service worker app-shell caching for production builds
- A separated inference interface (`src/ai.ts`) ready for a real model adapter

Not implemented:
- Actual text-to-image or image-to-image inference
- Model download / model weights
- Face identity preservation
- Production-grade model caching or GPU memory management

The Generate button intentionally reports that inference is not connected. It does not fabricate an AI result. A browser-compatible diffusion model and runtime must be selected, licensed, integrated and tested on physical Android devices before generation can be enabled.

## Requirements

- Windows, macOS or Linux computer
- Node.js 20.19+ or 22.12+
- VS Code (optional, but recommended)
- Android phone with Chrome for device testing

## Run on your computer

1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal in that folder.
4. Run:

```bash
npm install
npm run dev -- --host 0.0.0.0
```

5. On the computer, open the local URL printed by Vite (usually `http://localhost:5173`).

## Test on an Android phone on the same Wi-Fi

1. Find your computer's local IPv4 address.
   - Windows: run `ipconfig` and look for the IPv4 address of your Wi-Fi adapter.
   - macOS: check System Settings → Wi-Fi → Details → TCP/IP.
2. On Android Chrome, open `http://YOUR-COMPUTER-IP:5173`.
3. Allow the computer's firewall to accept the local development connection.

Note: `http://` on a LAN may not be treated as a secure context. WebGPU generally requires a secure context. For reliable WebGPU testing, deploy the app to HTTPS hosting or configure a trusted local HTTPS development certificate. `localhost` is treated specially, but a LAN IP usually is not.

## Build for deployment

```bash
npm run build
npm run preview -- --host 0.0.0.0
```

The production files are created in `dist/`. Deploy that folder to an HTTPS static host. The PWA service worker is registered in production builds.

## Where the AI engine goes

`src/ai.ts` contains:
- `inspectDevice()` — capability checks
- `GenerationRequest` — common input contract
- `generateImage()` — adapter entry point

The next engineering milestone is a small feasibility spike: select a model with a compatible browser runtime and licence, export/quantize it if necessary, and benchmark it on at least one 8 GB Snapdragon phone and one 8 GB MediaTek phone. Do not assume 8 GB RAM alone guarantees that a model will fit: GPU memory, browser support, chipset, thermal throttling and available memory all matter.

## Current status

This is a runnable UI and PWA foundation, not yet a functioning AI image generator.
