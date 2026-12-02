export type DeviceReport = {
  webgpu: boolean
  secureContext: boolean
  userAgent: string
  memoryGb?: number
  cores?: number
}

export async function inspectDevice(): Promise<DeviceReport> {
  const nav = navigator as Navigator & { deviceMemory?: number; gpu?: unknown }
  return {
    webgpu: 'gpu' in nav && !!nav.gpu,
    secureContext: window.isSecureContext,
    userAgent: navigator.userAgent,
    memoryGb: nav.deviceMemory,
    cores: navigator.hardwareConcurrency
  }
}

/**
 * The UI is deliberately separated from the inference engine.
 *
 * No model weights or diffusion runtime are bundled in this starter.
 * A real text-to-image / image-to-image implementation must be connected
 * here after validating a browser-compatible model, licence, memory use,
 * and Android GPU support. Do not report a generated result until inference
 * has actually completed.
 */
export type GenerationRequest = {
  prompt: string
  image?: Blob
  mode: 'text-to-image' | 'image-to-image'
}

export type GenerationResult = {
  imageUrl: string
  note: string
}

export async function generateImage(_request: GenerationRequest): Promise<GenerationResult> {
  throw new Error(
    'The AI inference engine is not connected yet. This project currently provides the PWA, device checks, image input, and prompt workflow. Connect and validate a browser-compatible diffusion model before enabling generation.'
  )
}
