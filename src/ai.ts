export type DeviceReport = {
  webgpu: boolean
  secureContext: boolean
  userAgent: string
  memoryGb?: number
  cores?: number
  adapterFound: boolean
  deviceCreated: boolean
  shaderF16: boolean
}

type MinimalGpuDevice = { destroy: () => void }
type MinimalGpuAdapter = {
  features: { has: (feature: string) => boolean }
  requestDevice: () => Promise<MinimalGpuDevice>
}
type MinimalGpu = {
  requestAdapter: () => Promise<MinimalGpuAdapter | null>
}

export async function inspectDevice(): Promise<DeviceReport> {
  const nav = navigator as Navigator & {
    deviceMemory?: number
    gpu?: MinimalGpu
  }

  const report: DeviceReport = {
    webgpu: !!nav.gpu,
    secureContext: window.isSecureContext,
    userAgent: navigator.userAgent,
    memoryGb: nav.deviceMemory,
    cores: navigator.hardwareConcurrency,
    adapterFound: false,
    deviceCreated: false,
    shaderF16: false
  }

  if (!nav.gpu || !window.isSecureContext) return report

  try {
    const adapter = await nav.gpu.requestAdapter()
    if (!adapter) return report

    report.adapterFound = true
    report.shaderF16 = adapter.features.has('shader-f16')

    const device = await adapter.requestDevice()
    report.deviceCreated = !!device
    device.destroy()
  } catch (error) {
    console.warn('WebGPU readiness check failed:', error)
  }

  return report
}

/**
 * Inference is intentionally not implemented yet.
 * The next milestone is to validate a model/runtime combination, its licence,
 * browser compatibility, memory requirements and actual output quality on
 * the target Android phone. Do not fabricate a result before inference works.
 */
export type GenerationRequest = {
  prompt: string
  image: Blob
}

export type GenerationResult = {
  imageUrl: string
  note: string
}

export async function generateImage(_request: GenerationRequest): Promise<GenerationResult> {
  throw new Error(
    'No image-editing model is connected yet. GPU readiness has been checked, but model loading and image generation have not been implemented.'
  )
}
