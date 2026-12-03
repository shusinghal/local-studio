import * as ort from 'onnxruntime-web/webgpu'

const MODEL_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/vae_decoder/model.onnx'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const CACHE_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-vae-decoder/ddedb9324899b37f')
const EXPECTED_BYTES = 99126105
const EXPECTED_SHA256 = 'ddedb9324899b37f6d02f5b3ddeb3c7aa690b5656e1e4f185f6715d2bf93a75f'
const VAE_SCALING = 0.18215

export type VaeDecoderProgress = {
  phase: 'download' | 'verify' | 'load' | 'infer'
  loaded: number
  total: number
}

export type VaeDecoderResult = {
  cached: boolean
  bytes: number
  elapsedMs: number
  inferenceMs: number
  inputNames: string[]
  outputNames: string[]
  outputShape: number[]
  outputMin: number
  outputMax: number
  outputMean: number
  previewUrl: string
}

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, '0')).join('')
}

function halfToFloat(value: number): number {
  const sign = (value & 0x8000) ? -1 : 1
  const exponent = (value >> 10) & 0x1f
  const fraction = value & 0x03ff
  if (exponent === 0) return sign * Math.pow(2, -14) * (fraction / 1024)
  if (exponent === 31) return fraction === 0 ? sign * Infinity : NaN
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024)
}

async function verifyModel(bytes: Uint8Array): Promise<void> {
  if (bytes.byteLength !== EXPECTED_BYTES) {
    throw new Error('VAE decoder size mismatch. Expected ' + EXPECTED_BYTES.toLocaleString() + ' bytes, received ' + bytes.byteLength.toLocaleString() + '.')
  }
  const digest = await crypto.subtle.digest('SHA-256', bytes.buffer as ArrayBuffer)
  if (toHex(digest) !== EXPECTED_SHA256) throw new Error('VAE decoder checksum mismatch. The downloaded file was rejected.')
}

async function downloadModel(onProgress: (progress: VaeDecoderProgress) => void, signal: AbortSignal): Promise<Uint8Array> {
  const response = await fetch(MODEL_URL, { mode: 'cors', signal })
  if (!response.ok || !response.body) throw new Error('VAE decoder download failed (HTTP ' + response.status + ').')
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) {
      chunks.push(value)
      loaded += value.byteLength
      onProgress({ phase: 'download', loaded, total: EXPECTED_BYTES })
    }
  }
  const bytes = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    bytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  return bytes
}

/** Runs the SD-Turbo VAE decoder on a deterministic synthetic latent tensor. No UNet is loaded. */
export async function runVaeDecoderTest(
  onProgress: (progress: VaeDecoderProgress) => void,
  signal: AbortSignal
): Promise<VaeDecoderResult> {
  if (!window.isSecureContext || !('gpu' in navigator)) throw new Error('A secure browser context with WebGPU is required.')
  if (!('caches' in window)) throw new Error('This browser does not support the Cache API required for local model storage.')

  const started = performance.now()
  const cache = await caches.open(CACHE_NAME)
  let bytes: Uint8Array
  let cached = false
  const cachedResponse = await cache.match(CACHE_KEY)

  if (cachedResponse) {
    bytes = new Uint8Array(await cachedResponse.arrayBuffer())
    try {
      onProgress({ phase: 'verify', loaded: bytes.byteLength, total: EXPECTED_BYTES })
      await verifyModel(bytes)
      cached = true
    } catch {
      await cache.delete(CACHE_KEY)
      bytes = await downloadModel(onProgress, signal)
    }
  } else {
    bytes = await downloadModel(onProgress, signal)
  }

  if (signal.aborted) throw new DOMException('Download cancelled.', 'AbortError')
  onProgress({ phase: 'verify', loaded: bytes.byteLength, total: EXPECTED_BYTES })
  await verifyModel(bytes)
  if (!cached) {
    try {
      await cache.put(CACHE_KEY, new Response(bytes.buffer as ArrayBuffer, { headers: { 'Content-Type': 'application/octet-stream' } }))
    } catch (error) {
      console.warn('Could not persist the verified VAE decoder in browser cache:', error)
    }
  }
  if (signal.aborted) throw new DOMException('Test cancelled.', 'AbortError')

  onProgress({ phase: 'load', loaded: EXPECTED_BYTES, total: EXPECTED_BYTES })
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/'
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all'
  })

  const inputNames = [...session.inputNames]
  const outputNames = [...session.outputNames]
  let inferenceMs = 0
  let outputShape: number[] = []
  let outputMin = 0
  let outputMax = 0
  let outputMean = 0
  let previewUrl = ''

  try {
    const inputName = inputNames.find(name => name === 'latent_sample') ?? inputNames[0]
    if (!inputName) throw new Error('The VAE decoder graph exposes no input.')
    if (!outputNames.length) throw new Error('The VAE decoder graph exposes no output.')

    // Stable synthetic latent values, scaled exactly as SD-Turbo expects before VAE decoding.
    const latentData = new Float32Array(4 * 64 * 64)
    for (let i = 0; i < latentData.length; i++) {
      const noise = Math.sin((i + 1) * 12.9898) * 43758.5453
      const unit = (noise - Math.floor(noise)) * 2 - 1
      latentData[i] = unit * 0.5 * VAE_SCALING
    }
    const inputTensor = new ort.Tensor('float32', latentData, [1, 4, 64, 64])
    onProgress({ phase: 'infer', loaded: 0, total: 1 })
    const inferenceStarted = performance.now()
    const outputs = await session.run({ [inputName]: inputTensor })
    inferenceMs = Math.round(performance.now() - inferenceStarted)

    const output = outputs[outputNames[0]]
    if (!output) throw new Error('The VAE decoder returned no output tensor.')
    outputShape = [...output.dims]
    if (outputShape.length !== 4 || outputShape[0] !== 1 || outputShape[1] !== 3 || outputShape[2] !== 512 || outputShape[3] !== 512) {
      throw new Error('Unexpected VAE decoder output shape: ' + outputShape.join(' × ') + '. Expected 1 × 3 × 512 × 512.')
    }

    const raw = output.data
    const values = raw instanceof Uint16Array
      ? Float32Array.from(raw, halfToFloat)
      : raw as Float32Array
    if (values.length !== 3 * 512 * 512) throw new Error('The VAE decoder returned an unexpected output length.')

    outputMin = Number.POSITIVE_INFINITY
    outputMax = Number.NEGATIVE_INFINITY
    let sum = 0
    for (let i = 0; i < values.length; i++) {
      const value = values[i]
      if (!Number.isFinite(value)) throw new Error('The VAE decoder output contains non-finite values.')
      outputMin = Math.min(outputMin, value)
      outputMax = Math.max(outputMax, value)
      sum += value
    }
    outputMean = sum / values.length

    const rgba = new Uint8ClampedArray(512 * 512 * 4)
    const plane = 512 * 512
    for (let i = 0; i < plane; i++) {
      rgba[i * 4] = Math.round((Math.max(-1, Math.min(1, values[i])) / 2 + 0.5) * 255)
      rgba[i * 4 + 1] = Math.round((Math.max(-1, Math.min(1, values[plane + i])) / 2 + 0.5) * 255)
      rgba[i * 4 + 2] = Math.round((Math.max(-1, Math.min(1, values[plane * 2 + i])) / 2 + 0.5) * 255)
      rgba[i * 4 + 3] = 255
    }
    const canvas = document.createElement('canvas')
    canvas.width = 512
    canvas.height = 512
    const context = canvas.getContext('2d')
    if (!context) throw new Error('Could not create a canvas to preview the decoder output.')
    context.putImageData(new ImageData(rgba, 512, 512), 0, 0)
    previewUrl = canvas.toDataURL('image/png')
    inputTensor.dispose()
    for (const tensor of Object.values(outputs)) tensor.dispose()
  } finally {
    await session.release()
  }

  return {
    cached,
    bytes: bytes.byteLength,
    elapsedMs: Math.round(performance.now() - started),
    inferenceMs,
    inputNames,
    outputNames,
    outputShape,
    outputMin,
    outputMax,
    outputMean,
    previewUrl
  }
}
