import * as ort from 'onnxruntime-web/webgpu'

const MODEL_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/vae_encoder/model.onnx'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const CACHE_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-vae-encoder/44fd12276c9ad16d')
const EXPECTED_BYTES = 68453963
const EXPECTED_SHA256 = '44fd12276c9ad16dd873ae50627ada527e75e7f22abccc923b4c92eaa5e17b8c'

export type ModelTestProgress = {
  phase: 'download' | 'verify' | 'load'
  loaded: number
  total: number
}
export type ModelTestResult = {
  cached: boolean
  bytes: number
  elapsedMs: number
  inputNames: string[]
  outputNames: string[]
}

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, '0')).join('')
}

async function verifyModel(bytes: Uint8Array): Promise<void> {
  if (bytes.byteLength !== EXPECTED_BYTES) {
    throw new Error('Model size mismatch. Expected ' + EXPECTED_BYTES.toLocaleString() + ' bytes, received ' + bytes.byteLength.toLocaleString() + '.')
  }
  const digest = await crypto.subtle.digest('SHA-256', bytes.buffer as ArrayBuffer)
  if (toHex(digest) !== EXPECTED_SHA256) {
    throw new Error('Model checksum mismatch. The downloaded file was rejected.')
  }
}

async function downloadModel(
  onProgress: (progress: ModelTestProgress) => void,
  signal: AbortSignal
): Promise<Uint8Array> {
  const response = await fetch(MODEL_URL, { mode: 'cors', signal })
  if (!response.ok || !response.body) throw new Error('Model download failed (HTTP ' + response.status + ').')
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

/** Downloads and verifies only the 68.45 MB SD-Turbo VAE encoder, then creates a WebGPU session. */
export async function runVaeEncoderLoadTest(
  onProgress: (progress: ModelTestProgress) => void,
  signal: AbortSignal
): Promise<ModelTestResult> {
  if (!window.isSecureContext || !('gpu' in navigator)) {
    throw new Error('A secure browser context with WebGPU is required.')
  }
  if (!('caches' in window)) {
    throw new Error('This browser does not support the Cache API required for local model storage.')
  }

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
      await cache.put(CACHE_KEY, new Response(bytes.buffer as ArrayBuffer, {
        headers: { 'Content-Type': 'application/octet-stream' }
      }))
    } catch (error) {
      console.warn('Could not persist the verified model in browser cache:', error)
    }
  }
  if (signal.aborted) throw new DOMException('Download cancelled.', 'AbortError')

  onProgress({ phase: 'load', loaded: EXPECTED_BYTES, total: EXPECTED_BYTES })
  ort.env.wasm.numThreads = 1
  // Vite's optimized-dependency URL currently resolves the WASM file to an HTML fallback.
  // Pin both ORT runtime assets to the exact installed package version instead.
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/'
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all'
  })
  const result: ModelTestResult = {
    cached,
    bytes: bytes.byteLength,
    elapsedMs: Math.round(performance.now() - started),
    inputNames: [...session.inputNames],
    outputNames: [...session.outputNames]
  }
  await session.release()
  return result
}
