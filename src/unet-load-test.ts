import * as ort from 'onnxruntime-web/webgpu'

const MODEL_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/unet/model.onnx'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const CACHE_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-unet/cc779b5c9afec9df')
const EXPECTED_BYTES = 1733131719
const EXPECTED_SHA256 = 'cc779b5c9afec9df6bb862f49c079506d9850a6d76cf4cacbb33d45a44bb9d2f'

export type UnetLoadProgress = {
  phase: 'storage' | 'download' | 'verify' | 'load'
  loaded: number
  total: number
}

export type UnetLoadResult = {
  cached: boolean
  bytes: number
  elapsedMs: number
  storageQuota: number | null
  storageUsage: number | null
  inputNames: string[]
  outputNames: string[]
  inputMetadata: string[]
  outputMetadata: string[]
}

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, '0')).join('')
}

async function verifyModel(buffer: ArrayBuffer): Promise<void> {
  if (buffer.byteLength !== EXPECTED_BYTES) {
    throw new Error('UNet size mismatch. Expected ' + EXPECTED_BYTES.toLocaleString() + ' bytes, received ' + buffer.byteLength.toLocaleString() + '.')
  }
  const digest = await crypto.subtle.digest('SHA-256', buffer)
  if (toHex(digest) !== EXPECTED_SHA256) {
    throw new Error('UNet checksum mismatch. The downloaded file was rejected.')
  }
}

export async function runUnetLoadTest(
  onProgress: (progress: UnetLoadProgress) => void,
  signal: AbortSignal
): Promise<UnetLoadResult> {
  if (!window.isSecureContext || !('gpu' in navigator)) {
    throw new Error('A secure browser context with WebGPU is required.')
  }
  if (!('caches' in window)) {
    throw new Error('This browser does not support the Cache API required for local model storage.')
  }

  const started = performance.now()
  onProgress({ phase: 'storage', loaded: 0, total: EXPECTED_BYTES })
  let storageQuota: number | null = null
  let storageUsage: number | null = null
  if (navigator.storage?.estimate) {
    const estimate = await navigator.storage.estimate()
    storageQuota = estimate.quota ?? null
    storageUsage = estimate.usage ?? null
    const available = storageQuota !== null && storageUsage !== null ? storageQuota - storageUsage : null
    // Require a little headroom beyond the model size for browser/runtime overhead.
    if (available !== null && available < EXPECTED_BYTES + 256 * 1024 * 1024) {
      throw new Error('Insufficient browser storage headroom. Estimated available: ' +
        (available / (1024 ** 3)).toFixed(2) + ' GB; required: at least ' +
        ((EXPECTED_BYTES + 256 * 1024 * 1024) / (1024 ** 3)).toFixed(2) +
        ' GB. No UNet download was started.')
    }
  }

  const cache = await caches.open(CACHE_NAME)
  let buffer: ArrayBuffer
  let cached = false
  const cachedResponse = await cache.match(CACHE_KEY)
  if (cachedResponse) {
    buffer = await cachedResponse.arrayBuffer()
    onProgress({ phase: 'verify', loaded: buffer.byteLength, total: EXPECTED_BYTES })
    try {
      await verifyModel(buffer)
      cached = true
    } catch {
      await cache.delete(CACHE_KEY)
      throw new Error('The cached UNet failed verification and was removed. Run the test again to download a fresh copy.')
    }
  } else {
    onProgress({ phase: 'download', loaded: 0, total: EXPECTED_BYTES })
    const response = await fetch(MODEL_URL, { mode: 'cors', signal })
    if (!response.ok || !response.body) {
      throw new Error('UNet download failed (HTTP ' + response.status + ').')
    }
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
    if (signal.aborted) throw new DOMException('Download cancelled.', 'AbortError')
    const bytes = new Uint8Array(loaded)
    let offset = 0
    for (const chunk of chunks) {
      bytes.set(chunk, offset)
      offset += chunk.byteLength
    }
    buffer = bytes.buffer
    onProgress({ phase: 'verify', loaded, total: EXPECTED_BYTES })
    await verifyModel(buffer)
    try {
      await cache.put(CACHE_KEY, new Response(buffer.slice(0), {
        headers: { 'Content-Type': 'application/octet-stream' }
      }))
    } catch (error) {
      console.warn('Could not persist the verified UNet in browser cache:', error)
    }
  }

  if (signal.aborted) throw new DOMException('Test cancelled.', 'AbortError')
  onProgress({ phase: 'load', loaded: EXPECTED_BYTES, total: EXPECTED_BYTES })
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/'
  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['webgpu'],
    graphOptimizationLevel: 'all'
  })

  try {
    const inputNames = [...session.inputNames]
    const outputNames = [...session.outputNames]
    const metadata = (items: unknown): string[] => {
      if (!Array.isArray(items)) return []
      return items.map((item: any) => {
        const shape = Array.isArray(item.shape) ? item.shape.join(' × ') : 'shape unavailable'
        return item.name + ': ' + item.type + ' [' + shape + ']'
      })
    }
    return {
      cached,
      bytes: buffer.byteLength,
      elapsedMs: Math.round(performance.now() - started),
      storageQuota,
      storageUsage,
      inputNames,
      outputNames,
      inputMetadata: metadata((session as any).inputMetadata),
      outputMetadata: metadata((session as any).outputMetadata)
    }
  } finally {
    await session.release()
  }
}
