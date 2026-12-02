import * as ort from 'onnxruntime-web/webgpu'

const MODEL_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/vae_encoder/model.onnx'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const CACHE_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-vae-encoder/44fd12276c9ad16d')
const EXPECTED_BYTES = 68453963
const EXPECTED_SHA256 = '44fd12276c9ad16dd873ae50627ada527e75e7f22abccc923b4c92eaa5e17b8c'

export type ModelTestProgress = {
  phase: 'download' | 'verify' | 'load' | 'infer'
  loaded: number
  total: number
}
export type ModelTestResult = {
  cached: boolean
  bytes: number
  elapsedMs: number
  inputNames: string[]
  outputNames: string[]
  inferenceMs: number
  outputShape: number[]
  outputMin: number
  outputMax: number
  outputMean: number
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
  signal: AbortSignal,
  imageBlob: Blob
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
  const inputNames = [...session.inputNames]
  const outputNames = [...session.outputNames]
  let inferenceMs = 0
  let outputShape: number[] = []
  let outputMin = 0
  let outputMax = 0
  let outputMean = 0
  try {
    const bitmap = await createImageBitmap(imageBlob)
    const canvas = document.createElement('canvas')
    canvas.width = 512
    canvas.height = 512
    const context = canvas.getContext('2d', { willReadFrequently: true })
    if (!context) throw new Error('Could not create a canvas for image preprocessing.')
    const scale = Math.max(512 / bitmap.width, 512 / bitmap.height)
    const drawWidth = bitmap.width * scale
    const drawHeight = bitmap.height * scale
    context.drawImage(bitmap, (512 - drawWidth) / 2, (512 - drawHeight) / 2, drawWidth, drawHeight)
    bitmap.close()
    const pixels = context.getImageData(0, 0, 512, 512).data
    const planeSize = 512 * 512
    const inputData = new Float32Array(3 * planeSize)
    for (let pixel = 0; pixel < planeSize; pixel++) {
      inputData[pixel] = pixels[pixel * 4] / 127.5 - 1
      inputData[planeSize + pixel] = pixels[pixel * 4 + 1] / 127.5 - 1
      inputData[planeSize * 2 + pixel] = pixels[pixel * 4 + 2] / 127.5 - 1
    }
    const inputTensor = new ort.Tensor('float32', inputData, [1, 3, 512, 512])
    onProgress({ phase: 'infer', loaded: 0, total: 1 })
    const inferenceStarted = performance.now()
    const outputs = await session.run({ [inputNames[0]]: inputTensor })
    inferenceMs = Math.round(performance.now() - inferenceStarted)
    const output = outputs[outputNames[0]]
    if (!output) throw new Error('The VAE encoder returned no output tensor.')
    outputShape = [...output.dims]
    const values = output.data as Float32Array
    if (!values.length) throw new Error('The VAE encoder returned an empty output tensor.')
    outputMin = Number.POSITIVE_INFINITY
    outputMax = Number.NEGATIVE_INFINITY
    let sum = 0
    let finiteCount = 0
    for (let i = 0; i < values.length; i++) {
      const value = values[i]
      if (Number.isFinite(value)) {
        outputMin = Math.min(outputMin, value)
        outputMax = Math.max(outputMax, value)
        sum += value
        finiteCount++
      }
    }
    if (finiteCount !== values.length) throw new Error('The VAE encoder output contains non-finite values.')
    outputMean = sum / finiteCount
    inputTensor.dispose()
  } finally {
    await session.release()
  }
  return {
    cached,
    bytes: bytes.byteLength,
    elapsedMs: Math.round(performance.now() - started),
    inputNames,
    outputNames,
    inferenceMs,
    outputShape,
    outputMin,
    outputMax,
    outputMean
  }
}
