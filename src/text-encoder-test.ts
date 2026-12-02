import * as ort from 'onnxruntime-web/webgpu'
import { loadClipTokenizer } from './clip-tokenizer'

const MODEL_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/text_encoder/model.onnx'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const CACHE_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-text-encoder/5b4fb87516e5b1e9')
const EXPECTED_BYTES = 681342985
const EXPECTED_SHA256 = '5b4fb87516e5b1e9bc261154f979095dbc3ea143b23b66235cd4f44cb100dacf'

export type TextEncoderTestProgress = {
  phase: 'download' | 'verify' | 'load' | 'infer'
  loaded: number
  total: number
}

export type TextEncoderTestResult = {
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
}

function toHex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, '0')).join('')
}

async function verifyModel(bytes: Uint8Array): Promise<void> {
  if (bytes.byteLength !== EXPECTED_BYTES) {
    throw new Error('Text encoder size mismatch. Expected ' + EXPECTED_BYTES.toLocaleString() + ' bytes, received ' + bytes.byteLength.toLocaleString() + '.')
  }
  const digest = await crypto.subtle.digest('SHA-256', bytes.buffer as ArrayBuffer)
  if (toHex(digest) !== EXPECTED_SHA256) {
    throw new Error('Text encoder checksum mismatch. The downloaded file was rejected.')
  }
}

async function downloadModel(
  onProgress: (progress: TextEncoderTestProgress) => void,
  signal: AbortSignal
): Promise<Uint8Array> {
  const response = await fetch(MODEL_URL, { mode: 'cors', signal })
  if (!response.ok || !response.body) {
    throw new Error('Text encoder download failed (HTTP ' + response.status + ').')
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
  const bytes = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    bytes.set(chunk, offset)
    offset += chunk.byteLength
  }
  return bytes
}

/**
 * Loads the SD-Turbo CLIP text encoder and runs a graph smoke test.
 * Tokenizes the supplied prompt with the SD-Turbo CLIP vocabulary and BPE merges.
 */
export async function runTextEncoderTest(
  onProgress: (progress: TextEncoderTestProgress) => void,
  signal: AbortSignal,
  prompt: string
): Promise<TextEncoderTestResult> {
  if (!prompt.trim()) throw new Error('Enter a prompt before running the text encoder test.')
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
      console.warn('Could not persist the verified text encoder in browser cache:', error)
    }
  }
  if (signal.aborted) throw new DOMException('Download cancelled.', 'AbortError')

  if (signal.aborted) throw new DOMException('Test cancelled.', 'AbortError')
  onProgress({ phase: 'verify', loaded: EXPECTED_BYTES, total: EXPECTED_BYTES })
  const tokenizer = await loadClipTokenizer(signal)
  const encodedPrompt = tokenizer.encode(prompt)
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

  try {
    const inputName = inputNames.find(name => name === 'input_ids') ?? inputNames[0]
    if (!inputName) throw new Error('The text encoder graph exposes no input.')
    if (!outputNames.length) throw new Error('The text encoder graph exposes no output.')

    // CLIP BPE token IDs: start token, prompt tokens, end token, then padding to 77 positions.
    const tokenIds = new BigInt64Array(encodedPrompt)
    const inputTensor = new ort.Tensor('int64', tokenIds, [1, 77])

    onProgress({ phase: 'infer', loaded: 0, total: 1 })
    const inferenceStarted = performance.now()
    const outputs = await session.run({ [inputName]: inputTensor })
    inferenceMs = Math.round(performance.now() - inferenceStarted)

    const output = outputs[outputNames[0]]
    if (!output) throw new Error('The text encoder returned no output tensor.')
    outputShape = [...output.dims]
    const values = output.data as Float32Array
    if (!values.length) throw new Error('The text encoder returned an empty output tensor.')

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
    if (finiteCount !== values.length) throw new Error('The text encoder output contains non-finite values.')
    outputMean = sum / finiteCount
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
    outputMean
  }
}
