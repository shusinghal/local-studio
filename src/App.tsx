import { useEffect, useRef, useState } from 'react'
import { ImagePlus, ShieldCheck, AlertTriangle, X, Cpu, Smartphone, Zap, Download, Ban } from 'lucide-react'
import { inspectDevice } from './ai'
import type { DeviceReport } from './ai'
import { runVaeEncoderLoadTest } from './model-test'
import type { ModelTestProgress, ModelTestResult } from './model-test'
import { runTextEncoderTest } from './text-encoder-test'
import type { TextEncoderTestProgress, TextEncoderTestResult } from './text-encoder-test'
import { runVaeDecoderTest } from './vae-decoder-test'
import type { VaeDecoderProgress, VaeDecoderResult } from './vae-decoder-test'
import { runUnetLoadTest } from './unet-load-test'
import type { UnetLoadProgress, UnetLoadResult } from './unet-load-test'

function formatMb(bytes: number): string {
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB'
}

export default function App() {
  const [prompt, setPrompt] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const [imageName, setImageName] = useState('')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [device, setDevice] = useState<DeviceReport | null>(null)
  const [message, setMessage] = useState('')
  const [modelBusy, setModelBusy] = useState(false)
  const [modelPhase, setModelPhase] = useState<'download' | 'verify' | 'load' | 'infer' | null>(null)
  const [modelProgress, setModelProgress] = useState<ModelTestProgress | null>(null)
  const [modelResult, setModelResult] = useState<ModelTestResult | null>(null)
  const [modelError, setModelError] = useState('')
  const [textBusy, setTextBusy] = useState(false)
  const [textProgress, setTextProgress] = useState<TextEncoderTestProgress | null>(null)
  const [textResult, setTextResult] = useState<TextEncoderTestResult | null>(null)
  const [textError, setTextError] = useState('')
  const [decoderBusy, setDecoderBusy] = useState(false)
  const [decoderProgress, setDecoderProgress] = useState<VaeDecoderProgress | null>(null)
  const [decoderResult, setDecoderResult] = useState<VaeDecoderResult | null>(null)
  const [decoderError, setDecoderError] = useState('')
  const decoderControllerRef = useRef<AbortController | null>(null)
  const [unetBusy, setUnetBusy] = useState(false)
  const [unetProgress, setUnetProgress] = useState<UnetLoadProgress | null>(null)
  const [unetResult, setUnetResult] = useState<UnetLoadResult | null>(null)
  const [unetError, setUnetError] = useState('')
  const unetControllerRef = useRef<AbortController | null>(null)
  const modelControllerRef = useRef<AbortController | null>(null)
  const textControllerRef = useRef<AbortController | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inspectDevice().then(setDevice).catch(error => {
      setMessage(error instanceof Error ? error.message : 'Device check failed.')
    })
  }, [])

  useEffect(() => {
    if (preview) URL.revokeObjectURL(preview)
  }, [preview])

  useEffect(() => () => {
    modelControllerRef.current?.abort()
    textControllerRef.current?.abort()
    decoderControllerRef.current?.abort()
    unetControllerRef.current?.abort()
  }, [])

  function chooseFile(file?: File) {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setMessage('Choose a valid image file.')
      return
    }
    setPreview(URL.createObjectURL(file))
    setSelectedFile(file)
    setImageName(file.name)
    setModelResult(null)
    setModelError('')
    setMessage('')
  }

  function clearImage() {
    setPreview(null)
    setSelectedFile(null)
    setImageName('')
    if (fileRef.current) fileRef.current.value = ''
  }

  async function startModelTest() {
    if (!selectedFile) {
      setModelError('Choose a reference photo before running the VAE inference test.')
      return
    }
    const controller = new AbortController()
    modelControllerRef.current = controller
    setModelBusy(true)
    setModelPhase('download')
    setModelProgress({ phase: 'download', loaded: 0, total: 68453963 })
    setModelResult(null)
    setModelError('')
    try {
      const result = await runVaeEncoderLoadTest(progress => {
        setModelPhase(progress.phase)
        setModelProgress(progress)
      }, controller.signal, selectedFile)
      setModelResult(result)
      setModelPhase(null)
    } catch (error) {
      setModelError(error instanceof Error && error.name === 'AbortError'
        ? 'Download cancelled. Any previously verified cache remains available.'
        : error instanceof Error ? error.message : 'Model load test failed.')
      setModelPhase(null)
    } finally {
      modelControllerRef.current = null
      setModelBusy(false)
    }
  }

  async function startTextEncoderTest() {
    const controller = new AbortController()
    textControllerRef.current = controller
    setTextBusy(true)
    setTextProgress({ phase: 'download', loaded: 0, total: 681342985 })
    setTextResult(null)
    setTextError('')
    try {
      const result = await runTextEncoderTest(progress => {
        setTextProgress(progress)
      }, controller.signal, prompt)
      setTextResult(result)
    } catch (error) {
      setTextError(error instanceof Error && error.name === 'AbortError'
        ? 'Download cancelled. Any previously verified cache remains available.'
        : error instanceof Error ? error.message : 'Text encoder test failed.')
    } finally {
      textControllerRef.current = null
      setTextBusy(false)
    }
  }

  function cancelDownload() {
    modelControllerRef.current?.abort()
  }

  function cancelTextDownload() {
    textControllerRef.current?.abort()
  }

  async function startVaeDecoderTest() {
    const controller = new AbortController()
    decoderControllerRef.current = controller
    setDecoderBusy(true)
    setDecoderProgress({ phase: 'download', loaded: 0, total: 99126105 })
    setDecoderResult(null)
    setDecoderError('')
    try {
      const result = await runVaeDecoderTest(progress => setDecoderProgress(progress), controller.signal)
      setDecoderResult(result)
    } catch (error) {
      setDecoderError(error instanceof Error && error.name === 'AbortError'
        ? 'Download cancelled. Any previously verified cache remains available.'
        : error instanceof Error ? error.message : 'VAE decoder test failed.')
    } finally {
      decoderControllerRef.current = null
      setDecoderBusy(false)
    }
  }

  function cancelDecoderDownload() {
    decoderControllerRef.current?.abort()
  }

  async function startUnetLoadTest() {
    const controller = new AbortController()
    unetControllerRef.current = controller
    setUnetBusy(true)
    setUnetProgress({ phase: 'storage', loaded: 0, total: 1733131719 })
    setUnetResult(null)
    setUnetError('')
    try {
      const result = await runUnetLoadTest(progress => setUnetProgress(progress), controller.signal)
      setUnetResult(result)
    } catch (error) {
      setUnetError(error instanceof Error && error.name === 'AbortError' ? 'Download cancelled.' : error instanceof Error ? error.message : 'UNet load test failed.')
    } finally {
      unetControllerRef.current = null
      setUnetBusy(false)
    }
  }

  function cancelUnetDownload() {
    unetControllerRef.current?.abort()
  }

  const progressPercent = modelProgress
    ? Math.min(100, Math.round((modelProgress.loaded / modelProgress.total) * 100))
    : 0

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brandmark"><ImagePlus size={19} /></div>
        <div>
          <div className="brand">LOCAL IMAGE STUDIO</div>
          <div className="subbrand">On-device image editing experiment</div>
        </div>
        <span className="privacy"><ShieldCheck size={14}/> Local-first</span>
      </header>

      <section className="intro">
        <div className="eyebrow">REFERENCE IMAGE EDITING</div>
        <h1>Change the photo.<br/><span>Keep it yours.</span></h1>
        <p>Select a photo, describe the edit, and test on-device image processing. The first inference test uses one cached model component.</p>
      </section>

      <section className="workspace">
        <div className="fieldLabel">1 · REFERENCE PHOTO</div>
        <div className="uploadArea">
          {preview ? (
            <div className="previewWrap">
              <img src={preview} alt="Selected reference photo"/>
              <button className="remove" onClick={clearImage} aria-label="Remove image"><X size={16}/></button>
            </div>
          ) : (
            <button className="uploadButton" onClick={() => fileRef.current?.click()}>
              <ImagePlus size={25}/>
              <strong>Choose a photo</strong>
              <span>JPG, PNG or WebP · stays in this browser</span>
            </button>
          )}
          <input ref={fileRef} type="file" accept="image/*" hidden onChange={e => chooseFile(e.target.files?.[0])}/>
          {preview && (
            <div className="selectedFile">
              <span>{imageName}</span>
              <button className="changeImage" onClick={() => fileRef.current?.click()}>Change photo</button>
            </div>
          )}
        </div>

        <label className="fieldLabel" htmlFor="prompt">2 · DESCRIBE THE EDIT</label>
        <textarea id="prompt" value={prompt} onChange={e => setPrompt(e.target.value)}
          placeholder="Example: Change the background to a quiet beach at sunset. Keep the person, face and pose unchanged." rows={5}/>
        <div className="promptHint">The prompt stays in this browser. No image or prompt is uploaded.</div>
        <button className="generate" disabled={!preview || !prompt.trim()}
          onClick={() => setMessage('Image generation is not connected yet. Complete the model compatibility tests first.')}>
          <Zap size={17}/> Image generation not connected
        </button>
        {message && <div className="notice"><AlertTriangle size={17}/><span>{message}</span></div>}
      </section>

      <section className="device">
        <div className="deviceTitle"><Cpu size={17}/> ANDROID GPU READINESS</div>
        {!device ? <p>Checking browser and GPU…</p> : (
          <>
            <div className="statusRow"><span>Secure browser context</span><b className={device.secureContext ? 'good' : 'bad'}>{device.secureContext ? 'Yes' : 'No'}</b></div>
            <div className="statusRow"><span>WebGPU API</span><b className={device.webgpu ? 'good' : 'bad'}>{device.webgpu ? 'Available' : 'Not detected'}</b></div>
            <div className="statusRow"><span>GPU adapter</span><b className={device.adapterFound ? 'good' : 'bad'}>{device.adapterFound ? 'Found' : 'Not available'}</b></div>
            <div className="statusRow"><span>GPU device creation</span><b className={device.deviceCreated ? 'good' : 'bad'}>{device.deviceCreated ? 'Passed' : 'Not passed'}</b></div>
            <div className="statusRow"><span>GPU FP16 support</span><b>{device.shaderF16 ? 'Available' : 'Not reported'}</b></div>
            <div className="statusRow"><span>Logical CPU cores</span><b>{device.cores ?? 'Not reported'}</b></div>
            <div className="statusRow"><span>Browser memory estimate</span><b>{device.memoryGb ? device.memoryGb + ' GB (approx.)' : 'Not reported'}</b></div>
            <p className="fineprint"><Smartphone size={13}/> GPU access does not prove that a large model will fit. This phone currently needs Chrome's experimental Unsafe WebGPU flag for this test; it is not a production recommendation.</p>
          </>
        )}
      </section>

      <section className="device modelTest">
        <div className="deviceTitle"><Download size={17}/> FIRST MODEL LOAD TEST</div>
        <p className="modelIntro">This uses the cached SD-Turbo VAE encoder (68.5 MB), prepares your selected photo at 512×512, and runs a real WebGPU inference pass. It does not generate an edited image.</p>
        <div className="statusRow"><span>Model component</span><b>VAE encoder · 512×512 pipeline</b></div>
        <div className="statusRow"><span>Download size</span><b>68.5 MB</b></div>
        <div className="statusRow"><span>Local cache</span><b>Browser Cache API</b></div>

        {!modelBusy && !modelResult && (
          <button className="modelButton" onClick={startModelTest} disabled={!device?.deviceCreated || !selectedFile || textBusy}>
            <Zap size={16}/> Run VAE inference on selected photo
          </button>
        )}
        {modelBusy && (
          <div className="modelProgress">
            <div className="progressHeading">
              <span>{modelPhase === 'download' ? 'Downloading model…' : modelPhase === 'verify' ? 'Verifying checksum…' : modelPhase === 'infer' ? 'Running image inference…' : 'Loading ONNX model on GPU…'}</span>
              <b>{modelPhase === 'download' ? progressPercent + '%' : modelPhase === 'verify' ? 'Verify' : modelPhase === 'infer' ? 'Run' : 'Load'}</b>
            </div>
            <div className="progressTrack"><div style={{ width: progressPercent + '%' }}/></div>
            {modelPhase === 'download' && <div className="progressMeta">{formatMb(modelProgress?.loaded ?? 0)} / 68.5 MB</div>}
            {modelPhase === 'load' || modelPhase === 'infer'
              ? <div className="progressMeta">Keep this tab open. GPU loading and inference cannot be cancelled once started.</div>
              : <button className="cancelButton" onClick={cancelDownload}><Ban size={14}/> Cancel download</button>}
          </div>
        )}
        {modelResult && (
          <div className="modelSuccess">
            <strong>VAE image inference completed</strong>
            <div className="statusRow"><span>Source</span><b>{modelResult.cached ? 'Verified local cache' : 'Downloaded and verified'}</b></div>
            <div className="statusRow"><span>Total test duration</span><b>{(modelResult.elapsedMs / 1000).toFixed(1)} seconds</b></div>
            <div className="statusRow"><span>Inference duration</span><b>{(modelResult.inferenceMs / 1000).toFixed(2)} seconds</b></div>
            <div className="statusRow"><span>ONNX inputs</span><b>{modelResult.inputNames.join(', ') || 'None reported'}</b></div>
            <div className="statusRow"><span>ONNX outputs</span><b>{modelResult.outputNames.join(', ') || 'None reported'}</b></div>
            <div className="statusRow"><span>Output tensor shape</span><b>{modelResult.outputShape.join(' × ')}</b></div>
            <div className="statusRow"><span>Output value range</span><b>{modelResult.outputMin.toFixed(4)} to {modelResult.outputMax.toFixed(4)}</b></div>
            <div className="statusRow"><span>Output mean</span><b>{modelResult.outputMean.toFixed(4)}</b></div>
            <p className="fineprint">This confirms the VAE encoder executed on your photo and returned finite tensor values. The text encoder, UNet, VAE decoder and complete image-editing pipeline remain untested.</p>
            <button className="modelButton secondary" onClick={startModelTest} disabled={textBusy}>Run inference again from cache</button>
          </div>
        )}
        {modelError && <div className="notice"><AlertTriangle size={17}/><span>{modelError}</span></div>}
        <p className="fineprint">The full model is about 2.6 GB. This test uses only the already cached 68.5 MB encoder. Your photo is processed locally and is not uploaded.</p>
      </section>


      <section className="device modelTest">
        <div className="deviceTitle"><Cpu size={17}/> SECOND MODEL TEST · TEXT ENCODER</div>
        <p className="modelIntro">This test downloads the SD-Turbo CLIP text encoder (681.3 MB) and its small tokenizer files, converts your prompt into CLIP token IDs, then runs one WebGPU inference pass. No image is processed in this test.</p>
        <div className="statusRow"><span>Model component</span><b>CLIP text encoder · FP16 weights</b></div>
        <div className="statusRow"><span>Download size</span><b>681.3 MB</b></div>
        <div className="statusRow"><span>Local cache</span><b>Browser Cache API</b></div>
        <p className="fineprint">Memory warning: this is a large model for a mobile browser. Loading may close the tab or fail from memory pressure. Run only when the phone is cool, plugged in and other apps/tabs are closed. Download starts only after you press the button.</p>

        {!textBusy && !textResult && (
          <button className="modelButton" onClick={startTextEncoderTest} disabled={!device?.deviceCreated || modelBusy || !prompt.trim()}>
            <Zap size={16}/> Download and test text encoder · 681 MB
          </button>
        )}
        {textBusy && (
          <div className="modelProgress">
            <div className="progressHeading">
              <span>{textProgress?.phase === 'download' ? 'Downloading text encoder…' : textProgress?.phase === 'verify' ? 'Verifying SHA-256…' : textProgress?.phase === 'infer' ? 'Running text encoder inference…' : 'Loading text encoder on GPU…'}</span>
              <b>{textProgress?.phase === 'download' ? Math.min(100, Math.round(((textProgress?.loaded ?? 0) / 681342985) * 100)) + '%' : textProgress?.phase === 'verify' ? 'Verify' : textProgress?.phase === 'infer' ? 'Run' : 'Load'}</b>
            </div>
            <div className="progressTrack"><div style={{ width: Math.min(100, Math.round(((textProgress?.loaded ?? 0) / 681342985) * 100)) + '%' }}/></div>
            {textProgress?.phase === 'download' && <div className="progressMeta">{formatMb(textProgress.loaded)} / 681.3 MB</div>}
            {textProgress?.phase === 'load' || textProgress?.phase === 'infer'
              ? <div className="progressMeta">Keep this tab open. GPU loading and inference cannot be cancelled once started.</div>
              : <button className="cancelButton" onClick={cancelTextDownload}><Ban size={14}/> Cancel download</button>}
          </div>
        )}
        {textResult && (
          <div className="modelSuccess">
            <strong>CLIP text encoder inference completed</strong>
            <div className="statusRow"><span>Source</span><b>{textResult.cached ? 'Verified local cache' : 'Downloaded and verified'}</b></div>
            <div className="statusRow"><span>Total test duration</span><b>{(textResult.elapsedMs / 1000).toFixed(1)} seconds</b></div>
            <div className="statusRow"><span>Inference duration</span><b>{(textResult.inferenceMs / 1000).toFixed(2)} seconds</b></div>
            <div className="statusRow"><span>ONNX inputs</span><b>{textResult.inputNames.join(', ')}</b></div>
            <div className="statusRow"><span>ONNX outputs</span><b>{textResult.outputNames.join(', ')}</b></div>
            <div className="statusRow"><span>Output tensor shape</span><b>{textResult.outputShape.join(' × ')}</b></div>
            <div className="statusRow"><span>Output value range</span><b>{textResult.outputMin.toFixed(4)} to {textResult.outputMax.toFixed(4)}</b></div>
            <div className="statusRow"><span>Output mean</span><b>{textResult.outputMean.toFixed(4)}</b></div>
            <p className="fineprint">This confirms the prompt was tokenized locally and its token IDs were processed by the text encoder. The resulting embedding has not yet been connected to the image-generation pipeline.</p>
            <button className="modelButton secondary" onClick={startTextEncoderTest} disabled={modelBusy}>Run text encoder again from cache</button>
          </div>
        )}
        {textError && <div className="notice"><AlertTriangle size={17}/><span>{textError}</span></div>}
      </section>
      <section className="device modelTest">
        <div className="deviceTitle"><Cpu size={17}/> THIRD MODEL TEST · VAE DECODER</div>
        <p className="modelIntro">This downloads the SD-Turbo VAE decoder (99.1 MB) and runs it on a deterministic synthetic latent tensor. It does not load the UNet or generate an edit from your photo.</p>
        <div className="statusRow"><span>Model component</span><b>VAE decoder · 512×512 output</b></div>
        <div className="statusRow"><span>Download size</span><b>99.1 MB</b></div>
        <div className="statusRow"><span>Input tensor</span><b>1 × 4 × 64 × 64</b></div>
        <div className="statusRow"><span>Local cache</span><b>Browser Cache API</b></div>
        <p className="fineprint">This is a separate 99 MB download. Run it only if the phone has enough free storage and memory. The model is downloaded only after you press the button.</p>
        {!decoderBusy && !decoderResult && (
          <button className="modelButton" onClick={startVaeDecoderTest} disabled={!device?.deviceCreated || modelBusy || textBusy}>
            <Zap size={16}/> Download and test VAE decoder · 99 MB
          </button>
        )}
        {decoderBusy && (
          <div className="modelProgress">
            <div className="progressHeading">
              <span>{decoderProgress?.phase === 'download' ? 'Downloading VAE decoder…' : decoderProgress?.phase === 'verify' ? 'Verifying SHA-256…' : decoderProgress?.phase === 'infer' ? 'Running decoder inference…' : 'Loading decoder on GPU…'}</span>
              <b>{decoderProgress?.phase === 'download' ? Math.min(100, Math.round(((decoderProgress?.loaded ?? 0) / 99126105) * 100)) + '%' : decoderProgress?.phase === 'verify' ? 'Verify' : decoderProgress?.phase === 'infer' ? 'Run' : 'Load'}</b>
            </div>
            <div className="progressTrack"><div style={{ width: Math.min(100, Math.round(((decoderProgress?.loaded ?? 0) / 99126105) * 100)) + '%' }}/></div>
            {decoderProgress?.phase === 'download' && <div className="progressMeta">{formatMb(decoderProgress.loaded)} / 99.1 MB</div>}
            {decoderProgress?.phase === 'load' || decoderProgress?.phase === 'infer'
              ? <div className="progressMeta">Keep this tab open. GPU loading and inference cannot be cancelled once started.</div>
              : <button className="cancelButton" onClick={cancelDecoderDownload}><Ban size={14}/> Cancel download</button>}
          </div>
        )}
        {decoderResult && (
          <div className="modelSuccess">
            <strong>VAE decoder inference completed</strong>
            <img src={decoderResult.previewUrl} alt="Synthetic image produced by the VAE decoder" style={{ display: 'block', width: '100%', maxWidth: 320, borderRadius: 12, margin: '12px auto' }}/>
            <div className="statusRow"><span>Source</span><b>{decoderResult.cached ? 'Verified local cache' : 'Downloaded and verified'}</b></div>
            <div className="statusRow"><span>Total test duration</span><b>{(decoderResult.elapsedMs / 1000).toFixed(1)} seconds</b></div>
            <div className="statusRow"><span>Inference duration</span><b>{(decoderResult.inferenceMs / 1000).toFixed(2)} seconds</b></div>
            <div className="statusRow"><span>ONNX inputs</span><b>{decoderResult.inputNames.join(', ')}</b></div>
            <div className="statusRow"><span>ONNX outputs</span><b>{decoderResult.outputNames.join(', ')}</b></div>
            <div className="statusRow"><span>Output tensor shape</span><b>{decoderResult.outputShape.join(' × ')}</b></div>
            <div className="statusRow"><span>Output value range</span><b>{decoderResult.outputMin.toFixed(4)} to {decoderResult.outputMax.toFixed(4)}</b></div>
            <div className="statusRow"><span>Output mean</span><b>{decoderResult.outputMean.toFixed(4)}</b></div>
            <p className="fineprint">The preview is decoded from synthetic latents, not your selected photo. This validates the decoder graph and its 512×512 output only. The UNet and full image-to-image pipeline remain untested.</p>
            <button className="modelButton secondary" onClick={startVaeDecoderTest} disabled={modelBusy || textBusy}>Run decoder again from cache</button>
          </div>
        )}
        {decoderError && <div className="notice"><AlertTriangle size={17}/><span>{decoderError}</span></div>}
      </section>
      <section className="device modelTest">
        <div className="deviceTitle"><Cpu size={17}/> FOURTH MODEL TEST · UNET</div>
        <p className="modelIntro">This is the largest component: SD-Turbo UNet, approximately 1.73 GB. The test checks browser storage, downloads and verifies the model, then attempts to create a WebGPU session and read its graph signatures. It does not run image generation.</p>
        <div className="statusRow"><span>Model component</span><b>UNet · FP16 weights</b></div>
        <div className="statusRow"><span>Download size</span><b>1,733.1 MB (1.61 GiB)</b></div>
        <div className="statusRow"><span>Operation</span><b>WebGPU session load only</b></div>
        <p className="fineprint">High risk of Chrome tab termination or device memory pressure. Close other apps and tabs, keep the phone cool and plugged in, and ensure substantial free storage. The test is manual; nothing downloads until you press the button. If the tab closes, treat that as a failed memory-feasibility result.</p>
        {!unetBusy && !unetResult && (
          <button className="modelButton" onClick={startUnetLoadTest} disabled={!device?.deviceCreated || modelBusy || textBusy || decoderBusy}>
            <Zap size={16}/> Download and test UNet · 1.73 GB
          </button>
        )}
        {unetBusy && (
          <div className="modelProgress">
            <div className="progressHeading">
              <span>{unetProgress?.phase === 'storage' ? 'Checking browser storage…' : unetProgress?.phase === 'download' ? 'Downloading UNet…' : unetProgress?.phase === 'verify' ? 'Verifying SHA-256…' : 'Creating WebGPU session…'}</span>
              <b>{unetProgress?.phase === 'download' ? Math.min(100, Math.round(((unetProgress?.loaded ?? 0) / 1733131719) * 100)) + '%' : unetProgress?.phase === 'storage' ? 'Check' : unetProgress?.phase === 'verify' ? 'Verify' : 'Load'}</b>
            </div>
            <div className="progressTrack"><div style={{ width: Math.min(100, Math.round(((unetProgress?.loaded ?? 0) / 1733131719) * 100)) + '%' }}/></div>
            {unetProgress?.phase === 'download' && <div className="progressMeta">{formatMb(unetProgress.loaded)} / 1,733.1 MB</div>}
            {unetProgress?.phase === 'download' || unetProgress?.phase === 'storage'
              ? <button className="cancelButton" onClick={cancelUnetDownload}><Ban size={14}/> Cancel</button>
              : <div className="progressMeta">Keep this tab open. Verification and GPU session creation may take several minutes.</div>}
          </div>
        )}
        {unetResult && (
          <div className="modelSuccess">
            <strong>UNet WebGPU session loaded successfully</strong>
            <div className="statusRow"><span>Source</span><b>{unetResult.cached ? 'Verified local cache' : 'Downloaded and verified'}</b></div>
            <div className="statusRow"><span>Load test duration</span><b>{(unetResult.elapsedMs / 1000).toFixed(1)} seconds</b></div>
            <div className="statusRow"><span>ONNX inputs</span><b>{unetResult.inputNames.join(', ')}</b></div>
            <div className="statusRow"><span>ONNX outputs</span><b>{unetResult.outputNames.join(', ')}</b></div>
            {unetResult.inputMetadata.map((item, index) => <div className="statusRow" key={'ui' + index}><span>Input signature {index + 1}</span><b>{item}</b></div>)}
            {unetResult.outputMetadata.map((item, index) => <div className="statusRow" key={'uo' + index}><span>Output signature {index + 1}</span><b>{item}</b></div>)}
            <p className="fineprint">The model loaded and its graph was inspected. No UNet inference has been run yet. The session was released after inspection.</p>
          </div>
        )}
        {unetError && <div className="notice"><AlertTriangle size={17}/><span>{unetError}</span></div>}
      </section>
      <footer>Experimental prototype · No cloud inference · No photo or prompt upload · Model download only after explicit action</footer>
    </main>
  )
}
