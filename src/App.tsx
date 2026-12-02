import { useEffect, useRef, useState } from 'react'
import { ImagePlus, ShieldCheck, AlertTriangle, X, Cpu, Smartphone, Zap } from 'lucide-react'
import { inspectDevice } from './ai'
import type { DeviceReport } from './ai'

export default function App() {
  const [prompt, setPrompt] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const [imageName, setImageName] = useState('')
  const [device, setDevice] = useState<DeviceReport | null>(null)
  const [message, setMessage] = useState('')
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inspectDevice().then(setDevice).catch(error => {
      setMessage(error instanceof Error ? error.message : 'Device check failed.')
    })
  }, [])

  function chooseFile(file?: File) {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setMessage('Choose a valid image file.')
      return
    }
    if (preview) URL.revokeObjectURL(preview)
    setPreview(URL.createObjectURL(file))
    setImageName(file.name)
    setMessage('')
  }

  function clearImage() {
    if (preview) URL.revokeObjectURL(preview)
    setPreview(null)
    setImageName('')
    if (fileRef.current) fileRef.current.value = ''
  }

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
        <p>Select a photo, describe the edit, and eventually run the model on this device. This build checks GPU readiness; image generation is not connected yet.</p>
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
        <textarea
          id="prompt"
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          placeholder="Example: Change the background to a quiet beach at sunset. Keep the person, face and pose unchanged."
          rows={5}
        />
        <div className="promptHint">The prompt is collected for the future image-editing test. It is not sent anywhere.</div>

        <button className="generate" disabled={!preview || !prompt.trim()} onClick={() => setMessage('The image-editing model is not connected in this build. The next milestone is to integrate and benchmark a compatible on-device model.')}>
          <Zap size={17}/> Model not connected yet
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
            <div className="statusRow"><span>Browser memory estimate</span><b>{device.memoryGb ? `${device.memoryGb} GB (approx.)` : 'Not reported'}</b></div>
            <p className="fineprint"><Smartphone size={13}/> These checks confirm browser access to a GPU device, not that a large image model will fit or run reliably. This phone currently needs Chrome's experimental Unsafe WebGPU flag for the test. Do not treat that flag as a production requirement. Model loading and generation still need a separate test.</p>
          </>
        )}
      </section>
      <footer>Experimental prototype · Selected photos and prompts remain in this browser. No AI inference is active in this build.</footer>
    </main>
  )
}
