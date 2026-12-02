import { useEffect, useRef, useState } from 'react'
import { ImagePlus, Sparkles, Download, Cpu, ShieldCheck, AlertTriangle, X, WandSparkles } from 'lucide-react'
import { inspectDevice, generateImage } from './ai'
import type { DeviceReport } from './ai'

type Mode = 'text-to-image' | 'image-to-image'

export default function App() {
  const [mode, setMode] = useState<Mode>('text-to-image')
  const [prompt, setPrompt] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const [imageBlob, setImageBlob] = useState<Blob | undefined>()
  const [device, setDevice] = useState<DeviceReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [output, setOutput] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    inspectDevice().then(setDevice)
  }, [])

  function chooseFile(file?: File) {
    if (!file) return
    if (!file.type.startsWith('image/')) {
      setMessage('Choose an image file.')
      return
    }
    if (preview) URL.revokeObjectURL(preview)
    const url = URL.createObjectURL(file)
    setPreview(url)
    setImageBlob(file)
    setMode('image-to-image')
    setMessage('')
    setOutput(null)
  }

  function clearImage() {
    if (preview) URL.revokeObjectURL(preview)
    setPreview(null)
    setImageBlob(undefined)
    if (fileRef.current) fileRef.current.value = ''
  }

  async function run() {
    if (!prompt.trim()) {
      setMessage('Enter a description first.')
      return
    }
    if (mode === 'image-to-image' && !imageBlob) {
      setMessage('Choose a reference image first.')
      return
    }
    setBusy(true)
    setMessage('')
    try {
      const result = await generateImage({
        prompt: prompt.trim(),
        image: imageBlob,
        mode
      })
      setOutput(result.imageUrl)
      setMessage(result.note)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Generation failed.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="shell">
      <header className="topbar">
        <div className="brandmark"><WandSparkles size={19} /></div>
        <div>
          <div className="brand">LOCAL IMAGE STUDIO</div>
          <div className="subbrand">Browser-based AI prototype</div>
        </div>
        <span className="privacy"><ShieldCheck size={14}/> On-device design</span>
      </header>

      <section className="intro">
        <div className="eyebrow">IMAGE CREATION</div>
        <h1>Make an image.<br/><span>Shape it with words.</span></h1>
        <p>Choose a reference image or describe what you want to create.</p>
      </section>

      <section className="workspace">
        <div className="tabs">
          <button className={mode === 'text-to-image' ? 'tab active' : 'tab'} onClick={() => { setMode('text-to-image'); setMessage(''); }}>
            <Sparkles size={16}/> Create from words
          </button>
          <button className={mode === 'image-to-image' ? 'tab active' : 'tab'} onClick={() => { setMode('image-to-image'); setMessage(''); }}>
            <ImagePlus size={16}/> Edit a reference
          </button>
        </div>

        {mode === 'image-to-image' && (
          <div className="uploadArea">
            {preview ? (
              <div className="previewWrap">
                <img src={preview} alt="Reference preview"/>
                <button className="remove" onClick={clearImage} aria-label="Remove image"><X size={16}/></button>
              </div>
            ) : (
              <button className="uploadButton" onClick={() => fileRef.current?.click()}>
                <ImagePlus size={25}/>
                <strong>Choose a reference image</strong>
                <span>JPG, PNG or WebP</span>
              </button>
            )}
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={e => chooseFile(e.target.files?.[0])}/>
            {preview && <button className="changeImage" onClick={() => fileRef.current?.click()}>Change image</button>}
          </div>
        )}

        <label className="fieldLabel" htmlFor="prompt">DESCRIBE THE RESULT</label>
        <textarea
          id="prompt"
          value={prompt}
          onChange={e => setPrompt(e.target.value)}
          placeholder={mode === 'text-to-image'
            ? 'A cinematic portrait at golden hour, natural skin texture, shallow depth of field...'
            : 'Give this photo cinematic lighting while keeping the person and composition recognisable...'}
          rows={5}
        />
        <div className="promptHint">Be specific about lighting, mood, setting, style and composition.</div>

        <button className="generate" onClick={run} disabled={busy}>
          <Sparkles size={17}/>{busy ? 'Preparing…' : 'Generate image'}
        </button>

        {message && <div className="notice"><AlertTriangle size={17}/><span>{message}</span></div>}

        {output && (
          <div className="result">
            <div className="fieldLabel">RESULT</div>
            <img src={output} alt="Generated result"/>
            <a className="download" href={output} download="generated-image.png"><Download size={16}/> Download image</a>
          </div>
        )}
      </section>

      <section className="device">
        <div className="deviceTitle"><Cpu size={17}/> DEVICE CHECK</div>
        {!device ? <p>Checking browser capabilities…</p> : (
          <>
            <div className="statusRow"><span>WebGPU detected</span><b className={device.webgpu ? 'good' : 'bad'}>{device.webgpu ? 'Available' : 'Not detected'}</b></div>
            <div className="statusRow"><span>Secure context</span><b className={device.secureContext ? 'good' : 'bad'}>{device.secureContext ? 'Yes' : 'No'}</b></div>
            <div className="statusRow"><span>Logical CPU cores</span><b>{device.cores ?? 'Not reported'}</b></div>
            <div className="statusRow"><span>Browser memory estimate</span><b>{device.memoryGb ? `${device.memoryGb} GB (approx.)` : 'Not reported'}</b></div>
            <p className="fineprint">Browser capability detection is not a benchmark. WebGPU availability does not guarantee that a diffusion model will fit or run reliably.</p>
          </>
        )}
      </section>
      <footer>Prototype · No image is uploaded by this starter. AI generation is not connected yet.</footer>
    </main>
  )
}
