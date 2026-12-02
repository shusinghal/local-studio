const VOCAB_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/tokenizer/vocab.json'
const MERGES_URL = 'https://huggingface.co/johannes-kaindl/local-image-generator-models/resolve/main/sd-turbo/tokenizer/merges.txt'
const CACHE_NAME = 'local-image-studio-sd-turbo-test-v1'
const VOCAB_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-tokenizer/vocab-e089ad92')
const MERGES_KEY = new Request('https://local-image-studio.invalid/assets/sd-turbo-tokenizer/merges-9fd691f7')
const VOCAB_BYTES = 1059962
const MERGES_BYTES = 524619
const VOCAB_SHA256 = 'e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349'
const MERGES_SHA256 = '9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a'

function hex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), value => value.toString(16).padStart(2, '0')).join('')
}

async function verifiedAsset(url: string, key: Request, size: number, sha: string, signal: AbortSignal): Promise<string> {
  const cache = await caches.open(CACHE_NAME)
  let response = await cache.match(key)
  if (!response) {
    response = await fetch(url, { mode: 'cors', signal })
    if (!response.ok) throw new Error('Tokenizer asset download failed (HTTP ' + response.status + ').')
    const bytes = await response.arrayBuffer()
    if (bytes.byteLength !== size) throw new Error('Tokenizer asset size mismatch.')
    if (hex(await crypto.subtle.digest('SHA-256', bytes)) !== sha) throw new Error('Tokenizer asset checksum mismatch.')
    response = new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } })
    try { await cache.put(key, response.clone()) } catch (error) {
      console.warn('Could not cache tokenizer asset:', error)
    }
  }
  const bytes = await response.arrayBuffer()
  if (bytes.byteLength !== size || hex(await crypto.subtle.digest('SHA-256', bytes)) !== sha) {
    await cache.delete(key)
    throw new Error('Cached tokenizer asset failed verification. Run the test again to download a clean copy.')
  }
  return new TextDecoder().decode(bytes)
}

function makeByteEncoder(): Map<number, string> {
  const bytes: number[] = []
  for (let i = 33; i <= 126; i++) bytes.push(i)
  for (let i = 161; i <= 172; i++) bytes.push(i)
  for (let i = 174; i <= 255; i++) bytes.push(i)
  const codepoints = [...bytes]
  let extra = 0
  for (let i = 0; i < 256; i++) {
    if (!bytes.includes(i)) {
      bytes.push(i)
      codepoints.push(256 + extra)
      extra++
    }
  }
  return new Map(bytes.map((byte, index) => [byte, String.fromCodePoint(codepoints[index])]))
}

function getPairs(word: string[]): Array<[string, string]> {
  const pairs: Array<[string, string]> = []
  for (let i = 0; i < word.length - 1; i++) pairs.push([word[i], word[i + 1]])
  return pairs
}

export class ClipTokenizer {
  private readonly vocab: Record<string, number>
  private readonly ranks = new Map<string, number>()
  private readonly byteEncoder = makeByteEncoder()
  private readonly cache = new Map<string, string[]>()
  private readonly pattern = /'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+/giu

  constructor(vocabText: string, mergesText: string) {
    this.vocab = JSON.parse(vocabText) as Record<string, number>
    const merges = mergesText.split(/\\r?\\n/).slice(1).filter(Boolean)
    merges.forEach((line, index) => {
      const parts = line.split(' ')
      if (parts.length === 2) this.ranks.set(parts[0] + '\\u0000' + parts[1], index)
    })
    if (this.vocab['<|startoftext|>'] !== 49406 || this.vocab['<|endoftext|>'] !== 49407) {
      throw new Error('Tokenizer special-token IDs do not match the SD-Turbo text encoder.')
    }
  }

  private bpe(token: string): string[] {
    const cached = this.cache.get(token)
    if (cached) return cached
    const chars = Array.from(token)
    if (chars.length === 0) return []
    let word = chars.map((char, index) => index === chars.length - 1 ? char + '</w>' : char)
    while (word.length > 1) {
      const pairs = getPairs(word)
      let best: [string, string] | null = null
      let bestRank = Number.POSITIVE_INFINITY
      for (const pair of pairs) {
        const rank = this.ranks.get(pair[0] + '\\u0000' + pair[1])
        if (rank !== undefined && rank < bestRank) {
          best = pair
          bestRank = rank
        }
      }
      if (!best) break
      const merged: string[] = []
      let i = 0
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === best[0] && word[i + 1] === best[1]) {
          merged.push(word[i] + word[i + 1])
          i += 2
        } else {
          merged.push(word[i])
          i++
        }
      }
      word = merged
    }
    this.cache.set(token, word)
    return word
  }

  encode(text: string): bigint[] {
    const normalized = text.trim().replace(/\\s+/g, ' ').toLowerCase()
    const ids: bigint[] = [49406n]
    const pieces = normalized.match(this.pattern) ?? []
    for (const piece of pieces) {
      const bytes = new TextEncoder().encode(piece)
      let encoded = ''
      for (const byte of bytes) encoded += this.byteEncoder.get(byte)
      for (const token of this.bpe(encoded)) {
        const id = this.vocab[token]
        if (id === undefined) throw new Error('Tokenizer vocabulary is missing token: ' + token)
        ids.push(BigInt(id))
        if (ids.length >= 76) break
      }
      if (ids.length >= 76) break
    }
    ids.push(49407n)
    while (ids.length < 77) ids.push(49407n)
    return ids.slice(0, 77)
  }
}

export async function loadClipTokenizer(signal: AbortSignal): Promise<ClipTokenizer> {
  const [vocab, merges] = await Promise.all([
    verifiedAsset(VOCAB_URL, VOCAB_KEY, VOCAB_BYTES, VOCAB_SHA256, signal),
    verifiedAsset(MERGES_URL, MERGES_KEY, MERGES_BYTES, MERGES_SHA256, signal)
  ])
  return new ClipTokenizer(vocab, merges)
}
