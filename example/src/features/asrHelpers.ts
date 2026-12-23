// Speech-to-text helpers for the ASR screen.

export type AudioSegment = { start: number; end: number }

/**
 * Cut `nSamples` of audio into segments of at most `maxSeconds`, for models
 * that take one segment per request (getASRCapabilities().maxSegmentSeconds).
 * Each cut is placed at the quietest 100 ms window of the last `searchSeconds`
 * before the limit, so it falls between words rather than inside one.
 * maxSeconds <= 0: one segment.
 */
export const splitAudio = (
  pcm: Float32Array,
  sampleRate: number,
  maxSeconds: number,
  searchSeconds = 5,
): AudioSegment[] => {
  const n = pcm.length
  const maxLen = Math.floor(maxSeconds * sampleRate)
  if (maxSeconds <= 0 || n <= maxLen) return [{ start: 0, end: n }]

  const search = Math.min(Math.floor(searchSeconds * sampleRate), maxLen - 1)
  const win = Math.max(1, Math.floor(sampleRate / 10))
  const segments: AudioSegment[] = []
  let start = 0
  while (n - start > maxLen) {
    const s0 = start + maxLen - search
    const s1 = start + maxLen
    let cut = s1
    let minEnergy = Infinity
    for (let i = s0; i + win <= s1; i += win) {
      let energy = 0
      for (let j = i; j < i + win; j += 1) energy += pcm[j]! * pcm[j]!
      if (energy < minEnergy) {
        minEnergy = energy
        cut = i + Math.floor(win / 2)
      }
    }
    segments.push({ start, end: cut })
    start = cut
  }
  segments.push({ start, end: n })
  return segments
}

/** Join the transcripts of consecutive segments. */
export const joinTranscripts = (parts: string[]): string =>
  parts
    .map((part) => part.trim())
    .filter(Boolean)
    .join(' ')
