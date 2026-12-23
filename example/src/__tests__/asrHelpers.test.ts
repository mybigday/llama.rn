import { joinTranscripts, splitAudio } from '../features/asrHelpers'

const SR = 1000

// Loud audio with silent gaps at the given seconds (100 ms each).
const audio = (seconds: number, gaps: number[] = []) => {
  const pcm = new Float32Array(seconds * SR).fill(0.5)
  gaps.forEach((at) => pcm.fill(0, at * SR, at * SR + SR / 10))
  return pcm
}

describe('splitAudio', () => {
  it('keeps short audio and unlimited models in one segment', () => {
    expect(splitAudio(audio(30), SR, 35)).toEqual([{ start: 0, end: 30 * SR }])
    expect(splitAudio(audio(100), SR, 0)).toEqual([{ start: 0, end: 100 * SR }])
  })

  it('cuts at the quietest window before the limit', () => {
    const segments = splitAudio(audio(50, [32]), SR, 35)
    expect(segments).toHaveLength(2)
    expect(segments[0]!.start).toBe(0)
    expect(segments[0]!.end).toBeGreaterThanOrEqual(32 * SR)
    expect(segments[0]!.end).toBeLessThanOrEqual(32 * SR + SR / 10)
    expect(segments[1]!.end).toBe(50 * SR)
  })

  it('never makes a segment longer than the limit', () => {
    const segments = splitAudio(audio(200), SR, 35)
    segments.forEach(({ start, end }) => {
      expect(end - start).toBeLessThanOrEqual(35 * SR)
      expect(end).toBeGreaterThan(start)
    })
    expect(segments[0]!.start).toBe(0)
    expect(segments[segments.length - 1]!.end).toBe(200 * SR)
    segments.slice(1).forEach((s, i) => expect(s.start).toBe(segments[i]!.end))
  })
})

describe('joinTranscripts', () => {
  it('trims each part and skips empty ones', () => {
    expect(joinTranscripts([' And so,', '', ' ask not. '])).toBe(
      'And so, ask not.',
    )
  })
})
