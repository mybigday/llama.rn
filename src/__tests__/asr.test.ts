import { NativeModules } from 'react-native'
import { initLlama, LlamaContext } from '..'

jest.mock('..', () => require('../../jest/mock'))

// Grab the JSI mocks before initLlama's installJsi() moves them off global.
let mockGetFormattedChat: jest.Mock
let mockGetASRPrompt: jest.Mock
let ctx: LlamaContext

beforeAll(async () => {
  await NativeModules.RNLlama.install()
  const g = global as typeof globalThis & {
    llamaGetFormattedChat: jest.Mock
    llamaGetASRPrompt: jest.Mock
  }
  mockGetFormattedChat = g.llamaGetFormattedChat
  mockGetASRPrompt = g.llamaGetASRPrompt
  ctx = await initLlama({ model: 'x.gguf' })
})

beforeEach(() => {
  mockGetFormattedChat.mockClear()
  mockGetASRPrompt.mockClear()
  mockGetFormattedChat.mockResolvedValueOnce({
    prompt: '<prompt>',
    chat_format: 7,
    chat_parser: 'parser',
    generation_prompt: '<gen>',
    additional_stops: ['<stop>'],
  })
})

it('builds the chat from the native preset and returns completionParams', async () => {
  mockGetASRPrompt.mockResolvedValueOnce({
    system: '<|verbatim|><|en|>',
    user: '',
    media_first: true,
  })
  const f = await ctx.getFormattedASRCompletion({
    audio: 'file:///a/b.wav',
    language: 'en',
    prompt: 'Kennedy',
  })

  const [, audio, opts] = mockGetASRPrompt.mock.calls[0]
  expect(audio).toBe('/a/b.wav')
  expect(opts).toEqual({ language: 'en', prompt: 'Kennedy' })

  const [, messages, , chatOpts] = mockGetFormattedChat.mock.calls[0]
  expect(JSON.parse(messages)).toEqual([
    { role: 'system', content: '<|verbatim|><|en|>' },
    { role: 'user', content: [{ type: 'text', text: '<__media__>' }] },
  ])
  expect(chatOpts.reasoning_format).toBe('auto')

  expect(f.prompt).toBe('<prompt>')
  expect(f.media_paths).toEqual(['/a/b.wav'])
  expect(f.completionParams).toMatchObject({
    prompt: '<prompt>',
    media_paths: ['/a/b.wav'],
    chat_format: 7,
    chat_parser: 'parser',
    generation_prompt: '<gen>',
    stop: ['<stop>'],
    reasoning_format: 'auto',
  })
})

it('puts the instruction before the audio unless the preset says media_first', async () => {
  await ctx.getFormattedASRCompletion({ audio: 'data:audio/wav;base64,AAAA' })
  const [, messages] = mockGetFormattedChat.mock.calls[0]
  expect(JSON.parse(messages)).toEqual([
    {
      role: 'user',
      content: [
        { type: 'text', text: 'Transcribe the audio.' },
        { type: 'text', text: '<__media__>' },
      ],
    },
  ])
})

it('reports ASR capabilities', async () => {
  expect(await ctx.getASRCapabilities()).toEqual({
    encoderDecoder: false,
    maxSegmentSeconds: 0,
  })
})
