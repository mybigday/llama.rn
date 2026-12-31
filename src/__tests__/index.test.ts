import { NativeModules } from 'react-native'
import { initLlama, releaseAllLlama } from '..'
import type {
  JinjaFormattedChatResult,
  NativeCompletionResult,
  TokenData,
} from '..'

jest.mock('..', () => require('../../jest/mock'))

Math.random = () => 0.5

let llamaCompletionMock: jest.Mock
let llamaQueueCompletionMock: jest.Mock

beforeAll(async () => {
  await NativeModules.RNLlama.install()
  const mocks = global as typeof globalThis & {
    llamaCompletion: jest.Mock
    llamaQueueCompletion: jest.Mock
  }
  llamaCompletionMock = mocks.llamaCompletion
  llamaQueueCompletionMock = mocks.llamaQueueCompletion
})

test('LoRA and speculative inputs are passed through', async () => {
  await NativeModules.RNLlama.install()
  const mocks = global as typeof globalThis & {
    llamaInitContext: jest.Mock
    llamaApplyLoraAdapters: jest.Mock
    llamaCompletion: jest.Mock
    llamaQueueCompletion: jest.Mock
  }
  const {
    llamaInitContext,
    llamaApplyLoraAdapters,
    llamaCompletion,
    llamaQueueCompletion,
  } = mocks

  const context = await initLlama({
    model: 'test.gguf',
    model_draft: 'file:///draft-top.gguf',
    lora: 'file:///adapter-a.gguf',
    lora_scaled: 0.25,
    lora_list: [
      { path: 'file:///adapter-a.gguf', scaled: 0.75 },
      { path: 'file:///adapter-b.gguf', scaled: 0.5 },
    ],
    speculative: {
      enabled: true,
      draft: {
        model: 'file:///draft-nested.gguf',
        n_max: 4,
        p_min: 0.6,
      },
    },
    spec_draft_n_min: 1,
  })

  const initParams = llamaInitContext.mock.calls.at(-1)?.[1]
  expect(initParams).toEqual(
    expect.objectContaining({
      lora_list: [
        { path: '/adapter-a.gguf', scaled: 0.75 },
        { path: '/adapter-b.gguf', scaled: 0.5 },
      ],
      model_draft: '/draft-top.gguf',
      speculative: {
        enabled: true,
        draft: {
          model: '/draft-nested.gguf',
          n_max: 4,
          p_min: 0.6,
        },
      },
      spec_draft_n_min: 1,
    }),
  )
  expect(initParams).not.toHaveProperty('lora')

  await context.completion({
    prompt: 'Test',
    speculative: false,
  })

  expect(llamaCompletion.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      speculative: false,
    }),
  )

  const queued = await context.parallel.completion({
    prompt: 'Parallel',
    speculative: {
      type: 'draft-mtp',
      n_max: 4,
    },
    spec_draft_n_min: 1,
  })
  const queuedResult = await queued.promise

  expect(llamaQueueCompletion.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      speculative: {
        type: 'draft-mtp',
        n_max: 4,
      },
      spec_draft_n_min: 1,
      emit_partial_completion: true,
    }),
  )
  expect(queuedResult).toEqual(
    expect.objectContaining({
      draft_tokens: 0,
      draft_tokens_accepted: 0,
    }),
  )

  const delayedResult = {
    ...queuedResult,
    text: 'final',
    content: 'final',
    draft_tokens: 2,
    draft_tokens_accepted: 1,
  }
  llamaQueueCompletion.mockImplementationOnce(
    async (_ctx, _params, onToken, onComplete) => {
      onToken({ token: 'partial', content: 'partial' }, 4242)
      setTimeout(() => onComplete(delayedResult), 10)
      return { requestId: 4242 }
    },
  )

  const delayed = await context.parallel.completion({ prompt: 'Delayed' })
  let resolvedFromToken = false
  const delayedResolution = delayed.promise.then((value) => {
    resolvedFromToken = true
    return value
  })
  await Promise.resolve()
  expect(resolvedFromToken).toBe(false)
  await expect(delayedResolution).resolves.toEqual(delayedResult)

  await context.applyLoraAdapters([
    { path: 'file:///adapter-b.gguf', scaled: 0.5 },
    { path: 'file:///adapter-b.gguf', scaled: 1.0 },
    { path: '/adapter-c.gguf' },
  ])

  expect(llamaApplyLoraAdapters).toHaveBeenLastCalledWith(context.id, [
    { path: '/adapter-b.gguf', scaled: 1.0 },
    { path: '/adapter-c.gguf', scaled: undefined },
  ])

  await context.release()
})

test('Mock', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })
  expect(context.id).toBeGreaterThanOrEqual(0)
  const events: TokenData[] = []
  const completionResult = await context.completion({
    prompt: 'Test',
  }, data => {
    events.push(data)
  })
  expect(events).toMatchSnapshot()
  expect(completionResult).toMatchSnapshot('completion result')

  expect(await context.bench(512, 128, 1, 3)).toMatchSnapshot('bench')

  await context.initMultimodal({
    path: 'mmproj-test.gguf',
  })
  expect(await context.isMultimodalEnabled()).toBe(true)

  await context.releaseMultimodal()
  expect(await context.isMultimodalEnabled()).toBe(false)

  await context.initVocoder({
    path: 'vocoder-test.gguf',
  })
  expect(await context.isVocoderEnabled()).toBe(true)

  expect(
    await context.getFormattedAudioCompletion({ prompt: 'Hello world' }),
  ).toHaveProperty('prompt')

  await context.releaseVocoder()
  expect(await context.isVocoderEnabled()).toBe(false)

  await context.release()
  await releaseAllLlama()
})

test('message completion passes response_format through chat formatting', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })
  const getFormattedChat = jest.spyOn(context, 'getFormattedChat')
  const formattedResult: JinjaFormattedChatResult = {
    type: 'jinja',
    prompt: 'formatted prompt',
    grammar: 'root ::= "{}"',
    has_media: false,
    media_paths: [],
  }
  getFormattedChat.mockResolvedValueOnce(formattedResult)

  const schema = {
    type: 'object',
    properties: {
      title: { type: 'string' },
    },
    required: ['title'],
  }

  await context.completion({
    messages: [{ role: 'user', content: 'Extract a title' }],
    response_format: {
      type: 'json_schema',
      json_schema: {
        strict: true,
        schema,
      },
    },
  })

  expect(getFormattedChat).toHaveBeenLastCalledWith(
    [{ role: 'user', content: 'Extract a title' }],
    undefined,
    expect.objectContaining({
      response_format: {
        type: 'json_schema',
        json_schema: {
          strict: true,
          schema,
        },
      },
    }),
  )

  expect(llamaCompletionMock.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      grammar: 'root ::= "{}"',
      grammar_from_chat_template: true,
    }),
  )

  await context.release()
  getFormattedChat.mockRestore()
})

test('a grammar written by the caller is not marked as the chat template one', async () => {
  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 2,
  })
  const getFormattedChat = jest.spyOn(context, 'getFormattedChat')
  const formattedResult: JinjaFormattedChatResult = {
    type: 'jinja',
    prompt: 'formatted prompt',
    grammar: '',
    grammar_from_chat_template: false,
    generation_prompt: '<|im_start|>assistant\n',
    has_media: false,
    media_paths: [],
  }
  const params = {
    messages: [{ role: 'user' as const, content: 'Say yes or no' }],
    grammar: 'root ::= "yes" | "no"',
    grammar_from_chat_template: true,
  }

  getFormattedChat.mockResolvedValueOnce(formattedResult)
  await context.completion(params)
  expect(llamaCompletionMock.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      grammar: 'root ::= "yes" | "no"',
      grammar_from_chat_template: false,
    }),
  )

  getFormattedChat.mockResolvedValueOnce(formattedResult)
  const request = await context.parallel.completion(params)
  await request.promise
  expect(llamaQueueCompletionMock.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      grammar: 'root ::= "yes" | "no"',
      grammar_from_chat_template: false,
    }),
  )

  await context.release()
  getFormattedChat.mockRestore()
})

test('a formatted chat can be passed on to a completion as it is', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })
  const getFormattedChat = jest.spyOn(context, 'getFormattedChat')
  const formattedResult: JinjaFormattedChatResult = {
    type: 'jinja',
    prompt: 'formatted prompt',
    grammar: 'root ::= "{}"',
    grammar_from_chat_template: true,
    generation_prompt: '<|im_start|>assistant\n',
    has_media: false,
    media_paths: [],
  }
  getFormattedChat.mockResolvedValueOnce(formattedResult)

  const formatted = (await context.getFormattedChat(
    [{ role: 'user', content: 'Extract a title' }],
    null,
    { jinja: true },
  )) as JinjaFormattedChatResult
  await context.completion({
    prompt: formatted.prompt,
    grammar: formatted.grammar,
    grammar_from_chat_template: formatted.grammar_from_chat_template,
    generation_prompt: formatted.generation_prompt,
  })

  expect(llamaCompletionMock.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      prompt: 'formatted prompt',
      grammar: 'root ::= "{}"',
      grammar_from_chat_template: true,
      generation_prompt: '<|im_start|>assistant\n',
    }),
  )

  await context.release()
  getFormattedChat.mockRestore()
})

test('parallel message completion passes response_format through chat formatting', async () => {
  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 2,
  })
  const getFormattedChat = jest.spyOn(context, 'getFormattedChat')
  const formattedResult: JinjaFormattedChatResult = {
    type: 'jinja',
    prompt: 'formatted prompt',
    grammar: 'root ::= "{}"',
    has_media: false,
    media_paths: [],
  }
  getFormattedChat.mockResolvedValueOnce(formattedResult)

  const schema = {
    type: 'object',
    properties: {
      title: { type: 'string' },
    },
    required: ['title'],
  }

  const request = await context.parallel.completion({
    messages: [{ role: 'user', content: 'Extract a title' }],
    response_format: {
      type: 'json_schema',
      json_schema: {
        strict: true,
        schema,
      },
    },
  })

  await request.promise

  expect(getFormattedChat).toHaveBeenLastCalledWith(
    [{ role: 'user', content: 'Extract a title' }],
    undefined,
    expect.objectContaining({
      response_format: {
        type: 'json_schema',
        json_schema: {
          strict: true,
          schema,
        },
      },
    }),
  )

  expect(llamaQueueCompletionMock.mock.calls.at(-1)?.[1]).toEqual(
    expect.objectContaining({
      grammar: 'root ::= "{}"',
      grammar_from_chat_template: true,
    }),
  )

  await context.release()
  getFormattedChat.mockRestore()
})

test('Parallel APIs - completion', async () => {
  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 4,
  })

  // Enable parallel mode
  await context.parallel.enable({ n_parallel: 2 })

  // Queue a completion
  const tokens: TokenData[] = []
  const { requestId, promise, stop } = await context.parallel.completion(
    { prompt: 'Hello' },
    (_reqId, data) => {
      tokens.push(data)
    },
  )

  expect(typeof requestId).toBe('number')
  expect(typeof stop).toBe('function')

  // Wait for completion
  const result = await promise
  expect(result).toMatchSnapshot('parallel completion result')
  expect(tokens.length).toBeGreaterThan(0)
  expect(tokens).toMatchSnapshot('parallel completion tokens')

  await context.release()
})

test('Parallel APIs - multiple completions', async () => {
  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 4,
  })

  await context.parallel.enable({ n_parallel: 3 })

  // Queue multiple completions in parallel
  const req1 = await context.parallel.completion({ prompt: 'First' })
  const req2 = await context.parallel.completion({ prompt: 'Second' })
  const req3 = await context.parallel.completion({ prompt: 'Third' })

  expect(req1.requestId).not.toBe(req2.requestId)
  expect(req2.requestId).not.toBe(req3.requestId)

  // Wait for all to complete
  const [result1, result2, result3] = await Promise.all([
    req1.promise,
    req2.promise,
    req3.promise,
  ])

  expect(result1).toHaveProperty('text')
  expect(result2).toHaveProperty('text')
  expect(result3).toHaveProperty('text')

  await context.release()
})

test('Parallel APIs - completion with stop settles the result once', async () => {
  const queueCompletionImplementation =
    llamaQueueCompletionMock.getMockImplementation()
  if (!queueCompletionImplementation) {
    throw new Error('llamaQueueCompletion mock is not configured')
  }
  const completedResults: NativeCompletionResult[] = []
  llamaQueueCompletionMock.mockImplementationOnce(
    async (contextId, params, onToken, onComplete) =>
      queueCompletionImplementation(
        contextId,
        params,
        onToken,
        (result: NativeCompletionResult) => {
          completedResults.push(result)
          onComplete(result)
        },
      ),
  )

  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 2,
  })

  await context.parallel.enable()

  const { requestId, promise, stop } = await context.parallel.completion({
    prompt: 'Test',
  })

  expect(typeof requestId).toBe('number')

  await stop()
  const result = await promise

  expect(result).toEqual(
    expect.objectContaining({
      chat_format: 0,
      content: '*giggles*',
      context_full: false,
      draft_tokens: 0,
      draft_tokens_accepted: 0,
      incomplete: false,
      interrupted: true,
      n_decoded: 6,
      requestId,
      stopped_eos: false,
      stopped_limit: false,
      stopped_word: false,
      stopping_word: '',
      text: '*giggles*',
      tokens_cached: 54,
      tokens_evaluated: 15,
      tokens_predicted: 6,
      truncated: false,
      timings: expect.objectContaining({
        cache_n: 54,
        predicted_n: 6,
        prompt_n: 5,
      }),
    }),
  )
  expect(result.completion_probabilities).toHaveLength(5)
  expect(result.audio_tokens).toHaveLength(11)

  // Repeated cancellation must not invoke the terminal callback again.
  await stop()
  await new Promise<void>((resolve) => {
    setTimeout(resolve, 0)
  })
  expect(completedResults).toEqual([result])

  await context.release()
})

test('Parallel APIs - stopping a completed request does not complete it twice', async () => {
  const queueCompletionImplementation =
    llamaQueueCompletionMock.getMockImplementation()
  if (!queueCompletionImplementation) {
    throw new Error('llamaQueueCompletion mock is not configured')
  }
  const completedResults: NativeCompletionResult[] = []
  llamaQueueCompletionMock.mockImplementationOnce(
    async (contextId, params, onToken, onComplete) =>
      queueCompletionImplementation(
        contextId,
        params,
        onToken,
        (result: NativeCompletionResult) => {
          completedResults.push(result)
          onComplete(result)
        },
      ),
  )

  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 2,
  })
  const request = await context.parallel.completion({ prompt: 'Test' })
  const result = await request.promise

  expect(result).toEqual(
    expect.objectContaining({
      stopped_eos: true,
      text: '*giggles*',
    }),
  )

  await request.stop()
  await new Promise<void>((resolve) => {
    setTimeout(resolve, 0)
  })
  expect(completedResults).toEqual([result])

  await context.release()
})

test('Parallel APIs - embedding', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })

  const { requestId, promise } = await context.parallel.embedding('Test text')

  expect(typeof requestId).toBe('number')

  const result = await promise
  expect(result).toHaveProperty('embedding')
  expect(Array.isArray(result.embedding)).toBe(true)
  expect(result.embedding.length).toBe(768)

  await context.release()
})

test('Parallel APIs - multiple embeddings', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })

  // Queue multiple embeddings in parallel
  const req1 = await context.parallel.embedding('First text')
  const req2 = await context.parallel.embedding('Second text')
  const req3 = await context.parallel.embedding('Third text')

  expect(req1.requestId).not.toBe(req2.requestId)
  expect(req2.requestId).not.toBe(req3.requestId)

  // Wait for all to complete
  const [result1, result2, result3] = await Promise.all([
    req1.promise,
    req2.promise,
    req3.promise,
  ])

  expect(result1.embedding.length).toBe(768)
  expect(result2.embedding.length).toBe(768)
  expect(result3.embedding.length).toBe(768)

  await context.release()
})

test('Parallel APIs - rerank', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })

  const query = 'What is the capital of France?'
  const documents = [
    'Paris is the capital of France.',
    'London is the capital of England.',
    'Berlin is the capital of Germany.',
  ]

  const { requestId, promise } = await context.parallel.rerank(query, documents)

  expect(typeof requestId).toBe('number')

  const results = await promise
  expect(Array.isArray(results)).toBe(true)
  expect(results.length).toBe(3)

  // Check that results are sorted by score (descending)
  for (let i = 0; i < results.length - 1; i += 1) {
    expect(results[i]?.score).toBeGreaterThanOrEqual(results[i + 1]?.score ?? 0)
  }

  // Each result should have index, score, and document
  results.forEach((result) => {
    expect(result).toHaveProperty('index')
    expect(result).toHaveProperty('score')
    expect(result).toHaveProperty('document')
    expect(typeof result.index).toBe('number')
    expect(typeof result.score).toBe('number')
    expect(typeof result.document).toBe('string')
  })

  await context.release()
})

test('Parallel APIs - configure and disable', async () => {
  const context = await initLlama({
    model: 'test.gguf',
    n_parallel: 8,
  })

  // Configure (enables if not already enabled)
  await context.parallel.configure({ n_parallel: 4, n_batch: 256 })

  // Reconfigure with different settings
  await context.parallel.configure({ n_parallel: 6 })

  // Disable parallel mode
  await context.parallel.disable()

  await context.release()
})

test('Decision API', async () => {
  const context = await initLlama({
    model: 'test.gguf',
  })

  const request = {
    state: { utterance: 'one medium fries please', cart: [] },
    questions: {
      is_ordering: { type: 'noul', instructions: 'The customer is ordering' },
      product: {
        type: 'choice',
        instructions: 'Which product is ordered?',
        criteria: { 'fries-m': 'Fries M', none: null },
      },
      mood: {
        type: 'score',
        instructions: 'How impatient is the customer?',
        criteria: ['calm', 'neutral', 'impatient'],
      },
    },
  } as const

  const { answers } = await context.decide(request)
  // the keys of a choice question narrow its answer
  const { choice }: { choice: 'fries-m' | 'none' } = answers.product
  expect(['fries-m', 'none']).toContain(choice)
  expect(Object.keys(answers.product.probabilities)).toEqual(['fries-m', 'none'])
  expect(typeof answers.is_ordering.noul).toBe('number')
  expect(answers.mood.legend).toEqual({ 0: 'calm', 1: 'neutral', 2: 'impatient' })

  const { requestId, promise } = await context.parallel.decide(request)
  expect(typeof requestId).toBe('number')
  expect((await promise).answers.mood.type).toBe('score')

  await context.release()
})

test('stopCompletion while the chat is being formatted stops that completion', async () => {
  const context = await initLlama({ model: 'test.gguf' })
  const formattedResult: JinjaFormattedChatResult = {
    type: 'jinja',
    prompt: 'formatted prompt',
    has_media: false,
    media_paths: [],
  }
  let finishFormatting: (result: JinjaFormattedChatResult) => void = () => {}
  const getFormattedChat = jest
    .spyOn(context, 'getFormattedChat')
    .mockReturnValueOnce(
      new Promise((resolve) => {
        finishFormatting = resolve
      }),
    )
    .mockResolvedValueOnce(formattedResult)
  const nativeCalls = llamaCompletionMock.mock.calls.length
  const events: TokenData[] = []

  const completion = context.completion(
    { messages: [{ role: 'user', content: 'Hello' }] },
    (data) => events.push(data),
  )
  await context.stopCompletion()
  finishFormatting(formattedResult)

  expect(await completion).toMatchObject({ interrupted: true, text: '' })
  expect(events).toEqual([])
  expect(llamaCompletionMock.mock.calls).toHaveLength(nativeCalls)

  // A stop does not carry over to the next completion, also when idle
  await context.stopCompletion()
  await context.completion({ messages: [{ role: 'user', content: 'Again' }] })
  expect(llamaCompletionMock.mock.calls).toHaveLength(nativeCalls + 1)

  await context.release()
  getFormattedChat.mockRestore()
})
