import { NativeModules } from 'react-native'
import { initLlama } from '..'

jest.mock('..', () => require('../../jest/mock'))

// Own file: the first initLlama moves the JSI globals into a module cache, so
// the mock must be captured before any other test initializes a context.
let llamaInitContext: jest.Mock

beforeAll(async () => {
  await NativeModules.RNLlama.install()
  ;({ llamaInitContext } = global as typeof globalThis & {
    llamaInitContext: jest.Mock
  })
})

const initParamsFor = async (params: Parameters<typeof initLlama>[0]) => {
  const context = await initLlama(params)
  const initParams = llamaInitContext.mock.calls.at(-1)?.[1]
  await context.release()
  return initParams
}

test('lazy_mode values are passed to native unchanged', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {})
  const on = await initParamsFor({ model: 'test.gguf', lazy_mode: 'on' })
  const auto = await initParamsFor({ model: 'test.gguf', lazy_mode: 'auto' })
  const off = await initParamsFor({ model: 'test.gguf', lazy_mode: 'off' })
  const omitted = await initParamsFor({ model: 'test.gguf' })

  expect(on.lazy_mode).toBe('on')
  expect(auto.lazy_mode).toBe('auto')
  expect(off.lazy_mode).toBe('off')
  expect(omitted).not.toHaveProperty('lazy_mode')
  expect(warn).not.toHaveBeenCalled()
  warn.mockRestore()
})

test('an invalid lazy_mode warns once and is dropped', async () => {
  const warn = jest.spyOn(console, 'warn').mockImplementation(() => {})
  const params = await initParamsFor({
    model: 'test.gguf',
    lazy_mode: 'yes' as unknown as 'on',
  })

  expect(params).not.toHaveProperty('lazy_mode')
  expect(warn).toHaveBeenCalledTimes(1)
  expect(warn.mock.calls[0]?.[0]).toContain('Invalid lazy_mode: yes')
  warn.mockRestore()
})
