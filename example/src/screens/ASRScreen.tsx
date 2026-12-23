import React, { useEffect, useRef, useState } from 'react'
import {
  View,
  Text,
  ScrollView,
  Alert,
  TouchableOpacity,
  StyleSheet,
  Platform,
  PermissionsAndroid,
} from 'react-native'
import Icon from '@react-native-vector-icons/material-design-icons'
import { pick, keepLocalCopy } from '@react-native-documents/picker'
import ReactNativeBlobUtil from 'react-native-blob-util'
import { AudioManager, AudioRecorder } from 'react-native-audio-api'
import ContextParamsModal from '../components/ContextParamsModal'
import { ExampleModelSetup } from '../components/ExampleModelSetup'
import { ParameterTextInput } from '../components/ParameterFormFields'
import { createThemedStyles } from '../styles/commonStyles'
import { useTheme } from '../contexts/ThemeContext'
import { MODELS } from '../utils/constants'
import { loadContextParams } from '../utils/storage'
import { readWavFile, writeWavFile } from '../utils/audioUtils'
import { initLlama } from '../../../src' // import 'llama.rn'
import {
  useStoredContextParams,
  useStoredCustomModels,
} from '../hooks/useStoredSetting'
import { useExampleContext } from '../hooks/useExampleContext'
import { useExampleScreenHeader } from '../hooks/useExampleScreenHeader'
import {
  createExampleModelDefinitions,
  isASRModel,
  type ExampleModelKey,
} from '../utils/exampleModels'
import { joinTranscripts, splitAudio } from '../features/asrHelpers'

const ASR_MODELS = createExampleModelDefinitions(
  (Object.keys(MODELS) as ExampleModelKey[]).filter((key) =>
    isASRModel(MODELS[key]),
  ),
)

// ASR models take 16 kHz audio; recording at that rate skips the resampling.
const RECORD_SAMPLE_RATE = 16000

type Outcome = {
  transcript: string
  info: string
  segments: number
  ms: number
  error?: string
}

const baseName = (path: string) => path.split('/').pop() || path

export default function ASRScreen({ navigation }: { navigation: any }) {
  const { theme } = useTheme()
  const themedStyles = createThemedStyles(theme.colors)
  const styles = createStyles(theme, themedStyles)

  const [isLoading, setIsLoading] = useState(false)
  const [showContextParamsModal, setShowContextParamsModal] = useState(false)
  const [showCustomModelModal, setShowCustomModelModal] = useState(false)
  const [modelName, setModelName] = useState('')
  const [maxSegmentSeconds, setMaxSegmentSeconds] = useState(0)

  const [audioPath, setAudioPath] = useState('')
  const [isRecording, setIsRecording] = useState(false)
  const recorder = useRef<AudioRecorder | null>(null)
  const recorded = useRef<Float32Array[]>([])

  const [language, setLanguage] = useState('')
  const [prompt, setPrompt] = useState('')
  const [isRunning, setIsRunning] = useState(false)
  const [progress, setProgress] = useState('')
  const [partial, setPartial] = useState('')
  const [outcome, setOutcome] = useState<Outcome | null>(null)

  const { context, initProgress, isModelReady, replaceContext, setInitProgress } =
    useExampleContext()
  const { setValue: setContextParams } = useStoredContextParams()
  const { value: customModels, reload: reloadCustomModels } =
    useStoredCustomModels()

  useEffect(() => () => recorder.current?.stop(), [])

  useExampleScreenHeader({
    navigation,
    isModelReady,
    readyActions: [],
    setupActions: [
      {
        key: 'context-settings',
        iconName: 'cog-outline',
        onPress: () => setShowContextParamsModal(true),
      },
    ],
  })

  const initializeModel = async (
    modelPath: string,
    mmprojPath: string,
    title?: string,
  ) => {
    try {
      setIsLoading(true)
      setInitProgress(0)
      const params = await loadContextParams()
      const llamaContext = await initLlama(
        { ...params, model: modelPath, ctx_shift: false },
        (p) => setInitProgress(Math.round(p * 0.8)),
      )
      setInitProgress(85)
      const ok = await llamaContext.initMultimodal({
        path: mmprojPath,
        use_gpu: true,
      })
      const support = ok ? await llamaContext.getMultimodalSupport() : null
      if (!support?.audio) {
        await llamaContext.release()
        Alert.alert(
          'Not a speech model',
          ok
            ? 'This projector does not take audio input.'
            : 'Failed to load the multimodal projector.',
        )
        return
      }
      const { maxSegmentSeconds: maxSeconds } =
        await llamaContext.getASRCapabilities()
      await replaceContext(llamaContext)
      setModelName(title || baseName(modelPath))
      setMaxSegmentSeconds(maxSeconds)
      setOutcome(null)
      setInitProgress(100)
    } catch (error: any) {
      Alert.alert('Error', `Failed to initialize model: ${error.message}`)
    } finally {
      setIsLoading(false)
      setInitProgress(0)
    }
  }

  const chooseFile = async () => {
    try {
      const [file] = await pick({
        type:
          Platform.OS === 'ios'
            ? ['com.microsoft.waveform-audio', 'public.mp3']
            : ['audio/wav', 'audio/x-wav', 'audio/mpeg'],
        allowMultiSelection: false,
      })
      if (!file?.uri) return
      const [copy] = await keepLocalCopy({
        files: [{ uri: file.uri, fileName: file.name ?? 'audio.wav' }],
        destination: 'cachesDirectory',
      })
      if (copy.status === 'success') {
        setAudioPath(copy.localUri.replace(/^file:\/\//, ''))
        setOutcome(null)
      }
    } catch (error: any) {
      if (error?.code !== 'OPERATION_CANCELED') {
        Alert.alert('Error', error.message)
      }
    }
  }

  const toggleRecording = async () => {
    try {
      if (isRecording) {
        recorder.current?.stop()
        recorder.current = null
        setIsRecording(false)
        const n = recorded.current.reduce((acc, c) => acc + c.length, 0)
        const pcm = new Float32Array(n)
        recorded.current.reduce((at, c) => {
          pcm.set(c, at)
          return at + c.length
        }, 0)
        const path = `${ReactNativeBlobUtil.fs.dirs.CacheDir}/asr-recording-${Date.now()}.wav`
        await writeWavFile(path, pcm, RECORD_SAMPLE_RATE)
        setAudioPath(path)
        setOutcome(null)
        return
      }
      // react-native-audio-api's permission request never settles on
      // Android; React Native's own asks there.
      const granted =
        Platform.OS === 'android'
          ? (await PermissionsAndroid.request(
              PermissionsAndroid.PERMISSIONS.RECORD_AUDIO,
            )) === PermissionsAndroid.RESULTS.GRANTED
          : (await AudioManager.requestRecordingPermissions()) === 'Granted'
      if (!granted) {
        Alert.alert('Microphone', 'Recording needs the microphone permission.')
        return
      }
      AudioManager.setAudioSessionOptions({
        iosCategory: 'playAndRecord',
        iosMode: 'default',
        iosOptions: ['defaultToSpeaker'],
      })
      recorded.current = []
      const rec = new AudioRecorder({
        sampleRate: RECORD_SAMPLE_RATE,
        bufferLengthInSamples: RECORD_SAMPLE_RATE / 10,
      })
      rec.onAudioReady(({ buffer, numFrames }) => {
        // copyFromChannel, not getChannelData: the latter's ArrayBuffer frees
        // the recorder's own samples (a double free in react-native-audio-api 0.9).
        const chunk = new Float32Array(numFrames)
        buffer.copyFromChannel(chunk, 0)
        recorded.current.push(chunk)
      })
      rec.start()
      recorder.current = rec
      setIsRecording(true)
    } catch (error: any) {
      setIsRecording(false)
      Alert.alert('Error', error.message)
    }
  }

  // The request's audio: the file itself, or segments of at most
  // maxSegmentSeconds for models that take one segment per request.
  // Only WAV is cut here; a longer MP3 is left to the model, which rejects it.
  const segmentAudio = async (path: string): Promise<string[]> => {
    if (maxSegmentSeconds <= 0 || !/\.wav$/i.test(path)) return [path]
    const { pcm, sampleRate } = await readWavFile(path)
    const segments = splitAudio(pcm, sampleRate, maxSegmentSeconds)
    if (segments.length === 1) return [path]
    const stamp = Date.now()
    return Promise.all(
      segments.map(async ({ start, end }, i) => {
        const out = `${ReactNativeBlobUtil.fs.dirs.CacheDir}/asr-segment-${stamp}-${i}.wav`
        await writeWavFile(out, pcm.subarray(start, end), sampleRate)
        return out
      }),
    )
  }

  const transcribe = async () => {
    if (!context || isRunning || !audioPath) return
    setIsRunning(true)
    setPartial('')
    setOutcome(null)
    const t0 = Date.now()
    const parts: string[] = []
    let info = ''
    let segments: string[] = []
    try {
      segments = await segmentAudio(audioPath)
      // One request per segment, in order
      await segments.reduce(async (previous, segment, i) => {
        await previous
        if (segments.length > 1) {
          setProgress(`Segment ${i + 1} / ${segments.length}`)
        }
        const { completionParams } = await context.getFormattedASRCompletion({
          audio: segment,
          language: language.trim() || undefined,
          prompt: prompt.trim() || undefined,
        })
        const done = joinTranscripts(parts)
        const result = await context.completion(
          { ...completionParams, temperature: 0, n_predict: 1024 },
          (data) => {
            if (data.content !== undefined) {
              setPartial(joinTranscripts([done, data.content]))
            }
          },
        )
        parts.push(result.content)
        if (!info && result.reasoning_content) info = result.reasoning_content
      }, Promise.resolve())
      setOutcome({
        transcript: joinTranscripts(parts),
        info: info.trim(),
        segments: segments.length,
        ms: Date.now() - t0,
      })
    } catch (error: any) {
      setOutcome({
        transcript: joinTranscripts(parts),
        info: info.trim(),
        segments: segments.length,
        ms: Date.now() - t0,
        error: error.message,
      })
    } finally {
      setIsRunning(false)
      setProgress('')
      setPartial('')
      segments
        .filter((s) => s !== audioPath)
        .forEach((s) => ReactNativeBlobUtil.fs.unlink(s).catch(() => {}))
    }
  }

  if (!isModelReady) {
    return (
      <>
        <ExampleModelSetup
          description="Transcribe speech with a speech-to-text model (Qwen3-ASR, Cohere Transcribe) through getFormattedASRCompletion() and completion(). Record from the microphone or pick a WAV / MP3 file."
          defaultModels={ASR_MODELS}
          customModels={(customModels || []).filter(
            (model) => model.mmprojFilename,
          )}
          onInitializeCustomModel={(model, modelPath, mmprojPath) =>
            initializeModel(modelPath, mmprojPath || '', model.filename)
          }
          onInitializeModel={(model, modelPath, mmprojPath) =>
            initializeModel(modelPath, mmprojPath || '', model.title)
          }
          onReloadCustomModels={reloadCustomModels}
          showCustomModelModal={showCustomModelModal}
          onOpenCustomModelModal={() => setShowCustomModelModal(true)}
          onCloseCustomModelModal={() => setShowCustomModelModal(false)}
          customModelModalTitle="Add Custom Speech-to-Text Model"
          requireMMProj
          isLoading={isLoading}
          initProgress={initProgress}
          progressText={`Initializing model... ${initProgress}%`}
        />
        <ContextParamsModal
          visible={showContextParamsModal}
          onClose={() => setShowContextParamsModal(false)}
          onSave={setContextParams}
        />
      </>
    )
  }

  const shownTranscript = isRunning ? partial : outcome?.transcript
  let audioLabel = 'No audio yet'
  if (isRecording) audioLabel = 'Recording…'
  else if (audioPath) audioLabel = baseName(audioPath)

  return (
    <View style={styles.container}>
      <ScrollView
        style={styles.content}
        contentContainerStyle={styles.contentContainer}
        keyboardShouldPersistTaps="handled"
      >
        <Text style={styles.modelName}>{modelName}</Text>
        <Text style={styles.hint}>
          {maxSegmentSeconds > 0
            ? `Takes up to ${maxSegmentSeconds} s per request; longer WAV audio is split into segments.`
            : 'Takes audio of any length.'}
        </Text>

        <Text style={styles.sectionTitle}>Audio</Text>
        <View style={styles.row}>
          <TouchableOpacity
            style={[styles.button, isRecording && styles.recordingButton]}
            onPress={toggleRecording}
            disabled={isRunning}
          >
            <Icon
              name={isRecording ? 'stop' : 'microphone'}
              size={18}
              color={theme.colors.white}
            />
            <Text style={styles.buttonText}>
              {isRecording ? 'Stop' : 'Record'}
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={styles.button}
            onPress={chooseFile}
            disabled={isRunning || isRecording}
          >
            <Icon name="file-music-outline" size={18} color={theme.colors.white} />
            <Text style={styles.buttonText}>Choose file</Text>
          </TouchableOpacity>
        </View>
        <Text style={styles.audioLabel} numberOfLines={1}>
          {audioLabel}
        </Text>

        <ParameterTextInput
          label="Language (optional)"
          description="Language code, e.g. en. Models that detect the language ignore it."
          value={language}
          onChangeText={setLanguage}
          placeholder="auto"
        />
        <ParameterTextInput
          label="Prompt (optional)"
          description="Context such as names and terms for models that take it; for the others, it replaces the default instruction."
          value={prompt}
          onChangeText={setPrompt}
          keyboardType="default"
        />

        {outcome?.error ? (
          <View style={styles.errorCard}>
            <Icon name="alert-circle-outline" size={18} color={theme.colors.error} />
            <Text style={styles.errorText}>{outcome.error}</Text>
          </View>
        ) : null}

        {shownTranscript || isRunning ? (
          <>
            <Text style={styles.sectionTitle}>Transcript</Text>
            {progress ? <Text style={styles.hint}>{progress}</Text> : null}
            <Text style={styles.transcript} selectable>
              {shownTranscript || '…'}
            </Text>
          </>
        ) : null}
        {outcome && !isRunning ? (
          <Text style={styles.hint}>
            {[
              outcome.info,
              outcome.segments > 1 ? `${outcome.segments} segments` : '',
              `${(outcome.ms / 1000).toFixed(2)} s`,
            ]
              .filter(Boolean)
              .join(' · ')}
          </Text>
        ) : null}
      </ScrollView>

      <View style={styles.footer}>
        <TouchableOpacity
          style={[
            styles.transcribeButton,
            (!audioPath || isRunning || isRecording) && styles.disabled,
          ]}
          onPress={transcribe}
          disabled={!audioPath || isRunning || isRecording}
        >
          <Icon name="text-recognition" size={18} color={theme.colors.white} />
          <Text style={styles.transcribeText}>
            {isRunning ? 'Transcribing…' : 'Transcribe'}
          </Text>
        </TouchableOpacity>
      </View>
    </View>
  )
}

function createStyles(
  theme: ReturnType<typeof useTheme>['theme'],
  themedStyles: ReturnType<typeof createThemedStyles>,
) {
  const { colors } = theme
  return StyleSheet.create({
    container: themedStyles.container,
    content: { flex: 1 },
    contentContainer: { padding: 16, paddingBottom: 32 },
    modelName: {
      fontSize: 16,
      fontWeight: '700',
      color: colors.text,
      marginBottom: 4,
    },
    hint: { fontSize: 13, color: colors.textSecondary, marginBottom: 12 },
    sectionTitle: {
      fontSize: 15,
      fontWeight: '700',
      color: colors.text,
      marginBottom: 8,
    },
    row: { flexDirection: 'row', gap: 12 },
    button: {
      flex: 1,
      flexDirection: 'row',
      alignItems: 'center',
      justifyContent: 'center',
      gap: 6,
      backgroundColor: colors.primary,
      borderRadius: 10,
      paddingVertical: 10,
    },
    recordingButton: { backgroundColor: colors.error },
    buttonText: { color: colors.white, fontSize: 14, fontWeight: '600' },
    audioLabel: {
      fontSize: 13,
      color: colors.textSecondary,
      marginTop: 8,
      marginBottom: 16,
    },
    transcript: {
      fontSize: 15,
      lineHeight: 22,
      color: colors.text,
      backgroundColor: colors.surface,
      borderWidth: 1,
      borderColor: colors.border,
      borderRadius: 12,
      padding: 12,
      marginBottom: 8,
    },
    errorCard: {
      flexDirection: 'row',
      gap: 8,
      padding: 12,
      borderRadius: 12,
      borderWidth: 1,
      borderColor: colors.error,
      marginBottom: 12,
    },
    errorText: { flex: 1, fontSize: 14, color: colors.error },
    footer: {
      padding: 12,
      paddingBottom: 20,
      borderTopWidth: 1,
      borderTopColor: colors.border,
      backgroundColor: colors.surface,
    },
    transcribeButton: {
      flexDirection: 'row',
      alignItems: 'center',
      justifyContent: 'center',
      gap: 6,
      backgroundColor: colors.primary,
      borderRadius: 10,
      paddingVertical: 12,
    },
    disabled: { opacity: 0.5 },
    transcribeText: { color: colors.white, fontSize: 16, fontWeight: '700' },
  })
}
