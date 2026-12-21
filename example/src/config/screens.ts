import SimpleChatScreen from '../screens/SimpleChatScreen'
import MultimodalScreen from '../screens/MultimodalScreen'
import TTSScreen from '../screens/TTSScreen'
import ASRScreen from '../screens/ASRScreen'
import ToolCallsScreen from '../screens/ToolCallsScreen'
import ModelInfoScreen from '../screens/ModelInfoScreen'
import BenchScreen from '../screens/BenchScreen'
import TextCompletionScreen from '../screens/TextCompletionScreen'
import StructuredOutputScreen from '../screens/StructuredOutputScreen'
import MTPSpeculativeScreen from '../screens/MTPSpeculativeScreen'
import ParallelDecodingScreen from '../screens/ParallelDecodingScreen'
import EmbeddingScreen from '../screens/EmbeddingScreen'
import DecisionScreen from '../screens/DecisionScreen'
import StressTestScreen from '../screens/StressTestScreen'
import type {
  ExampleRouteName,
  ExampleScreenDefinition,
} from '../types/example'
import { EXAMPLE_SCREEN_METADATA } from './screenMetadata'

const SCREEN_COMPONENTS: Record<
  ExampleRouteName,
  ExampleScreenDefinition['component']
> = {
  SimpleChat: SimpleChatScreen,
  TextCompletion: TextCompletionScreen,
  StructuredOutput: StructuredOutputScreen,
  MTPSpeculative: MTPSpeculativeScreen,
  ParallelDecoding: ParallelDecodingScreen,
  Multimodal: MultimodalScreen,
  ToolCalling: ToolCallsScreen,
  Embeddings: EmbeddingScreen,
  Decision: DecisionScreen,
  TTS: TTSScreen,
  ASR: ASRScreen,
  ModelInfo: ModelInfoScreen,
  Bench: BenchScreen,
  StressTest: StressTestScreen,
}

export const EXAMPLE_SCREENS: ExampleScreenDefinition[] =
  EXAMPLE_SCREEN_METADATA.map((screen) => ({
    ...screen,
    component: SCREEN_COMPONENTS[screen.routeName],
  }))
