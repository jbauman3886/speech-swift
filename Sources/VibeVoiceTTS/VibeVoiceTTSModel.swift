import AudioCommon
import Foundation
import MLX
import Tokenizers

/// Top-level speech-swift wrapper around the mzbac VibeVoice streaming model.
///
/// Conforms to `AudioCommon.SpeechGenerationModel` so `VibeVoiceTTSModel`
/// drops into `ModelSet` and any API expecting a TTS model.
///
/// Usage:
/// ```swift
/// let tts = try await VibeVoiceTTSModel.fromPretrained()
/// try tts.loadVoice(from: voiceCacheURL)        // .safetensors voice cache
/// let pcm = try await tts.generate(text: "Hello world.", language: nil)
/// ```
public final class VibeVoiceTTSModel {

    public struct Configuration: Sendable {
        /// HuggingFace model id for the VibeVoice weights (MLX-compatible).
        public var modelId: String
        /// HuggingFace model id for the Qwen2.5 tokenizer.
        public var tokenizerModelId: String
        /// DPM-Solver inference steps. 10–20 typical; higher = quality over speed.
        public var numInferenceSteps: Int
        /// Classifier-free guidance scale. 1.3 is the Realtime-0.5B default.
        public var cfgScale: Float
        /// Cap on generated speech tokens per call.
        public var maxSpeechTokens: Int

        public init(
            modelId: String = "microsoft/VibeVoice-Realtime-0.5B",
            tokenizerModelId: String = "Qwen/Qwen2.5-0.5B",
            numInferenceSteps: Int = 20,
            cfgScale: Float = 1.3,
            maxSpeechTokens: Int = 500
        ) {
            self.modelId = modelId
            self.tokenizerModelId = tokenizerModelId
            self.numInferenceSteps = numInferenceSteps
            self.cfgScale = cfgScale
            self.maxSpeechTokens = maxSpeechTokens
        }

        /// Long-form VibeVoice 1.5B variant (EN/ZH, up to 90-min multi-speaker).
        public static let longForm1_5B = Configuration(
            modelId: "microsoft/VibeVoice-1.5B",
            tokenizerModelId: "Qwen/Qwen2.5-1.5B",
            numInferenceSteps: 20,
            cfgScale: 1.5,
            maxSpeechTokens: 4000
        )
    }

    public let configuration: Configuration
    public let inference: VibeVoiceStreamInference
    private let tokenizer: Tokenizer
    private var voiceLoaded: Bool = false

    private init(
        configuration: Configuration,
        inference: VibeVoiceStreamInference,
        tokenizer: Tokenizer
    ) {
        self.configuration = configuration
        self.inference = inference
        self.tokenizer = tokenizer
    }

    // MARK: - Loading

    /// Load a pretrained VibeVoice model.
    ///
    /// Downloads model weights + tokenizer from HuggingFace (or uses cache).
    public static func fromPretrained(
        configuration: Configuration = Configuration(),
        cacheDir: URL? = nil,
        offlineMode: Bool = false,
        progressHandler: ((Double, String) -> Void)? = nil
    ) async throws -> VibeVoiceTTSModel {
        let modelCacheDir = try cacheDir
            ?? HuggingFaceDownloader.getCacheDirectory(for: configuration.modelId)
        if !HuggingFaceDownloader.weightsExist(in: modelCacheDir) {
            progressHandler?(0.0, "Downloading \(configuration.modelId)...")
            try await HuggingFaceDownloader.downloadWeights(
                modelId: configuration.modelId,
                to: modelCacheDir,
                additionalFiles: ["config.json", "preprocessor_config.json", "quantization.json"],
                offlineMode: offlineMode
            ) { fraction in
                progressHandler?(fraction * 0.7, "Downloading model...")
            }
        }

        progressHandler?(0.75, "Downloading tokenizer...")
        let tokenizerCacheDir = try HuggingFaceDownloader.getCacheDirectory(
            for: configuration.tokenizerModelId
        )
        if !HuggingFaceDownloader.weightsExist(in: tokenizerCacheDir) {
            try await HuggingFaceDownloader.downloadWeights(
                modelId: configuration.tokenizerModelId,
                to: tokenizerCacheDir,
                additionalFiles: [
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.json",
                    "merges.txt",
                    "special_tokens_map.json",
                    "added_tokens.json",
                ],
                offlineMode: offlineMode
            )
        }

        progressHandler?(0.85, "Loading model...")
        let model = try loadVibeVoiceStreamModel(from: modelCacheDir)
        let inference = VibeVoiceStreamInference(
            model: model,
            numInferenceSteps: configuration.numInferenceSteps,
            cfgScale: configuration.cfgScale
        )

        progressHandler?(0.95, "Loading tokenizer...")
        let tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerCacheDir)

        progressHandler?(1.0, "Ready")
        return VibeVoiceTTSModel(
            configuration: configuration,
            inference: inference,
            tokenizer: tokenizer
        )
    }

    // MARK: - Voice cache

    /// Load a voice cache (.safetensors) for speaker conditioning.
    ///
    /// Voice caches contain pre-computed KV caches + hidden states for a
    /// specific speaker, produced by running reference audio through the
    /// VibeVoice encoder offline. Reference caches ship with the mzbac port;
    /// see `docs/models/vibevoice.md` for the format.
    public func loadVoice(from url: URL) throws {
        try inference.loadVoiceCache(from: url.path)
        voiceLoaded = true
    }

    /// Load a voice cache from a file path string.
    public func loadVoice(from path: String) throws {
        try loadVoice(from: URL(fileURLWithPath: path))
    }

    // MARK: - Generation

    /// Synthesize speech for the given text. Requires a voice cache to be
    /// loaded first via `loadVoice(from:)`.
    public func generate(text: String) async throws -> [Float] {
        guard voiceLoaded else {
            throw VibeVoiceError.voiceCacheNotLoaded
        }

        let ids = tokenizer.encode(text: text + "\n", addSpecialTokens: false)
        let int32Ids = ids.map { Int32($0) }
        let tokenIds = MLXArray(int32Ids).reshaped([1, int32Ids.count])

        let audio = try inference.generateWithVoiceCache(
            tokenIds: tokenIds,
            maxSpeechTokens: configuration.maxSpeechTokens
        )
        eval(audio)

        // Shape: [1, 1, samples] — flatten to [Float].
        let flat = audio.reshaped([-1])
        return flat.asArray(Float.self)
    }

    /// Synthesize speech and yield each acoustic-decoder chunk as it's produced.
    ///
    /// Each yielded `[Float]` is a 24 kHz mono audio chunk (typically 100–250 ms).
    /// Wire this into `AudioCommon.StreamingAudioPlayer.scheduleChunk(_:)` for
    /// play-while-generating UX.
    ///
    /// Requires a voice cache to be loaded first via `loadVoice(from:)`.
    public func generateChunkStream(text: String) -> AsyncThrowingStream<[Float], Error> {
        AsyncThrowingStream { continuation in
            Task {
                do {
                    guard voiceLoaded else {
                        throw VibeVoiceError.voiceCacheNotLoaded
                    }
                    let ids = tokenizer.encode(text: text + "\n", addSpecialTokens: false)
                    let int32Ids = ids.map { Int32($0) }
                    let tokenIds = MLXArray(int32Ids).reshaped([1, int32Ids.count])

                    try inference.generateWithVoiceCacheStream(
                        tokenIds: tokenIds,
                        maxSpeechTokens: configuration.maxSpeechTokens
                    ) { chunk in
                        // chunk shape: [B, 1, samples]; flatten to [Float].
                        let samples = chunk.reshaped([-1]).asArray(Float.self)
                        continuation.yield(samples)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }
}
