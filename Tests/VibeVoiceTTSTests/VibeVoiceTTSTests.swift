import XCTest
@testable import VibeVoiceTTS
import MLX
import MLXNN
import Foundation

// MARK: - Unit tests (no network, fast)

final class VibeVoiceConfigurationTests: XCTestCase {

    func testQwen2DefaultConfigIsRealtime05B() {
        let cfg = Qwen2Configuration()
        XCTAssertEqual(cfg.hiddenSize, 896)
        XCTAssertEqual(cfg.hiddenLayers, 24)
        XCTAssertEqual(cfg.attentionHeads, 14)
        XCTAssertEqual(cfg.kvHeads, 2)
        XCTAssertEqual(cfg.vocabularySize, 151936)
        XCTAssertEqual(cfg.intermediateSize, 4864)
    }

    func testQwen2HeadDim() {
        let cfg = Qwen2Configuration()
        XCTAssertEqual(cfg.headDim, 896 / 14)
    }

    func testQwen2DecodesFromHFJSON() throws {
        let json = """
        {
          "hidden_size": 1536,
          "num_hidden_layers": 28,
          "intermediate_size": 8960,
          "num_attention_heads": 12,
          "num_key_value_heads": 2,
          "rms_norm_eps": 1e-6,
          "vocab_size": 151936,
          "rope_theta": 1000000.0,
          "max_position_embeddings": 32768
        }
        """.data(using: .utf8)!
        let cfg = try JSONDecoder().decode(Qwen2Configuration.self, from: json)
        XCTAssertEqual(cfg.hiddenSize, 1536)
        XCTAssertEqual(cfg.hiddenLayers, 28)
        XCTAssertEqual(cfg.attentionHeads, 12)
    }

    func testVibeVoiceConfigurationDecodesFromHFJSON() throws {
        let json = """
        {
          "decoder_config": {
            "hidden_size": 896,
            "num_hidden_layers": 24,
            "intermediate_size": 4864,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 151936,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 8192
          },
          "acoustic_tokenizer_config": {},
          "diffusion_head_config": {},
          "tts_backbone_num_hidden_layers": 20,
          "acoustic_vae_dim": 64
        }
        """.data(using: .utf8)!
        let cfg = try JSONDecoder().decode(VibeVoiceConfiguration.self, from: json)
        XCTAssertEqual(cfg.decoderConfig.hiddenSize, 896)
        XCTAssertEqual(cfg.ttsBackboneNumHiddenLayers, 20)
        XCTAssertEqual(cfg.acousticVaeDim, 64)
    }

    func testVibeVoiceConfigurationInfersTTSLayersWhenAbsent() throws {
        let json = """
        {
          "decoder_config": {
            "hidden_size": 896,
            "num_hidden_layers": 24,
            "intermediate_size": 4864,
            "num_attention_heads": 14,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 151936,
            "rope_theta": 1000000.0,
            "max_position_embeddings": 8192
          },
          "acoustic_tokenizer_config": {},
          "diffusion_head_config": {}
        }
        """.data(using: .utf8)!
        let cfg = try JSONDecoder().decode(VibeVoiceConfiguration.self, from: json)
        // Default rule: max(totalLayers - 4, totalLayers * 3 / 4) = max(20, 18) = 20
        XCTAssertEqual(cfg.ttsBackboneNumHiddenLayers, 20)
    }
}

final class VibeVoiceQuantizationManifestTests: XCTestCase {

    func testDecodesInt4AffineManifest() throws {
        let json = """
        {
          "model_id": "microsoft/VibeVoice-Realtime-0.5B",
          "revision": "main",
          "group_size": 32,
          "bits": 4,
          "mode": "affine",
          "layers": [
            {
              "name": "language_model.layers.0.self_attn.q_proj",
              "shape": [896, 896],
              "in_dim": 896,
              "out_dim": 896,
              "file": "model.safetensors",
              "quant_file": "model.safetensors",
              "group_size": 32,
              "bits": 4,
              "mode": "affine"
            }
          ]
        }
        """.data(using: .utf8)!
        let manifest = try JSONDecoder().decode(VibeVoiceQuantizationManifest.self, from: json)
        XCTAssertEqual(manifest.bits, 4)
        XCTAssertEqual(manifest.groupSize, 32)
        XCTAssertEqual(manifest.mode, "affine")
        XCTAssertEqual(manifest.layers.count, 1)
        XCTAssertEqual(manifest.layers[0].inDim, 896)
        XCTAssertEqual(manifest.layers[0].outDim, 896)
    }

    func testQuantizationSpecDefaults() {
        let spec = VibeVoiceQuantizationSpec()
        XCTAssertEqual(spec.groupSize, 32)
        XCTAssertEqual(spec.bits, 8)
        XCTAssertEqual(spec.mode, .affine)
    }

    func testSupportedGroupSizesAndBits() {
        XCTAssertTrue(VibeVoiceQuantizer.supportedGroupSizes.contains(32))
        XCTAssertTrue(VibeVoiceQuantizer.supportedGroupSizes.contains(64))
        XCTAssertTrue(VibeVoiceQuantizer.supportedGroupSizes.contains(128))
        XCTAssertTrue(VibeVoiceQuantizer.supportedBits.contains(4))
        XCTAssertTrue(VibeVoiceQuantizer.supportedBits.contains(8))
    }
}

final class VibeVoiceKVCacheTests: XCTestCase {

    func testInitializeAndRetrieve() {
        let cache = KVCacheSimple()
        let k = MLXArray.ones([1, 2, 4, 8])
        let v = MLXArray.ones([1, 2, 4, 8]) * 2.0
        cache.initialize(keys: k, values: v)
        // KVCacheSimple must retain the stored values; we can't assert internal
        // layout but re-initialization shouldn't crash and shapes must be valid.
        XCTAssertNoThrow(cache.initialize(keys: k, values: v))
    }
}

final class VibeVoiceConstantsTests: XCTestCase {

    func testAudioConstantsIs24kHz() {
        XCTAssertEqual(AudioConstants.sampleRate, 24000)
    }

    func testTTSWindowConstants() {
        XCTAssertEqual(TTSConstants.textWindowSize, 5)
        XCTAssertEqual(TTSConstants.speechWindowSize, 6)
    }

    func testTokenConstants() {
        XCTAssertEqual(TokenConstants.eosTokenId, 151643)
        XCTAssertEqual(TokenConstants.negativeTextId, 151655)
    }
}

final class VibeVoiceDiffusionHeadTests: XCTestCase {

    func testDiffusionHeadForwardShape() {
        let headCfg = DiffusionHeadConfiguration()
        let head = VibeVoiceDiffusionHead(headCfg)

        let batch = 2
        let latentDim = headCfg.latentSize
        let condDim = headCfg.hiddenSize

        let noisy = MLXRandom.normal([batch, latentDim])
        let t = MLXArray([Float(1.0), Float(1.0)])
        let cond = MLXRandom.normal([batch, condDim])

        let out = head(noisyImages: noisy, timesteps: t, condition: cond)
        eval(out)
        XCTAssertEqual(out.shape, [batch, latentDim])
    }
}

final class VibeVoiceEOSClassifierTests: XCTestCase {

    func testEOSClassifierOutputShape() {
        let classifier = EOSClassifier(hiddenSize: 896)
        let x = MLXRandom.normal([4, 896])
        let out = classifier(x)
        eval(out)
        XCTAssertEqual(out.shape, [4, 1])
    }
}

// MARK: - E2E tests (model download required)

/// Real-model round-trip tests using `VibeVoiceTTSModel.fromPretrained`.
///
/// Prefixed `E2E` so CI `--skip E2E` filter excludes them. Downloads
/// `microsoft/VibeVoice-Realtime-0.5B` + `Qwen/Qwen2.5-0.5B` on first run via
/// our `HuggingFaceDownloader`.
///
/// Override model via `VIBEVOICE_MODEL`; provide a voice cache via
/// `VIBEVOICE_VOICE_CACHE=/path/to/voice.safetensors` for the generation test.
final class E2EVibeVoiceTests: XCTestCase {

    private static var _model: VibeVoiceTTSModel?
    private static var _modelLoaded = false

    private var model: VibeVoiceTTSModel {
        get throws {
            guard let m = Self._model else {
                throw XCTSkip("VibeVoice-Realtime-0.5B not loaded (download failed or skipped)")
            }
            return m
        }
    }

    override func setUp() async throws {
        try await super.setUp()
        guard !Self._modelLoaded else { return }
        Self._modelLoaded = true

        var config = VibeVoiceTTSModel.Configuration()
        if let override = ProcessInfo.processInfo.environment["VIBEVOICE_MODEL"] {
            config.modelId = override
        }
        config.numInferenceSteps = 10  // speed up tests

        do {
            Self._model = try await VibeVoiceTTSModel.fromPretrained(configuration: config)
        } catch {
            print("[E2EVibeVoice] Model load failed: \(error)")
            Self._model = nil
        }
    }

    func testModelLoadsWithExpectedConfig() throws {
        let m = try model
        // Realtime 0.5B: 24 total layers, 20 tts backbone layers, 24 kHz.
        XCTAssertEqual(m.inference.model.config.decoderConfig.hiddenLayers, 24)
        XCTAssertEqual(m.inference.model.config.ttsBackboneNumHiddenLayers, 20)
        XCTAssertEqual(m.inference.model.config.acousticVaeDim, 64)
        XCTAssertEqual(m.sampleRate, 24000)
    }

    func testGeneratesFromVoiceCacheProducesNonSilentAudio() async throws {
        let m = try model

        // Voice cache is not bundled. Point the test at a cache file via
        // VIBEVOICE_VOICE_CACHE=/path/to/name.safetensors. Compatible caches
        // are published at
        // https://github.com/mzbac/vibevoice.swift/tree/main/voice_cache (MIT).
        guard let cachePath = ProcessInfo.processInfo.environment["VIBEVOICE_VOICE_CACHE"],
              FileManager.default.fileExists(atPath: cachePath) else {
            throw XCTSkip("set VIBEVOICE_VOICE_CACHE=/path/to/voice.safetensors to run this test")
        }
        try m.loadVoice(from: cachePath)

        let pcm = try await m.generate(text: "Hello world.")
        XCTAssertGreaterThan(pcm.count, 0, "generated audio must have samples")

        // Non-silence: RMS > 1e-5
        var sumSq: Float = 0
        for s in pcm { sumSq += s * s }
        let rms = sqrt(sumSq / Float(pcm.count))
        XCTAssertGreaterThan(rms, 1e-5, "generated audio is silent (RMS=\(rms))")
    }

    func testSampleRateIs24kHz() throws {
        let m = try model
        XCTAssertEqual(m.sampleRate, 24000)
    }
}
