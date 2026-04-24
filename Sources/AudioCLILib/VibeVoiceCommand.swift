import Foundation
import ArgumentParser
import VibeVoiceTTS
import AudioCommon

public struct VibeVoiceCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "vibevoice",
        abstract: "Text-to-speech synthesis using Microsoft VibeVoice (MLX, EN/ZH)",
        discussion: """
        VibeVoice is a long-form / multi-speaker TTS model from Microsoft. This
        subcommand targets the Realtime-0.5B variant by default. Voice identity
        comes from a voice-cache .safetensors file (pre-computed from reference
        audio) — pass one via --voice-cache.

        Compatible voice caches are published under MIT at
        https://github.com/mzbac/vibevoice.swift/tree/main/voice_cache
        """
    )

    @Argument(help: "Text to synthesize")
    public var text: String

    @Option(name: [.customLong("voice-cache"), .customShort("v")],
            help: "Path to a .safetensors voice cache (required)")
    public var voiceCache: String

    @Option(name: .shortAndLong, help: "Output WAV file path")
    public var output: String = "vibevoice.wav"

    @Option(name: .long, help: "HuggingFace model ID")
    public var model: String = "microsoft/VibeVoice-Realtime-0.5B"

    @Option(name: .long, help: "Qwen2.5 tokenizer model ID")
    public var tokenizer: String = "Qwen/Qwen2.5-0.5B"

    @Option(name: .long, help: "DPM-Solver inference steps (higher = better quality, slower)")
    public var steps: Int = 20

    @Option(name: .long, help: "Classifier-free guidance scale")
    public var cfg: Float = 1.3

    @Option(name: .long, help: "Cap on generated speech tokens")
    public var maxTokens: Int = 500

    @Flag(name: .long, help: "Use the long-form 1.5B variant preset")
    public var longForm: Bool = false

    @Flag(name: .long, help: "Show detailed timing info")
    public var verbose: Bool = false

    public init() {}

    public func validate() throws {
        guard FileManager.default.fileExists(atPath: voiceCache) else {
            throw ValidationError("Voice cache not found at \(voiceCache)")
        }
    }

    public func run() throws {
        try runAsync {
            var config: VibeVoiceTTSModel.Configuration = longForm
                ? .longForm1_5B
                : VibeVoiceTTSModel.Configuration()
            // Allow CLI overrides.
            if !longForm {
                config.modelId = model
                config.tokenizerModelId = tokenizer
            }
            config.numInferenceSteps = steps
            config.cfgScale = cfg
            config.maxSpeechTokens = maxTokens

            print("Loading VibeVoice model (\(config.modelId))...")
            let tts = try await VibeVoiceTTSModel.fromPretrained(
                configuration: config,
                progressHandler: reportProgress
            )

            print("Loading voice cache: \(voiceCache)")
            try tts.loadVoice(from: voiceCache)

            print("Synthesizing: \"\(text)\"")
            let start = CFAbsoluteTimeGetCurrent()
            let audio = try await tts.generate(text: text)
            let elapsed = CFAbsoluteTimeGetCurrent() - start

            guard !audio.isEmpty else {
                print("Error: no audio generated")
                throw ExitCode(1)
            }

            let duration = Double(audio.count) / Double(tts.sampleRate)
            print(String(format: "  Duration: %.2fs, Time: %.3fs, RTFx: %.1f",
                         duration, elapsed, duration / elapsed))

            let outputURL = URL(fileURLWithPath: output)
            try WAVWriter.write(samples: audio, sampleRate: tts.sampleRate, to: outputURL)
            print("Saved to \(output)")
        }
    }
}
