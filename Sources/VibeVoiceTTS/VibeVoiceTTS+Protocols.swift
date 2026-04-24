import AudioCommon

extension VibeVoiceTTSModel: SpeechGenerationModel {
    public var sampleRate: Int { AudioConstants.sampleRate }

    public func generate(text: String, language: String?) async throws -> [Float] {
        // VibeVoice-Realtime-0.5B is EN/ZH only — `language` is accepted for
        // protocol conformance but not used for language dispatch. Non-EN/ZH
        // input will produce unintelligible audio per upstream model card.
        try await generate(text: text)
    }
}
