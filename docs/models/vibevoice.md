# VibeVoice (Microsoft) — Long-form Multi-Speaker TTS

VibeVoice is a long-form, multi-speaker text-to-speech model from Microsoft. It
targets podcast / audiobook / dialogue synthesis — not short one-shot
utterances. Two variants are supported:

| Variant | Params | Focus | Context |
|---|---|---|---|
| **Realtime-0.5B** | ~500M | Low-latency streaming | ~8K tokens |
| **1.5B long-form** | ~1.5B + diffusion | Up to 90 min / 4 speakers / single pass | 64K tokens |

Both variants share the same architecture and are trained on English + Chinese
only. Non-EN/ZH input will produce unintelligible audio per Microsoft's model
card.

- **License**: MIT
- **Output**: 24 kHz mono Float32 PCM
- **Backend**: MLX (Apple Silicon GPU)
- **HF (upstream)**: [microsoft/VibeVoice-Realtime-0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B), [microsoft/VibeVoice-1.5B](https://huggingface.co/microsoft/VibeVoice-1.5B)

## Pipeline

```
text (EN/ZH) → Qwen2.5 BPE tokenizer → token ids
                                           ↓
                    language_model (4 lower Qwen2 layers)
                                           ↓
                tts_language_model (20 upper Qwen2 layers, GQA)
                                           ↓
            TTS input-type embedding (text=1, speech=0)
                                           ↓
         sample_speech_tokens: 20-step DPM-Solver diffusion head
                 + classifier-free guidance (cfg=1.3 default)
                                           ↓
              speech latents (acoustic_vae_dim=64, 7.5 Hz)
                                           ↓
            acoustic_tokenizer.decode (σ-VAE streaming conv stack)
                                           ↓
                        audio (24 kHz mono Float32)
```

At inference, the model alternates between:
1. **Text window** — consumes `TTSConstants.textWindowSize = 5` tokens, runs
   the split LM (base LM → TTS LM) to produce a conditioning hidden state.
2. **Speech window** — emits `TTSConstants.speechWindowSize = 6` speech latents
   via diffusion + decodes each to waveform via the acoustic tokenizer.

End-of-speech is detected by a per-step binary classifier on the TTS LM's
final hidden state (`> 0.5` → stop).

## Voice cloning via voice-cache

Speaker identity does **not** come from a reference waveform at generation
time. Instead, a precomputed **voice cache** (`.safetensors`) holds the
conditioning KV cache + hidden states for a specific speaker:

- `lm_hidden`, `tts_lm_hidden`, `neg_tts_lm_hidden`
- `lm_key_{i}`, `lm_value_{i}` for each base-LM layer
- `tts_lm_key_{i}`, `tts_lm_value_{i}` for each TTS-LM layer
- `neg_tts_lm_key_{i}`, `neg_tts_lm_value_{i}` for CFG negative conditioning

Loading a voice cache is instantaneous at runtime. Example caches ship at
[mzbac/vibevoice.swift](https://github.com/mzbac/vibevoice.swift/tree/main/voice_cache)
(MIT). Mint your own from any reference audio + transcript via
`VibeVoiceTTSModel.encodeAndSaveVoice(...)` or the CLI:

```bash
audio vibevoice-encode-voice reference.wav "exact transcript" \
    --output voices/my-voice.safetensors
```

The encoder runs the audio through `acoustic_tokenizer.encode` and the
transcript through both LMs, capturing per-layer KV caches and hidden
states. Encoding is fast: a 17-second clip on M2 Max takes ~2 s.

## Model parameters (Realtime-0.5B)

| Component | Params |
|---|---|
| Qwen2 backbone (24 layers, hidden 896, intermediate 4864, GQA 14/2) | ~460M |
| σ-VAE acoustic tokenizer (encoder + decoder) | ~40M |
| Diffusion head (4 layers, adaLN modulation, latent 64) | ~4M |
| Speech connector + TTS-input-types + EOS classifier | < 1M |
| **Total** | **~500M** |

## Weight bundles

| Bundle | Quantization | Size |
|---|---|---|
| `microsoft/VibeVoice-Realtime-0.5B` | BF16 | ~1 GB |
| `aufklarer/VibeVoice-Realtime-0.5B-MLX-INT4` | Qwen2 INT4, tokenizer+diffusion FP16 | ~350 MB |
| `aufklarer/VibeVoice-Realtime-0.5B-MLX-INT8` | Qwen2 INT8 | ~570 MB |
| `microsoft/VibeVoice-1.5B` | BF16 | ~3 GB |
| `aufklarer/VibeVoice-1.5B-MLX-INT4` | Qwen2 INT4 | ~1 GB |

Quantization is produced by `models/vibevoice/export/convert.py` in
`soniqo/speech-models` and uses MLX group-wise affine quantization (32-group,
INT4/INT8). Embeddings, norms, acoustic-tokenizer convs, and the EOS
classifier are kept in their source dtype.

## Source files

```
Sources/VibeVoiceTTS/
  VibeVoiceTTSModel.swift          Primary public API (fromPretrained, loadVoice, generate)
  VibeVoiceTTS+Protocols.swift     SpeechGenerationModel conformance
  Constants.swift                  AudioConstants, TTSConstants, TokenConstants
  Models/
    VibeVoiceStreamModel.swift     Split LM + inference loop + voice-cache loader
    Qwen2*.swift                   Qwen2 backbone layers
    AcousticTokenizer*.swift       σ-VAE encoder/decoder
    DiffusionHead.swift            4-layer DDPM head with adaLN modulation
    EOSClassifier.swift
  Layers/                          TimestepEmbedder, Normalization, StreamingConv1d
  Inference/                       DPMSolver, KVCache, WeightLoader
  Quantization/                    VibeVoiceQuantizer + manifest
  Errors/VibeVoiceError.swift
```

## License and attribution

The Swift module adapts [mzbac/vibevoice.swift](https://github.com/mzbac/vibevoice.swift)
(MIT). Each source file carries an MIT attribution header. Microsoft's
VibeVoice model weights are MIT. The long-form 1.5B is currently
disabled by Microsoft on the upstream HF repo — check availability before
running.
