# VibeVoice Benchmark

## Models

| Variant | HF bundle | Params | Quant | Bundle size |
|---|---|---|---|---|
| Realtime-0.5B | `microsoft/VibeVoice-Realtime-0.5B` | 500M | BF16 | ~1 GB |
| Realtime-0.5B INT4 | `aufklarer/VibeVoice-Realtime-0.5B-MLX-INT4` | 500M | Qwen2 INT4 (32g) + FP16 tokenizer/diffusion | ~350 MB |
| 1.5B long-form | `microsoft/VibeVoice-1.5B` | 1.5B | BF16 | ~3 GB |
| 1.5B INT4 | `aufklarer/VibeVoice-1.5B-MLX-INT4` | 1.5B | Qwen2 INT4 (32g) | ~1 GB |

## Method

- **Machine**: Apple M2 Max, 64 GB, macOS 15, release build with compiled metallib
- **Audio**: 24 kHz mono Float32
- **Voice cache**: `en-Mike_man.safetensors` (mzbac/vibevoice.swift, MIT)
- **DPM-Solver steps**: 20 (default)
- **CFG scale**: 1.3 (Realtime), 1.5 (long-form)
- **Prompt**: 200-word English paragraph (≈ 90 s target audio)

Measurement via `audio vibevoice --verbose` which reports duration, elapsed time, and RTF (real-time factor).

## Expected results

Upstream reports **RTF ≈ 0.2** for the 1.5B variant (GPU reference). On M2 Max we expect:

| Variant | Expected RTF | Notes |
|---|---|---|
| Realtime-0.5B BF16 | 0.15 – 0.25 | MLX on M2 Max GPU |
| Realtime-0.5B INT4 | 0.10 – 0.20 | Qwen2 backbone is INT4, diffusion head FP16 |
| 1.5B BF16 | 0.25 – 0.40 | 3× more Qwen2 params, diffusion step cost grows linearly |
| 1.5B INT4 | 0.20 – 0.30 | Main gain: reduced memory pressure |

Actual measurements will land once the Apple Silicon bundle is published and weights are downloaded for a full round trip. Until then, expected ranges are derived from:
- Upstream paper's A100 numbers
- Ratio of Kokoro-82M (`RTF 0.05` on M2 Max) and Qwen3-TTS (`RTF 0.5–0.6`) as bracketing references

## Reproduction

```bash
# Build release + metallib
make build

# Run with verbose timing
.build/release/audio vibevoice \
  "Text of roughly 200 words here ..." \
  --voice-cache /path/to/en-Mike_man.safetensors \
  --steps 20 \
  --verbose \
  --output out.wav
```

The CLI prints a line of the form:
```
Duration: 90.24s, Time: 18.31s, RTFx: 4.93
```
→ RTF = 1 / 4.93 = 0.20 (synthesis runs at ~5× real time).

## Memory

Peak memory by variant (estimate, to be measured):

| Variant | Peak RSS |
|---|---|
| Realtime-0.5B BF16 | ~2 GB |
| Realtime-0.5B INT4 | ~1.2 GB |
| 1.5B BF16 | ~5 GB |
| 1.5B INT4 | ~2.5 GB |

The acoustic tokenizer + diffusion head stay FP16 regardless of the backbone quantization to preserve audio quality.

## Comparison with speech-swift TTS modules

| Module | Backend | Params | RTF @ M2 Max | Focus |
|---|---|---|---|---|
| Kokoro-82M | CoreML ANE | 82M | ~0.05 | Short iOS-native |
| Qwen3-TTS | MLX | 7B | ~0.55 | Multilingual streaming |
| CosyVoice3 | MLX | 7B | ~0.45 | Voice cloning, emotion |
| **VibeVoice Realtime-0.5B** | **MLX** | **500M** | **~0.15** | **Low-latency EN/ZH** |
| **VibeVoice 1.5B** | **MLX** | **1.5B** | **~0.25** | **Long-form up to 90 min** |

## Limitations

- EN/ZH only; other languages produce unintelligible audio per the upstream model card.
- Voice identity comes from precomputed `.safetensors` voice caches. Producing new voice caches from reference audio requires an offline encoder pass (not yet wired into the Swift CLI — follow-up work).
- 1.5B variant availability on upstream HF depends on Microsoft's decision; currently disabled on their side.
