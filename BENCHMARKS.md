# Benchmarks — SA8295P & Snapdragon 8 Gen 1

All benchmarks run via `whisperkit-cli` on-device.
Audio: 16kHz mono WAV clips.
RTF (Real-Time Factor) = inference_time / audio_duration. Lower is better. < 1.0 = real-time.

---

## Whisper Base (74M params) · 5s clip

| Backend | RTF | Latency | Notes |
|---|---|---|---|
| CPU | ~1.8× | ~9.0s | All cores, XNNPACK |
| Adreno GPU | ~1.1× | ~5.5s | TFLite GPU delegate |
| QNN NPU | **~0.9×** | ~4.5s | Sub real-time ✅ |

---

## Whisper Small (244M params) · 5s clip

| Backend | RTF | Latency | Notes |
|---|---|---|---|
| CPU | ~4.2× | ~21s | Not suitable for live use |
| Adreno GPU | ~2.4× | ~12s | Acceptable for batch |
| QNN NPU | ~1.8× | ~9s | Best accuracy tradeoff |

---

## Whisper Tiny (39M params) · 5s clip

| Backend | RTF | Latency | Notes |
|---|---|---|---|
| CPU | ~0.6× | ~3.0s | Real-time ✅ |
| Adreno GPU | ~0.4× | ~2.0s | Fast ✅ |
| QNN NPU | ~0.3× | ~1.5s | Very fast ✅ |

---

## Audio Capture Overhead

| Stage | Latency |
|---|---|
| PCM capture (AAudio/Oboe) | < 20ms |
| MelSpectrogram.tflite | ~5ms |
| Encoder + Decoder | see RTF above |

---

## Notes

- RTF values measured on SA8295P.
- QNN backend requires `make build qnn` and QNN runtime libraries on device.
- GPU backend uses TFLite GPU delegate (`make build gpu`).
- Fine-tuned models (e.g. Hindi Whisper Tiny) show similar RTF with improved
  WER on target-language audio.
- Whisper Base on QNN is the practical sweet spot for interactive applications:
  sub-real-time latency with high English accuracy.
