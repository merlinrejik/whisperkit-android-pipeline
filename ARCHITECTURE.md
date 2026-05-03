# System Architecture — On-Device Whisper ASR Pipeline

## Overview

The pipeline runs **Whisper ASR entirely on-device** across three stages:
audio capture → spectrogram → encoder-decoder inference.
No network calls occur at runtime.

---

## Full Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                    Android Device                       │
│                                                         │
│  Microphone                                             │
│      │                                                  │
│      │ AAudio / Oboe                                    │
│      │ PCM 16kHz mono  (< 20ms capture latency)        │
│      ▼                                                  │
│  ┌─────────────────────────────────┐                   │
│  │       MelSpectrogram.tflite     │                   │
│  │  PCM → 80-band log-Mel, ~5ms   │                   │
│  └──────────────┬──────────────────┘                   │
│                 │  [80 × 3000] float tensor             │
│                 ▼                                       │
│  ┌─────────────────────────────────┐                   │
│  │      AudioEncoder.tflite        │  ← Whisper Enc    │
│  │  CNN + Transformer encoder      │                   │
│  │  Runs on: CPU | Adreno | QNN    │                   │
│  └──────────────┬──────────────────┘                   │
│                 │  [1 × 1500 × n_state] embeddings      │
│                 ▼                                       │
│  ┌─────────────────────────────────┐                   │
│  │      TextDecoder.tflite         │  ← Whisper Dec    │
│  │  Autoregressive transformer     │                   │
│  │  Cross-attention on enc output  │                   │
│  │  Runs on: CPU | Adreno | QNN    │                   │
│  └──────────────┬──────────────────┘                   │
│                 │  token ids                            │
│                 ▼                                       │
│            tokenizer.json                              │
│                 │  decoded text                         │
│                 ▼                                       │
│         Application Layer                              │
│         (C++ / Kotlin / Python)                        │
└─────────────────────────────────────────────────────────┘
```

---

## Model File Roles

| File | Role | Size (Base) |
|---|---|---|
| `MelSpectrogram.tflite` | PCM → log-Mel spectrogram | ~50 KB |
| `AudioEncoder.tflite` | Whisper encoder (CNN + Transformer) | ~90 MB |
| `TextDecoder.tflite` | Autoregressive token decoder | ~90 MB |
| `tokenizer.json` | Token ID → text | ~2 MB |
| `config.json` | Model hyperparameters | ~2 KB |

---

## Execution Backends

WhisperKit Android supports three execution backends selectable at build time:

```
whisperkit-cli  ──build flag──►  Backend
                linux            CPU (XNNPACK / default TFLite)
                gpu              Adreno GPU (TFLite GPU delegate)
                qnn              Qualcomm NPU (QNN runtime)
```

On SA8295P, the QNN backend achieves sub-real-time RTF (~0.9×) for Whisper Base.

---

## Native Library Stack

```
Application (Kotlin / Python)
        │
        │  JNI
        ▼
libwhisperkit.so         ← WhisperKit Android core
        │
        ├── libtensorflowlite.so              ← TFLite runtime
        ├── libtensorflowlite_gpu_delegate.so ← Adreno GPU delegate
        ├── libavcodec/avformat/avutil.so      ← FFmpeg (audio decode)
        ├── libswresample.so                   ← Audio resampling
        └── libtokenizers_sys.so               ← Rust tokenizer
```

---

## Audio Capture (AAudio / Oboe)

```
Device Microphone
      │
      │  AAudio low-latency stream
      │  Format: PCM_FLOAT, 16000 Hz, mono
      │  Capture latency: < 20ms (measured)
      ▼
PCM buffer (30s context window, sliding)
      │
      │  Voice Activity Detection (VAD)
      │  End-of-speech triggers inference
      ▼
MelSpectrogram.tflite
```

---

## Model Export Pipeline (Development time)

```
HuggingFace fine-tuned Whisper
        │
        │  convert_whisper_to_openai.py
        ▼
OpenAI .pt checkpoint
        │
        │  patch_whisper_model.py
        │  → patches AI Hub SDK model.py
        ▼
Qualcomm AI Hub SDK (v0.23.0)
  export.py --target-runtime tflite --chipset qualcomm-sa8295p
        │
        ▼
encoder.tflite + decoder.tflite
        │
        │  rename_model_files.sh
        ▼
AudioEncoder.tflite + TextDecoder.tflite
        │
        │  + MelSpectrogram.tflite + tokenizer.json + config.json
        ▼
Complete model folder (5 files) → push_to_device.sh → On-device inference
```

---

## Supported Platforms

| Platform | CPU | Adreno GPU | QNN NPU | Notes |
|---|---|---|---|---|
| Snapdragon SA8295P | ✅ | ✅ | ✅ | Automotive-grade |
| Snapdragon 8 Gen 1 | ✅ | ✅ | ✅ | Mobile flagship |
| Linux x86/ARM | ✅ | — | — | Development / testing |
