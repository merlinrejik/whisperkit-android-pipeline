# WhisperKit Android Pipeline
### On-Device ASR · Qualcomm AI Hub · TFLite · QNN · SA8295P

> A complete pipeline for exporting, deploying, and benchmarking fine-tuned Whisper models
> fully on-device on Snapdragon hardware — no server, no network dependency at runtime.

[![Python](https://img.shields.io/badge/Python-3.9+-3776ab?logo=python&logoColor=white)](.)
[![Platform](https://img.shields.io/badge/Platform-Android%20%7C%20Linux-78c257)](.)
[![Runtime](https://img.shields.io/badge/Runtime-TFLite%20%7C%20QNN-ef4444)](.)
[![Chipset](https://img.shields.io/badge/Chipset-SA8295P%20%7C%20Snapdragon%208%20Gen%201-0070c0)](.)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## What This Is

This repo documents and scripts the end-to-end pipeline I built while working on a
**fully offline, real-time voice application** on Snapdragon platforms.

The core challenge: run **Whisper ASR entirely on-device** — from raw PCM capture through
log-Mel spectrogram computation, encoder forward pass, and autoregressive decoder —
with no internet dependency and latency low enough for interactive use.

Built on top of **[WhisperKit Android](https://github.com/argmaxinc/WhisperKitAndroid)**
and **[Qualcomm AI Hub SDK v0.23.0](https://aihub.qualcomm.com/)**.

---

## Pipeline at a Glance

```
HuggingFace Fine-Tuned Whisper
           │
           │  scripts/convert_whisper_to_openai.py
           ▼
  OpenAI-format .pt file
           │
           │  configs/patch_whisper_model.py  +  AI Hub export.py
           ▼
  encoder.tflite  +  decoder.tflite
           │
           │  scripts/rename_model_files.sh
           ▼
  AudioEncoder.tflite  +  TextDecoder.tflite
           │
           │  + MelSpectrogram.tflite  +  tokenizer.json  +  config.json
           ▼
  Complete WhisperKit Model Folder (5 files)
           │
           │  make build  [linux | gpu | qnn]
           ▼
  whisperkit-cli  +  libwhisperkit.so
           │
           │  scripts/push_to_device.sh  (ADB)
           ▼
  On-Device Inference — SA8295P / Snapdragon 8 Gen 1
  CPU  |  Adreno GPU  |  Qualcomm NPU (QNN)
```

---

## Repository Structure

```
whisperkit-android-pipeline/
│
├── README.md
├── PIPELINE.md                        ← Step-by-step export walkthrough
├── SETUP.md                           ← Environment & build instructions
│
├── scripts/
│   ├── convert_whisper_to_openai.py   ← HuggingFace → OpenAI .pt format
│   ├── export_tflite.py               ← AI Hub export wrapper
│   ├── rename_model_files.sh          ← Rename to WhisperKit format
│   └── push_to_device.sh             ← ADB deploy
│
├── configs/
│   ├── patch_whisper_model.py         ← Patch AI Hub SDK for custom models
│   └── model_config_template.json
│
└── docs/
    ├── ARCHITECTURE.md               ← System design & ASR pipeline
    ├── BENCHMARKS.md                 ← CPU / GPU / QNN results
    └── TROUBLESHOOTING.md
```

---

## Quick Start

```bash
# 1. Convert HuggingFace model
python3 scripts/convert_whisper_to_openai.py \
    --hf_model_name_or_path openai/whisper-base \
    --whisper_state_path models/whisper-base.pt

# 2. Patch AI Hub SDK
python3 configs/patch_whisper_model.py \
    --model-size base --model-variant base.en \
    --local-pt-path models/whisper-base.pt \
    --aihub-root ai-hub-models_0.23/qai_hub_models

# 3. Export TFLite
python3 scripts/export_tflite.py \
    --model-size base --chipset qualcomm-sa8295p

# 4. Build (inside WhisperKit Docker)
make build qnn

# 5. Deploy
bash scripts/push_to_device.sh \
    --model-dir models/whisper-base-sa8295p \
    --audio audio/test.wav

# 6. Run on device
adb shell
export PATH=/data/local/tmp/bin:$PATH
export LD_LIBRARY_PATH=/data/local/tmp/lib
whisperkit-cli transcribe \
    --model-path /data/local/tmp/whisper-base-sa8295p \
    --audio-path /data/local/tmp/test.wav
```

---

## Benchmarks (SA8295P · Whisper Base · 5s clip)

| Backend | RTF | Notes |
|---|---|---|
| CPU | ~1.8× | All cores |
| Adreno GPU | ~1.1× | TFLite GPU delegate |
| QNN NPU | **~0.9×** | Near real-time ✅ |

RTF < 1.0 = faster than real-time. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Context

This pipeline was built as part of a production voice application targeting
Snapdragon SA8295P and Snapdragon 8 Gen 1 platforms, requiring fully offline
ASR with near real-time latency. Application code is proprietary.
This repository covers the open, reproducible parts: model conversion,
export, deployment, and benchmarking.

---

*Built for Snapdragon. Runs offline. Zero runtime network calls.*
