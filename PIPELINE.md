# End-to-End Export Pipeline

Step-by-step walkthrough from a HuggingFace Whisper model to on-device TFLite inference.

---

## Step 1 — Convert HuggingFace → OpenAI .pt

```bash
python3 scripts/convert_whisper_to_openai.py \
    --hf_model_name_or_path <hf-model-name> \
    --whisper_state_path models/<output>.pt
```

Output: `models/<output>.pt`

The script remaps HuggingFace parameter names (`model.encoder.*`, `model.decoder.*`)
to the OpenAI Whisper naming convention expected by the AI Hub SDK.

---

## Step 2 — Patch AI Hub SDK

Two files in the AI Hub SDK need editing to support a custom `.pt` file:

**Option A — automated:**
```bash
python3 configs/patch_whisper_model.py \
    --model-size <tiny|base|small|medium> \
    --model-variant <variant-name> \
    --local-pt-path models/<output>.pt \
    --aihub-root ai-hub-models_0.23/qai_hub_models
```

**Option B — manual:**

`qai_hub_models/models/_shared/whisper/model.py`:
```python
@classmethod
def from_pretrained(cls, model: str = "tiny.en"):
    import whisper
    if model == "<your-variant>":
        return cls.from_source_model(whisper.load_model("<path-to.pt>"))
    return cls.from_source_model(whisper.load_model(model))
```

`qai_hub_models/models/whisper_<size>_en/model.py`:
```python
WHISPER_VERSION = "<your-variant>"
```

---

## Step 3 — Export TFLite (AI Hub)

```bash
python3 scripts/export_tflite.py \
    --model-size base \
    --chipset qualcomm-sa8295p \
    --runtime tflite \
    --output-dir models/whisper-base
```

Or manually:
```bash
cd ai-hub-models_0.23/qai_hub_models/models/whisper_base_en
python3 export.py --target-runtime tflite --chipset qualcomm-sa8295p
```

Outputs: `encoder.tflite`, `decoder.tflite`

---

## Step 4 — Rename to WhisperKit Format

```bash
bash scripts/rename_model_files.sh \
    --input-dir  <ai-hub-export-dir> \
    --output-dir models/whisper-base
```

| AI Hub Output | WhisperKit Name |
|---|---|
| `encoder.tflite` | `AudioEncoder.tflite` |
| `decoder.tflite` | `TextDecoder.tflite` |

---

## Step 5 — Complete the Model Folder

Download the remaining 3 files and add them to your model folder:

```
models/whisper-base/
├── AudioEncoder.tflite    ✅ from AI Hub
├── TextDecoder.tflite     ✅ from AI Hub
├── MelSpectrogram.tflite  ← argmaxinc/whisperkit-litert (HuggingFace)
├── tokenizer.json         ← HuggingFace model page
└── config.json            ← HuggingFace model page
```

---

## Step 6 — Build WhisperKit Android

```bash
cd WhisperKitAndroid
make setup    # first time only
make env      # enter Docker

# Inside Docker:
make build qnn     # Qualcomm NPU
make build gpu     # Adreno GPU
make build linux   # CPU / Linux
```

Outputs:
```
build/android/whisperkit-cli
build/android/libwhisperkit.so
external/libs/android/*.so
```

---

## Step 7 — Deploy & Run

```bash
bash scripts/push_to_device.sh \
    --model-dir models/whisper-base \
    --audio audio/test.wav

adb shell
export PATH=/data/local/tmp/bin:$PATH
export LD_LIBRARY_PATH=/data/local/tmp/lib
whisperkit-cli transcribe \
    --model-path /data/local/tmp/whisper-base \
    --audio-path /data/local/tmp/test.wav
```

---

## Supported Chipsets

| Chipset | CPU | Adreno GPU | QNN NPU |
|---|---|---|---|
| Snapdragon SA8295P | ✅ | ✅ | ✅ |
| Snapdragon 8 Gen 1 | ✅ | ✅ | ✅ |
