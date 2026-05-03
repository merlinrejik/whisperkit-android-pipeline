#!/usr/bin/env bash
# push_to_device.sh
#
# Deploys WhisperKit Android CLI, native libraries, model folder,
# and test audio to a connected Android device via ADB.
#
# Usage:
#   bash scripts/push_to_device.sh \
#       --model-dir models/whisper-base \
#       --audio     audio/test.wav \
#       [--libs-dir external/libs/android] \
#       [--cli-path build/android/whisperkit-cli]

set -euo pipefail

MODEL_DIR=""
AUDIO_FILE=""
LIBS_DIR="external/libs/android"
CLI_PATH="build/android/whisperkit-cli"
TMP="/data/local/tmp"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-dir) MODEL_DIR="$2";  shift 2 ;;
        --audio)     AUDIO_FILE="$2"; shift 2 ;;
        --libs-dir)  LIBS_DIR="$2";   shift 2 ;;
        --cli-path)  CLI_PATH="$2";   shift 2 ;;
        *) echo "[ERROR] Unknown: $1"; exit 1 ;;
    esac
done

[[ -z "$MODEL_DIR" ]] && { echo "--model-dir required"; exit 1; }
command -v adb &>/dev/null || { echo "[ERROR] adb not found"; exit 1; }
adb devices | grep -q "device$" || { echo "[ERROR] No device connected"; exit 1; }

MODEL_FOLDER=$(basename "$MODEL_DIR")

echo "============================================================"
echo "  WhisperKit Android — ADB Deploy"
echo "============================================================"

# 1. Libraries
if [[ -d "$LIBS_DIR" ]]; then
    echo "[1/4] Pushing native libs → $TMP/lib/"
    adb shell "mkdir -p $TMP/lib"
    adb push "$LIBS_DIR"/* "$TMP/lib/"
    echo "      ✅ done"
else
    echo "[1/4] Libs dir not found ($LIBS_DIR) — skipping"
fi

# 2. CLI binary
if [[ -f "$CLI_PATH" ]]; then
    echo "[2/4] Pushing whisperkit-cli → $TMP/bin/"
    adb shell "mkdir -p $TMP/bin"
    adb push "$CLI_PATH" "$TMP/bin/whisperkit-cli"
    adb shell "chmod +x $TMP/bin/whisperkit-cli"
    echo "      ✅ done"
else
    echo "[2/4] CLI not found ($CLI_PATH) — skipping"
fi

# 3. Model folder
echo "[3/4] Pushing model → $TMP/$MODEL_FOLDER/"
adb push "$MODEL_DIR" "$TMP/"
echo "      ✅ done"

# 4. Audio
if [[ -n "$AUDIO_FILE" && -f "$AUDIO_FILE" ]]; then
    AUDIO_FNAME=$(basename "$AUDIO_FILE")
    echo "[4/4] Pushing audio → $TMP/$AUDIO_FNAME"
    adb push "$AUDIO_FILE" "$TMP/$AUDIO_FNAME"
    echo "      ✅ done"
else
    AUDIO_FNAME="test.wav"
    echo "[4/4] No audio specified — skipping"
fi

echo "============================================================"
echo "  Run on device:"
echo ""
echo "    adb shell"
echo "    export PATH=$TMP/bin:\$PATH"
echo "    export LD_LIBRARY_PATH=$TMP/lib"
echo ""
echo "    whisperkit-cli transcribe \\"
echo "        --model-path $TMP/$MODEL_FOLDER \\"
echo "        --audio-path $TMP/$AUDIO_FNAME"
echo "============================================================"
