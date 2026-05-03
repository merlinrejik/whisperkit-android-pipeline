"""
export_tflite.py

Wrapper around the Qualcomm AI Hub export.py.
Exports a Whisper model to TFLite targeting SA8295P or Snapdragon 8 Gen 1,
then renames outputs to WhisperKit Android format.

Usage:
    python3 scripts/export_tflite.py \
        --model-size base \
        --chipset qualcomm-sa8295p \
        --output-dir models/whisper-base

    python3 scripts/export_tflite.py \
        --model-size small \
        --chipset qualcomm-snapdragon-8-gen-1 \
        --output-dir models/whisper-small

Requirements:
    pip install qai-hub
    AI Hub SDK cloned at ai-hub-models_0.23/
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


SUPPORTED_SIZES = ["tiny", "base", "small", "medium"]
SUPPORTED_CHIPS = ["qualcomm-sa8295p", "qualcomm-snapdragon-8-gen-1"]

MODEL_DIR_MAP = {
    "tiny":   "whisper_tiny_en",
    "base":   "whisper_base_en",
    "small":  "whisper_small_en",
    "medium": "whisper_medium_en",
}

RENAME_MAP = {
    "encoder.tflite": "AudioEncoder.tflite",
    "decoder.tflite": "TextDecoder.tflite",
}


def parse_args():
    p = argparse.ArgumentParser(description="Export Whisper to TFLite via Qualcomm AI Hub")
    p.add_argument("--model-size",  required=True, choices=SUPPORTED_SIZES)
    p.add_argument("--chipset",     default="qualcomm-sa8295p", choices=SUPPORTED_CHIPS)
    p.add_argument("--runtime",     default="tflite", choices=["tflite", "qnn"])
    p.add_argument("--aihub-root",  default="ai-hub-models_0.23/qai_hub_models")
    p.add_argument("--output-dir",  default="models")
    p.add_argument("--model-name",  default=None,
                   help="Output folder name (default: whisper-<size>)")
    return p.parse_args()


def run_export(export_dir: Path, runtime: str, chipset: str):
    cmd = [
        sys.executable, "export.py",
        "--target-runtime", runtime,
        "--chipset",        chipset,
    ]
    print(f"\n[CMD] {' '.join(cmd)}")
    print(f"[CWD] {export_dir}\n")
    result = subprocess.run(cmd, cwd=str(export_dir))
    if result.returncode != 0:
        print("[ERROR] Export failed.")
        sys.exit(result.returncode)


def collect_and_rename(export_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    for src_name, dst_name in RENAME_MAP.items():
        matches = list(export_dir.rglob(src_name))
        if matches:
            dst = output_dir / dst_name
            shutil.copy2(matches[0], dst)
            print(f"  {matches[0].name}  →  {dst}")
            found += 1
        else:
            print(f"  [WARN] {src_name} not found under {export_dir}")
    return found


def main():
    args = parse_args()

    aihub_root  = Path(args.aihub_root)
    export_dir  = aihub_root / "models" / MODEL_DIR_MAP[args.model_size]
    model_name  = args.model_name or f"whisper-{args.model_size}"
    output_dir  = Path(args.output_dir) / model_name

    if not export_dir.exists():
        print(f"[ERROR] AI Hub model dir not found: {export_dir}")
        print(f"        Clone ai-hub-models at commit ae3fc378 (see SETUP.md)")
        sys.exit(1)

    print("=" * 55)
    print(f"  Whisper TFLite Export")
    print("=" * 55)
    print(f"  Model   : {args.model_size}")
    print(f"  Chipset : {args.chipset}")
    print(f"  Runtime : {args.runtime}")
    print(f"  Output  : {output_dir}")
    print("=" * 55)

    run_export(export_dir, args.runtime, args.chipset)
    found = collect_and_rename(export_dir, output_dir)

    print(f"""
[DONE] {found}/2 TFLite files exported → {output_dir}/

Still needed (add manually):
  MelSpectrogram.tflite → https://huggingface.co/argmaxinc/whisperkit-litert
  tokenizer.json        → HuggingFace model page
  config.json           → HuggingFace model page

Final layout:
  {output_dir}/
  ├── AudioEncoder.tflite   ✅
  ├── TextDecoder.tflite    ✅
  ├── MelSpectrogram.tflite ← add manually
  ├── tokenizer.json        ← add manually
  └── config.json           ← add manually
""")


if __name__ == "__main__":
    main()
