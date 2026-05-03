"""
patch_whisper_model.py

Patches two files in the Qualcomm AI Hub SDK to load a custom
fine-tuned Whisper model from a local .pt file instead of downloading
from OpenAI's servers.

Files patched:
  1. qai_hub_models/models/_shared/whisper/model.py
     → adds custom load branch in from_pretrained()
  2. qai_hub_models/models/whisper_<size>_en/model.py
     → sets WHISPER_VERSION to your variant name

Usage:
    python3 configs/patch_whisper_model.py \
        --model-size   base \
        --model-variant base.en \
        --local-pt-path models/whisper-base.pt \
        --aihub-root   ai-hub-models_0.23/qai_hub_models

    # Dry run (prints patches, writes nothing):
    python3 configs/patch_whisper_model.py ... --dry-run
"""

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path


MODEL_DIR_MAP = {
    "tiny":   "whisper_tiny_en",
    "base":   "whisper_base_en",
    "small":  "whisper_small_en",
    "medium": "whisper_medium_en",
}

FROM_PRETRAINED_TEMPLATE = '''\
    @classmethod
    def from_pretrained(cls, model: str = "tiny.en"):
        import whisper

        # Custom fine-tuned model — patched by patch_whisper_model.py
        if model == "{variant}":
            local_path = "{pt_path}"
            print(f"[INFO] Loading custom Whisper from: {{local_path}}")
            return cls.from_source_model(whisper.load_model(local_path))

        return cls.from_source_model(whisper.load_model(model))
'''


def parse_args():
    p = argparse.ArgumentParser(description="Patch AI Hub SDK for custom Whisper model")
    p.add_argument("--model-size",    required=True, choices=list(MODEL_DIR_MAP))
    p.add_argument("--model-variant", required=True,
                   help="Variant name used in WHISPER_VERSION, e.g. base.en or tiny.hi")
    p.add_argument("--local-pt-path", required=True,
                   help="Path to local .pt file")
    p.add_argument("--aihub-root",    default="ai-hub-models_0.23/qai_hub_models")
    p.add_argument("--dry-run",       action="store_true")
    return p.parse_args()


def backup(path: Path):
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = path.with_suffix(f".py.bak_{ts}")
    shutil.copy2(path, bak)
    print(f"  [backup] {bak}")


def patch_shared(path: Path, variant: str, pt_path: str, dry_run: bool) -> bool:
    if not path.exists():
        print(f"[ERROR] Not found: {path}"); return False

    src = path.read_text()
    new_method = FROM_PRETRAINED_TEMPLATE.format(variant=variant, pt_path=pt_path)

    pattern = re.compile(
        r'(@classmethod\s+def from_pretrained\(cls.*?)(?=\n    @|\nclass |\Z)',
        re.DOTALL
    )
    m = pattern.search(src)
    new_src = src.replace(m.group(0), new_method.strip()) if m else src + "\n" + new_method

    print(f"\n[PATCH] {path}")
    print(f"  {'Would write' if dry_run else 'Writing'} new from_pretrained with variant={variant!r}")

    if not dry_run:
        backup(path)
        path.write_text(new_src)
        print("  ✅ Done")
    return True


def patch_version(path: Path, variant: str, dry_run: bool) -> bool:
    if not path.exists():
        print(f"[ERROR] Not found: {path}"); return False

    src     = path.read_text()
    new_line = f'WHISPER_VERSION = "{variant}"'
    pattern  = re.compile(r'^WHISPER_VERSION\s*=\s*["\'].*?["\']', re.MULTILINE)
    new_src  = pattern.sub(new_line, src) if pattern.search(src) else src + f"\n{new_line}\n"

    print(f"\n[PATCH] {path}")
    print(f"  {'Would set' if dry_run else 'Setting'}: {new_line}")

    if not dry_run:
        backup(path)
        path.write_text(new_src)
        print("  ✅ Done")
    return True


def main():
    args = parse_args()
    root = Path(args.aihub_root)

    shared_py  = root / "models" / "_shared" / "whisper" / "model.py"
    version_py = root / "models" / MODEL_DIR_MAP[args.model_size] / "model.py"

    print("=" * 55)
    print(f"  AI Hub SDK Patcher {'[DRY RUN] ' if args.dry_run else ''}")
    print("=" * 55)
    print(f"  Size    : {args.model_size}")
    print(f"  Variant : {args.model_variant}")
    print(f"  PT path : {args.local_pt_path}")

    ok1 = patch_shared(shared_py,  args.model_variant, args.local_pt_path, args.dry_run)
    ok2 = patch_version(version_py, args.model_variant, args.dry_run)

    if ok1 and ok2 and not args.dry_run:
        print(f"""
[DONE] Patches applied. Now export:

  python3 scripts/export_tflite.py \\
      --model-size {args.model_size} \\
      --chipset qualcomm-sa8295p \\
      --output-dir models/my-whisper
""")


if __name__ == "__main__":
    main()
