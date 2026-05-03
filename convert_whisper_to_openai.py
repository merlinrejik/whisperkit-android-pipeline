"""
convert_whisper_to_openai.py

Converts a HuggingFace fine-tuned Whisper model to the OpenAI Whisper .pt format
required by the Qualcomm AI Hub SDK export pipeline.

Usage:
    python3 scripts/convert_whisper_to_openai.py \
        --hf_model_name_or_path openai/whisper-base \
        --whisper_state_path models/whisper-base.pt

    # Fine-tuned example:
    python3 scripts/convert_whisper_to_openai.py \
        --hf_model_name_or_path ARTPARK-IISc/whisper-tiny-vaani-hindi \
        --whisper_state_path models/whisper-tiny-hi.pt

Requirements:
    pip install transformers torch
"""

import argparse
import torch
from pathlib import Path


# HuggingFace config key → OpenAI dims key
HF_TO_OPENAI_DIMS = {
    "d_model":                 "n_audio_state",
    "encoder_attention_heads": "n_audio_head",
    "encoder_layers":          "n_audio_layer",
    "decoder_attention_heads": "n_text_head",
    "decoder_layers":          "n_text_layer",
    "vocab_size":              "n_vocab",
    "max_source_positions":    "n_audio_ctx",
    "max_target_positions":    "n_text_ctx",
    "num_mel_bins":            "n_mels",
}


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert HuggingFace Whisper to OpenAI .pt format"
    )
    p.add_argument("--hf_model_name_or_path", required=True,
                   help="HuggingFace model name or local path")
    p.add_argument("--whisper_state_path", required=True,
                   help="Output path for .pt file")
    return p.parse_args()


def hf_config_to_dims(hf_cfg: dict) -> dict:
    return {oa: hf_cfg[hf] for hf, oa in HF_TO_OPENAI_DIMS.items() if hf in hf_cfg}


def remap_state_dict(hf_state: dict) -> dict:
    """Strip HF 'model.' prefix; drop tied proj_out weight."""
    out = {}
    for k, v in hf_state.items():
        if k == "proj_out.weight":
            continue          # tied to token_embedding, skip
        new_k = k[len("model."):] if k.startswith("model.") else k
        out[new_k] = v
    return out


def main():
    args = parse_args()

    try:
        from transformers import WhisperForConditionalGeneration, WhisperConfig
    except ImportError:
        raise ImportError("Run: pip install transformers")

    print(f"[INFO] Loading: {args.hf_model_name_or_path}")
    config = WhisperConfig.from_pretrained(args.hf_model_name_or_path)
    model  = WhisperForConditionalGeneration.from_pretrained(
        args.hf_model_name_or_path, torch_dtype=torch.float32
    )
    model.eval()

    dims     = hf_config_to_dims(config.to_dict())
    oa_state = remap_state_dict(model.state_dict())
    ckpt     = {"dims": dims, "model_state_dict": oa_state}

    out = Path(args.whisper_state_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)

    mb = out.stat().st_size / 1024 ** 2
    print(f"[DONE] Saved: {out}  ({mb:.1f} MB)")
    print(f"       dims : {dims}")
    print(f"\nNext: python3 configs/patch_whisper_model.py --local-pt-path {out} ...")


if __name__ == "__main__":
    main()
