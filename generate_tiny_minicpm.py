#!/usr/bin/env python3
"""
Tiny MiniCPM-o-2_6 model generation script for Optimum-Intel validation.

Creates a minimal (~6MB) random version of MiniCPM-o-2_6 by drastically reducing:
- LLM dimensions (hidden_size, num_layers, intermediate_size)
- Vision encoder dimensions
- Audio encoder/decoder dimensions
- TTS dimensions

Uses patched modeling (num_heads=max(1, embed_dim//128)) to allow hidden_size < 128.

Output: HuggingFace-compatible model with config, safetensors, processor, tokenizer.
"""

import os
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Silence verbose HuggingFace logs
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# Custom code files from MiniCPM-o-2_6 to ship with our model
CUSTOM_CODE_FILES = [
    "configuration_minicpm.py",
    "modeling_minicpmo.py",
    "modeling_navit_siglip.py",
    "image_processing_minicpmv.py",
    "processing_minicpmo.py",
    "resampler.py",
    "utils.py",
]


def _find_transformers_modules_cache() -> str | None:
    """Find the transformers_modules cache dir for MiniCPM-o-2_6."""
    try:
        from huggingface_hub import constants
        hf_cache = os.path.dirname(constants.HF_HUB_CACHE)
        modules_dir = os.path.join(hf_cache, "modules", "transformers_modules", "openbmb", "MiniCPM-o-2_6")
        if not os.path.isdir(modules_dir):
            return None
        for name in os.listdir(modules_dir):
            path = os.path.join(modules_dir, name, "modeling_minicpmo.py")
            if os.path.isfile(path):
                return os.path.join(modules_dir, name)
    except Exception:
        pass
    return None


def _patch_resampler_in_cache(cache_dir: str) -> None:
    """Patch modeling_minicpmo.py in cache so num_heads >= 1 for small embed_dim."""
    path = os.path.join(cache_dir, "modeling_minicpmo.py")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    if "num_heads=max(1, embed_dim // 128)" in content:
        return
    content = content.replace(
        "num_heads=embed_dim // 128,",
        "num_heads=max(1, embed_dim // 128),",
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _copy_and_patch_custom_code(model_cache_dir: str, output_dir: str) -> None:
    """Copy custom code from cache to output dir with resampler patch for small hidden_size."""
    os.makedirs(output_dir, exist_ok=True)
    for fname in CUSTOM_CODE_FILES:
        src = os.path.join(model_cache_dir, fname)
        if not os.path.isfile(src):
            continue
        dst = os.path.join(output_dir, fname)
        with open(src, "r", encoding="utf-8") as f:
            content = f.read()
        if fname == "modeling_minicpmo.py":
            content = content.replace(
                "num_heads=embed_dim // 128,",
                "num_heads=max(1, embed_dim // 128),",
            )
        with open(dst, "w", encoding="utf-8") as f:
            f.write(content)


def main():
    try:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoConfig, AutoModel, AutoProcessor, AutoTokenizer
    except ImportError as e:
        logger.error(
            "Missing dependencies. Install: pip install -r requirements.txt "
            "(or at least: torch transformers huggingface_hub). "
            "MiniCPM-o also requires Pillow, soundfile, torchaudio, librosa, vocos, vector-quantize-pytorch."
        )
        sys.exit(1)

    MODEL_ID = "openbmb/MiniCPM-o-2_6"
    OUTPUT_DIR = os.environ.get("TINY_MINICPM_OUTPUT", "./tiny-random-MiniCPM-o-2_6")
    device = "cpu"

    logger.info("Loading base config from %s", MODEL_ID)
    cfg = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)

    # Get model cache and patch resampler for small hidden_size
    cache_dir = snapshot_download(repo_id=MODEL_ID, allow_patterns="*.py")
    # Patch transformers_modules (used by from_config) and copy patched code to output
    tf_cache = _find_transformers_modules_cache()
    if tf_cache:
        _patch_resampler_in_cache(tf_cache)
    else:
        logger.warning(
            "Transformers modules cache not found. If AutoModel.from_config fails with num_heads=0, "
            "run once with internet access so HuggingFace can cache the MiniCPM-o module."
        )
    _copy_and_patch_custom_code(cache_dir, OUTPUT_DIR)

    # --- LLM: Minimal dimensions (~6-7MB model.safetensors, embed_dim must be divisible by 4) ---
    cfg.hidden_size = 12
    cfg.num_hidden_layers = 1
    cfg.num_attention_heads = 1
    cfg.num_key_value_heads = 1
    cfg.intermediate_size = 16
    cfg.max_window_layers = 1

    # --- Vision: Minimal (vision_dim feeds resampler kv_dim) ---
    cfg.vision_config.hidden_size = 8
    cfg.vision_config.num_hidden_layers = 1
    cfg.vision_config.num_attention_heads = 1
    cfg.vision_config.intermediate_size = 8

    # --- Audio (Whisper): Minimal ---
    cfg.audio_config.d_model = 32
    cfg.audio_config.encoder_layers = 1
    cfg.audio_config.decoder_layers = 1
    cfg.audio_config.encoder_attention_heads = 1
    cfg.audio_config.decoder_attention_heads = 1
    cfg.audio_config.encoder_ffn_dim = 32
    cfg.audio_config.decoder_ffn_dim = 32

    # --- TTS: Minimal, llm_dim must match hidden_size ---
    cfg.tts_config.llm_dim = cfg.hidden_size
    cfg.tts_config.hidden_size = 8
    cfg.tts_config.intermediate_size = 4
    cfg.tts_config.num_layers = 1
    cfg.tts_config.num_hidden_layers = 1
    cfg.tts_config.num_heads = 1
    cfg.tts_config.num_attention_heads = 1
    cfg.tts_config.num_mel_bins = 8
    cfg.tts_config.num_text_tokens = 16
    cfg.tts_config.num_audio_tokens = 8

    # Disable audio and TTS for image-text-to-text only (~6MB target)
    cfg.init_audio = False
    cfg.init_tts = False

    logger.info("Building tiny model from config...")
    model = AutoModel.from_config(cfg, trust_remote_code=True)
    model = model.to(dtype=torch.bfloat16, device=device)

    logger.info("Loading tokenizer and processor...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    if hasattr(model, "processor") and model.processor is not None:
        processor = model.processor
    else:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logger.info("Saving model, tokenizer, and processor to %s", OUTPUT_DIR)
    model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    # Report size
    total_size = sum(
        os.path.getsize(os.path.join(OUTPUT_DIR, f))
        for f in os.listdir(OUTPUT_DIR)
        if os.path.isfile(os.path.join(OUTPUT_DIR, f))
    )
    total_size_mb = total_size / (1024 * 1024)
    logger.info("Done. Total size: %.2f MB", total_size_mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
