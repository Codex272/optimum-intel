#!/usr/bin/env python3
"""
Tiny MiniCPM-o-2_6 validation script for Optimum-Intel.

Loads the tiny model and runs a minimal inference (forward pass and generation)
to confirm correctness. Supports loading from a local path or HuggingFace repo.
"""

import os
import sys
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def main():
    parser = argparse.ArgumentParser(description="Validate tiny MiniCPM-o-2_6 model")
    parser.add_argument(
        "model_path",
        nargs="?",
        default="./tiny-random-MiniCPM-o-2_6",
        help="Path to model dir or HuggingFace model ID",
    )
    parser.add_argument(
        "--openvino",
        action="store_true",
        help="Use OVModelForVisualCausalLM (Optimum-Intel) instead of PyTorch",
    )
    args = parser.parse_args()

    model_path = args.model_path
    if not os.path.isdir(model_path) and not model_path.startswith(("http", ".")):
        model_path = model_path  # assume HF repo ID

    logger.info("Loading model from %s", model_path)

    try:
        import torch
        from PIL import Image
        from transformers import AutoModel, AutoProcessor
    except ImportError as e:
        logger.error(
            "Missing dependencies. Install: pip install -r requirements.txt "
            "(or at least: torch transformers Pillow). "
            "For MiniCPM-o, see requirements.txt for full dependency list."
        )
        return 1

    trust_remote_code = True

    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    except Exception as e:
        logger.error("Failed to load processor: %s", e)
        return 1

    if args.openvino:
        try:
            from optimum.intel.openvino import OVModelForVisualCausalLM

            model = OVModelForVisualCausalLM.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
        except ImportError:
            logger.error("Optimum-Intel not installed. Run: pip install optimum[openvino]")
            return 1
    else:
        try:
            model = AutoModel.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
            model = model.to(dtype=torch.bfloat16, device="cpu")
        except Exception as e:
            logger.error("Failed to load model: %s", e)
            return 1

    model.eval()

    # Minimal test: use chat interface (MiniCPMO expects msgs + image)
    image = Image.new("RGB", (224, 224), color=(128, 128, 128))
    msgs = [{"role": "user", "content": [image, "What is in the image?"]}]

    try:
        if hasattr(model, "chat"):
            # PyTorch MiniCPMO: use chat interface
            with torch.no_grad():
                outputs = model.chat(
                    msgs=msgs,
                    processor=processor,
                    tokenizer=processor.tokenizer,
                    max_new_tokens=5,
                    sampling=False,
                )
            logger.info("Chat (forward) OK. Output type: %s", type(outputs))
        elif args.openvino:
            # OVModelForVisualCausalLM: use preprocess_inputs + generate
            preprocessors = {"processor": processor}
            inputs = model.preprocess_inputs(
                text="What is in the image?", image=image, **preprocessors
            )
            with torch.no_grad():
                gen_outputs = model.generate(**inputs, max_new_tokens=5)
            decoded = processor.tokenizer.batch_decode(
                gen_outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            logger.info("Generation OK. Decoded: %s", decoded)
        else:
            logger.error("Model has no chat() and --openvino not set")
            return 1
    except Exception as e:
        logger.error("Forward/generation failed: %s", e)
        import traceback
        traceback.print_exc()
        if not args.openvino:
            logger.info("Tip: If using a PyTorch model, try --openvino with an exported OpenVINO model.")
        return 1

    logger.info("Validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
