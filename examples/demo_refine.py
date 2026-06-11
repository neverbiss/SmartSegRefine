#!/usr/bin/env python3
"""
Demo: Refine a segmentation mask using VLM correction points.

This example shows how to:
1. Run SAM3 initial segmentation
2. Use a VLM to evaluate mask quality and generate correction points
3. Iteratively refine the mask using those points

Usage:
    python examples/demo_refine.py \
        --image path/to/image.jpg \
        --mask path/to/initial_mask.png \
        --answer path/to/answer.json \
        --checkpoint /mnt/sam3/sam3.pt
"""

import argparse
import os
import sys

# Add segrefine to path if running from examples/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from segrefine.refine import refine_single_image


def main():
    parser = argparse.ArgumentParser(description="SmartSegRefine Demo")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--mask", type=str, required=True, help="Path to initial SAM3 mask")
    parser.add_argument("--answer", type=str, required=True, help="Path to VLM answer.json")
    parser.add_argument("--checkpoint", type=str, default="/mnt/sam3/sam3.pt", help="SAM3 checkpoint")
    parser.add_argument("--output", type=str, default="refined_mask.png", help="Output mask path")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    result = refine_single_image(
        image_path=args.image,
        mask_path=args.mask,
        answer_json_path=args.answer,
        ckpt_path=args.checkpoint,
        output_path=args.output,
        device=args.device,
        sequential=True,
        use_mask_input=True,
    )

    print(f"\nResult: {result}")


if __name__ == "__main__":
    main()
