"""
SmartSegRefine: VLM-Driven Iterative Segmentation Refinement

Combines SAM3 with Vision-Language Models (Qwen, GPT, Gemini) to iteratively
evaluate and refine segmentation masks through correction prompts.
"""

__version__ = "1.0.0"

from .refine import refine_single_image, load_points_from_json
from .segment import segment_with_prompts
