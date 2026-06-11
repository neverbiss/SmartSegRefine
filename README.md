<div align="center">

# SmartSegRefine

### VLM-Driven Iterative Segmentation Refinement

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB.svg)](https://www.python.org/)
[![SAM3](https://img.shields.io/badge/SAM3-supported-blue.svg)](https://github.com/facebookresearch/sam3-code)

*Combines Segment Anything Model 3 with Vision-Language Models to iteratively evaluate and refine segmentation masks.*

</div>

---

## Overview

**SmartSegRefine** is an interactive segmentation refinement framework that uses Vision-Language Models (VLMs) to evaluate mask quality and generate correction prompts for SAM3. The pipeline:

1. **Segment**: Run SAM3 to produce initial instance masks
2. **Evaluate**: Use a VLM (Qwen, GPT, Gemini) to analyze mask quality and identify issues
3. **Correct**: Generate correction points and bounding boxes for each problematic region
4. **Refine**: Feed corrections back into SAM3 to improve the mask
5. **Iterate**: Repeat until quality converges

### Key Features

- **Multi-VLM support**: Works with Qwen2.5-VL, Qwen3-VL, Qwen3.6, GPT-4o/5, and Gemini
- **Structured evaluation**: VLMs grade each instance (A/B/C/D/F) and output precise correction points
- **Sequential refinement**: Applies correction points one-by-one for maximum control
- **Mask prompt support**: Passes previous masks as priors for consistent refinement
- **Evaluation toolkit**: IoU, Boundary IoU, Boundary F1, Dice, and more
- **Fine-tuning pipeline**: Tools to fine-tune VLMs (e.g., Qwen3-VL-32B) for better segmentation evaluation

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│  Input Image │────▶│  SAM3 Auto   │────▶│ Initial Mask │
└─────────────┘     │  Segmentation│     └──────┬───────┘
                    └──────────────┘            │
                                                ▼
                    ┌──────────────┐     ┌──────────────┐
                    │  SAM3 Point  │◀────│ VLM Evaluate │
                    │  Refinement  │     │ + Corrections│
                    └──────┬───────┘     └──────────────┘
                           │                     ▲
                           ▼                     │
                    ┌──────────────┐             │
                    │ Refined Mask │─────────────┘
                    └──────────────┘         (iterate)
```

## Getting Started

### Prerequisites

- Python >= 3.8
- PyTorch >= 1.7 with CUDA
- SAM3 checkpoint ([download](https://github.com/facebookresearch/sam3-code))
- SAM3 codebase (`git clone https://github.com/facebookresearch/sam3-code`)

### Installation

```bash
git clone https://github.com/neverbiss/SmartSegRefine.git
cd SmartSegRefine
pip install -e .
```

### Quick Start

```python
from segrefine.refine import refine_single_image

result = refine_single_image(
    image_path="path/to/image.jpg",
    mask_path="path/to/initial_mask.png",
    answer_json_path="path/to/answer.json",
    ckpt_path="/mnt/sam3/sam3.pt",
    output_path="refined_mask.png",
)
```

### CLI Demo

```bash
python examples/demo_refine.py \
    --image path/to/image.jpg \
    --mask path/to/initial_mask.png \
    --answer path/to/answer.json \
    --checkpoint /mnt/sam3/sam3.pt
```

## Project Structure

```
SmartSegRefine/
├── segrefine/                  # Core Python package
│   ├── __init__.py
│   ├── refine.py               # Iterative point-based refinement
│   ├── segment.py              # SAM3 segmentation with prompts
│   ├── visualize.py            # VLM evaluation visualization
│   └── eval.py                 # Segmentation metrics (IoU, BIoU, etc.)
├── api/                        # VLM API clients
│   ├── dmx_api.py              # DMX API client
│   ├── run_openai.py           # OpenAI-compatible API runner
│   ├── run_gemini.py           # Google Gemini runner
│   ├── run_openrouter.py       # OpenRouter runner
│   └── pipelines/              # All pipeline versions (v0407-v0610)
│       ├── pipeline_iter_seg_first_v0423.py
│       ├── pipeline_qwen3vl_finetuned_0609.py
│       └── ... (16 pipeline variants)
├── prompts/                    # VLM prompt templates (v8-v16)
├── tools/                      # Data downloaders
│   ├── download_mass13k.py     # MaSS13K dataset downloader
│   └── download_video_case.py  # Video frame case downloader
├── finetune/                   # VLM fine-tuning tools
│   ├── prepare_swift_data.py   # Data preparation for Swift training
│   └── process_sft_data.py     # SFT data processing
├── examples/                   # Demo scripts
└── setup.py
```

## Pipeline Versions

The `api/pipelines/` directory contains all pipeline evolution stages:

| Pipeline | Description |
|----------|-------------|
| `pipeline_all_pictures_v0407` | Initial full pipeline |
| `pipeline_iter_v0409` | Iterative refinement added |
| `pipeline_iter_seg_first_v0423` | Segment-first approach (recommended) |
| `pipeline_iter_seg_first_v0428_hqsam` | HQ-SAM variant |
| `pipeline_qwen3vl_0528` | Qwen3-VL integration |
| `pipeline_qwen3vl_thinking_0601` | Qwen3-VL with thinking mode |
| `pipeline_qwen3vl_finetuned_0609` | Fine-tuned Qwen3-VL pipeline |
| `eval_mass13k_first_vs_final` | MaSS13K evaluation script |

## VLM Answer Format

The VLM returns structured JSON evaluation:

```json
{
    "image_size": {"W": 896, "H": 1200},
    "num_instances": 2,
    "instances": [
        {
            "instance_id": 0,
            "role": "main subject",
            "grade": "B",
            "instance_bbox": {"x1": 100, "y1": 50, "x2": 400, "y2": 600},
            "issues": [
                {
                    "type": "under_coverage",
                    "points": [
                        {"x": 250, "y": 300, "label": "positive"},
                        {"x": 150, "y": 200, "label": "negative"}
                    ],
                    "boxes": [{"x1": 120, "y1": 80, "x2": 380, "y2": 550}]
                }
            ]
        }
    ]
}
```

## Evaluation

Run evaluation on MaSS13K:

```bash
python api/pipelines/eval_mass13k_first_vs_final.py \
    --output-root /path/to/pipeline/output \
    --gt-dir /path/to/MaSS13K/annotations \
    --save-dir /path/to/eval/results
```

Metrics computed:
- **IoU / mIoU**: Standard intersection-over-union
- **Boundary IoU**: IoU computed on boundary regions
- **Boundary F1**: Boundary precision, recall, and F1 score
- **Dice**: Dice coefficient
- **Precision / Recall**: Per-pixel accuracy metrics

## Fine-Tuning

Prepare training data for VLM fine-tuning:

```bash
python finetune/prepare_swift_data.py
```

This converts SFT data to Swift-compatible JSONL format for training
Qwen3-VL-32B with LoRA on segmentation evaluation tasks.

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SAM3_CODE_PATH` | Path to SAM3 codebase | `/mnt/sam3-code` |

## License

MIT License. See [LICENSE](LICENSE) for details.
