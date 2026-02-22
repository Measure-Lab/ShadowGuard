# ShadowGuard

### Shadow-Guided and Safeguarded Exposure for Low-Light Enhancement

> *"Only shadows may call for light."*

![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Parameters: 0](https://img.shields.io/badge/Parameters-0-orange)

<p align="center">
  <img src="assets/overview.jpg" alt="ShadowGuard Overview" width="100%"/>
</p>

*ShadowGuard overview and the role of SEM. (a) SEM estimation from luminance ratio, chroma stability, and low-frequency darkness cues. (b) Overall pipeline with SEM-guided exposure generation and selection. (c) SEM suppresses highlight blowout while enhancing genuine shadow regions.*

ShadowGuard is a **training-free, parameter-free** low-light image enhancer. It builds a Shadow Estimation Map (SEM) directly from the input image and enforces a simple rule: only genuinely underexposed regions receive brightening, while well-lit content is safeguarded from overexposure.

## Highlights

- **Parameter-free** -- zero trainable parameters; purely analytic pipeline
- **Training-free** -- no pre-training, fine-tuning, or weight loading
- **External-data-free** -- no reference images, pre-trained models, or external datasets
- **Shadow-guided** -- the SEM gates all exposure operations, making decisions visible and controllable

## How It Works

ShadowGuard follows a four-stage pipeline (see Figure 2 in the paper):

1. **Shadow Estimation Map (SEM)** -- Three stable cues (luminance ratio, chroma stability, low-frequency darkness) are fused in YCbCr space and refined with guided + bilateral filtering to produce a soft shadow map S(x) in [0, 1].

2. **Per-pixel Gain Optimization (PGO)** -- In linear RGB, a shadow-only energy is minimized per pixel with edge-aware smoothness. The gain field brightens shadows while leaving lit regions unchanged. Five view-specific targets produce five exposure candidates.

3. **Multi-scale Fusion** -- Contrast, saturation, and well-exposedness weights feed a Laplacian-pyramid blend of all views, producing a sixth (fused) candidate.

4. **No-Reference Selection** -- A blind quality scorer with two hard guards (over-brightness rejection + edge-overshoot suppression) picks the best candidate. Bright-region masks then hard-copy back windows and light fixtures.

## Installation

```bash
git clone https://github.com/your-username/shadowguard.git
cd shadowguard
pip install -r requirements.txt
```

Requires **Python 3.8+** and OpenCV. CUDA-enabled OpenCV is supported but not required.

## Quick Start

**Basic usage** (processes images from the configured input directory):
```bash
python main.py -i path/to/low-light/images -o outputs/
```

**With a custom config file:**
```bash
python main.py -i data/ -o outputs/ --config configs/default.yaml
```

**With ground-truth evaluation:**
```bash
python main.py -i LOL-v1/Test/Low/ -g LOL-v1/Test/Normal/ -o results/lol-v1/
```

**Save all 5 exposure candidates:**
```bash
python main.py -i data/ -o outputs/ --save-all-views
```

## Configuration

ShadowGuard uses a YAML-based configuration system. All parameters have sensible defaults built in; passing `--config` is optional.

```bash
python main.py --config configs/default.yaml -i data/ -o outputs/
```

### Configuration Sections

| Section | Key Parameters | Description |
|---|---|---|
| `global_enhancement` | `global_expo`, `highlight_comp`, `target_bright` | SEM-gated shadow exposure and NR scoring target |
| `shadow_gate` | `ratio_win`, `ratio_weight`, `chroma_sigma`, `chroma_weight`, `lp_sigma`, `lp_weight`, `sigma_edge` | Stage 1 — SEM three-cue fusion weights and refinement |
| `processing` | `crop_px` | Border crop for full-reference PSNR/SSIM evaluation |
| `paths` | `default_input_dir`, `default_gt_dir`, `default_output_dir` | Default I/O directories |
| `views` | 5 view dicts (V1--V5), each with ~20 params | Stage 2 — PGO gain targets and Laplacian-pyramid fusion weights |
| `quality_assessment` | `exp_loss`, `noise`, `cast`, `contrast`, `overboost`, `overshoot` | Stage 4 — NR blind scorer with over-brightness rejection and edge-overshoot suppression |
| `masks` | `window_y_thr`, `window_gate_thr`, `window_sat_thr`, `window_min_area`, `hard_window_min_area` | Bright-region masks for windows and light fixtures |
| `fusion` | `pyramid_levels`, `saturation_boost_k` | Stage 3 — Laplacian-pyramid depth and saturation boost |

See [`configs/default.yaml`](configs/default.yaml) for the full annotated configuration.

## CLI Reference

| Argument | Short | Default | Description |
|---|---|---|---|
| `--config` | `-c` | None | Path to YAML config file |
| `--input-dir` | `-i` | `data/` | Input image directory |
| `--output-dir` | `-o` | `outputs/` | Output directory |
| `--gt-dir` | `-g` | None | Ground truth directory for PSNR/SSIM evaluation |
| `--gpu` | `-d` | 0 | GPU device ID (for OpenCV CUDA) |
| `--save-all-views` | | False | Save all 5 exposure candidates |
| `--dataset-name` | | auto | Dataset name (auto-detected from path) |
| `--start-index` | | None | Start processing at image N (1-based) |
| `--end-index` | | None | Stop processing at image N (1-based) |
| `--last-n` | | None | Process only the last N images |
| `--no-shadow-gate` | | False | Disable SEM (uniform gate = 1.0) |
| `--no-progress` | | False | Disable tqdm progress bar |

## Results

### Full-Reference: LOL-v1 and LOL-v2-Real (Table 1)

| Method | Setting | Params (M) | LOL-v1 PSNR | LOL-v1 SSIM | LOL-v1 LPIPS | LOL-v2 PSNR | LOL-v2 SSIM | LOL-v2 LPIPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EnlightenGAN | UL-U | 8.44 | 17.48 | 0.651 | 0.322 | 18.64 | 0.675 | 0.308 |
| NeRCO | UL-U | 23.30 | 19.70 | 0.742 | 0.234 | 19.66 | 0.717 | 0.270 |
| PairLIE | UL-U | 0.34 | 19.51 | 0.736 | 0.247 | 19.70 | 0.774 | 0.235 |
| CLIP-LIT | UL-U | 0.28 | 17.21 | 0.589 | 0.335 | 17.06 | 0.589 | 0.352 |
| LightenDiffusion | UL-U | 27.83 | 20.45 | 0.803 | 0.192 | 20.60 | 0.810 | 0.201 |
| Zero-DCE | UL-ZR | 0.08 | 14.86 | 0.559 | 0.335 | 18.06 | 0.573 | 0.312 |
| RUAS | UL-ZR | 0.01 | 16.40 | 0.500 | 0.270 | 15.33 | 0.488 | 0.310 |
| SCI | UL-ZR | 0.0003 | 14.78 | 0.522 | 0.339 | 17.30 | 0.534 | 0.308 |
| DENet | UL-ZR | 0.35 | 19.80 | 0.750 | 0.253 | 20.22 | 0.793 | 0.266 |
| QuadPrior | ZR-T | 1313.60 | 20.31 | 0.808 | 0.202 | 20.59 | 0.811 | 0.202 |
| ExCNet | ZS | 8.27 | 13.88 | 0.648 | 0.370 | 15.50 | 0.574 | 0.410 |
| GDP | ZS | 552.81 | 15.83 | 0.688 | 0.338 | 14.36 | 0.630 | 0.364 |
| LLIEDiff | ZS | 1066.24 | 19.82 | 0.841 | 0.242 | 19.95 | 0.781 | 0.272 |
| JieP | OP-OT | 0.00 | 11.58 | 0.479 | - | - | - | - |
| **ShadowGuard (Ours)** | **OP-OT** | **0.00** | **19.30** | **0.665** | **0.316** | **19.21** | **0.688** | **0.297** |

*OP-OT: Parameter-free & Training-free. ShadowGuard achieves competitive PSNR with zero parameters.*

### No-Reference IQA: ExDark (Table 2)

| Method | Setting | Params (M) | NIQE | BRISQUE | PIQE | mAP | AP50 |
|---|---|---:|---:|---:|---:|---:|---:|
| DENet | UL-ZR | 0.35 | 3.914 | 27.577 | 38.582 | 0.633 | 0.892 |
| CLODE | UL-ZR | 0.29 | 4.521 | 37.137 | 46.677 | 0.623 | 0.888 |
| DarkIR | Sup-P | 3.32 | 4.060 | 29.631 | 41.554 | 0.626 | 0.891 |
| LightenDiffusion | UL-U | 27.83 | 3.848 | 25.935 | 38.456 | 0.643 | 0.893 |
| QuadPrior | ZR-T | 1313.60 | 4.912 | 16.618 | 25.018 | 0.652 | 0.895 |
| **ShadowGuard (Ours)** | **OP-OT** | **0.00** | **4.148** | **29.108** | **34.948** | **0.611** | **0.884** |

### Overexposure Analysis (Table 5)

Average overexposed pixel ratio at different intensity thresholds:

| Method | > 0.95 | > 0.90 | > 0.85 | > 0.80 |
|---|---:|---:|---:|---:|
| LightenDiffusion | 0.0048 | 0.0079 | 0.0125 | 0.0181 |
| QuadPrior | 0.0057 | 0.0099 | 0.0138 | 0.0183 |
| DENet | 0.0174 | 0.0230 | 0.0304 | 0.0414 |
| CLODE | 0.0084 | 0.0166 | 0.0267 | 0.0374 |
| DarkIR | 0.0059 | 0.0092 | 0.0129 | 0.0171 |
| **ShadowGuard (Ours)** | **0.0025** | **0.0043** | **0.0061** | **0.0086** |

*ShadowGuard achieves the lowest overexposure ratio across all thresholds.*

### Runtime Comparison (Table 7)

| Method | Time per image (s) |
|---|---:|
| DarkIR | 7.28 |
| **ShadowGuard (Ours)** | **9.48** |
| LightenDiffusion | 9.77 |
| DENet | 16.85 |
| CLODE | 67.94 |
| QuadPrior | 121.73 |

## Qualitative Results

<p align="center">
  <img src="assets/qualitative.jpg" alt="Qualitative comparison" width="100%"/>
</p>

*Ablation study on the effectiveness of SEM in ShadowGuard. This figure compares the qualitative results of enhancing low-light images with and without SEM guidance. SEM suppresses over-exposure in bright areas (e.g., windows, street lights, and lanterns) and preserves natural color fidelity, which is lost in the without-SEM variant.*

## Project Structure

```
shadowguard/
├── configs/
│   └── default.yaml            # Four-stage pipeline parameters
├── src/
│   ├── __init__.py             # Version and public API
│   ├── config.py               # YAML config loading and CLI override merging
│   ├── core.py                 # SEM, PGO, fusion, NR selection, bright-region masks
│   ├── utils.py                # Image I/O, file utils, memory manager, visualizer
│   ├── pipeline.py             # Single-image processing with OOM retry
│   └── cli.py                  # CLI argument parsing and batch loop
├── assets/
│   ├── paper.pdf               # Technical paper
│   ├── overview.jpg            # Pipeline overview figure
│   └── qualitative.jpg         # SEM ablation figure
├── data/                       # Default input directory
├── outputs/                    # Default output directory
├── main.py                     # Entry point
├── requirements.txt            # Dependencies
└── README.md
```

## Supported Datasets

ShadowGuard auto-detects dataset names from input paths:

| Dataset | Type | Evaluation | Notes |
|---|---|---|---|
| **LOL-v1** | Paired indoor | PSNR / SSIM / LPIPS | 15 test images, 400x600 |
| **LOL-v2-Real** | Paired real-captured | PSNR / SSIM / LPIPS | 100 test images, mixed resolution |
| **ExDark** | Unpaired outdoor | NIQE / BRISQUE / PIQE / mAP | 12 object categories, preserves subdirectory structure |
| **DarkFace** | Unpaired faces | NIQE / BRISQUE / PIQE / mAP | Night-street detection scenes |

## Authors

**Hao Huang**\* · **Mann Soo Hong**\* · **Da Fu** · **Jee-Hyong Lee**†

\* Equal contribution · † Corresponding author

| Author | Affiliation | Email |
|---|---|---|
| Hao Huang | Dept. of Computer Science and Engineering, Sungkyunkwan University, Suwon, Korea | huanghao92@skku.edu |
| Mann Soo Hong | Dept. of Artificial Intelligence, Sungkyunkwan University, Suwon, Korea | msjo91@skku.edu |
| Da Fu | Dept. of Electronic Engineering and Information Science, USTC, Hefei, China | fuda@mail.ustc.edu.cn |
| Jee-Hyong Lee | Dept. of Artificial Intelligence, Sungkyunkwan University, Suwon, Korea | john@skku.edu |

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
