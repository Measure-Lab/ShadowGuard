# -*- coding: utf-8 -*-

"""CLI argument parsing and batch processing loop."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .config import load_config, merge_cli_overrides
from .pipeline import process_single_image
from .utils import FileUtils, HAS_PSUTIL, MemoryManager

def main():
    """Parse arguments and run batch processing."""
    parser = argparse.ArgumentParser(
        description="ShadowGuard - Low-Light Image Enhancement",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    project_root = Path.cwd()

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--input-dir",
        "-i",
        type=str,
        default=None,
        help="Input directory (relative or absolute path)",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        help="Output directory (relative or absolute path)",
    )
    parser.add_argument(
        "--gt-dir",
        "-g",
        type=str,
        default=None,
        help="Ground truth directory (relative or absolute path)",
    )
    parser.add_argument(
        "--gpu",
        "-d",
        type=int,
        default=int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]),
        help="GPU device ID",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="Disable progress bar"
    )
    parser.add_argument(
        "--save-all-views",
        action="store_true",
        help="Save all view variants",
    )
    parser.add_argument("--dataset-name", type=str, default=None, help="Dataset name")
    parser.add_argument(
        "--start-index",
        type=int,
        default=None,
        help="Start index (1-based)",
    )
    parser.add_argument(
        "--end-index", type=int, default=None, help="End index (1-based)"
    )
    parser.add_argument(
        "--last-n", type=int, default=None, help="Process last N images"
    )
    parser.add_argument(
        "--no-shadow-gate",
        action="store_true",
        help="Disable shadow gate (use uniform gate=1.0)",
    )

    args = parser.parse_args()

    # Load config: YAML (if given) merged on top of defaults, then CLI overrides
    try:
        cfg = load_config(args.config)
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return
    cfg = merge_cli_overrides(cfg, args)

    import cv2  # name binding for CUDA detection below

    # Setup paths
    if args.input_dir:
        input_dir = Path(args.input_dir)
        if not input_dir.is_absolute():
            input_dir = project_root / input_dir
    else:
        input_dir = project_root / cfg.paths["default_input_dir"]

    input_dir = input_dir.resolve()

    if not input_dir.is_dir():
        print(f"[ERROR] Input directory does not exist: {input_dir}")
        print(f"  Hint: use --input-dir / -i to specify a valid image directory.")
        return

    if args.gt_dir:
        gt_dir = Path(args.gt_dir)
        if not gt_dir.is_absolute():
            gt_dir = project_root / gt_dir
        if gt_dir.exists():
            gt_dir = gt_dir.resolve()
        else:
            print(f"[WARN] GT directory does not exist, skipping evaluation: {gt_dir}")
            gt_dir = None
    else:
        default_gt = cfg.paths["default_gt_dir"]
        if default_gt:
            gt_dir = project_root / default_gt
            gt_dir = gt_dir.resolve() if gt_dir.exists() else None
        else:
            gt_dir = None

    # Auto-detect dataset name
    dataset_name = args.dataset_name
    if dataset_name is None:
        input_str = str(input_dir).lower()
        if "darkface" in input_str:
            dataset_name = "DarkFace"
        elif "exdark" in input_str:
            dataset_name = "ExDark"
        elif "lol-v2" in input_str or "lolv2" in input_str:
            dataset_name = "LOL-v2"
        elif "lol-v1" in input_str or "lolv1" in input_str:
            dataset_name = "LOL-v1"
        else:
            dataset_name = "default"

    # Setup output directory
    if args.output_dir:
        out_root = Path(args.output_dir)
        if not out_root.is_absolute():
            out_root = project_root / out_root
    else:
        default_out = cfg.paths["default_output_dir"]
        out_root = project_root / default_out

    out_root = out_root.resolve()
    preserve_structure = "exdark" in str(input_dir).lower()

    out_img = out_root / "best"
    out_fig = out_root / "figs"

    for d in [out_img, out_fig]:
        d.mkdir(parents=True, exist_ok=True)

    # Create view directories if needed
    view_dirs = {}
    if args.save_all_views:
        for view in cfg.views:
            view_dir = out_root / view["name"]
            view_dir.mkdir(parents=True, exist_ok=True)
            view_dirs[view["name"]] = str(view_dir)

    # Display configuration
    print("=" * 80)
    print("ShadowGuard - Low-Light Image Enhancement")
    print("=" * 80)
    print(f"Dataset name:     {dataset_name}")
    print(f"Input directory:  {input_dir}")
    print(f"Output directory: {out_root}")
    gt_display = gt_dir if gt_dir else "None (no evaluation)"
    print(f"GT directory:     {gt_display}")
    print(f"GPU device:       {args.gpu}")
    print(f"Save all views:   {args.save_all_views}")
    print(f"Preserve structure: {preserve_structure}")
    gate_status = "Disabled (uniform)" if args.no_shadow_gate else "Enabled"
    print(f"Shadow gate:      {gate_status}")
    if args.config:
        print(f"Config file:      {args.config}")

    if HAS_PSUTIL:
        mem_gb = MemoryManager.get_usage_gb()
        total_mem = MemoryManager.get_total_memory_gb()
        print(f"Memory usage:     {mem_gb:.2f} GB / {total_mem:.2f} GB")

    print("=" * 80)

    # GPU setup
    try:
        cuda_device_count = cv2.cuda.getCudaEnabledDeviceCount()
        if cuda_device_count > 0:
            device_id = args.gpu if args.gpu < cuda_device_count else 0
            cv2.cuda.setDevice(device_id)
            print(f"[INFO] OpenCV CUDA enabled: Using GPU {device_id}")
        else:
            print("[INFO] OpenCV without CUDA support, using CPU")
    except Exception as e:
        print(f"[INFO] OpenCV CUDA not available: {str(e)}")

    # Find images
    imgs = []
    img_relative_paths = []

    if preserve_structure:
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(
                    (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm")
                ):
                    full_path = Path(root) / file
                    relative_path = full_path.relative_to(input_dir)
                    imgs.append(str(full_path))
                    img_relative_paths.append(str(relative_path))

        combined = sorted(
            zip(imgs, img_relative_paths),
            key=lambda x: FileUtils.natural_sort_key(x[0]),
        )
        imgs, img_relative_paths = zip(*combined) if combined else ([], [])
        imgs, img_relative_paths = list(imgs), list(img_relative_paths)
    else:
        imgs = FileUtils.list_images(str(input_dir))
        img_relative_paths = [None] * len(imgs)

    if not imgs:
        print("[ERROR] No images found")
        return

    # Apply filtering
    original_count = len(imgs)
    if args.last_n and args.last_n < len(imgs):
        imgs = imgs[-args.last_n :]
        img_relative_paths = img_relative_paths[-args.last_n :]
        print(f"[INFO] Processing last {args.last_n} images")
    elif args.start_index or args.end_index:
        start_idx = (args.start_index - 1) if args.start_index else 0
        end_idx = args.end_index if args.end_index else len(imgs)
        start_idx = max(0, min(start_idx, len(imgs) - 1))
        end_idx = max(1, min(end_idx, len(imgs)))
        imgs = imgs[start_idx:end_idx]
        img_relative_paths = img_relative_paths[start_idx:end_idx]
        print(f"[INFO] Processing images {start_idx + 1} to {end_idx}")

    print(f"[INFO] Found {original_count} total, processing {len(imgs)}")
    print()

    # Process images
    blind_psnrs, blind_ssims = [], []
    oracle_psnrs, oracle_ssims = [], []
    regrets = []
    processing_times = []
    overexposed_ratios = []

    img_iterator = enumerate(zip(imgs, img_relative_paths), 1)
    if not args.no_progress:
        img_iterator = tqdm(
            img_iterator, total=len(imgs), desc="Processing", unit="img"
        )

    success_count = 0
    fail_count = 0

    for idx, (p, rel_path) in img_iterator:
        if args.no_progress:
            name_display = rel_path or os.path.basename(p)
            print(f"[{idx}/{len(imgs)}] Processing {name_display}...")

        gt_dir_str = str(gt_dir) if gt_dir else None
        success, metrics, process_time, overexposed_ratio = process_single_image(
            p,
            gt_dir_str,
            str(out_img),
            str(out_fig),
            idx,
            len(imgs),
            cfg,
            view_dirs if args.save_all_views else None,
            preserve_structure,
            rel_path,
            not args.no_shadow_gate,
        )

        if success:
            success_count += 1
            processing_times.append(process_time)
            overexposed_ratios.append(overexposed_ratio)

            if metrics:
                oracle_psnrs.append(metrics["oracle_psnr"])
                oracle_ssims.append(metrics["oracle_ssim"])
                blind_psnrs.append(metrics["blind_psnr"])
                blind_ssims.append(metrics["blind_ssim"])
                regrets.append(metrics["regret"])
        else:
            fail_count += 1

    # Print summary
    print()
    print("=" * 80)
    print("PROCESSING COMPLETE")
    print("=" * 80)
    print(f"Successfully processed: {success_count}/{len(imgs)}")
    if fail_count > 0:
        print(f"Failed: {fail_count}/{len(imgs)}")

    if oracle_psnrs:
        print()
        print("EVALUATION METRICS")
        print("-" * 80)
        print(f"Images evaluated:  {len(oracle_psnrs)}")
        print(f"Oracle PSNR mean:  {np.mean(oracle_psnrs):.3f} dB")
        print(f"Blind PSNR mean:   {np.mean(blind_psnrs):.3f} dB")
        print(f"Regret mean:       {np.mean(regrets):.3f} dB")
        print(f"Oracle SSIM mean:  {np.mean(oracle_ssims):.4f}")
        print(f"Blind SSIM mean:   {np.mean(blind_ssims):.4f}")

    if processing_times:
        avg_time = np.mean(processing_times)
        total_time = np.sum(processing_times)
        avg_ratios = {
            key: np.mean([r[key] for r in overexposed_ratios])
            for key in ["ratio_0.95", "ratio_0.90", "ratio_0.85", "ratio_0.80"]
        }

        print()
        print("PERFORMANCE METRICS")
        print("-" * 80)
        print(f"Average time per image:    {avg_time:.4f} seconds")
        total_min = total_time / 60
        print(
            f"Total processing time:     {total_time:.2f} seconds "
            f"({total_min:.2f} minutes)"
        )
        print("Average overexposed ratios:")
        for key, val in avg_ratios.items():
            threshold = key.split("_")[1]
            print(f"    >= {threshold}: {val:.6f} ({val*100:.4f}%)")

        # Save metrics
        metrics_data = {
            "method": "ShadowGuard",
            "dataset": dataset_name,
            "avg_time_per_image_seconds": float(avg_time),
            "total_time_seconds": float(total_time),
            "model_parameters": "N/A",
            "avg_overexposed_ratios": {k: float(v) for k, v in avg_ratios.items()},
            "num_images_processed": len(processing_times),
            "individual_times": [float(t) for t in processing_times],
            "individual_overexposed_ratios": overexposed_ratios,
        }

        metrics_file = out_root / "performance_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics_data, f, indent=2)
        print(f"\nMetrics saved to: {metrics_file}")

    print()
    print("OUTPUT LOCATIONS")
    print("-" * 80)
    print(f"Enhanced images: {out_img}")
    print(f"Panels: {out_fig}")

    if HAS_PSUTIL:
        final_mem = MemoryManager.get_usage_gb()
        print(f"\nFinal memory usage: {final_mem:.2f} GB")

    print("=" * 80)
