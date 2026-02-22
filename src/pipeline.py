# -*- coding: utf-8 -*-

"""Single-image processing pipeline with OOM retry, evaluation, and visualization."""

import os
import time
import traceback
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from .config import Config
from .core import (
    ImageEnhancer,
    ImageProcessor,
    MaskGenerator,
    QualityAssessor,
    ShadowGuardProcessor,
)
from .utils import FileUtils, ImageIO, MemoryManager, Visualizer


def process_single_image(
    p: str,
    gt_dir: Optional[str],
    out_img_dir: str,
    out_fig_dir: str,
    idx: int,
    total: int,
    cfg: Config,
    view_dirs: Optional[Dict] = None,
    preserve_structure: bool = False,
    relative_path: Optional[str] = None,
    use_shadow_gate: bool = True,
) -> Tuple:
    """Process one image. Returns (success, metrics, process_time, overexposed_ratio)."""
    name = os.path.basename(p)
    retry_count = 0
    max_retries = 2
    start_time = time.time()

    crop_px = cfg.processing["crop_px"]
    target_bright = cfg.global_enhancement["target_bright"]
    qa_weights = cfg.quality_assessment
    masks_cfg = cfg.masks

    while retry_count <= max_retries:
        try:
            if not MemoryManager.check_available(threshold_gb=1.0):
                print(f"[WARNING] Low memory before processing {name}")
                MemoryManager.clean()

            # Read image and run SEM + PGO + fusion
            low = ImageIO.read_rgb(p)
            if low is None:
                print(f"[{idx}/{total}] {name} -> Failed to read")
                return False, None, 0, {}

            fused, outs, names, gate, edge_mask = ShadowGuardProcessor.process(
                low, cfg, use_shadow_gate
            )

            # Bright-region masks
            window_mask = MaskGenerator.window_mask(
                low,
                gate,
                y_thr=masks_cfg["window_y_thr"],
                gate_thr=masks_cfg["window_gate_thr"],
                sat_thr=masks_cfg["window_sat_thr"],
                min_area=masks_cfg["window_min_area"],
            )

            # Safeguard bright regions
            outs_restore = [
                ImageEnhancer.preserve_outdoor(low, o, gate, window_mask=window_mask)
                for o in outs
            ]
            fused_restore = ImageEnhancer.preserve_outdoor(
                low, fused, gate, window_mask=window_mask
            )

            # Stage 4: NR selection (best of 6 candidates)
            candidates = outs_restore + [fused_restore]
            cand_names = names + ["Fused"]
            scores = [
                QualityAssessor.score(
                    c,
                    gate,
                    edge_mask,
                    target_bright=target_bright,
                    qa_weights=qa_weights,
                )
                for c in candidates
            ]
            best_idx = int(np.argmin(np.array(scores)))
            best = candidates[best_idx]

            # Hard-copy back windows and light fixtures
            hard_win = MaskGenerator.hard_window_mask(
                low,
                gate,
                y_thr=masks_cfg["window_y_thr"],
                gate_thr=masks_cfg["window_gate_thr"],
                sat_thr=masks_cfg["window_sat_thr"],
                min_area=masks_cfg["hard_window_min_area"],
            )
            final = best.copy()
            final[hard_win > 0] = low[hard_win > 0]
            low_y = (
                cv2.cvtColor(low, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
                / 255.0
            )
            bright_flat = ((low_y > 0.72) & (gate < 0.35)).astype(np.uint8) * 255
            final[bright_flat > 0] = low[bright_flat > 0]

            # Determine output path
            if preserve_structure and relative_path:
                out_subdir = os.path.join(out_img_dir, os.path.dirname(relative_path))
                os.makedirs(out_subdir, exist_ok=True)
                out_path = os.path.join(out_subdir, name)
            else:
                os.makedirs(out_img_dir, exist_ok=True)
                out_path = os.path.join(out_img_dir, name)

            # Save results
            ImageIO.write_rgb(out_path, final)

            # Save view variants if requested
            if view_dirs:
                for view_name, out in zip(names, outs_restore):
                    if view_name in view_dirs:
                        if preserve_structure and relative_path:
                            view_subdir = os.path.join(
                                view_dirs[view_name],
                                os.path.dirname(relative_path),
                            )
                            os.makedirs(view_subdir, exist_ok=True)
                            view_out_path = os.path.join(view_subdir, name)
                        else:
                            view_out_path = os.path.join(view_dirs[view_name], name)
                        ImageIO.write_rgb(view_out_path, out)

            # Full-reference evaluation if GT available
            metrics = None
            if gt_dir:
                gt_p = FileUtils.find_ground_truth(gt_dir, p)
                if gt_p:
                    gt = ImageIO.read_rgb(gt_p)
                    if gt is not None:
                        if gt.shape[:2] != low.shape[:2]:
                            gt = cv2.resize(
                                gt,
                                (low.shape[1], low.shape[0]),
                                interpolation=cv2.INTER_CUBIC,
                            )
                        psnr_all, ssim_all = [], []
                        for cand in candidates:
                            gtc = ImageProcessor.center_crop(gt, px=crop_px)
                            candc = ImageProcessor.center_crop(cand, px=crop_px)
                            gt_float = ImageIO.to_float(gtc)
                            cand_float = ImageIO.to_float(candc)
                            psv = psnr(gt_float, cand_float, data_range=1.0)
                            try:
                                ssv = ssim(
                                    gt_float,
                                    cand_float,
                                    data_range=1.0,
                                    channel_axis=2,
                                )
                            except TypeError:
                                ssv = ssim(
                                    gt_float,
                                    cand_float,
                                    data_range=1.0,
                                    multichannel=True,
                                )
                            psnr_all.append(psv)
                            ssim_all.append(ssv)
                        o_idx = int(np.argmax(psnr_all))
                        metrics = {
                            "oracle_psnr": psnr_all[o_idx],
                            "oracle_ssim": ssim_all[o_idx],
                            "blind_psnr": psnr_all[best_idx],
                            "blind_ssim": ssim_all[best_idx],
                            "regret": psnr_all[o_idx] - psnr_all[best_idx],
                            "oracle_name": cand_names[o_idx],
                            "blind_name": cand_names[best_idx],
                        }

            # Visualization panel
            panel_name = os.path.splitext(name)[0] + "_panel.png"
            panel_path = os.path.join(out_fig_dir, panel_name)
            Visualizer.create_panel(
                panel_path,
                low,
                final,
                outs_restore,
                names,
                gate,
                cand_names[best_idx],
            )

            # Overexposure metrics
            overexposed_ratio = ShadowGuardProcessor.calculate_overexposed_ratio(final)
            process_time = time.time() - start_time

            # Cleanup
            del low, fused, outs, gate, edge_mask, candidates, final
            del outs_restore, fused_restore, window_mask, hard_win, scores

            return True, metrics, process_time, overexposed_ratio

        except MemoryError as e:
            retry_count += 1
            error_msg = (
                f"[ERROR] MemoryError on {name} "
                f"(attempt {retry_count}/{max_retries}): {str(e)}"
            )
            print(error_msg)
            MemoryManager.clean()
            if retry_count > max_retries:
                msg = f"[ERROR] Failed after {max_retries} retries. Skipping {name}"
                print(msg)
                return False, None, 0, {}

        except Exception as e:
            error_msg = f"[ERROR] Unexpected error processing {name}: {e}"
            print(error_msg)
            traceback.print_exc()
            return False, None, 0, {}

    return False, None, 0, {}
