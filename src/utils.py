# -*- coding: utf-8 -*-

"""Image I/O, file utilities, memory management, and visualization."""

import gc
import glob
import os
import re
from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Try to import psutil for memory monitoring
try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("[WARNING] psutil not installed. Memory monitoring disabled.")
    print("           Install with: pip install psutil")


class MemoryManager:
    """Memory monitoring and cleanup utilities."""

    @staticmethod
    def get_usage_gb() -> float:
        """Get current process memory usage in GB."""
        if HAS_PSUTIL:
            process = psutil.Process()
            return process.memory_info().rss / (1024**3)
        return 0.0

    @staticmethod
    def clean():
        """Force garbage collection."""
        gc.collect()
        if HAS_PSUTIL:
            usage = MemoryManager.get_usage_gb()
            print(f"[INFO] Memory cleaned. Current usage: {usage:.2f} GB")

    @staticmethod
    def get_total_memory_gb() -> float:
        """Get total system memory in GB."""
        if HAS_PSUTIL:
            return psutil.virtual_memory().total / (1024**3)
        return 0.0

    @staticmethod
    def check_available(threshold_gb: float = 1.0) -> bool:
        """Return True if at least threshold_gb of memory is available."""
        if HAS_PSUTIL:
            mem = psutil.virtual_memory()
            return (mem.available / (1024**3)) > threshold_gb
        return True


class ImageIO:
    """Image I/O with RGB/BGR conversion."""

    @staticmethod
    def read_rgb(path: str) -> Optional[np.ndarray]:
        """Read image as RGB uint8, or None if read fails."""
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            return None

        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def write_rgb(path: str, rgb: np.ndarray):
        """Write RGB image to disk, creating parent dirs as needed."""
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        success = cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not success:
            print(f"[WARN] Failed to write image: {path}")

    @staticmethod
    def to_float(x: np.ndarray) -> np.ndarray:
        """Convert uint8 image to float32 [0, 1]."""
        return x.astype(np.float32) / 255.0


class FileUtils:
    """File and path utilities."""

    @staticmethod
    def natural_sort_key(path: str) -> List:
        """Natural sort key for numerical filenames."""
        basename = os.path.basename(path)
        parts = re.split(r"(\d+)", basename)
        return [int(part) if part.isdigit() else part for part in parts]

    @staticmethod
    def list_images(root: str) -> List[str]:
        """List all images in directory, naturally sorted."""
        if not os.path.isdir(root):
            print(f"[WARN] Image directory does not exist: {root}")
            return []
        exts = [
            "*.png",
            "*.PNG",
            "*.jpg",
            "*.JPG",
            "*.jpeg",
            "*.JPEG",
            "*.bmp",
            "*.BMP",
            "*.tif",
            "*.TIF",
            "*.tiff",
            "*.TIFF",
            "*.webp",
            "*.WEBP",
            "*.ppm",
            "*.PPM",
        ]
        files = []
        for ext in exts:
            files.extend(glob.glob(os.path.join(root, ext)))
        return sorted(files, key=FileUtils.natural_sort_key)

    @staticmethod
    def find_ground_truth(gt_dir: str, low_path: str) -> Optional[str]:
        """Find matching ground-truth image by basename, or None."""
        if not os.path.isdir(gt_dir):
            return None
        base = os.path.splitext(os.path.basename(low_path))[0]
        for ext in [
            ".png",
            ".PNG",
            ".jpg",
            ".JPG",
            ".jpeg",
            ".JPEG",
            ".bmp",
            ".BMP",
            ".tif",
            ".TIF",
            ".tiff",
            ".TIFF",
            ".webp",
            ".WEBP",
            ".ppm",
            ".PPM",
        ]:
            path = os.path.join(gt_dir, base + ext)
            if os.path.exists(path):
                return path
        return None


class Visualizer:
    """Generate visualization panels."""

    @staticmethod
    def create_panel(
        save_path: str,
        low: np.ndarray,
        fused: np.ndarray,
        outs: List[np.ndarray],
        names: List[str],
        gate: np.ndarray,
        best_name: str,
    ):
        """Create and save visualization panel."""
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        fig = plt.figure(figsize=(16, 12), dpi=220)
        ax = fig.add_subplot(3, 3, 1)
        ax.imshow(low)
        ax.set_title("Low")
        ax.axis("off")

        ax = fig.add_subplot(3, 3, 2)
        ax.imshow(fused)
        ax.set_title("Fused")
        ax.axis("off")

        ax = fig.add_subplot(3, 3, 3)
        ax.imshow((gate * 255).astype(np.uint8), cmap="gray")
        ax.set_title("Gate")
        ax.axis("off")

        for i, (im, nm) in enumerate(zip(outs, names), start=4):
            ax = fig.add_subplot(3, 3, i)
            ax.imshow(im)
            ax.set_title(nm + (" <- NR-best" if nm == best_name else ""))
            ax.axis("off")

        fig.tight_layout()

        try:
            fig.savefig(save_path, bbox_inches="tight")
        except OSError:
            alt_path = save_path.replace("\\", "/")
            try:
                fig.savefig(alt_path, bbox_inches="tight")
            except OSError:
                print(f"[WARN] Failed to save panel: {save_path}")

        plt.close(fig)
