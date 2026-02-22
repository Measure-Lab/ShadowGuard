# -*- coding: utf-8 -*-

"""Configuration system with YAML loading and CLI override merging."""

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


DEFAULTS = {
    "global_enhancement": {
        "global_expo": 28.0,
        "highlight_comp": 0.65,
        "target_bright": 0.68,
    },
    "shadow_gate": {
        "ratio_win": 21,
        "ratio_weight": 0.48,
        "chroma_sigma": 1.8,
        "chroma_weight": 0.40,
        "lp_sigma": 12.0,
        "lp_weight": 0.12,
        "sigma_edge": 0.10,
    },
    "processing": {
        "crop_px": 12,
    },
    "paths": {
        "default_input_dir": "data/",
        "default_gt_dir": "",
        "default_output_dir": "outputs/",
    },
    "views": [
        {
            "name": "V1_clean",
            "TAU0": 0.76,
            "DELTA_TAU": 0.20,
            "TAU_MIN": 0.50,
            "TAU_MAX": 0.95,
            "G_MIN": 0.90,
            "G_MAX": 5.2,
            "MU": 12.0,
            "LAMBDA_S": 0.52,
            "LAMBDA_R": 0.48,
            "BETA": 0.95,
            "POST_LIFT": 0.08,
            "prefer": "light",
            "expo_sigma": 0.24,
            "wE": 0.50,
            "wC": 0.25,
            "wS": 0.25,
            "gate_pow": 1.1,
            "blend_pow": 1.15,
        },
        {
            "name": "V2_balanced",
            "TAU0": 0.80,
            "DELTA_TAU": 0.22,
            "TAU_MIN": 0.50,
            "TAU_MAX": 0.98,
            "G_MIN": 0.90,
            "G_MAX": 5.8,
            "MU": 12.0,
            "LAMBDA_S": 0.45,
            "LAMBDA_R": 0.38,
            "BETA": 0.85,
            "POST_LIFT": 0.12,
            "prefer": "neutral",
            "expo_sigma": 0.22,
            "wE": 0.45,
            "wC": 0.30,
            "wS": 0.25,
            "gate_pow": 1.0,
            "blend_pow": 1.10,
        },
        {
            "name": "V3_detail",
            "TAU0": 0.80,
            "DELTA_TAU": 0.24,
            "TAU_MIN": 0.48,
            "TAU_MAX": 0.98,
            "G_MIN": 0.90,
            "G_MAX": 6.5,
            "MU": 12.0,
            "LAMBDA_S": 0.35,
            "LAMBDA_R": 0.30,
            "BETA": 0.80,
            "POST_LIFT": 0.14,
            "prefer": "shadow",
            "expo_sigma": 0.18,
            "wE": 0.48,
            "wC": 0.32,
            "wS": 0.20,
            "gate_pow": 1.1,
            "blend_pow": 1.05,
        },
        {
            "name": "V4_bright",
            "TAU0": 0.82,
            "DELTA_TAU": 0.28,
            "TAU_MIN": 0.48,
            "TAU_MAX": 1.00,
            "G_MIN": 0.90,
            "G_MAX": 7.0,
            "MU": 12.0,
            "LAMBDA_S": 0.30,
            "LAMBDA_R": 0.25,
            "BETA": 0.75,
            "POST_LIFT": 0.16,
            "prefer": "shadow",
            "expo_sigma": 0.16,
            "wE": 0.48,
            "wC": 0.32,
            "wS": 0.20,
            "gate_pow": 1.2,
            "blend_pow": 1.00,
        },
        {
            "name": "V5_boost",
            "TAU0": 0.84,
            "DELTA_TAU": 0.32,
            "TAU_MIN": 0.52,
            "TAU_MAX": 0.98,
            "G_MIN": 0.90,
            "G_MAX": 6.5,
            "MU": 12.0,
            "LAMBDA_S": 0.35,
            "LAMBDA_R": 0.28,
            "BETA": 0.78,
            "POST_LIFT": 0.10,
            "prefer": "shadow",
            "expo_sigma": 0.22,
            "wE": 0.42,
            "wC": 0.38,
            "wS": 0.20,
            "gate_pow": 1.15,
            "blend_pow": 1.00,
        },
    ],
    "quality_assessment": {
        "exp_loss": 0.9,
        "noise": 0.6,
        "cast": 0.4,
        "contrast": 0.50,
        "overboost": 0.5,
        "overshoot": 0.5,
    },
    "masks": {
        "window_y_thr": 0.68,
        "window_gate_thr": 0.35,
        "window_sat_thr": 0.20,
        "window_min_area": 480,
        "hard_window_min_area": 400,
    },
    "fusion": {
        "pyramid_levels": 6,
        "saturation_boost_k": 1.2,
    },
}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class Config:
    """Configuration container with section-level property accessors."""

    def __init__(self, data: Optional[Dict] = None):
        self._data = data if data is not None else copy.deepcopy(DEFAULTS)

    # --- Section accessors ---

    @property
    def global_enhancement(self) -> Dict[str, Any]:
        return self._data["global_enhancement"]

    @property
    def shadow_gate(self) -> Dict[str, Any]:
        return self._data["shadow_gate"]

    @property
    def processing(self) -> Dict[str, Any]:
        return self._data["processing"]

    @property
    def paths(self) -> Dict[str, str]:
        return self._data["paths"]

    @property
    def views(self) -> list:
        return self._data["views"]

    @property
    def quality_assessment(self) -> Dict[str, float]:
        return self._data["quality_assessment"]

    @property
    def masks(self) -> Dict[str, Any]:
        return self._data["masks"]

    @property
    def fusion(self) -> Dict[str, Any]:
        return self._data["fusion"]

    # --- Constructors ---

    @classmethod
    def from_defaults(cls) -> "Config":
        """Create a Config from built-in defaults only."""
        return cls(copy.deepcopy(DEFAULTS))

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load a YAML file and merge on top of defaults."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"Config file not found: {p.resolve()}\n"
                f"  Hint: use --config with a valid path, or omit it to use built-in defaults."
            )
        with open(p, "r") as f:
            overrides = yaml.safe_load(f) or {}
        merged = _deep_merge(DEFAULTS, overrides)
        return cls(merged)

    def __repr__(self) -> str:
        sections = list(self._data.keys())
        return f"Config(sections={sections})"


def load_config(path: Optional[str] = None) -> Config:
    """Load config from YAML path, or return defaults."""
    if path:
        return Config.from_yaml(path)
    return Config.from_defaults()


def merge_cli_overrides(cfg: Config, args) -> Config:
    """Overlay CLI args onto config. Mutates and returns cfg."""
    # Map CLI args to config sections
    cli_map = {
        "input_dir": ("paths", "default_input_dir"),
        "output_dir": ("paths", "default_output_dir"),
        "gt_dir": ("paths", "default_gt_dir"),
    }

    for arg_name, (section, key) in cli_map.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            cfg._data[section][key] = val

    return cfg
