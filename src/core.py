# -*- coding: utf-8 -*-

"""Core algorithm classes for shadow-guided low-light enhancement."""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .utils import ImageIO


# ====== Color Space Utilities ======
class ColorSpace:
    """RGB, YCbCr, sRGB, and linear color space conversions."""

    @staticmethod
    def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
        """RGB uint8 to YCbCr float32 (Y in [0,1], Cb/Cr centered at 0.5)."""
        x = ImageIO.to_float(rgb)
        M = np.array(
            [
                [0.299, 0.587, 0.114],
                [-0.168736, -0.331264, 0.5],
                [0.5, -0.418688, -0.081312],
            ],
            dtype=np.float32,
        )
        ycbcr = np.tensordot(x, M.T, axes=1)
        ycbcr[..., 1:] += 0.5
        return ycbcr

    @staticmethod
    def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
        """Convert YCbCr to RGB color space."""
        M = np.array(
            [[1.0, 0.0, 1.402], [1.0, -0.344136, -0.714136], [1.0, 1.772, 0.0]],
            dtype=np.float32,
        )
        z = ycbcr.copy()
        z[..., 1:] -= 0.5
        rgb = np.tensordot(z, M.T, axes=1)
        return np.clip(rgb, 0.0, 1.0)

    @staticmethod
    def srgb_to_linear(x: np.ndarray) -> np.ndarray:
        """Convert sRGB to linear color space."""
        a = 0.055
        return np.where(x <= 0.04045, x / 12.92, ((x + a) / (1 + a)) ** 2.4).astype(
            np.float32
        )

    @staticmethod
    def linear_to_srgb(x: np.ndarray) -> np.ndarray:
        """Convert linear to sRGB color space."""
        a = 0.055
        x = np.clip(x, 0.0, 1.0)
        return np.where(
            x <= 0.0031308, 12.92 * x, (1 + a) * np.power(x, 1 / 2.4) - a
        ).astype(np.float32)


# ====== Image Processing Utilities ======
class ImageProcessor:
    """Core image processing operations."""

    @staticmethod
    def boost_saturation(img01: np.ndarray, k: float = 1.10) -> np.ndarray:
        """Boost color saturation."""
        img_u8 = (np.clip(img01, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        ycb = ColorSpace.rgb_to_ycbcr(img_u8)
        ycb[..., 1:] = 0.5 + (ycb[..., 1:] - 0.5) * k
        out = ColorSpace.ycbcr_to_rgb(ycb)
        return np.clip(out, 0.0, 1.0)

    @staticmethod
    def apply_exposure_highlight(lin_img: np.ndarray, k: float, a: float) -> np.ndarray:
        """Apply exposure adjustment with highlight compression."""
        lin = np.clip(lin_img, 0.0, 1.0).astype(np.float32)
        return (k * lin) / (1.0 + (k - 1.0) * a * lin)

    @staticmethod
    def guided_filter(
        guide: np.ndarray, src: np.ndarray, r: int = 8, eps: float = 1e-4
    ) -> np.ndarray:
        """Edge-preserving guided filter."""
        mean_guide = cv2.blur(guide, (r, r))
        mean_src = cv2.blur(src, (r, r))
        corr_guide = cv2.blur(guide * guide, (r, r))
        corr_guide_src = cv2.blur(guide * src, (r, r))
        var_guide = corr_guide - mean_guide * mean_guide
        cov_guide_src = corr_guide_src - mean_guide * mean_src
        a = cov_guide_src / (var_guide + eps)
        b = mean_src - a * mean_guide
        mean_a = cv2.blur(a, (r, r))
        mean_b = cv2.blur(b, (r, r))
        q = mean_a * guide + mean_b
        return np.clip(q, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def center_crop(img: np.ndarray, px: int = 12) -> np.ndarray:
        """Center crop image by px pixels on each side."""
        if px <= 0:
            return img
        h, w = img.shape[:2]
        if h <= 2 * px or w <= 2 * px:
            return img
        return img[px : h - px, px : w - px]


# ====== Shadow Estimation Map (SEM) ======
class ShadowGate:
    """Shadow Estimation Map (SEM) generation."""

    @staticmethod
    def ratio_of_gaussian(Y: np.ndarray, k: int = 21) -> np.ndarray:
        """Luminance ratio cue (Ratio-of-Gaussian)."""
        k = k if k % 2 == 1 else k + 1
        blur = cv2.GaussianBlur(Y, (k, k), 0, borderType=cv2.BORDER_REFLECT)
        rog = np.log(np.clip(Y / (blur + 1e-6), 1e-4, 1e4))
        rog = (np.abs(rog) - rog.min()) / max(rog.max() - rog.min(), 1e-6)
        return rog

    @staticmethod
    def chroma_stability(ycbcr: np.ndarray, sigma: float = 1.8) -> np.ndarray:
        """Chroma stability cue."""
        Cb, Cr = ycbcr[..., 1], ycbcr[..., 2]
        Cb_bl = cv2.GaussianBlur(Cb, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        Cr_bl = cv2.GaussianBlur(Cr, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        d = (Cb - Cb_bl) ** 2 + (Cr - Cr_bl) ** 2
        d = d / (np.percentile(d, 99.0) + 1e-6)
        return 1.0 - np.clip(d, 0.0, 1.0)

    @staticmethod
    def refine_gate(gate: np.ndarray, Yref: np.ndarray) -> np.ndarray:
        """Refine SEM with guided + bilateral filtering."""
        g = ImageProcessor.guided_filter(
            Yref.astype(np.float32), gate.astype(np.float32), r=12, eps=1e-3
        )
        g = (
            cv2.bilateralFilter(
                (g * 255).astype(np.uint8), d=7, sigmaColor=40, sigmaSpace=9
            )
            / 255.0
        )
        return np.clip(g, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def compute(ycbcr: np.ndarray, cfg: Config) -> np.ndarray:
        """Fuse three cues into the SEM in YCbCr space. Returns S(x) in [0, 1]."""
        sg = cfg.shadow_gate
        Y = ycbcr[..., 0].astype(np.float32)
        rog = ShadowGate.ratio_of_gaussian(Y, k=sg["ratio_win"])
        cs = ShadowGate.chroma_stability(ycbcr, sigma=sg["chroma_sigma"])
        low = cv2.GaussianBlur(
            Y, (0, 0), sg["lp_sigma"], borderType=cv2.BORDER_REFLECT
        )
        low = (low - low.min()) / max(low.max() - low.min(), 1e-6)
        rough = (
            sg["ratio_weight"] * rog
            + sg["chroma_weight"] * cs
            + sg["lp_weight"] * (1.0 - low)
        )
        rough = (rough - rough.min()) / max(rough.max() - rough.min(), 1e-6)
        gate = 1.0 / (1.0 + np.exp(-4.0 * (rough - 0.5)))
        return ShadowGate.refine_gate(gate, Y)


# ====== Per-pixel Gain Optimization (PGO) ======
class GainSolver:
    """Per-pixel Gain Optimization (PGO)."""

    @staticmethod
    def neighbor_weights(
        Y: np.ndarray, sigma: float = 0.10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Edge-aware smoothness weights for 4-connected neighbors."""
        YN = np.vstack([Y[0:1, :], Y[:-1, :]])
        YS = np.vstack([Y[1:, :], Y[-1:, :]])
        YW = np.hstack([Y[:, 0:1], Y[:, :-1]])
        YE = np.hstack([Y[:, 1:], Y[:, -1:]])
        w = lambda a, b: 1.0 / (1.0 + ((a - b) / max(sigma, 1e-6)) ** 2)
        return w(Y, YN), w(Y, YS), w(Y, YW), w(Y, YE)

    @staticmethod
    def solve(
        Y: np.ndarray,
        tau: np.ndarray,
        gate: np.ndarray,
        params: Dict,
        sigma_edge: float = 0.10,
    ) -> np.ndarray:
        """Minimize shadow-only energy to produce the gain field."""
        G0 = np.clip(
            tau / np.maximum(Y, 1e-6), params["G_MIN"], params["G_MAX"]
        ).astype(np.float32)
        G = G0.copy()
        wN, wS, wW, wE = GainSolver.neighbor_weights(Y, sigma_edge)
        lam_s_map = params["LAMBDA_S"] * (1.0 - params["BETA"] * gate)

        for _ in range(60):
            GN = np.vstack([G[0:1, :], G[:-1, :]])
            GS = np.vstack([G[1:, :], G[-1:, :]])
            GW = np.hstack([G[:, 0:1], G[:, :-1]])
            GE = np.hstack([G[:, 1:], G[:, -1:]])
            sum_w = wN + wS + wW + wE
            numer = (
                params["MU"] * Y * tau
                + params["LAMBDA_R"] * G0
                + lam_s_map * (wN * GN + wS * GS + wW * GW + wE * GE)
            )
            denom = (
                params["MU"] * (Y * Y) + params["LAMBDA_R"] + lam_s_map * sum_w + 1e-6
            )
            G = np.clip(numer / denom, params["G_MIN"], params["G_MAX"]).astype(
                np.float32
            )

        return G


# ====== Bright-Region Masks ======
class MaskGenerator:
    """Bright-region and window masks for highlight preservation."""

    @staticmethod
    def window_mask(
        low_rgb: np.ndarray,
        gate: np.ndarray,
        y_thr: float = 0.68,
        gate_thr: float = 0.35,
        sat_thr: float = 0.20,
        min_area: int = 480,
    ) -> np.ndarray:
        """Soft bright-region mask for windows and light fixtures."""
        low_f = low_rgb.astype(np.float32) / 255.0
        low_y = (
            cv2.cvtColor(low_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
            / 255.0
        )
        mx = low_f.max(axis=2)
        mn = low_f.min(axis=2)
        sat = (mx - mn) / (mx + 1e-6)
        m = ((low_y > y_thr) & (gate < gate_thr) & (sat < sat_thr)).astype(
            np.uint8
        ) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), 1.2, borderType=cv2.BORDER_REFLECT)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (m > 127).astype(np.uint8), connectivity=8
        )
        m_clean = np.zeros_like(m, np.uint8)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                m_clean[labels == i] = 255
        m_clean = cv2.GaussianBlur(m_clean, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
        return np.clip(m_clean.astype(np.float32) / 255.0, 0.0, 1.0)

    @staticmethod
    def hard_window_mask(
        low_rgb: np.ndarray,
        gate: np.ndarray,
        y_thr: float = 0.68,
        gate_thr: float = 0.35,
        sat_thr: float = 0.20,
        min_area: int = 400,
    ) -> np.ndarray:
        """Hard bright-region mask for final highlight preservation."""
        h, w = gate.shape
        low_f = low_rgb.astype(np.float32) / 255.0
        low_y = (
            cv2.cvtColor(low_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
            / 255.0
        )
        mx = low_f.max(axis=2)
        mn = low_f.min(axis=2)
        sat = (mx - mn) / (mx + 1e-6)
        m = ((low_y > y_thr) & (gate < gate_thr) & (sat < sat_thr)).astype(
            np.uint8
        ) * 255
        m = cv2.morphologyEx(
            m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=2
        )
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (m > 127).astype(np.uint8), connectivity=8
        )
        hard = np.zeros((h, w), np.uint8)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                hard[labels == i] = 255
        return hard

    @staticmethod
    def edge_mask(low_rgb: np.ndarray) -> np.ndarray:
        """Edge mask for overshoot suppression in NR scoring."""
        g = cv2.cvtColor(low_rgb, cv2.COLOR_RGB2GRAY)
        e = cv2.Canny(g, 40, 120)
        e = cv2.dilate(e, np.ones((3, 3), np.uint8), iterations=1)
        return e > 0


# ====== No-Reference (NR) Selection ======
class QualityAssessor:
    """No-Reference (NR) quality scorer with hard guards."""

    @staticmethod
    def overshoot_penalty(Y_out: np.ndarray, edge_mask: np.ndarray) -> float:
        """Edge-overshoot suppression penalty."""
        if not np.any(edge_mask):
            return 0.0
        lap = np.abs(cv2.Laplacian(Y_out.astype(np.float32), cv2.CV_32F, ksize=3))
        base = lap[~edge_mask] if np.any(~edge_mask) else lap
        t = np.percentile(base, 99.0)
        return float((lap[edge_mask] > 1.5 * t).mean())

    @staticmethod
    def overboost_penalty(Y_out: np.ndarray, gate: np.ndarray) -> float:
        """Over-brightness rejection penalty."""
        sh = Y_out[gate > 0.6]
        lt = Y_out[gate < 0.3]
        if sh.size < 256 or lt.size < 256:
            return 0.0
        ratio = float((sh.mean() + 1e-6) / (lt.mean() + 1e-6))
        return max(0.0, ratio - 1.05)

    @staticmethod
    def score(
        img_u8: np.ndarray,
        gate: np.ndarray,
        edge_mask: np.ndarray,
        target_bright: float = 0.68,
        qa_weights: Optional[Dict[str, float]] = None,
    ) -> float:
        """Blind NR quality score (lower is better)."""
        if qa_weights is None:
            qa_weights = {
                "exp_loss": 0.9,
                "noise": 0.6,
                "cast": 0.4,
                "contrast": 0.50,
                "overboost": 0.5,
                "overshoot": 0.5,
            }

        ycb = ColorSpace.rgb_to_ycbcr(img_u8)
        Y = ycb[..., 0].astype(np.float32)
        exp_loss = (float(Y.mean()) - target_bright) ** 2
        lap = cv2.Laplacian(Y, cv2.CV_32F, ksize=3)
        noise = 1.4826 * float(
            np.median(np.abs(lap[gate > 0.5]))
            if np.any(gate > 0.5)
            else np.median(np.abs(lap))
        )
        cbm, crm = float(ycb[..., 1].mean() - 0.5), float(ycb[..., 2].mean() - 0.5)
        cast = np.hypot(cbm, crm)
        gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        contrast = float(np.std(gray))
        ob = QualityAssessor.overboost_penalty(Y, gate)
        os_pen = QualityAssessor.overshoot_penalty(Y, edge_mask)
        return (
            qa_weights["exp_loss"] * exp_loss
            + qa_weights["noise"] * noise
            + qa_weights["cast"] * cast
            - qa_weights["contrast"] * contrast
            + qa_weights["overboost"] * ob
            + qa_weights["overshoot"] * os_pen
        )


# ====== SEM-Guided Exposure Generation ======
class ImageEnhancer:
    """SEM-guided exposure generation and bright-region preservation."""

    @staticmethod
    def enhance_view_shadow_only(
        low_rgb: np.ndarray,
        gate: np.ndarray,
        params: Dict,
        global_expo: float = 28.0,
        highlight_comp: float = 0.65,
        sigma_edge: float = 0.10,
        saturation_boost_k: float = 1.2,
    ) -> np.ndarray:
        """Generate one exposure candidate via PGO in linear RGB. Returns uint8 sRGB."""
        img_srgb = ImageIO.to_float(low_rgb)
        lin = ColorSpace.srgb_to_linear(img_srgb)
        Ylin = (
            0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        ).astype(np.float32)

        # Shadow pre-lift
        SHADOW_LIFT = 0.08
        MIDPOINT = 0.60
        m = gate * np.clip((MIDPOINT - Ylin) / MIDPOINT, 0.0, 1.0)
        Ylin = np.clip(Ylin + SHADOW_LIFT * m * (1.0 - Ylin), 0.0, 1.0)

        # Compute target luminance tau
        blur4 = cv2.GaussianBlur(Ylin, (0, 0), 4.0, borderType=cv2.BORDER_REFLECT)
        blur12 = cv2.GaussianBlur(Ylin, (0, 0), 12.0, borderType=cv2.BORDER_REFLECT)
        Yb = 0.4 * blur4 + 0.6 * blur12
        tau = (
            params["TAU0"] * (0.80 + 0.35 * (1.0 - Yb / max(Yb.mean(), 1e-6)))
            + params["DELTA_TAU"] * gate
        )
        tau = np.clip(tau, params["TAU_MIN"], params["TAU_MAX"]).astype(np.float32)

        # PGO: solve for gain field
        G = GainSolver.solve(Ylin, tau, gate, params, sigma_edge=sigma_edge)
        ylin = np.clip(G * Ylin, 0.0, 1.0)
        ylin = np.clip(ylin + gate * params["POST_LIFT"] * (1.0 - ylin), 0.0, 1.0)

        # SEM-gated guided filter for denoising
        shadow_mask = (gate > 0.55).astype(np.float32)
        if np.any(shadow_mask > 0):
            lap_full = cv2.Laplacian(ylin.astype(np.float32), cv2.CV_32F, ksize=3)
            sigma_est = 1.4826 * np.median(np.abs(lap_full[shadow_mask > 0]))
            gf_r = 8
            gf_eps = (0.01 + 2.0 * sigma_est) ** 2
            y_gf = ImageProcessor.guided_filter(Ylin, ylin, r=gf_r, eps=gf_eps)
            ylin = ylin * (1 - shadow_mask) + (0.25 * ylin + 0.75 * y_gf) * shadow_mask

        # Apply gain field to linear RGB
        g = ylin / np.maximum(Ylin, 1e-6)
        g = np.clip(g, params["G_MIN"] / max(Ylin.max(), 1e-6), params["G_MAX"])
        lin_out = np.clip(lin * g[..., None], 0.0, 1.0)

        # SEM-gated global exposure with highlight compression
        lin_expo = ImageProcessor.apply_exposure_highlight(
            lin_out, k=global_expo, a=highlight_comp
        )
        lin_out = lin_out * (1 - gate[..., None]) + lin_expo * gate[..., None]

        # Linear to sRGB
        srgb_out = ColorSpace.linear_to_srgb(lin_out)
        srgb_out = np.clip(srgb_out, 0.0, 1.0)

        # SEM-based blend with original
        pow_g = np.power(np.clip(gate, 0.0, 1.0), params.get("blend_pow", 1.0))[
            ..., None
        ]
        final = srgb_out * pow_g + img_srgb * (1.0 - pow_g)
        final = ImageProcessor.boost_saturation(final, k=saturation_boost_k)
        return (np.clip(final, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    @staticmethod
    def preserve_outdoor(
        low_rgb: np.ndarray,
        out_rgb: np.ndarray,
        gate: np.ndarray,
        thr_in: float = 0.68,
        thr_inc: float = 0.025,
        gate_thr: float = 0.35,
        blur_sigma: float = 3.0,
        window_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Safeguard bright regions and light fixtures from overexposure."""
        low_y = (
            cv2.cvtColor(low_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
            / 255.0
        )
        out_y = (
            cv2.cvtColor(out_rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
            / 255.0
        )
        m_bright = low_y > thr_in
        m_nonshadow = gate < gate_thr
        m_over = out_y > (low_y + thr_inc)
        mask = (m_bright & m_nonshadow & m_over).astype(np.float32)
        if blur_sigma > 0:
            mask = cv2.GaussianBlur(
                mask, (0, 0), blur_sigma, borderType=cv2.BORDER_REFLECT
            )
        if window_mask is not None:
            mask = np.maximum(mask, window_mask)
        mask = mask[..., None]
        low_f = low_rgb.astype(np.float32) / 255.0
        out_f = out_rgb.astype(np.float32) / 255.0
        fixed = out_f * (1.0 - mask) + low_f * mask
        return (fixed * 255.0 + 0.5).astype(np.uint8)


# ====== Multi-Scale Fusion ======
class MultiscaleFusion:
    """Multi-scale Laplacian-pyramid exposure fusion."""

    @staticmethod
    def contrast_weight(img_f: np.ndarray) -> np.ndarray:
        """Contrast weight map."""
        g = (
            cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(
                np.float32
            )
            / 255.0
        )
        c = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
        return np.clip(c / (np.percentile(c, 99.0) + 1e-6), 0, 1)

    @staticmethod
    def saturation_weight(img_f: np.ndarray) -> np.ndarray:
        """Saturation weight map."""
        s = img_f.std(axis=2)
        return np.clip(s / (np.percentile(s, 99.0) + 1e-6), 0, 1)

    @staticmethod
    def well_exposed_weight(img_f: np.ndarray, sigma: float = 0.20) -> np.ndarray:
        """Well-exposedness weight map."""
        e = np.exp(-0.5 * ((img_f - 0.5) / sigma) ** 2)
        return np.prod(e, axis=2).astype(np.float32)

    @staticmethod
    def compute_weight_maps(
        imgs_u8: List[np.ndarray], gate: np.ndarray, views: List[Dict]
    ) -> List[np.ndarray]:
        """Normalized fusion weights for all views, modulated by SEM."""
        weights = []
        for img_u8, params in zip(imgs_u8, views):
            F = ImageIO.to_float(img_u8)
            c = MultiscaleFusion.contrast_weight(F)
            s = MultiscaleFusion.saturation_weight(F)
            we = MultiscaleFusion.well_exposed_weight(F, sigma=params["expo_sigma"])

            if params["prefer"] == "light":
                gfac = np.power(1.0 - gate, params["gate_pow"])
            elif params["prefer"] == "shadow":
                gfac = np.power(gate, params["gate_pow"])
            else:
                gfac = np.ones_like(gate, np.float32)

            w = params["wE"] * we * gfac + params["wC"] * c + params["wS"] * s
            weights.append(w.astype(np.float32))

        # Normalize weights
        Wsum = np.zeros_like(weights[0])
        for w in weights:
            Wsum += w
        Wsum += 1e-12
        return [(w / Wsum).astype(np.float32) for w in weights]

    @staticmethod
    def gaussian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
        """Build Gaussian pyramid."""
        G = [img]
        for _ in range(levels - 1):
            G.append(cv2.pyrDown(G[-1]))
        return G

    @staticmethod
    def laplacian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
        """Build Laplacian pyramid."""
        G = MultiscaleFusion.gaussian_pyramid(img, levels)
        L = []
        for i in range(levels - 1):
            GE = cv2.pyrUp(G[i + 1], dstsize=(G[i].shape[1], G[i].shape[0]))
            L.append(G[i] - GE)
        L.append(G[-1])
        return L

    @staticmethod
    def fuse(
        imgs_u8: List[np.ndarray], weights: List[np.ndarray], levels: int = 6
    ) -> np.ndarray:
        """Laplacian-pyramid blend of all views into the fused candidate. Returns uint8 RGB."""
        LAs = [
            MultiscaleFusion.laplacian_pyramid(ImageIO.to_float(im), levels)
            for im in imgs_u8
        ]
        GWs = [MultiscaleFusion.gaussian_pyramid(w, levels) for w in weights]
        GW3 = [[np.dstack([g, g, g]) for g in GW] for GW in GWs]

        LF = []
        for lvl in range(levels):
            acc = np.zeros_like(LAs[0][lvl])
            for i in range(len(imgs_u8)):
                acc += GW3[i][lvl] * LAs[i][lvl]
            LF.append(acc)

        F = LF[-1]
        for i in range(levels - 2, -1, -1):
            F = cv2.pyrUp(F, dstsize=(LF[i].shape[1], LF[i].shape[0])) + LF[i]

        F = np.clip(F, 0.0, 1.0)
        return (F * 255.0 + 0.5).astype(np.uint8)


# ====== Main Processing Pipeline ======
class ShadowGuardProcessor:
    """Four-stage pipeline: SEM, PGO, multi-scale fusion, NR selection."""

    @staticmethod
    def process(
        low: np.ndarray, cfg: Config, use_shadow_gate: bool = True
    ) -> Tuple:
        """Run SEM, multi-view PGO, and fusion. Returns (fused, view_outputs, names, gate, edge_mask)."""
        ycb = ColorSpace.rgb_to_ycbcr(low)

        if use_shadow_gate:
            gate = ShadowGate.compute(ycb, cfg)
        else:
            h, w = low.shape[:2]
            gate = np.ones((h, w), dtype=np.float32)

        edge_mask = MaskGenerator.edge_mask(low)

        ge = cfg.global_enhancement
        sg = cfg.shadow_gate
        fus = cfg.fusion

        # Stage 2: PGO — generate five exposure candidates
        outs = []
        names = []
        for params in cfg.views:
            out = ImageEnhancer.enhance_view_shadow_only(
                low,
                gate,
                params,
                global_expo=ge["global_expo"],
                highlight_comp=ge["highlight_comp"],
                sigma_edge=sg["sigma_edge"],
                saturation_boost_k=fus["saturation_boost_k"],
            )
            outs.append(out)
            names.append(params["name"])

        # Stage 3: Multi-scale Laplacian-pyramid fusion
        weights = MultiscaleFusion.compute_weight_maps(outs, gate, cfg.views)
        fused = MultiscaleFusion.fuse(outs, weights, levels=fus["pyramid_levels"])

        return fused, outs, names, gate, edge_mask

    @staticmethod
    def calculate_overexposed_ratio(img_rgb: np.ndarray) -> Dict[str, float]:
        """Overexposed pixel ratios at thresholds 0.95, 0.90, 0.85, 0.80."""
        if img_rgb.dtype == np.uint8:
            img_float = img_rgb.astype(np.float32) / 255.0
        elif img_rgb.dtype == np.uint16:
            img_float = img_rgb.astype(np.float32) / 65535.0
        elif img_rgb.dtype in [np.float32, np.float64]:
            max_val = img_rgb.max()
            img_float = (
                img_rgb.astype(np.float32) / 255.0
                if max_val > 1.0
                else img_rgb.astype(np.float32)
            )
        else:
            img_float = img_rgb.astype(np.float32) / 255.0

        total_pixels = img_float.size
        return {
            "ratio_0.95": float(np.sum(img_float >= 0.95) / total_pixels),
            "ratio_0.90": float(np.sum(img_float >= 0.90) / total_pixels),
            "ratio_0.85": float(np.sum(img_float >= 0.85) / total_pixels),
            "ratio_0.80": float(np.sum(img_float >= 0.80) / total_pixels),
        }
