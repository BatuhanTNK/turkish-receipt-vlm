from __future__ import annotations

import math
import random
from io import BytesIO
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DESK_COLORS: List[Tuple[int, int, int]] = [
    (118, 92, 68),   # warm walnut wood
    (155, 128, 98),  # light oak desk
    (66, 70, 74),    # dark matte desk
    (194, 191, 184), # stone countertop
    (138, 124, 108), # neutral cafe table
    (216, 212, 206), # bright office table
]


def _find_perspective_coeffs(
    dst_pts: List[Tuple[float, float]],
    src_pts: List[Tuple[float, float]],
) -> List[float]:
    """Solve 8-parameter perspective transform coefficients mapping dst -> src."""
    matrix = []
    for p1, p2 in zip(dst_pts, src_pts):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(src_pts, dtype=np.float64).reshape(8)
    coeffs = np.linalg.lstsq(a, b, rcond=None)[0]
    return coeffs.tolist()


def _add_paper_tint_and_noise(img: Image.Image, rng: random.Random, strength: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    # Slight warm/cool thermal paper cast
    tint = np.array(
        [
            rng.uniform(-6, 4),
            rng.uniform(-7, 2),
            rng.uniform(-14, 0),
        ],
        dtype=np.float32,
    ) * strength
    arr += tint

    # Subtle paper fiber noise
    noise_sigma = rng.uniform(2.0, 5.5) * strength
    noise = np.random.default_rng(rng.randint(0, 10_000_000)).normal(0.0, noise_sigma, size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _add_directional_shadow(img: Image.Image, rng: random.Random, max_drop: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx /= max(1.0, w - 1.0)
    yy /= max(1.0, h - 1.0)

    angle = rng.uniform(0.0, 2.0 * math.pi)
    grad = (xx - 0.5) * math.cos(angle) + (yy - 0.5) * math.sin(angle)
    grad = (grad - grad.min()) / max(1e-6, grad.max() - grad.min())

    # Smooth uneven lighting dropoff
    drop = rng.uniform(0.06, max_drop)
    lighting = 1.0 - drop * (grad ** rng.uniform(1.1, 2.0))
    arr *= lighting[:, :, None]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _place_on_desk(img: Image.Image, rng: random.Random, pad_frac: float) -> Image.Image:
    w, h = img.size
    pad_x = int(w * rng.uniform(pad_frac * 0.6, pad_frac * 1.4))
    pad_y = int(h * rng.uniform(pad_frac * 0.4, pad_frac * 1.0))
    base_rgb = rng.choice(DESK_COLORS)
    canvas = Image.new("RGB", (w + 2 * pad_x, h + 2 * pad_y), base_rgb)

    # Subtle textured desk background
    bg_arr = np.asarray(canvas, dtype=np.float32)
    bg_rng = np.random.default_rng(rng.randint(0, 10_000_000))
    bg_noise = bg_rng.normal(0.0, 6.0, size=(bg_arr.shape[0], bg_arr.shape[1], 1))
    canvas = Image.fromarray(np.clip(bg_arr + bg_noise, 0, 255).astype(np.uint8), mode="RGB")

    # Subtle drop shadow behind the paper
    shadow = Image.new("RGB", (w, h), tuple(max(0, c - 36) for c in base_rgb))
    canvas.paste(shadow, (pad_x + 5, pad_y + 6))
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=1.5))
    canvas.paste(img, (pad_x, pad_y))
    return canvas


def apply_camera_augmentations(
    img: Image.Image,
    rng: random.Random,
    level: str = "realistic",
) -> Image.Image:
    """Apply phone-camera artifacts (paper tint, shadow, tilt, perspective, blur, JPEG).

    Args:
        img: Clean RGB receipt or e-invoice image.
        rng: Python Random instance for reproducibility.
        level: 'clean' | 'realistic' | 'hard'
    """
    level = (level or "realistic").lower().strip()
    out = img.convert("RGB")

    if level == "clean":
        return out

    is_hard = level == "hard"
    paper_strength = 1.4 if is_hard else 0.9
    max_angle = 4.5 if is_hard else 2.6
    max_persp = 0.055 if is_hard else 0.028
    max_shadow = 0.28 if is_hard else 0.16
    blur_max = 0.85 if is_hard else 0.45
    jpg_q = rng.randint(58, 78) if is_hard else rng.randint(74, 88)

    # 1) Thermal paper tint & slight grain
    out = _add_paper_tint_and_noise(out, rng, strength=paper_strength)

    # 2) Place onto subtle desk/table surface so edges & tilt stay natural
    out = _place_on_desk(out, rng, pad_frac=0.075 if is_hard else 0.055)

    # 3) Slight perspective warp
    w, h = out.size
    dx = w * max_persp
    dy = h * (max_persp * 0.45)
    src_pts = [(0, 0), (w, 0), (w, h), (0, h)]
    dst_pts = [
        (rng.uniform(0, dx), rng.uniform(0, dy)),
        (w - rng.uniform(0, dx), rng.uniform(0, dy)),
        (w - rng.uniform(0, dx), h - rng.uniform(0, dy)),
        (rng.uniform(0, dx), h - rng.uniform(0, dy)),
    ]
    coeffs = _find_perspective_coeffs(dst_pts, src_pts)
    bg_fill = rng.choice(DESK_COLORS)
    out = out.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=bg_fill,
    )

    # 4) Mild rotation
    angle = rng.uniform(-max_angle, max_angle)
    out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg_fill)

    # 5) Directional shadow / uneven phone lighting
    out = _add_directional_shadow(out, rng, max_drop=max_shadow)

    # 6) Subtle contrast jitter (simulates faint thermal ink when hard)
    if is_hard:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.80, 1.08))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.90, 1.08))
    else:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.92, 1.06))

    # 7) Mild optical blur
    blur_r = rng.uniform(0.15, blur_max)
    if blur_r > 0.22:
        out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))

    # 8) Slight JPEG compression artifact roundtrip
    buf = BytesIO()
    out.save(buf, format="JPEG", quality=jpg_q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
