"""
HomeGym.fr – Product Image Processor
Removes the background from a product photo, then composites it onto the
gym-room template with realistic shadows and floor reflections.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps
from rembg import remove, new_session

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "template.png"

# The "floor zone" in the template where products should be placed.
# Expressed as ratios of the template dimensions (left, top, right, bottom).
FLOOR_ZONE = (0.10, 0.52, 0.90, 0.97)

# Maximum fraction of the floor zone that the product may occupy
PRODUCT_MAX_FILL = 0.85

# Shadow settings
SHADOW_OFFSET_Y = 12          # px downward
SHADOW_BLUR_RADIUS = 30       # Gaussian blur radius
SHADOW_OPACITY = 100           # 0-255
SHADOW_SCALE_Y = 0.08         # vertical squash for contact shadow

# Reflection settings
REFLECTION_OPACITY = 35       # 0-255
REFLECTION_HEIGHT_RATIO = 0.25 # fraction of product height


# ---------------------------------------------------------------------------
# Session (lazy singleton so the model is loaded only once)
# ---------------------------------------------------------------------------
_session = None


def _get_session():
    global _session
    if _session is None:
        _session = new_session("u2net")
    return _session


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def process_product_image(
    product_bytes: bytes,
    template_path: str | Path | None = None,
    product_scale: float = 1.0,
    position_x: float = 0.5,
    position_y: float = 0.85,
    shadow_intensity: float = 1.0,
    reflection: bool = True,
    output_format: str = "PNG",
) -> bytes:
    """
    Full pipeline: background removal -> compositing onto template.

    Parameters
    ----------
    product_bytes : raw bytes of the uploaded product image.
    template_path : path to the gym-room template (defaults to built-in).
    product_scale : 0.3 – 2.0, relative size of the product on the floor.
    position_x    : 0.0 (left) – 1.0 (right), horizontal position on floor.
    position_y    : 0.0 (top of floor zone) – 1.0 (bottom), vertical anchor.
    shadow_intensity : multiplier for shadow opacity.
    reflection    : whether to render a floor reflection.
    output_format : "PNG" or "JPEG".

    Returns
    -------
    bytes – the final composited image.
    """
    template_path = Path(template_path) if template_path else TEMPLATE_PATH
    template = Image.open(template_path).convert("RGBA")
    tw, th = template.size

    # 1. Remove background -------------------------------------------------
    product_rgba = _remove_background(product_bytes)

    # 2. Compute floor zone in pixel coords --------------------------------
    fz_left   = int(tw * FLOOR_ZONE[0])
    fz_top    = int(th * FLOOR_ZONE[1])
    fz_right  = int(tw * FLOOR_ZONE[2])
    fz_bottom = int(th * FLOOR_ZONE[3])
    fz_w = fz_right - fz_left
    fz_h = fz_bottom - fz_top

    # 3. Resize product to fit floor zone ----------------------------------
    product_rgba = _fit_product(product_rgba, fz_w, fz_h, product_scale)
    pw, ph = product_rgba.size

    # 4. Compute paste position (anchor = bottom-center of product) --------
    paste_x = fz_left + int(position_x * fz_w) - pw // 2
    paste_y = fz_top + int(position_y * fz_h) - ph

    # Clamp to template bounds
    paste_x = max(0, min(paste_x, tw - pw))
    paste_y = max(0, min(paste_y, th - ph))

    # 5. Colour-grade the product to match the template lighting -----------
    product_rgba = _match_lighting(product_rgba)

    # 6. Build shadow layer ------------------------------------------------
    if shadow_intensity > 0:
        shadow = _build_contact_shadow(product_rgba, tw, th, paste_x, paste_y,
                                       shadow_intensity)
        template = Image.alpha_composite(template, shadow)

    # 7. Build reflection layer --------------------------------------------
    if reflection:
        refl = _build_reflection(product_rgba, tw, th, paste_x, paste_y)
        template = Image.alpha_composite(template, refl)

    # 8. Composite the product itself --------------------------------------
    layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    layer.paste(product_rgba, (paste_x, paste_y), product_rgba)
    result = Image.alpha_composite(template, layer)

    # 9. Export ------------------------------------------------------------
    buf = io.BytesIO()
    if output_format.upper() == "JPEG":
        result = result.convert("RGB")
        result.save(buf, format="JPEG", quality=95)
    else:
        result.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _remove_background(image_bytes: bytes) -> Image.Image:
    """Use rembg/U2-Net to strip the background, return RGBA."""
    session = _get_session()
    try:
        out_bytes = remove(
            image_bytes,
            session=session,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
    except Exception:
        # Fallback without alpha matting if numba/pymatting unavailable
        out_bytes = remove(image_bytes, session=session)
    img = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
    img = _crop_to_content(img)
    return img


def _crop_to_content(img: Image.Image, padding: int = 4) -> Image.Image:
    """Crop transparent borders."""
    bbox = img.getbbox()
    if bbox is None:
        return img
    left, top, right, bottom = bbox
    left   = max(0, left - padding)
    top    = max(0, top - padding)
    right  = min(img.width, right + padding)
    bottom = min(img.height, bottom + padding)
    return img.crop((left, top, right, bottom))


def _fit_product(
    img: Image.Image, zone_w: int, zone_h: int, scale: float
) -> Image.Image:
    """Resize product so it fits the floor zone, respecting aspect ratio."""
    max_w = int(zone_w * PRODUCT_MAX_FILL * scale)
    max_h = int(zone_h * PRODUCT_MAX_FILL * scale)
    max_w = max(max_w, 1)
    max_h = max(max_h, 1)

    pw, ph = img.size
    ratio = min(max_w / pw, max_h / ph)
    new_w = max(int(pw * ratio), 1)
    new_h = max(int(ph * ratio), 1)
    return img.resize((new_w, new_h), Image.LANCZOS)


def _match_lighting(product: Image.Image) -> Image.Image:
    """
    Subtly adjust the product to feel like it sits under the same
    soft studio lighting as the template (slightly desaturated, cool tones).
    """
    r, g, b, a = product.split()
    rgb = Image.merge("RGB", (r, g, b))

    # Slightly reduce saturation
    enhancer = ImageEnhance.Color(rgb)
    rgb = enhancer.enhance(0.92)

    # Slight brightness bump (studio light)
    enhancer = ImageEnhance.Brightness(rgb)
    rgb = enhancer.enhance(1.04)

    # Slight contrast bump
    enhancer = ImageEnhance.Contrast(rgb)
    rgb = enhancer.enhance(1.03)

    r2, g2, b2 = rgb.split()
    return Image.merge("RGBA", (r2, g2, b2, a))


def _build_contact_shadow(
    product: Image.Image,
    canvas_w: int,
    canvas_h: int,
    paste_x: int,
    paste_y: int,
    intensity: float,
) -> Image.Image:
    """
    Create a realistic soft contact shadow beneath the product.
    The shadow is a vertically-squashed, blurred silhouette.
    """
    pw, ph = product.size

    # Extract alpha as shadow shape
    alpha = product.split()[3]

    # Squash vertically to create a ground-contact shadow
    shadow_h = max(int(ph * SHADOW_SCALE_Y), 1)
    shadow_shape = alpha.resize((pw, shadow_h), Image.LANCZOS)

    # Create a dark shadow from the alpha
    shadow_img = Image.new("RGBA", (pw, shadow_h), (0, 0, 0, 0))
    shadow_array = np.array(shadow_img)
    shape_array = np.array(shadow_shape)
    opacity = int(SHADOW_OPACITY * intensity)
    shadow_array[:, :, 3] = np.minimum(shape_array, opacity)
    shadow_img = Image.fromarray(shadow_array)

    # Blur
    shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(SHADOW_BLUR_RADIUS))

    # Place on canvas at the bottom of the product
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    sx = paste_x
    sy = paste_y + ph - shadow_h // 2 + SHADOW_OFFSET_Y
    canvas.paste(shadow_img, (sx, sy), shadow_img)
    return canvas


def _build_reflection(
    product: Image.Image,
    canvas_w: int,
    canvas_h: int,
    paste_x: int,
    paste_y: int,
) -> Image.Image:
    """
    Create a subtle floor reflection (flipped, faded product).
    """
    pw, ph = product.size
    refl_h = int(ph * REFLECTION_HEIGHT_RATIO)
    if refl_h < 2:
        return Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    # Take the bottom slice of the product and flip it vertically
    bottom_slice = product.crop((0, ph - refl_h, pw, ph))
    flipped = ImageOps.flip(bottom_slice)

    # Create a vertical gradient mask (stronger near the product, fading out)
    gradient = Image.new("L", (pw, refl_h), 0)
    gradient_array = np.array(gradient)
    for y in range(refl_h):
        gradient_array[y, :] = int(REFLECTION_OPACITY * (1.0 - y / refl_h))
    gradient = Image.fromarray(gradient_array)

    # Apply gradient to the flipped alpha
    flipped_arr = np.array(flipped)
    flipped_arr[:, :, 3] = np.minimum(flipped_arr[:, :, 3], np.array(gradient))
    reflection = Image.fromarray(flipped_arr)

    # Blur slightly for realism
    reflection = reflection.filter(ImageFilter.GaussianBlur(3))

    # Place below the product
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    rx = paste_x
    ry = paste_y + ph
    if ry + refl_h <= canvas_h:
        canvas.paste(reflection, (rx, ry), reflection)

    return canvas
