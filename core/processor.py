"""
HomeGym.fr – Product Image Processor
Removes the background from a product photo, then composites it onto the
gym-room template with realistic shadows and floor reflections.

Supports two modes:
  - "Fond uni"   : fast U2-Net model, ideal for white/grey studio backgrounds.
  - "Photo réelle": BiRefNet model, handles complex gym/room backgrounds,
                    with adaptive thresholds and edge-cleanup post-processing.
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

# Available models
MODELS = {
    "fond_uni": "u2net",
    "photo_reelle": "birefnet-general",
}


# ---------------------------------------------------------------------------
# Session cache (one per model so we don't reload)
# ---------------------------------------------------------------------------
_sessions: dict[str, object] = {}


def _get_session(model_key: str = "fond_uni"):
    if model_key not in _sessions:
        model_name = MODELS.get(model_key, MODELS["fond_uni"])
        _sessions[model_key] = new_session(model_name)
    return _sessions[model_key]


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
    mode: str = "fond_uni",
    edge_cleanup: bool = True,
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
    mode          : "fond_uni" (white bg) or "photo_reelle" (complex bg).
    edge_cleanup  : apply edge refinement post-processing.

    Returns
    -------
    bytes – the final composited image.
    """
    template_path = Path(template_path) if template_path else TEMPLATE_PATH
    template = Image.open(template_path).convert("RGBA")
    tw, th = template.size

    # 1. Remove background -------------------------------------------------
    product_rgba = _remove_background(product_bytes, mode)

    # 2. Edge cleanup (especially useful for complex backgrounds) -----------
    if edge_cleanup:
        product_rgba = _refine_edges(product_rgba, strength=2 if mode == "photo_reelle" else 1)

    # 3. Compute floor zone in pixel coords --------------------------------
    fz_left   = int(tw * FLOOR_ZONE[0])
    fz_top    = int(th * FLOOR_ZONE[1])
    fz_right  = int(tw * FLOOR_ZONE[2])
    fz_bottom = int(th * FLOOR_ZONE[3])
    fz_w = fz_right - fz_left
    fz_h = fz_bottom - fz_top

    # 4. Resize product to fit floor zone ----------------------------------
    product_rgba = _fit_product(product_rgba, fz_w, fz_h, product_scale)
    pw, ph = product_rgba.size

    # 5. Compute paste position (anchor = bottom-center of product) --------
    paste_x = fz_left + int(position_x * fz_w) - pw // 2
    paste_y = fz_top + int(position_y * fz_h) - ph

    # Clamp to template bounds
    paste_x = max(0, min(paste_x, tw - pw))
    paste_y = max(0, min(paste_y, th - ph))

    # 6. Colour-grade the product to match the template lighting -----------
    product_rgba = _match_lighting(product_rgba, mode)

    # 7. Build shadow layer ------------------------------------------------
    if shadow_intensity > 0:
        shadow = _build_contact_shadow(product_rgba, tw, th, paste_x, paste_y,
                                       shadow_intensity)
        template = Image.alpha_composite(template, shadow)

    # 8. Build reflection layer --------------------------------------------
    if reflection:
        refl = _build_reflection(product_rgba, tw, th, paste_x, paste_y)
        template = Image.alpha_composite(template, refl)

    # 9. Composite the product itself --------------------------------------
    layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    layer.paste(product_rgba, (paste_x, paste_y), product_rgba)
    result = Image.alpha_composite(template, layer)

    # 10. Export ------------------------------------------------------------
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

def _analyse_background(image_bytes: bytes) -> dict:
    """Analyse the source image to determine background characteristics."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    arr = np.array(img)

    # Sample the corners (top-left, top-right, bottom-left, bottom-right)
    h, w = arr.shape[:2]
    margin = max(1, min(h, w) // 10)
    corners = [
        arr[:margin, :margin],           # top-left
        arr[:margin, -margin:],          # top-right
        arr[-margin:, :margin],          # bottom-left
        arr[-margin:, -margin:],         # bottom-right
    ]
    corner_pixels = np.concatenate([c.reshape(-1, 3) for c in corners])

    mean_brightness = corner_pixels.mean()
    std_brightness = corner_pixels.std()

    return {
        "mean_brightness": mean_brightness,
        "std_brightness": std_brightness,
        "is_light_bg": mean_brightness > 180 and std_brightness < 40,
        "is_dark_bg": mean_brightness < 80,
    }


def _remove_background(image_bytes: bytes, mode: str = "fond_uni") -> Image.Image:
    """
    Remove the background using the appropriate model and settings.

    - "fond_uni":      U2-Net with alpha matting (fast, best on white/grey bg).
    - "photo_reelle":  BiRefNet-general (slower, handles complex scenes).
    """
    session = _get_session(mode)
    bg_info = _analyse_background(image_bytes)

    if mode == "photo_reelle":
        # BiRefNet is excellent on its own; skip alpha matting which can
        # introduce artefacts on complex dark backgrounds.
        out_bytes = remove(image_bytes, session=session)
    else:
        # For clean studio backgrounds, alpha matting improves edge quality.
        # Adapt thresholds based on actual background brightness.
        if bg_info["is_light_bg"]:
            fg_thresh, bg_thresh = 240, 10
        else:
            fg_thresh, bg_thresh = 200, 30

        try:
            out_bytes = remove(
                image_bytes,
                session=session,
                alpha_matting=True,
                alpha_matting_foreground_threshold=fg_thresh,
                alpha_matting_background_threshold=bg_thresh,
                alpha_matting_erode_size=10,
            )
        except Exception:
            out_bytes = remove(image_bytes, session=session)

    img = Image.open(io.BytesIO(out_bytes)).convert("RGBA")
    img = _crop_to_content(img)
    return img


def _refine_edges(img: Image.Image, strength: int = 1) -> Image.Image:
    """
    Clean up semi-transparent fringe pixels left by the background removal.

    strength=1: light cleanup (studio shots)
    strength=2: aggressive cleanup (complex backgrounds)
    """
    arr = np.array(img)
    alpha = arr[:, :, 3].astype(np.float32)

    if strength >= 2:
        # Hard-threshold: remove pixels that are barely visible (ghost edges)
        alpha[alpha < 40] = 0
        # Sharpen the transition zone (remove semi-transparent halo)
        alpha[(alpha >= 40) & (alpha < 180)] = np.clip(
            (alpha[(alpha >= 40) & (alpha < 180)] - 40) * (255.0 / 140.0), 0, 255
        )
        alpha[alpha >= 180] = 255
    else:
        # Light cleanup
        alpha[alpha < 20] = 0
        alpha[alpha >= 220] = 255

    arr[:, :, 3] = alpha.astype(np.uint8)
    result = Image.fromarray(arr)

    # Slight blur on the alpha edge only (anti-alias) to avoid jagged look
    smooth_alpha = result.split()[3].filter(ImageFilter.GaussianBlur(0.8))
    result.putalpha(smooth_alpha)

    # Re-crop after cleanup (some fringe pixels may have been removed)
    result = _crop_to_content(result)
    return result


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


def _match_lighting(product: Image.Image, mode: str = "fond_uni") -> Image.Image:
    """
    Adjust the product to feel like it sits under the same
    soft studio lighting as the template.

    For "photo_reelle" mode, apply a stronger correction to neutralise
    the original scene's warm/coloured lighting.
    """
    r, g, b, a = product.split()
    rgb = Image.merge("RGB", (r, g, b))

    if mode == "photo_reelle":
        # Stronger colour neutralisation for photos taken in coloured lighting
        enhancer = ImageEnhance.Color(rgb)
        rgb = enhancer.enhance(0.82)

        # Boost brightness more (the original scene is often darker)
        enhancer = ImageEnhance.Brightness(rgb)
        rgb = enhancer.enhance(1.12)

        # Stronger contrast to look crisp on the clean template
        enhancer = ImageEnhance.Contrast(rgb)
        rgb = enhancer.enhance(1.08)
    else:
        enhancer = ImageEnhance.Color(rgb)
        rgb = enhancer.enhance(0.92)

        enhancer = ImageEnhance.Brightness(rgb)
        rgb = enhancer.enhance(1.04)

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
