"""
Basic Image Processing Module — implemented from scratch with NumPy.

Supported operations
--------------------
- flip_horizontal  : mirror image left ↔ right
- flip_vertical    : mirror image top ↔ bottom
- invert           : reverse pixel values (negative effect)
- grayscale        : convert RGB to grayscale (luminosity formula)
- grayscale_avg    : convert RGB to grayscale (simple average)
- to_rgb           : expand grayscale back to 3-channel RGB for display

All functions accept and return ``numpy.ndarray`` with dtype ``uint8``
(values 0–255), shape ``(H, W, C)`` for colour or ``(H, W)`` for grayscale.

Usage
-----
    import numpy as np
    from image_processing import flip_horizontal, flip_vertical, invert, grayscale

    # Load with Pillow (optional)
    from PIL import Image
    img = np.array(Image.open("photo.jpg"))

    h_flipped  = flip_horizontal(img)
    v_flipped  = flip_vertical(img)
    inverted   = invert(img)
    gray       = grayscale(img)

    # Save result
    Image.fromarray(gray).save("gray.jpg")

The module also ships a built-in demo that works without any image file:
run ``python image_processing.py`` to see a synthetic test pattern processed
and (optionally) displayed / saved.
"""

from __future__ import annotations

import numpy as np
from typing import Union

# Type alias
ImageArray = np.ndarray  # dtype uint8, shape (H, W, C) or (H, W)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate(img: ImageArray) -> None:
    """Raise ValueError for obviously wrong inputs."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(img).__name__}")
    if img.ndim not in (2, 3):
        raise ValueError(f"Image must be 2-D (H,W) or 3-D (H,W,C), got shape {img.shape}")
    if img.dtype != np.uint8:
        raise ValueError(f"Image dtype must be uint8, got {img.dtype}")


def _ensure_uint8(arr: np.ndarray) -> ImageArray:
    """Clip and cast array to uint8."""
    return np.clip(arr, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Flip operations
# ---------------------------------------------------------------------------

def flip_horizontal(img: ImageArray) -> ImageArray:
    """Mirror the image left <-> right.

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W) or (H, W, C)

    Returns
    -------
    np.ndarray  Same shape and dtype as input.
    """
    _validate(img)
    # Reverse columns (axis=1)
    return img[:, ::-1, ...].copy()


def flip_vertical(img: ImageArray) -> ImageArray:
    """Mirror the image top <-> bottom.

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W) or (H, W, C)

    Returns
    -------
    np.ndarray  Same shape and dtype as input.
    """
    _validate(img)
    # Reverse rows (axis=0)
    return img[::-1, :, ...].copy()


# ---------------------------------------------------------------------------
# Invert (negative)
# ---------------------------------------------------------------------------

def invert(img: ImageArray) -> ImageArray:
    """Invert pixel values: out = 255 - pixel.

    Works on both grayscale and colour images.

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W) or (H, W, C)

    Returns
    -------
    np.ndarray  Same shape and dtype as input.
    """
    _validate(img)
    return _ensure_uint8(255 - img.astype(np.int16))


# ---------------------------------------------------------------------------
# Grayscale conversion
# ---------------------------------------------------------------------------

def grayscale(img: ImageArray) -> ImageArray:
    """Convert an RGB image to grayscale using the ITU-R BT.601 luminosity formula.

    Y = 0.299 R + 0.587 G + 0.114 B

    This weighting matches human perception (green contributes most).

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W, 3) — RGB
          If already grayscale (H, W), the array is returned unchanged.

    Returns
    -------
    np.ndarray, dtype uint8, shape (H, W)
    """
    _validate(img)
    if img.ndim == 2:
        return img.copy()  # already grayscale
    if img.shape[2] == 4:
        img = img[:, :, :3]  # strip alpha channel
    if img.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB image, got {img.shape[2]} channels")
    r, g, b = img[:, :, 0].astype(float), img[:, :, 1].astype(float), img[:, :, 2].astype(float)
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return _ensure_uint8(gray)


def grayscale_avg(img: ImageArray) -> ImageArray:
    """Convert an RGB image to grayscale by simple channel average.

    Y = (R + G + B) / 3

    Simpler than the luminosity formula but less perceptually accurate.

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W, 3)

    Returns
    -------
    np.ndarray, dtype uint8, shape (H, W)
    """
    _validate(img)
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return _ensure_uint8(img.mean(axis=2))


# ---------------------------------------------------------------------------
# Utility: grayscale -> 3-channel RGB
# ---------------------------------------------------------------------------

def to_rgb(img: ImageArray) -> ImageArray:
    """Expand a grayscale (H, W) image to a 3-channel (H, W, 3) RGB array.

    Useful when you need to stack results or save with Pillow in colour mode.

    Parameters
    ----------
    img : np.ndarray, dtype uint8, shape (H, W) or (H, W, C)
          If already 3-channel, returned unchanged.

    Returns
    -------
    np.ndarray, dtype uint8, shape (H, W, 3)
    """
    _validate(img)
    if img.ndim == 3 and img.shape[2] >= 3:
        return img[:, :, :3].copy()
    if img.ndim == 2:
        return np.stack([img, img, img], axis=2)
    raise ValueError(f"Cannot convert image with shape {img.shape} to RGB")


# ---------------------------------------------------------------------------
# Convenience: apply multiple operations in a pipeline
# ---------------------------------------------------------------------------

def pipeline(img: ImageArray, *operations) -> ImageArray:
    """Apply a sequence of image operations in order.

    Parameters
    ----------
    img : ImageArray
    *operations : callable
        Functions that each accept and return an ImageArray.

    Returns
    -------
    ImageArray

    Example
    -------
        result = pipeline(img, flip_horizontal, grayscale, invert)
    """
    result = img
    for op in operations:
        result = op(result)
    return result


# ---------------------------------------------------------------------------
# Demo / smoke test
# ---------------------------------------------------------------------------

def _make_test_image(height: int = 64, width: int = 96) -> ImageArray:
    """Generate a synthetic RGB test image: colour gradient + white border."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Red gradient left->right
    img[:, :, 0] = np.tile(np.linspace(0, 255, width, dtype=np.uint8), (height, 1))
    # Green gradient top->bottom
    img[:, :, 1] = np.tile(np.linspace(0, 255, height, dtype=np.uint8), (width, 1)).T
    # Blue checkerboard
    xs = np.arange(width) // 12
    ys = np.arange(height) // 12
    checker = ((xs[np.newaxis, :] + ys[:, np.newaxis]) % 2).astype(np.uint8) * 200
    img[:, :, 2] = checker
    # White border (4 px)
    img[:4, :] = 255
    img[-4:, :] = 255
    img[:, :4] = 255
    img[:, -4:] = 255
    return img


if __name__ == "__main__":
    print("=== Image Processing Demo ===")

    original = _make_test_image(64, 96)
    print(f"Original       shape={original.shape}  dtype={original.dtype}")

    h_flip = flip_horizontal(original)
    print(f"Flip horizontal shape={h_flip.shape}  — first row match reversed: "
          f"{np.array_equal(h_flip[0], original[0, ::-1])}")

    v_flip = flip_vertical(original)
    print(f"Flip vertical  shape={v_flip.shape}  — first col match reversed: "
          f"{np.array_equal(v_flip[:, 0], original[::-1, 0])}")

    inv = invert(original)
    print(f"Invert         shape={inv.shape}  — pixel[0,0] {original[0,0]} -> {inv[0,0]}")

    gray_lum = grayscale(original)
    print(f"Grayscale(lum) shape={gray_lum.shape}  dtype={gray_lum.dtype}  "
          f"mean={gray_lum.mean():.1f}")

    gray_avg = grayscale_avg(original)
    print(f"Grayscale(avg) shape={gray_avg.shape}  dtype={gray_avg.dtype}  "
          f"mean={gray_avg.mean():.1f}")

    # Pipeline example: flip horizontally, convert to gray, invert
    result = pipeline(original, flip_horizontal, grayscale, invert)
    print(f"Pipeline       shape={result.shape}  dtype={result.dtype}")

    # Optional: save outputs if Pillow is available
    try:
        from PIL import Image as PILImage
        import os
        out_dir = "img_output"
        os.makedirs(out_dir, exist_ok=True)
        PILImage.fromarray(original).save(f"{out_dir}/original.png")
        PILImage.fromarray(h_flip).save(f"{out_dir}/flip_horizontal.png")
        PILImage.fromarray(v_flip).save(f"{out_dir}/flip_vertical.png")
        PILImage.fromarray(inv).save(f"{out_dir}/inverted.png")
        PILImage.fromarray(gray_lum).save(f"{out_dir}/grayscale_luminosity.png")
        PILImage.fromarray(gray_avg).save(f"{out_dir}/grayscale_average.png")
        PILImage.fromarray(result).save(f"{out_dir}/pipeline_result.png")
        print(f"\nImages saved to ./{out_dir}/")
    except ImportError:
        print("\n(Install Pillow to save images: pip install Pillow)")

    print("\nAll operations completed successfully.")
