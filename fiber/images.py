"""The encoder works on 1024px RGB crops. The editor sees a 512px resize."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HIGH_SIZE = 1024
LOW_SIZE = 512


def center_crop(image: Image.Image) -> np.ndarray:
    square = ImageOps.fit(image.convert("RGB"), (HIGH_SIZE, HIGH_SIZE), Image.Resampling.LANCZOS)
    return np.asarray(square)


def read_photo(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return center_crop(ImageOps.exif_transpose(image))


def resize(image: np.ndarray, kernel: Image.Resampling) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((LOW_SIZE, LOW_SIZE), kernel))


def preprocess(image: np.ndarray) -> np.ndarray:
    """Pillow Lanczos is part of the signed transaction."""
    if image.shape != (HIGH_SIZE, HIGH_SIZE, 3) or image.dtype != np.uint8:
        raise ValueError("expected a 1024 × 1024 uint8 RGB array")
    return resize(image, Image.Resampling.LANCZOS)


def presentation_image(low: np.ndarray) -> np.ndarray:
    """Expand each pixel to a 2 × 2 block for the contract and history experiments."""
    image = Image.fromarray(low.astype(np.uint8))
    return np.asarray(image.resize((HIGH_SIZE, HIGH_SIZE), Image.Resampling.NEAREST))


def psnr(first: np.ndarray, second: np.ndarray) -> float:
    delta = first.astype(np.float64) - second.astype(np.float64)
    mse = float(np.square(delta).mean())
    return float(10 * np.log10(255**2 / mse)) if mse else float("inf")
