"""Utilidades de extracción de características para imágenes de surtidores."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


def load_image(source: bytes | BytesIO | Path) -> Image.Image:
    """Carga una imagen desde bytes o ruta y la normaliza a RGB."""
    if isinstance(source, Path):
        with source.open("rb") as buffer:
            data = buffer.read()
    elif isinstance(source, BytesIO):
        data = source.getvalue()
    elif isinstance(source, bytes):
        data = source
    else:  # pragma: no cover - salvaguarda
        raise TypeError(f"Tipo no soportado: {type(source)!r}")

    image = Image.open(BytesIO(data))
    return image.convert("RGB")


def color_histogram(image: Image.Image, bins_per_channel: int = 32) -> np.ndarray:
    """Calcula histogramas normalizados para cada canal RGB y los concatena.

    Args:
        image: Imagen en formato Pillow.
        bins_per_channel: número de bins a usar por canal (default=32).

    Returns:
        Vector numpy normalizado con longitud 3 * bins_per_channel.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    histograms: Iterable[np.ndarray] = []
    features: list[np.ndarray] = []
    for channel in range(3):
        channel_data = rgb[..., channel].ravel()
        histogram, _ = np.histogram(
            channel_data, bins=bins_per_channel, range=(0, 256), density=True
        )
        features.append(histogram.astype(np.float32))
    return np.concatenate(features)


def extract_feature_vector(source: bytes | BytesIO | Path, bins_per_channel: int = 32) -> np.ndarray:
    """Carga una imagen y devuelve su vector de características."""
    image = load_image(source)
    return color_histogram(image, bins_per_channel=bins_per_channel)
