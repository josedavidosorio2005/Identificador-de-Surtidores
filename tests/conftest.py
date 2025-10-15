from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pytest
from PIL import Image

from app.services.feature_extractor import extract_feature_vector


@pytest.fixture
def tmp_dataset(tmp_path: Path) -> Iterator[Path]:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for label in ("tipo_a", "tipo_b"):
        label_dir = dataset / label
        label_dir.mkdir()
        for idx in range(3):
            image = Image.fromarray(np.full((64, 64, 3), fill_value=idx * 40, dtype=np.uint8))
            image.save(label_dir / f"img_{idx}.jpg")
    yield dataset


@pytest.fixture(autouse=True)
def cleanup_lru_cache() -> Iterator[None]:
    from app.api.dependencies import get_classifier_service

    get_classifier_service.cache_clear()
    yield
    get_classifier_service.cache_clear()
