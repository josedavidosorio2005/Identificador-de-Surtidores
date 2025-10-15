from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.services.training import build_dataset, train_model


def test_build_dataset(tmp_dataset: Path) -> None:
    x, y, encoder = build_dataset(tmp_dataset, bins_per_channel=8)
    assert x.shape == (6, 24)
    assert len(np.unique(y)) == 2
    assert sorted(encoder.classes_) == ["tipo_a", "tipo_b"]


def test_train_model(tmp_dataset: Path) -> None:
    artifacts = train_model(tmp_dataset, bins_per_channel=8, neighbors=3)
    assert artifacts.model is not None
    assert artifacts.label_encoder is not None
    features = np.random.rand(1, artifacts.model.n_features_).astype(np.float32)
    assert artifacts.model.predict(features).shape == (1,)
