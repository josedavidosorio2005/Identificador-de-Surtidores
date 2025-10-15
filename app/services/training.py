"""Rutinas de entrenamiento para el clasificador de surtidores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np

from app.services.feature_extractor import extract_feature_vector


class SimpleLabelEncoder:
    """Codificador mínimo para mapear etiquetas string a índices."""

    def __init__(self) -> None:
        self.classes_: list[str] = []
        self._to_index: dict[str, int] = {}

    def fit(self, labels: Sequence[str]) -> "SimpleLabelEncoder":
        self.classes_ = sorted(set(labels))
        if not self.classes_:
            raise ValueError("No se proporcionaron etiquetas para entrenar el encoder")
        self._to_index = {label: idx for idx, label in enumerate(self.classes_)}
        return self

    def transform(self, labels: Sequence[str]) -> np.ndarray:
        return np.asarray([self._to_index[label] for label in labels], dtype=np.int64)

    def fit_transform(self, labels: Sequence[str]) -> np.ndarray:
        self.fit(labels)
        return self.transform(labels)

    def inverse_transform(self, indices: Sequence[int]) -> list[str]:
        return [self.classes_[int(index)] for index in indices]


class KNNClassifier:
    """Implementación sencilla de k-NN basada en distancia euclidiana."""

    def __init__(self, neighbors: int = 3, weights: str = "distance") -> None:
        if neighbors < 1:
            raise ValueError("'neighbors' debe ser mayor o igual a 1")
        if weights not in {"distance", "uniform"}:
            raise ValueError("'weights' debe ser 'distance' o 'uniform'")
        self.neighbors = neighbors
        self.weights = weights
        self._x: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.n_features_: int | None = None
        self._class_to_index: dict[int, int] | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if x.ndim != 2:
            raise ValueError("Las características deben ser una matriz 2D")
        if len(x) != len(y):
            raise ValueError("Número de muestras y etiquetas no coincide")
        self._x = x
        self._y = y
        self.classes_ = np.unique(y)
        self.n_features_ = x.shape[1]
        self._class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        return self

    def _compute_weights(self, distances: np.ndarray) -> np.ndarray:
        if self.weights == "uniform":
            weights = np.ones_like(distances, dtype=np.float32)
        else:
            with np.errstate(divide="ignore"):
                weights = 1.0 / distances
            if np.isinf(weights).any():
                mask = distances == 0
                weights = np.zeros_like(distances, dtype=np.float32)
                weights[mask] = 1.0 / mask.sum()
        total = weights.sum()
        if total == 0:
            weights = np.ones_like(distances, dtype=np.float32) / len(distances)
        else:
            weights = weights.astype(np.float32) / total
        return weights

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self._x is None or self._y is None or self.classes_ is None:
            raise RuntimeError("El modelo debe entrenarse antes de predecir")

        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[1] != self.n_features_:
            raise ValueError("Número de características de entrada inválido")

        probabilities = np.zeros((x.shape[0], len(self.classes_)), dtype=np.float32)
        assert self._class_to_index is not None  # para el analizador estático
        for idx, sample in enumerate(x):
            distances = np.linalg.norm(self._x - sample, axis=1)
            neighbor_idx = np.argsort(distances)[: self.neighbors]
            neighbor_labels = self._y[neighbor_idx]
            neighbor_distances = distances[neighbor_idx]
            weights = self._compute_weights(neighbor_distances)
            for label, weight in zip(neighbor_labels, weights, strict=True):
                class_position = self._class_to_index[int(label)]
                probabilities[idx, class_position] += weight

        row_sums = probabilities.sum(axis=1, keepdims=True)
        mask = row_sums.squeeze(axis=1) > 0
        probabilities[mask] /= row_sums[mask]
        return probabilities

    def predict(self, x: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(x)
        return self.classes_[np.argmax(proba, axis=1)]


@dataclass
class ModelArtifacts:
    model: KNNClassifier
    label_encoder: SimpleLabelEncoder
    bins_per_channel: int

    def save(self, output_dir: Path, model_filename: str = "model.joblib") -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / model_filename
        joblib.dump(
            {
                "model": self.model,
                "label_encoder": self.label_encoder,
                "bins_per_channel": self.bins_per_channel,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "ModelArtifacts":
        payload = joblib.load(path)
        return cls(
            model=payload["model"],
            label_encoder=payload["label_encoder"],
            bins_per_channel=payload["bins_per_channel"],
        )

    def predict(self, features: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        if features.ndim == 1:
            features = features.reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0]
        indices = np.argsort(probabilities)[::-1][:top_k]
        labels = self.label_encoder.inverse_transform(indices)
        return list(zip(labels, probabilities[indices].tolist()))


def iter_image_files(dataset_dir: Path) -> Iterable[tuple[Path, str]]:
    for label_dir in sorted(dataset_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        for file in label_dir.glob("*"):
            if file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            yield file, label


def build_dataset(
    dataset_dir: Path, bins_per_channel: int = 32
) -> tuple[np.ndarray, np.ndarray, SimpleLabelEncoder]:
    samples: list[np.ndarray] = []
    labels: list[str] = []

    for image_path, label in iter_image_files(dataset_dir):
        samples.append(extract_feature_vector(image_path, bins_per_channel))
        labels.append(label)

    if not samples:
        raise ValueError("No se encontraron imágenes en el dataset proporcionado")

    x = np.stack(samples)
    encoder = SimpleLabelEncoder()
    y = encoder.fit_transform(labels)
    return x, y, encoder


def train_model(
    dataset_dir: Path,
    bins_per_channel: int = 32,
    neighbors: int = 3,
    weights: str = "distance",
) -> ModelArtifacts:
    x, y, encoder = build_dataset(dataset_dir, bins_per_channel)
    neighbors = max(1, min(neighbors, len(np.unique(y))))
    model = KNNClassifier(neighbors=neighbors, weights=weights)
    model.fit(x, y)

    return ModelArtifacts(model=model, label_encoder=encoder, bins_per_channel=bins_per_channel)


def save_metadata(
    output_dir: Path,
    metadata_filename: str,
    catalog: Sequence[dict],
    model_path: Path,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / metadata_filename
    payload = {"model_path": str(model_path), "catalog": list(catalog)}
    joblib.dump(payload, metadata_path)
    return metadata_path
