"""Carga de modelo y predicción para el clasificador de surtidores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from app.config import settings
from app.schemas import PredictionResponse
from app.services.feature_extractor import extract_feature_vector
from app.services.training import ModelArtifacts
from app.services.catalog import load_catalog


class ModelNotLoadedError(RuntimeError):
    """Se lanza cuando se intenta predecir sin modelo cargado."""


class ClassifierService:
    def __init__(
        self,
        artifacts: ModelArtifacts,
        catalog: list[dict[str, Any]],
        catalog_path: Path | None = None,
    ) -> None:
        self._artifacts = artifacts
        self._catalog_path = catalog_path or settings.catalog_path
        self._set_catalog(catalog)

    def _set_catalog(self, entries: list[dict[str, Any]]) -> None:
        self._catalog = {entry["label"]: entry for entry in entries}

    @classmethod
    def from_disk(cls, model_path: Path | None = None, metadata_path: Path | None = None) -> "ClassifierService":
        model_path = model_path or settings.model_dir / settings.model_filename
        metadata_path = metadata_path or settings.model_dir / settings.metadata_filename

        if not model_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "No se encontraron los artefactos del modelo. Ejecuta 'python train.py' primero."
            )
        artifacts = ModelArtifacts.load(model_path)
        payload = joblib.load(metadata_path)
        catalog = payload.get("catalog", [])
        service = cls(artifacts=artifacts, catalog=catalog)
        service.reload_catalog()
        return service

    def predict_image(self, data: bytes) -> PredictionResponse:
        features = extract_feature_vector(data, bins_per_channel=self._artifacts.bins_per_channel)
        preds = self._artifacts.predict(features, top_k=3)
        if not preds:
            raise ModelNotLoadedError("El modelo no devolvió predicciones")

        label, confidence = preds[0]
        catalog_entry = self._catalog.get(label, {})
        similar_labels = [lbl for lbl, _ in preds[1:]] or None
        return PredictionResponse(
            label=label,
            confidence=float(confidence),
            display_name=catalog_entry.get("display_name"),
            description=catalog_entry.get("description"),
            similar_labels=similar_labels,
        )

    def get_catalog(self) -> list[dict[str, Any]]:
        return list(self._catalog.values())

    def reload_catalog(self) -> None:
        entries = load_catalog(self._catalog_path)
        if entries:
            self._set_catalog(entries)
