"""Dependencias compartidas para los endpoints."""

from __future__ import annotations

from functools import lru_cache

from app.config import settings
from app.services.inference import ClassifierService


@lru_cache(maxsize=1)
def get_classifier_service() -> ClassifierService:
    return ClassifierService.from_disk()
