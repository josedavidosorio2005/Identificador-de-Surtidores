"""Utilidades para gestionar el catálogo de surtidores."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import yaml


def load_catalog(path: Path) -> list[dict[str, Any]]:
    """Carga el catálogo YAML si existe, devolviendo una lista de entradas."""
    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or []

    if not isinstance(data, list):
        raise ValueError("El catálogo debe ser una lista de entradas")

    entries: list[dict[str, Any]] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise ValueError("Cada entrada del catálogo debe ser un objeto")
        if "label" not in entry:
            raise ValueError("Cada entrada del catálogo debe incluir 'label'")
        entries.append(entry)
    return entries


def save_catalog(entries: List[dict[str, Any]], path: Path) -> None:
    """Guarda la lista de entradas en el catálogo YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(entries, fh, sort_keys=False, allow_unicode=True)


def merge_entry(entries: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Agrega o reemplaza una entrada por 'label'."""
    label = entry.get("label")
    if not label:
        raise ValueError("La entrada debe tener 'label'")

    updated = [item for item in entries if item.get("label") != label]
    updated.append(entry)
    return sorted(updated, key=lambda item: item.get("label", ""))


def remove_entry(entries: list[dict[str, Any]], label: str) -> list[dict[str, Any]]:
    """Elimina la entrada cuyo label coincida; devuelve la lista resultante ordenada."""
    updated = [item for item in entries if item.get("label") != label]
    if len(updated) == len(entries):
        raise KeyError(f"No se encontró la etiqueta '{label}' en el catálogo")
    return sorted(updated, key=lambda item: item.get("label", ""))
