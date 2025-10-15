from __future__ import annotations

from pathlib import Path

import pytest

from app.services import catalog as catalog_service


def test_load_catalog_returns_empty_when_file_missing(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    entries = catalog_service.load_catalog(path)
    assert entries == []


def test_save_and_load_catalog_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "catalog.yaml"
    sample = [
        {
            "label": "tipo_a",
            "display_name": "Tipo A",
            "description": "Surtidor de prueba",
            "examples": ["https://example.com/a"],
        }
    ]
    catalog_service.save_catalog(sample, path)
    loaded = catalog_service.load_catalog(path)
    assert loaded == sample


def test_merge_entry_updates_and_sorts(tmp_path: Path) -> None:
    entries = [
        {"label": "b", "display_name": "B"},
        {"label": "a", "display_name": "A"},
    ]
    updated = catalog_service.merge_entry(entries, {"label": "c", "display_name": "C"})
    assert [item["label"] for item in updated] == ["a", "b", "c"]

    updated = catalog_service.merge_entry(updated, {"label": "b", "display_name": "B Nuevo"})
    labels = [item["label"] for item in updated]
    assert labels == ["a", "b", "c"]
    assert next(item for item in updated if item["label"] == "b")["display_name"] == "B Nuevo"


def test_merge_entry_requires_label() -> None:
    with pytest.raises(ValueError):
        catalog_service.merge_entry([], {"display_name": "Sin label"})


def test_remove_entry_deletes_label_and_maintains_order() -> None:
    entries = [
        {"label": "a", "display_name": "A"},
        {"label": "b", "display_name": "B"},
        {"label": "c", "display_name": "C"},
    ]
    updated = catalog_service.remove_entry(entries, "b")
    assert [item["label"] for item in updated] == ["a", "c"]


def test_remove_entry_missing_label_raises() -> None:
    entries = [{"label": "a", "display_name": "A"}]
    with pytest.raises(KeyError):
        catalog_service.remove_entry(entries, "b")
