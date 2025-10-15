"""Script de entrenamiento para el clasificador de surtidores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import settings
from app.services.catalog import load_catalog
from app.services.training import ModelArtifacts, save_metadata, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena el clasificador de surtidores")
    parser.add_argument("--dataset", type=Path, default=settings.dataset_dir, help="Directorio del dataset")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.model_dir,
        help="Directorio donde guardar el modelo y metadatos",
    )
    parser.add_argument(
        "--neighbors", type=int, default=3, help="Número de vecinos para k-NN (se ajusta automáticamente)"
    )
    parser.add_argument("--bins", type=int, default=32, help="Bins por canal para histogramas")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not settings.catalog_path.exists():
        raise FileNotFoundError(
            f"No se encontró el catálogo en {settings.catalog_path}. Crea 'data/catalog.yaml' antes de entrenar."
        )

    catalog = load_catalog(settings.catalog_path)

    artifacts: ModelArtifacts = train_model(
        dataset_dir=args.dataset,
        bins_per_channel=args.bins,
        neighbors=args.neighbors,
    )

    model_path = artifacts.save(args.output, settings.model_filename)
    metadata_path = save_metadata(
        args.output,
        settings.metadata_filename,
        catalog,
        model_path,
    )

    print(json.dumps({"model": str(model_path), "metadata": str(metadata_path)}, indent=2))


if __name__ == "__main__":
    main()
