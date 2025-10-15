from __future__ import annotations

import os
import sys
from pathlib import Path

if __package__ is None:  # Permite ejecutar `python app/main.py`
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="Clasificador de Surtidores",
    description="Servicio para identificar surtidores a partir de fotografías.",
    version="0.1.0",
)

app.include_router(router)


def launch_desktop() -> None:
    """Levanta la interfaz de escritorio."""

    if os.environ.get("SURTIDOR_NO_GUI") == "1":
        print("SURTIDOR_NO_GUI=1 -> se omite la interfaz gráfica.")
        return

    from app.desktop import launch_desktop_app

    launch_desktop_app()


if __name__ == "__main__":
    launch_desktop()
