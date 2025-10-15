from typing import List, Optional

from pydantic import BaseModel


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    display_name: Optional[str] = None
    description: Optional[str] = None
    similar_labels: Optional[List[str]] = None


class CatalogEntry(BaseModel):
    label: str
    display_name: str
    description: Optional[str] = None
    examples: Optional[List[str]] = None


class CatalogResponse(BaseModel):
    items: List[CatalogEntry]
