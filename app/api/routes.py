from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from app.api.dependencies import get_classifier_service
from app.schemas import CatalogResponse, PredictionResponse
from app.services.inference import ClassifierService, ModelNotLoadedError
router = APIRouter()

@router.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(
    file: UploadFile = File(...),
    classifier: ClassifierService = Depends(get_classifier_service),
) -> PredictionResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="La imagen recibida está vacía")

    try:
        return classifier.predict_image(data)
    except FileNotFoundError as exc:  # pragma: no cover - depende del entorno
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(
    file: UploadFile = File(...),
    classifier: ClassifierService = Depends(get_classifier_service),
) -> PredictionResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="La imagen recibida está vacía")

    try:
        return classifier.predict_image(data)
    except FileNotFoundError as exc:  # pragma: no cover - depende del entorno
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/catalog", response_model=CatalogResponse)
async def get_catalog(
    classifier: ClassifierService = Depends(get_classifier_service),
) -> CatalogResponse:
    items = classifier.get_catalog()
    return CatalogResponse(items=items)

async def get_catalog(
    classifier: ClassifierService = Depends(get_classifier_service),
) -> CatalogResponse:
    items = classifier.get_catalog()
    return CatalogResponse(items=items)
