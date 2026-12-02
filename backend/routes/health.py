"""Health check route."""

from fastapi import APIRouter, Request

from ..schemas import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Report backend liveness and 7-class EEG Conformer model status."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager

    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        model_loaded=model_manager.is_loaded,
        model_status=model_manager.model_status,
        model_architecture="EEG Conformer",
        model_path=str(settings.resolved_model_path()),
    )
