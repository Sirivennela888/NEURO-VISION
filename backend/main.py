"""FastAPI application entrypoint for NEURO-VISION backend."""

import gc
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

if __package__ in (None, ""):
    # Allow running `uvicorn main:app` directly from inside backend/
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backend.config import SEVEN_CLASS_LABELS, Settings
    from backend.model_loader import ModelManager
    from backend.preprocessing import EEGValidationError
    from backend.routes import features, health, history, prediction, upload
    from backend.services.eeg_service import FileTooLargeError, UnsupportedFileError
    from backend.services.history_service import PredictionHistoryStore
    from backend.services.prediction_service import ModelNotReadyError
else:
    from .config import SEVEN_CLASS_LABELS, Settings
    from .model_loader import ModelManager
    from .preprocessing import EEGValidationError
    from .routes import features, health, history, prediction, upload
    from .services.eeg_service import FileTooLargeError, UnsupportedFileError
    from .services.history_service import PredictionHistoryStore
    from .services.prediction_service import ModelNotReadyError


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the NEURO-VISION FastAPI application."""
    runtime_settings = settings or Settings()
    model_manager = ModelManager(expected_classes=SEVEN_CLASS_LABELS)
    history_store = PredictionHistoryStore(runtime_settings.resolved_history_db_path())

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.settings.torch_num_threads >= 1:
            torch.set_num_threads(int(application.state.settings.torch_num_threads))
        application.state.model_manager.load(
            model_path=application.state.settings.resolved_model_path(),
            default_channels=application.state.settings.expected_channels,
            default_samples=application.state.settings.expected_samples,
            default_sampling_rate=application.state.settings.sampling_rate_hz,
        )
        if application.state.settings.low_memory_mode:
            gc.collect()
        yield

    application = FastAPI(
        title=runtime_settings.app_name,
        version=runtime_settings.app_version,
        description=(
            "Modular FastAPI backend for NEURO-VISION 7-class EEG Conformer "
            "classification and assistive feature command mapping."
        ),
        lifespan=lifespan,
    )

    application.state.settings = runtime_settings
    application.state.model_manager = model_manager
    application.state.history_store = history_store

    application.add_middleware(
        CORSMiddleware,
        allow_origins=runtime_settings.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(EEGValidationError)
    async def handle_eeg_validation_error(_: Request, exc: EEGValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "status": "invalid_eeg_input",
                "detail": str(exc),
            },
        )

    @application.exception_handler(UnsupportedFileError)
    async def handle_unsupported_file(_: Request, exc: UnsupportedFileError):
        return JSONResponse(
            status_code=415,
            content={
                "success": False,
                "status": "unsupported_file",
                "detail": str(exc),
            },
        )

    @application.exception_handler(FileTooLargeError)
    async def handle_file_too_large(_: Request, exc: FileTooLargeError):
        return JSONResponse(
            status_code=413,
            content={
                "success": False,
                "status": "file_too_large",
                "detail": str(exc),
            },
        )

    @application.exception_handler(ModelNotReadyError)
    async def handle_model_not_ready(_: Request, exc: ModelNotReadyError):
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "model": "EEG Conformer",
                "status": "model_integration_pending",
                "detail": str(exc),
            },
        )

    @application.get("/", tags=["Root"])
    def read_root():
        return {
            "service": runtime_settings.app_name,
            "version": runtime_settings.app_version,
            "model_architecture": "EEG Conformer",
            "supported_classes": list(SEVEN_CLASS_LABELS),
            "endpoints": {
                "health": "/health",
                "model_status": "/model/status",
                "predict": "/predict",
                "upload_eeg": "/upload-eeg",
                "predict_file": "/predict/file",
                "history": "/history",
                "features": "/features/{class_name}",
                "docs": "/docs",
            },
        }

    application.include_router(health.router)
    application.include_router(prediction.router)
    application.include_router(upload.router)
    application.include_router(history.router)
    application.include_router(features.router)

    return application


app = create_app()
