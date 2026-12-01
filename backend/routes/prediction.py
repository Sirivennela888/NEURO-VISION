"""Model status and EEG prediction routes."""

import numpy as np
from fastapi import APIRouter, File, Request, UploadFile

from ..config import SEVEN_CLASS_LABELS
from ..schemas import (
    EEGPredictRequest,
    ExpectedInputSpec,
    ModelStatusResponse,
    PredictionResponse,
)
from ..services.eeg_service import extract_eeg_from_upload
from ..services.prediction_service import run_eeg_prediction

router = APIRouter(tags=["Prediction"])


@router.get("/model/status", response_model=ModelStatusResponse)
def get_model_status(request: Request) -> ModelStatusResponse:
    """Return 7-class EEG Conformer availability, classes, and input requirements."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager
    bundle = model_manager.bundle

    n_channels = bundle.n_channels if bundle else settings.expected_channels
    n_samples = bundle.n_samples if bundle else settings.expected_samples
    sampling_rate = bundle.sampling_rate_hz if bundle else settings.sampling_rate_hz

    return ModelStatusResponse(
        model_available=model_manager.is_loaded,
        model_loaded=model_manager.is_loaded,
        model_architecture="EEG Conformer",
        model_status=model_manager.model_status,
        num_classes=len(SEVEN_CLASS_LABELS),
        supported_classes=list(SEVEN_CLASS_LABELS),
        expected_input=ExpectedInputSpec(
            n_channels=n_channels,
            n_samples=n_samples,
            sampling_rate_hz=sampling_rate,
            bandpass_hz=[settings.bandpass_low_hz, settings.bandpass_high_hz],
            tensor_shape=[1, n_channels, n_samples],
        ),
        checkpoint_metadata=bundle.metadata if bundle else {},
        message=model_manager.status_message,
    )


@router.post("/predict", response_model=PredictionResponse)
def predict_eeg(payload: EEGPredictRequest, request: Request) -> PredictionResponse:
    """Validate, preprocess, and classify a 2D EEG matrix using EEG Conformer."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager

    eeg_array = np.asarray(payload.eeg, dtype=np.float32)
    return run_eeg_prediction(
        eeg_data=eeg_array,
        model_manager=model_manager,
        settings=settings,
        source_sampling_rate=payload.sampling_rate,
        apply_bandpass=payload.apply_bandpass,
    )


@router.post("/predict/file", response_model=PredictionResponse)
async def predict_eeg_file(
    request: Request, file: UploadFile = File(...)
) -> PredictionResponse:
    """Extract EEG signals from an uploaded file and run the prediction pipeline."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager

    extracted = await extract_eeg_from_upload(file, settings)
    return run_eeg_prediction(
        eeg_data=extracted.data,
        model_manager=model_manager,
        settings=settings,
        source_sampling_rate=extracted.sampling_rate_hz,
        apply_bandpass=True,
    )
