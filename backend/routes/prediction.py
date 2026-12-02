"""Model status and EEG prediction routes."""

import gc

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
from ..services.prediction_service import run_eeg_prediction, run_eeg_trials_prediction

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
    """Extract event-locked EEG trials from an uploaded file and run 7-class inference."""
    settings = request.app.state.settings
    model_manager = request.app.state.model_manager
    bundle = model_manager.bundle
    target_channels = bundle.channel_names if bundle else None

    extracted = await (
        extract_eeg_from_upload(file, settings, target_channels=target_channels)
        if target_channels is not None
        else extract_eeg_from_upload(file, settings)
    )
    response = run_eeg_trials_prediction(
        trials=extracted.trials,
        model_manager=model_manager,
        settings=settings,
        source_sampling_rate=extracted.sampling_rate_hz,
        apply_bandpass=True,
        trial_metadata=extracted.trial_metadata,
        channels_aligned=extracted.channels_aligned,
        detected_events=extracted.detected_events,
        filename=extracted.filename,
    )

    history_store = getattr(request.app.state, "history_store", None)
    if (
        history_store is not None
        and response.success
        and response.status == "real_prediction"
    ):
        history_id, created_at = history_store.save_prediction(
            filename=extracted.filename,
            predicted_class=response.predicted_class,
            confidence=response.confidence,
            probabilities=response.probabilities,
            num_trials=response.num_trials,
            model=response.model,
            status=response.status,
            channels_aligned=response.channels_aligned or [],
            processing_summary=response.processing_summary or {},
            waveform_preview=(
                response.waveform_preview.model_dump()
                if response.waveform_preview is not None
                else None
            ),
            trial_results=[item.model_dump() for item in response.trial_results],
        )
        response = response.model_copy(
            update={"history_id": history_id, "created_at": created_at}
        )

    if settings.low_memory_mode:
        del extracted
        gc.collect()

    return response
