"""EEG recording upload and validation route."""

import numpy as np
from fastapi import APIRouter, File, Request, UploadFile

from ..schemas import UploadEEGResponse
from ..services.eeg_service import extract_eeg_from_upload

router = APIRouter(tags=["Upload"])


@router.post("/upload-eeg", response_model=UploadEEGResponse)
async def upload_eeg(
    request: Request, file: UploadFile = File(...)
) -> UploadEEGResponse:
    """Validate an uploaded EEG recording (.edf, .mat, .csv, .fif) and extract shape metadata."""
    settings = request.app.state.settings
    bundle = request.app.state.model_manager.bundle
    extracted = (
        await extract_eeg_from_upload(file, settings, target_channels=bundle.channel_names)
        if bundle is not None
        else await extract_eeg_from_upload(file, settings)
    )

    return UploadEEGResponse(
        success=True,
        filename=extracted.filename,
        file_format=extracted.file_format,
        file_size_bytes=extracted.file_size_bytes,
        shape=[extracted.channels_detected, extracted.samples_extracted],
        sampling_rate_hz=extracted.sampling_rate_hz,
        channels_detected=extracted.channels_detected,
        samples_extracted=extracted.samples_extracted,
        trials_extracted=extracted.trials_extracted,
        channels_aligned=extracted.channels_aligned,
        detected_events=extracted.detected_events,
        preview_stats={
            "mean": round(float(np.mean(extracted.data)), 6),
            "std": round(float(np.std(extracted.data)), 6),
            "min": round(float(np.min(extracted.data)), 6),
            "max": round(float(np.max(extracted.data)), 6),
        },
        message="EEG file validated and extracted successfully.",
    )
