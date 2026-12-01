"""Prediction service running preprocessing and 7-class EEG Conformer inference."""

from typing import Optional

import numpy as np
import torch

from ..config import Settings
from ..model_loader import ModelManager
from ..preprocessing import validate_and_preprocess_eeg
from ..schemas import PredictionResponse


class ModelNotReadyError(RuntimeError):
    """Raised when real inference is requested before the 7-class checkpoint is loaded."""


def run_eeg_prediction(
    eeg_data: np.ndarray,
    model_manager: ModelManager,
    settings: Settings,
    source_sampling_rate: Optional[float] = None,
    apply_bandpass: bool = True,
) -> PredictionResponse:
    """Validate, preprocess, and classify an EEG epoch via the loaded 7-class EEG Conformer."""
    bundle = model_manager.bundle
    expected_channels = bundle.n_channels if bundle else settings.expected_channels
    expected_samples = bundle.n_samples if bundle else settings.expected_samples
    target_rate = bundle.sampling_rate_hz if bundle else settings.sampling_rate_hz
    src_rate = float(source_sampling_rate or target_rate)

    # Always validate and preprocess incoming EEG data first so invalid inputs fail cleanly
    processed = validate_and_preprocess_eeg(
        eeg_data=eeg_data,
        expected_channels=expected_channels,
        expected_samples=expected_samples,
        source_sampling_rate=src_rate,
        target_sampling_rate=float(target_rate),
        low_hz=settings.bandpass_low_hz,
        high_hz=settings.bandpass_high_hz,
        apply_bandpass=apply_bandpass,
        scaler_mean=bundle.scaler_mean if bundle else None,
        scaler_scale=bundle.scaler_scale if bundle else None,
    )

    if bundle is None:
        raise ModelNotReadyError(model_manager.status_message)

    tensor = torch.from_numpy(processed).unsqueeze(0)
    with torch.no_grad():
        logits = bundle.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    percentages = [round(float(p) * 100.0, 2) for p in probs]
    best_idx = int(np.argmax(probs))
    predicted_class = bundle.class_names[best_idx]
    confidence = percentages[best_idx]

    probabilities = {
        label: percentages[idx] for idx, label in enumerate(bundle.class_names)
    }

    return PredictionResponse(
        success=True,
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        model="EEG Conformer",
        status="real_prediction",
    )
