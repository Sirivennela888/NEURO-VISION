"""Prediction service running preprocessing and 7-class EEG Conformer inference."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..config import Settings
from ..model_loader import ModelManager
from ..preprocessing import validate_and_preprocess_eeg
from ..schemas import PredictionResponse, TrialPrediction, WaveformPreview
from .eeg_service import TrialMetadata


PREVIEW_CHANNEL_PREFERENCE = ("FZ", "C3", "CZ", "C4")


class ModelNotReadyError(RuntimeError):
    """Raised when real inference is requested before the 7-class checkpoint is loaded."""


def _build_waveform_preview(
    raw_trial: np.ndarray,
    channel_names: Sequence[str],
    expected_channels: int,
    expected_samples: int,
    source_sampling_rate: float,
    target_sampling_rate: float,
    low_hz: float,
    high_hz: float,
    apply_bandpass: bool,
) -> WaveformPreview:
    """Extract an unscaled 4-40 Hz waveform preview in microvolts for key motor channels."""
    filtered = validate_and_preprocess_eeg(
        eeg_data=raw_trial,
        expected_channels=expected_channels,
        expected_samples=expected_samples,
        source_sampling_rate=source_sampling_rate,
        target_sampling_rate=target_sampling_rate,
        low_hz=low_hz,
        high_hz=high_hz,
        apply_bandpass=apply_bandpass,
        scaler_mean=None,
        scaler_scale=None,
    )
    max_abs = float(np.max(np.abs(filtered))) if filtered.size else 0.0
    scale_to_uv = 1e6 if max_abs < 0.01 else 1.0

    upper_to_idx = {str(name).upper(): idx for idx, name in enumerate(channel_names)}
    selected: List[tuple[str, int]] = []
    for preferred in PREVIEW_CHANNEL_PREFERENCE:
        if preferred in upper_to_idx:
            selected.append((preferred, upper_to_idx[preferred]))
    if not selected:
        for idx, name in enumerate(channel_names[:4]):
            selected.append((str(name), idx))

    traces = {
        label: [round(float(val) * scale_to_uv, 3) for val in filtered[idx]]
        for label, idx in selected
    }
    return WaveformPreview(
        channels=[label for label, _ in selected],
        sampling_rate_hz=int(round(target_sampling_rate)),
        duration_sec=round(float(expected_samples) / float(target_sampling_rate), 2),
        unit="uV",
        traces=traces,
    )


def _format_probs(probs_row: np.ndarray, class_names: Sequence[str]) -> tuple[str, float, Dict[str, float]]:
    percentages = [round(float(p) * 100.0, 2) for p in probs_row]
    best_idx = int(np.argmax(probs_row))
    predicted_class = str(class_names[best_idx])
    confidence = percentages[best_idx]
    probabilities = {str(label): percentages[idx] for idx, label in enumerate(class_names)}
    return predicted_class, confidence, probabilities


def run_eeg_prediction(
    eeg_data: np.ndarray,
    model_manager: ModelManager,
    settings: Settings,
    source_sampling_rate: Optional[float] = None,
    apply_bandpass: bool = True,
) -> PredictionResponse:
    """Validate, preprocess, and classify a single 2D EEG epoch via the loaded 7-class EEG Conformer."""
    bundle = model_manager.bundle
    expected_channels = bundle.n_channels if bundle else settings.expected_channels
    expected_samples = bundle.n_samples if bundle else settings.expected_samples
    target_rate = bundle.sampling_rate_hz if bundle else settings.sampling_rate_hz
    src_rate = float(source_sampling_rate or target_rate)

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

    predicted_class, confidence, probabilities = _format_probs(probs, bundle.class_names)
    waveform_preview = _build_waveform_preview(
        raw_trial=eeg_data,
        channel_names=bundle.channel_names,
        expected_channels=expected_channels,
        expected_samples=expected_samples,
        source_sampling_rate=src_rate,
        target_sampling_rate=float(target_rate),
        low_hz=settings.bandpass_low_hz,
        high_hz=settings.bandpass_high_hz,
        apply_bandpass=apply_bandpass,
    )
    return PredictionResponse(
        success=True,
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        model="EEG Conformer",
        status="real_prediction",
        num_trials=1,
        trial_results=[
            TrialPrediction(
                trial_index=1,
                event_code="single_epoch",
                onset_sec=0.0,
                predicted_class=predicted_class,
                confidence=confidence,
                probabilities=probabilities,
            )
        ],
        channels_aligned=list(bundle.channel_names),
        processing_summary={
            "sampling_rate_hz": int(target_rate),
            "bandpass_hz": [settings.bandpass_low_hz, settings.bandpass_high_hz],
            "n_channels": int(expected_channels),
            "n_samples": int(expected_samples),
        },
        waveform_preview=waveform_preview,
    )


def run_eeg_trials_prediction(
    trials: np.ndarray,
    model_manager: ModelManager,
    settings: Settings,
    source_sampling_rate: Optional[float] = None,
    apply_bandpass: bool = True,
    trial_metadata: Optional[Sequence[TrialMetadata]] = None,
    channels_aligned: Optional[List[str]] = None,
    detected_events: Optional[Dict[str, int]] = None,
    filename: Optional[str] = None,
) -> PredictionResponse:
    """Validate, preprocess, and classify 1..N extracted 4-second EEG trials using EEG Conformer."""
    arr = np.asarray(trials, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]

    bundle = model_manager.bundle
    expected_channels = bundle.n_channels if bundle else settings.expected_channels
    expected_samples = bundle.n_samples if bundle else settings.expected_samples
    target_rate = bundle.sampling_rate_hz if bundle else settings.sampling_rate_hz
    src_rate = float(source_sampling_rate or target_rate)

    processed_trials = [
        validate_and_preprocess_eeg(
            eeg_data=arr[i],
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
        for i in range(arr.shape[0])
    ]

    if bundle is None:
        raise ModelNotReadyError(model_manager.status_message)

    batch = torch.from_numpy(np.stack(processed_trials, axis=0))
    with torch.no_grad():
        logits = bundle.model(batch)
        probs_batch = torch.softmax(logits, dim=-1).cpu().numpy()

    trial_results: List[TrialPrediction] = []
    for idx in range(probs_batch.shape[0]):
        t_pred, t_conf, t_probs = _format_probs(probs_batch[idx], bundle.class_names)
        meta = trial_metadata[idx] if trial_metadata and idx < len(trial_metadata) else None
        trial_results.append(
            TrialPrediction(
                trial_index=meta.trial_index if meta else idx + 1,
                event_code=meta.event_code if meta else None,
                onset_sec=meta.onset_sec if meta else None,
                predicted_class=t_pred,
                confidence=t_conf,
                probabilities=t_probs,
            )
        )

    mean_probs = probs_batch.mean(axis=0)
    predicted_class, confidence, probabilities = _format_probs(mean_probs, bundle.class_names)

    summary: Dict[str, Any] = {
        "filename": filename,
        "trials_evaluated": int(probs_batch.shape[0]),
        "sampling_rate_hz": int(target_rate),
        "bandpass_hz": [settings.bandpass_low_hz, settings.bandpass_high_hz],
        "n_channels": int(expected_channels),
        "n_samples": int(expected_samples),
        "detected_events": detected_events or {},
        "aggregation": "mean_softmax_probability" if probs_batch.shape[0] > 1 else "single_trial",
    }

    resolved_channels = channels_aligned or list(bundle.channel_names)
    waveform_preview = _build_waveform_preview(
        raw_trial=arr[0],
        channel_names=resolved_channels,
        expected_channels=expected_channels,
        expected_samples=expected_samples,
        source_sampling_rate=src_rate,
        target_sampling_rate=float(target_rate),
        low_hz=settings.bandpass_low_hz,
        high_hz=settings.bandpass_high_hz,
        apply_bandpass=apply_bandpass,
    )

    return PredictionResponse(
        success=True,
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        model="EEG Conformer",
        status="real_prediction",
        num_trials=int(probs_batch.shape[0]),
        trial_results=trial_results,
        channels_aligned=resolved_channels,
        processing_summary=summary,
        waveform_preview=waveform_preview,
    )
