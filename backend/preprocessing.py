"""Reproducible EEG validation, resampling, filtering, and scaling pipeline."""

from math import gcd
from typing import Any, Optional

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


class EEGValidationError(ValueError):
    """Raised when incoming EEG signal shape, values, or parameters are invalid."""


def validate_and_preprocess_eeg(
    eeg_data: Any,
    expected_channels: int = 22,
    expected_samples: int = 512,
    source_sampling_rate: float = 128.0,
    target_sampling_rate: float = 128.0,
    low_hz: float = 4.0,
    high_hz: float = 40.0,
    apply_bandpass: bool = True,
    scaler_mean: Optional[np.ndarray] = None,
    scaler_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Validate 2D EEG input, resample if needed, apply 4-40 Hz bandpass, and standardize."""
    try:
        arr = np.asarray(eeg_data, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EEGValidationError(f"EEG payload must be numeric 2D array: {exc}") from exc

    if arr.ndim != 2:
        raise EEGValidationError(
            f"EEG input must be a 2D array (channels, samples); received {arr.ndim}D with shape {arr.shape}."
        )

    if arr.shape[0] != expected_channels:
        raise EEGValidationError(
            f"Expected {expected_channels} EEG channels, received {arr.shape[0]}."
        )

    if arr.shape[1] == 0:
        raise EEGValidationError("EEG time-series length cannot be empty.")

    if not np.isfinite(arr).all():
        raise EEGValidationError(
            "EEG input contains NaN or infinite values and cannot be processed."
        )

    if source_sampling_rate <= 0 or target_sampling_rate <= 0:
        raise EEGValidationError("Sampling rates must be strictly positive.")

    if abs(source_sampling_rate - target_sampling_rate) > 1e-3:
        src_int = int(round(source_sampling_rate))
        dst_int = int(round(target_sampling_rate))
        divisor = gcd(src_int, dst_int)
        arr = resample_poly(
            arr, up=dst_int // divisor, down=src_int // divisor, axis=-1
        ).astype(np.float32)

    if arr.shape[1] < expected_samples:
        raise EEGValidationError(
            f"Expected at least {expected_samples} time samples at {int(target_sampling_rate)} Hz, "
            f"received {arr.shape[1]}."
        )

    if arr.shape[1] > expected_samples:
        arr = arr[:, :expected_samples]

    if apply_bandpass:
        nyquist = 0.5 * target_sampling_rate
        if not (0 < low_hz < high_hz < nyquist):
            raise EEGValidationError(
                f"Invalid bandpass range [{low_hz}, {high_hz}] Hz for {target_sampling_rate} Hz sampling rate."
            )
        sos = butter(
            4,
            [low_hz, high_hz],
            btype="bandpass",
            fs=target_sampling_rate,
            output="sos",
        )
        arr = sosfiltfilt(sos, arr, axis=-1).astype(np.float32)

    if scaler_mean is not None and scaler_scale is not None:
        if len(scaler_mean) != arr.shape[0] or len(scaler_scale) != arr.shape[0]:
            raise EEGValidationError(
                "Scaler statistics do not match expected EEG channel count."
            )
        safe_scale = np.where(np.abs(scaler_scale) < 1e-8, 1.0, scaler_scale)
        arr = ((arr.T - scaler_mean) / safe_scale).T.astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)
