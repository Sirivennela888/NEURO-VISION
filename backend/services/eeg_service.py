"""EEG file upload validation and signal extraction service."""

import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
from fastapi import UploadFile
from scipy.io import loadmat

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_USE_USER_CONFIG", "false")
os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")

from ..config import SUPPORTED_EEG_EXTENSIONS, Settings
from ..preprocessing import EEGValidationError


class UnsupportedFileError(ValueError):
    """Raised when an uploaded file has an unsupported format or MIME type."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded file exceeds the configured size limit."""


@dataclass
class ExtractedEEG:
    """Extracted raw EEG matrix and file metadata prior to model preprocessing."""

    filename: str
    file_format: str
    file_size_bytes: int
    data: np.ndarray
    sampling_rate_hz: float
    channels_detected: int
    samples_extracted: int


async def extract_eeg_from_upload(
    upload: UploadFile, settings: Settings
) -> ExtractedEEG:
    """Validate an uploaded EEG file (.edf, .mat, .csv, .fif) and extract a 2D EEG matrix."""
    filename = Path(upload.filename or "").name
    if not filename:
        raise UnsupportedFileError("Uploaded file must include a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EEG_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported EEG file extension '{ext}'. "
            f"Supported formats: {', '.join(SUPPORTED_EEG_EXTENSIONS)}."
        )

    raw_bytes = await upload.read()
    file_size = len(raw_bytes)
    if file_size == 0:
        raise EEGValidationError(f"Uploaded file '{filename}' is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if file_size > max_bytes:
        raise FileTooLargeError(
            f"File size ({file_size} bytes) exceeds limit of {settings.max_upload_mb} MB."
        )

    if ext in (".edf", ".fif"):
        data, sfreq = _load_mne_bytes(raw_bytes, ext)
    elif ext == ".mat":
        data, sfreq = _load_mat_bytes(raw_bytes, settings.sampling_rate_hz)
    elif ext == ".csv":
        data, sfreq = _load_csv_bytes(raw_bytes, settings)
    else:
        raise UnsupportedFileError(f"Unsupported format: {ext}")

    if data.ndim != 2:
        raise EEGValidationError(
            f"Extracted EEG must be 2D (channels, samples); got shape {data.shape}."
        )

    if data.shape[0] < settings.expected_channels:
        raise EEGValidationError(
            f"File contains {data.shape[0]} channels, fewer than required {settings.expected_channels}."
        )

    if not np.isfinite(data).all():
        raise EEGValidationError("Uploaded EEG recording contains NaN or infinite values.")

    if data.shape[0] > settings.expected_channels:
        data = data[: settings.expected_channels, :]

    return ExtractedEEG(
        filename=filename,
        file_format=ext.lstrip("."),
        file_size_bytes=file_size,
        data=data.astype(np.float32),
        sampling_rate_hz=float(sfreq),
        channels_detected=int(data.shape[0]),
        samples_extracted=int(data.shape[1]),
    )


def _load_mne_bytes(raw_bytes: bytes, ext: str) -> Tuple[np.ndarray, float]:
    """Load EDF or FIF recordings cleanly via MNE using a temporary file."""
    import mne

    tmp_path = None
    try:
        file_suffix = "_raw.fif" if ext == ".fif" else ext
        with tempfile.NamedTemporaryFile(suffix=file_suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        reader = mne.io.read_raw_edf if ext == ".edf" else mne.io.read_raw_fif
        raw = reader(tmp_path, preload=True, verbose=False)
        eeg_picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
        if len(eeg_picks) > 0:
            data = raw.get_data(picks=eeg_picks)
        else:
            data = raw.get_data()
        return np.asarray(data, dtype=np.float32), float(raw.info["sfreq"])
    except EEGValidationError:
        raise
    except Exception as exc:
        raise EEGValidationError(
            f"Failed to parse {ext.upper()} EEG recording: {exc}"
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_mat_bytes(raw_bytes: bytes, default_sfreq: float) -> Tuple[np.ndarray, float]:
    """Extract a 2D EEG matrix and optional sampling rate from a MATLAB .mat file."""
    try:
        mat = loadmat(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise EEGValidationError(f"Invalid .mat EEG file: {exc}") from exc

    sfreq = float(default_sfreq)
    for rate_key in ("sfreq", "fs", "sampling_rate", "srate"):
        if rate_key in mat:
            try:
                sfreq = float(np.asarray(mat[rate_key]).squeeze())
                break
            except (TypeError, ValueError):
                pass

    preferred_keys = ("eeg", "data", "X", "signal", "signals")
    candidate = None
    for key in preferred_keys:
        if key in mat and isinstance(mat[key], np.ndarray) and mat[key].ndim >= 2:
            candidate = mat[key]
            break

    if candidate is None:
        for key, value in mat.items():
            if not key.startswith("__") and isinstance(value, np.ndarray) and value.ndim >= 2:
                candidate = value
                break

    if candidate is None:
        raise EEGValidationError(
            "No 2D/3D EEG array found inside the uploaded .mat file."
        )

    arr = np.asarray(candidate, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise EEGValidationError(
            f"Unsupported .mat EEG array dimensionality {arr.ndim}D."
        )

    return arr, sfreq


def _load_csv_bytes(raw_bytes: bytes, settings: Settings) -> Tuple[np.ndarray, float]:
    """Parse numeric CSV EEG tables shaped (channels, samples) or (samples, channels)."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EEGValidationError(f"CSV file must be UTF-8 encoded text: {exc}") from exc

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise EEGValidationError("CSV file has no data rows.")

    # Skip a single non-numeric header row if present
    first_tokens = [tok.strip() for tok in lines[0].split(",")]
    try:
        [float(tok) for tok in first_tokens]
        start_idx = 0
    except ValueError:
        start_idx = 1

    if start_idx >= len(lines):
        raise EEGValidationError("CSV file contains only a header and no EEG samples.")

    try:
        arr = np.loadtxt(lines[start_idx:], delimiter=",", dtype=np.float32)
    except Exception as exc:
        raise EEGValidationError(f"Failed to parse numeric CSV EEG data: {exc}") from exc

    if arr.ndim != 2:
        raise EEGValidationError(
            f"CSV EEG data must form a 2D table; received shape {arr.shape}."
        )

    # Support time-major CSV exports (samples x 22 channels) by transposing safely
    if (
        arr.shape[0] >= settings.expected_samples
        and arr.shape[1] == settings.expected_channels
    ):
        arr = arr.T

    return arr, float(settings.sampling_rate_hz)
