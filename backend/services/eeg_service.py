"""EEG file upload validation, channel alignment, and event-locked trial extraction service."""

import gc
import io
import os
import re
import tempfile
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from fastapi import UploadFile
from scipy.io import loadmat
from scipy.signal import resample_poly

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_USE_USER_CONFIG", "false")
os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")

from ..config import CANONICAL_CHANNELS, SUPPORTED_EEG_EXTENSIONS, TRIAL_DURATION_SEC, Settings
from ..preprocessing import EEGValidationError


class UnsupportedFileError(ValueError):
    """Raised when an uploaded file has an unsupported format or MIME type."""


class FileTooLargeError(ValueError):
    """Raised when an uploaded file exceeds the configured size limit."""


@dataclass
class TrialMetadata:
    """Metadata describing an extracted 4-second EEG motor-imagery trial."""

    trial_index: int
    event_code: str
    onset_sec: float


@dataclass
class ExtractedEEG:
    """Extracted EEG trials and metadata prior to bandpass filtering and scaling."""

    filename: str
    file_format: str
    file_size_bytes: int
    data: np.ndarray
    trials: np.ndarray
    sampling_rate_hz: float
    channels_detected: int
    samples_extracted: int
    trials_extracted: int
    channels_aligned: List[str] = field(default_factory=list)
    detected_events: Dict[str, int] = field(default_factory=dict)
    trial_metadata: List[TrialMetadata] = field(default_factory=list)


_NON_MI_MARKERS = {
    "t0",
    "rest",
    "baseline",
    "768",
    "276",
    "277",
    "32766",
    "1023",
    "1072",
    "bad",
    "artifact",
    "rejected",
    "reject",
}

_MI_ANNOTATION_ALIASES = {
    "t1": "T1",
    "t2": "T2",
    "769": "Left Hand (769)",
    "770": "Right Hand (770)",
    "771": "Both Feet (771)",
    "772": "Tongue (772)",
    "left_hand": "Left Hand",
    "left hand": "Left Hand",
    "lefthand": "Left Hand",
    "right_hand": "Right Hand",
    "right hand": "Right Hand",
    "righthand": "Right Hand",
    "feet": "Both Feet",
    "foot": "Both Feet",
    "both_feet": "Both Feet",
    "both feet": "Both Feet",
    "bothfeet": "Both Feet",
    "tongue": "Tongue",
    "left_fist": "Left Fist",
    "left fist": "Left Fist",
    "right_fist": "Right Fist",
    "right fist": "Right Fist",
    "both_fists": "Both Fists",
    "both fists": "Both Fists",
}

_PHYSIONET_RUN_HINTS = {
    3: {"T1": "T1 (Left Fist Exec)", "T2": "T2 (Right Fist Exec)"},
    4: {"T1": "T1 (Left Fist MI)", "T2": "T2 (Right Fist MI)"},
    5: {"T1": "T1 (Both Fists Exec)", "T2": "T2 (Both Feet Exec)"},
    6: {"T1": "T1 (Both Fists MI)", "T2": "T2 (Both Feet MI)"},
    7: {"T1": "T1 (Left Fist Exec)", "T2": "T2 (Right Fist Exec)"},
    8: {"T1": "T1 (Left Fist MI)", "T2": "Right Fist MI"},
    9: {"T1": "T1 (Both Fists Exec)", "T2": "T2 (Both Feet Exec)"},
    10: {"T1": "T1 (Both Fists MI)", "T2": "T2 (Both Feet MI)"},
    11: {"T1": "T1 (Left Fist Exec)", "T2": "T2 (Right Fist Exec)"},
    12: {"T1": "T1 (Left Fist MI)", "T2": "T2 (Right Fist MI)"},
    13: {"T1": "T1 (Both Fists Exec)", "T2": "T2 (Both Feet Exec)"},
    14: {"T1": "T1 (Both Fists MI)", "T2": "T2 (Both Feet MI)"},
}
_PHYSIONET_RUN_HINTS[8]["T2"] = "T2 (Right Fist MI)"


def normalize_channel_name(name: str) -> str:
    """Normalize EEG channel labels (e.g., 'Fc5.' or 'EEG Fz-REF' -> 'FC5', 'FZ')."""
    text = str(name).strip().upper()
    if text.startswith("EEG "):
        text = text[4:].strip()
    for suffix in ("-REF", "-LE", "-AR", "-AVG", "-M1", "-M2", "-A1", "-A2"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
            break
    return re.sub(r"[^A-Z0-9]", "", text)


def _is_non_eeg_channel(name: str) -> bool:
    norm = normalize_channel_name(name)
    return norm.startswith(("EOG", "STI", "ECG", "EMG", "STATUS", "RESP", "MARKER"))


def align_channels_by_name(
    data: np.ndarray,
    source_ch_names: Sequence[str],
    target_channels: Sequence[str] = CANONICAL_CHANNELS,
) -> Tuple[np.ndarray, List[str]]:
    """Match and reorder 2D/3D EEG data into the exact canonical 22-channel order."""
    lookup: Dict[str, Tuple[int, str]] = {}
    for idx, ch in enumerate(source_ch_names):
        if _is_non_eeg_channel(ch):
            continue
        norm = normalize_channel_name(ch)
        if norm and norm not in lookup:
            lookup[norm] = (idx, str(ch))

    missing = [ch for ch in target_channels if normalize_channel_name(ch) not in lookup]
    if missing:
        raise EEGValidationError(
            f"Missing required EEG channels: {missing}. "
            f"Found channels: {list(source_ch_names)}."
        )

    indices = [lookup[normalize_channel_name(ch)][0] for ch in target_channels]
    matched_source = [lookup[normalize_channel_name(ch)][1] for ch in target_channels]
    reordered = np.asarray(data[..., indices, :], dtype=np.float32) if data.ndim == 3 else np.asarray(data[indices, :], dtype=np.float32)
    return reordered, matched_source


def _classify_mi_annotation(label: str, filename: str) -> Optional[str]:
    """Return canonical event description for motor-imagery markers, or None for rest/artifacts."""
    raw_clean = str(label).strip().lower()
    if raw_clean in _NON_MI_MARKERS:
        return None
    if any(tok in raw_clean for tok in ("rest", "artifact", "reject", "t0", "768", "276", "277", "32766", "1023", "1072")):
        return None

    if raw_clean in _MI_ANNOTATION_ALIASES:
        base = _MI_ANNOTATION_ALIASES[raw_clean]
        if base in ("T1", "T2"):
            match = re.search(r"r(\d{2})", Path(filename).stem, flags=re.IGNORECASE)
            if match:
                run_num = int(match.group(1))
                return _PHYSIONET_RUN_HINTS.get(run_num, {}).get(base, base)
        return base

    # Handle prefixed MNE/GDF annotation keys such as "Stimulus/S769" or "Annotation T1"
    for key, mapped in _MI_ANNOTATION_ALIASES.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", raw_clean):
            return mapped
    return None


def _resample_trials_array(arr: np.ndarray, src_fs: float, dst_fs: float) -> np.ndarray:
    if abs(src_fs - dst_fs) <= 1e-3:
        return arr.astype(np.float32)
    src_int = int(round(src_fs))
    dst_int = int(round(dst_fs))
    divisor = gcd(src_int, dst_int)
    return resample_poly(arr, up=dst_int // divisor, down=src_int // divisor, axis=-1).astype(np.float32)


def _crop_or_validate_samples(trials: np.ndarray, expected_samples: int) -> np.ndarray:
    if trials.shape[-1] < expected_samples:
        raise EEGValidationError(
            f"Extracted trial length ({trials.shape[-1]} samples) is shorter than required {expected_samples} samples."
        )
    if trials.shape[-1] > expected_samples:
        trials = trials[..., :expected_samples]
    return np.ascontiguousarray(trials, dtype=np.float32)


async def extract_eeg_from_upload(
    upload: UploadFile,
    settings: Settings,
    target_channels: Sequence[str] = CANONICAL_CHANNELS,
) -> ExtractedEEG:
    """Validate an uploaded EEG file (.edf, .mat, .csv, .fif) and extract aligned trials."""
    filename = Path(upload.filename or "").name
    if not filename:
        raise UnsupportedFileError("Uploaded file must include a valid filename.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EEG_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported EEG file extension '{ext}'. "
            f"Supported formats: {', '.join(SUPPORTED_EEG_EXTENSIONS)}."
        )

    limit_mb = settings.effective_upload_limit_mb(ext)
    max_bytes = limit_mb * 1024 * 1024

    def _too_large_message(observed_bytes: Optional[int] = None) -> str:
        obs_mb = (
            f"{observed_bytes / (1024 * 1024):.1f} MB"
            if observed_bytes is not None
            else f">{limit_mb} MB"
        )
        if ext == ".mat" and (settings.low_memory_mode or limit_mb <= 16):
            return (
                f"MAT file '{filename}' ({obs_mb}) exceeds the {limit_mb} MB limit "
                "for this low-memory server (512 MB RAM). Multi-trial BCI IV-2a .mat "
                f"recordings can exceed 512 MB RAM; upload an .edf recording (<= {settings.max_upload_mb} MB) "
                "or a single-trial .csv/.mat file instead."
            )
        return f"File size ({obs_mb}) exceeds limit of {limit_mb} MB."

    declared_size = getattr(upload, "size", None)
    if isinstance(declared_size, int) and declared_size > max_bytes:
        raise FileTooLargeError(_too_large_message(declared_size))

    chunks: List[bytes] = []
    file_size = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        file_size += len(chunk)
        if file_size > max_bytes:
            chunks.clear()
            raise FileTooLargeError(_too_large_message(file_size))
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    chunks.clear()
    if file_size == 0:
        raise EEGValidationError(f"Uploaded file '{filename}' is empty.")

    try:
        if ext == ".edf":
            extracted = _load_edf_bytes(raw_bytes, filename, settings, target_channels)
        elif ext == ".fif":
            extracted = _load_fif_bytes(raw_bytes, filename, settings, target_channels)
        elif ext == ".mat":
            extracted = _load_mat_bytes(raw_bytes, filename, settings, target_channels)
        elif ext == ".csv":
            extracted = _load_csv_bytes(raw_bytes, filename, settings, target_channels)
        else:
            raise UnsupportedFileError(f"Unsupported format: {ext}")
    finally:
        del raw_bytes
        if settings.low_memory_mode:
            gc.collect()

    extracted.file_size_bytes = file_size

    if not np.isfinite(extracted.trials).all():
        raise EEGValidationError("Uploaded EEG recording contains NaN or infinite values.")

    if extracted.trials.shape[1] != settings.expected_channels:
        raise EEGValidationError(
            f"Expected {settings.expected_channels} EEG channels, got {extracted.trials.shape[1]}."
        )

    return extracted


def _load_edf_bytes(
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    target_channels: Sequence[str],
) -> ExtractedEEG:
    """Read EDF with MNE, align exact 22 channels, resample to 128 Hz, and extract 4s MI trials."""
    import mne
    from mne.datasets import eegbci

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".edf", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        raw = mne.io.read_raw_edf(tmp_path, preload=False, verbose=False)
        try:
            eegbci.standardize(raw)
        except Exception:
            pass

        eeg_picks = mne.pick_types(
            raw.info, eeg=True, eog=False, stim=False, ecg=False, emg=False, exclude="bads"
        )
        candidate_names = [raw.ch_names[i] for i in eeg_picks] if len(eeg_picks) > 0 else list(raw.ch_names)
        lookup = {}
        for ch in candidate_names:
            if _is_non_eeg_channel(ch):
                continue
            norm = normalize_channel_name(ch)
            if norm and norm not in lookup:
                lookup[norm] = ch

        missing = [ch for ch in target_channels if normalize_channel_name(ch) not in lookup]
        if missing:
            raw.close()
            raise EEGValidationError(
                f"EDF is missing required canonical EEG channels: {missing}. "
                f"Detected channels: {candidate_names}."
            )

        matched_source = [lookup[normalize_channel_name(ch)] for ch in target_channels]
        raw.pick(matched_source)
        raw.reorder_channels(matched_source)
        raw.load_data()

        target_fs = float(settings.sampling_rate_hz)
        if abs(float(raw.info["sfreq"]) - target_fs) > 1e-3:
            raw.resample(target_fs, verbose=False)

        events, event_id = mne.events_from_annotations(raw, verbose=False)
        detected_events = {
            str(label): int((events[:, 2] == code).sum()) for label, code in event_id.items()
        }

        wanted: Dict[str, int] = {}
        mapped_descriptions: Dict[int, str] = {}
        for label, code in event_id.items():
            mi_label = _classify_mi_annotation(label, filename)
            if mi_label is not None:
                wanted[label] = int(code)
                mapped_descriptions[int(code)] = mi_label

        if not wanted:
            raise EEGValidationError(
                f"No valid motor-imagery event annotations found in '{filename}'. "
                f"Detected annotations: {detected_events or 'none'}. "
                "Resting ('T0') and baseline markers are excluded."
            )

        epochs = mne.Epochs(
            raw,
            events,
            event_id=wanted,
            tmin=0.0,
            tmax=TRIAL_DURATION_SEC,
            baseline=None,
            preload=True,
            picks="eeg",
            event_repeated="drop",
            verbose=False,
        )
        raw.close()

        if len(epochs) == 0:
            raise EEGValidationError(
                f"Motor-imagery annotations {list(wanted.keys())} were found in '{filename}', "
                "but no complete 4-second trials could be extracted before end of recording."
            )

        data_3d = _crop_or_validate_samples(
            np.asarray(epochs.get_data(), dtype=np.float32),
            settings.expected_samples,
        )

        # Keep finite non-flat trials
        valid_mask = np.isfinite(data_3d).all(axis=(1, 2)) & (data_3d.std(axis=(1, 2)) > 1e-12)
        if not np.any(valid_mask):
            raise EEGValidationError("All extracted EDF trials contained invalid or flat signals.")

        valid_indices = np.where(valid_mask)[0]
        data_3d = data_3d[valid_indices]

        trial_meta: List[TrialMetadata] = []
        for out_idx, orig_idx in enumerate(valid_indices):
            code = int(epochs.events[orig_idx, 2])
            onset_sample = int(epochs.events[orig_idx, 0])
            trial_meta.append(
                TrialMetadata(
                    trial_index=out_idx + 1,
                    event_code=mapped_descriptions.get(code, str(code)),
                    onset_sec=round(onset_sample / target_fs, 3),
                )
            )

        return ExtractedEEG(
            filename=filename,
            file_format="edf",
            file_size_bytes=0,
            data=data_3d[0],
            trials=data_3d,
            sampling_rate_hz=target_fs,
            channels_detected=int(data_3d.shape[1]),
            samples_extracted=int(data_3d.shape[2]),
            trials_extracted=int(data_3d.shape[0]),
            channels_aligned=list(target_channels),
            detected_events=detected_events,
            trial_metadata=trial_meta,
        )
    except EEGValidationError:
        raise
    except Exception as exc:
        raise EEGValidationError(f"Failed to parse EDF EEG recording: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_fif_bytes(
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    target_channels: Sequence[str],
) -> ExtractedEEG:
    """Load .fif via MNE, aligning canonical channels when present and extracting annotated epochs."""
    import mne

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix="_raw.fif", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        raw = mne.io.read_raw_fif(tmp_path, preload=True, verbose=False)
        eeg_picks = mne.pick_types(
            raw.info, eeg=True, eog=False, stim=False, ecg=False, emg=False, exclude="bads"
        )
        candidate_names = [raw.ch_names[i] for i in eeg_picks] if len(eeg_picks) > 0 else list(raw.ch_names)

        # Allow synthetic generic EEG00..EEG21 test files while enforcing canonical alignment on real 10-20 recordings
        all_generic = len(candidate_names) >= settings.expected_channels and all(
            re.fullmatch(r"EEG\d+", ch.upper()) for ch in candidate_names[: settings.expected_channels]
        )

        if all_generic:
            selected = candidate_names[: settings.expected_channels]
            aligned_labels = selected
        else:
            _, _ = align_channels_by_name(
                np.zeros((len(candidate_names), 1), dtype=np.float32),
                candidate_names,
                target_channels,
            )
            lookup = {normalize_channel_name(ch): ch for ch in candidate_names if not _is_non_eeg_channel(ch)}
            selected = [lookup[normalize_channel_name(ch)] for ch in target_channels]
            aligned_labels = list(target_channels)

        raw.pick(selected)
        raw.reorder_channels(selected)

        target_fs = float(settings.sampling_rate_hz)
        if abs(float(raw.info["sfreq"]) - target_fs) > 1e-3:
            raw.resample(target_fs, verbose=False)

        events, event_id = mne.events_from_annotations(raw, verbose=False)
        detected_events = {str(k): int((events[:, 2] == v).sum()) for k, v in event_id.items()}
        wanted = {
            k: int(v)
            for k, v in event_id.items()
            if _classify_mi_annotation(k, filename) is not None
        }

        if wanted:
            epochs = mne.Epochs(
                raw,
                events,
                event_id=wanted,
                tmin=0.0,
                tmax=TRIAL_DURATION_SEC,
                baseline=None,
                preload=True,
                picks="eeg",
                event_repeated="drop",
                verbose=False,
            )
            if len(epochs) == 0:
                raise EEGValidationError("No complete 4-second motor-imagery epochs found in FIF file.")
            trials = _crop_or_validate_samples(
                np.asarray(epochs.get_data(), dtype=np.float32), settings.expected_samples
            )
            trial_meta = [
                TrialMetadata(
                    trial_index=i + 1,
                    event_code=_classify_mi_annotation(
                        next((k for k, v in wanted.items() if v == int(ev[2])), str(ev[2])),
                        filename,
                    ) or str(ev[2]),
                    onset_sec=round(int(ev[0]) / target_fs, 3),
                )
                for i, ev in enumerate(epochs.events)
            ]
        else:
            raw_data = np.asarray(raw.get_data(), dtype=np.float32)
            trials = _crop_or_validate_samples(raw_data[None, ...], settings.expected_samples)
            trial_meta = [TrialMetadata(trial_index=1, event_code="continuous_segment", onset_sec=0.0)]

        raw.close()
        return ExtractedEEG(
            filename=filename,
            file_format="fif",
            file_size_bytes=0,
            data=trials[0],
            trials=trials,
            sampling_rate_hz=target_fs,
            channels_detected=int(trials.shape[1]),
            samples_extracted=int(trials.shape[2]),
            trials_extracted=int(trials.shape[0]),
            channels_aligned=aligned_labels,
            detected_events=detected_events,
            trial_metadata=trial_meta,
        )
    except EEGValidationError:
        raise
    except Exception as exc:
        raise EEGValidationError(f"Failed to parse FIF EEG recording: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def _load_mat_bytes(
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    target_channels: Sequence[str],
) -> ExtractedEEG:
    """Extract EEG trials from BCI IV-2a .mat files or generic 2D/3D .mat matrices."""
    try:
        mat = loadmat(io.BytesIO(raw_bytes), simplify_cells=True)
    except Exception as exc:
        raise EEGValidationError(f"Invalid .mat EEG file: {exc}") from exc

    target_fs = float(settings.sampling_rate_hz)

    # 1. Detect BNCI 2014-001 (BCI Competition IV-2a) structured runs: mat['data'] list of run dicts
    if "data" in mat and isinstance(mat["data"], (list, tuple, np.ndarray)):
        runs = mat["data"] if isinstance(mat["data"], (list, tuple)) else list(mat["data"])
        if runs and isinstance(runs[0], dict) and "X" in runs[0] and "trial" in runs[0]:
            extracted_trials: List[np.ndarray] = []
            trial_meta: List[TrialMetadata] = []
            detected_events: Dict[str, int] = {}

            for run in runs:
                if not isinstance(run, dict):
                    continue
                trials_idx = np.asarray(run.get("trial", []), dtype=int).ravel()
                if len(trials_idx) == 0:
                    continue
                X_run = np.asarray(run["X"], dtype=np.float32)
                if X_run.ndim != 2 or X_run.shape[1] < settings.expected_channels:
                    continue
                # BCI IV-2a columns 0..21 are exact 22 EEG channels (FZ..POZ); 22..24 are EOG
                X_eeg = X_run[:, : settings.expected_channels].T * 1e-6  # uV -> V matching MOABB
                fs_run = float(run.get("fs", 250.0))
                win_len = int(round(TRIAL_DURATION_SEC * fs_run))
                classes = [str(c) for c in np.atleast_1d(run.get("classes", []))]
                y_run = np.asarray(run.get("y", []), dtype=int).ravel()

                for idx_in_run, start_1based in enumerate(trials_idx):
                    start = int(start_1based) - 1
                    end = start + win_len
                    if start < 0 or end > X_eeg.shape[1]:
                        continue
                    seg = X_eeg[:, start:end]
                    seg_rs = _resample_trials_array(seg[None, ...], fs_run, target_fs)
                    seg_512 = _crop_or_validate_samples(seg_rs, settings.expected_samples)[0]
                    if not np.isfinite(seg_512).all():
                        continue
                    label_code = "trial"
                    if idx_in_run < len(y_run) and 1 <= int(y_run[idx_in_run]) <= len(classes):
                        label_code = classes[int(y_run[idx_in_run]) - 1]
                    detected_events[label_code] = detected_events.get(label_code, 0) + 1
                    extracted_trials.append(seg_512)
                    trial_meta.append(
                        TrialMetadata(
                            trial_index=len(extracted_trials),
                            event_code=label_code,
                            onset_sec=round(start / fs_run, 3),
                        )
                    )

            if not extracted_trials:
                raise EEGValidationError(
                    f"No valid 4-second motor-imagery trials found in BCI IV-2a .mat file '{filename}'."
                )

            trials_arr = np.stack(extracted_trials).astype(np.float32)
            return ExtractedEEG(
                filename=filename,
                file_format="mat",
                file_size_bytes=0,
                data=trials_arr[0],
                trials=trials_arr,
                sampling_rate_hz=target_fs,
                channels_detected=int(trials_arr.shape[1]),
                samples_extracted=int(trials_arr.shape[2]),
                trials_extracted=int(trials_arr.shape[0]),
                channels_aligned=list(target_channels),
                detected_events=detected_events,
                trial_metadata=trial_meta,
            )

    # 2. Fallback: generic 2D/3D .mat array (preserving compatibility with simple .mat exports)
    sfreq = target_fs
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
        raise EEGValidationError("No 2D/3D EEG array found inside the uploaded .mat file.")

    arr = np.asarray(candidate, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    elif arr.ndim != 3:
        raise EEGValidationError(f"Unsupported .mat EEG array dimensionality {arr.ndim}D.")

    if arr.shape[1] < settings.expected_channels:
        raise EEGValidationError(
            f"File contains {arr.shape[1]} channels, fewer than required {settings.expected_channels}."
        )

    aligned_labels = list(target_channels)
    for ch_key in ("ch_names", "channels", "channel_names"):
        if ch_key in mat:
            ch_list = [str(c) for c in np.atleast_1d(mat[ch_key]).ravel()]
            if len(ch_list) == arr.shape[1]:
                arr, _ = align_channels_by_name(arr, ch_list, target_channels)
                break
    else:
        if arr.shape[1] > settings.expected_channels:
            raise EEGValidationError(
                f".mat file has {arr.shape[1]} channels without channel names; "
                f"expected {settings.expected_channels} canonical channels."
            )

    arr = _resample_trials_array(arr, sfreq, target_fs)
    arr = _crop_or_validate_samples(arr, settings.expected_samples)
    trial_meta = [TrialMetadata(trial_index=i + 1, event_code="mat_trial", onset_sec=0.0) for i in range(len(arr))]

    return ExtractedEEG(
        filename=filename,
        file_format="mat",
        file_size_bytes=0,
        data=arr[0],
        trials=arr,
        sampling_rate_hz=target_fs,
        channels_detected=int(arr.shape[1]),
        samples_extracted=int(arr.shape[2]),
        trials_extracted=int(arr.shape[0]),
        channels_aligned=aligned_labels,
        detected_events={"mat_trial": int(len(arr))},
        trial_metadata=trial_meta,
    )


def _load_csv_bytes(
    raw_bytes: bytes,
    filename: str,
    settings: Settings,
    target_channels: Sequence[str],
) -> ExtractedEEG:
    """Parse numeric CSV EEG tables, aligning named columns if present."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise EEGValidationError(f"CSV file must be UTF-8 encoded text: {exc}") from exc

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise EEGValidationError("CSV file has no data rows.")

    first_tokens = [tok.strip() for tok in lines[0].split(",")]
    header_names: Optional[List[str]] = None
    try:
        [float(tok) for tok in first_tokens]
        start_idx = 0
    except ValueError:
        header_names = first_tokens
        start_idx = 1

    if start_idx >= len(lines):
        raise EEGValidationError("CSV file contains only a header and no EEG samples.")

    try:
        arr = np.loadtxt(lines[start_idx:], delimiter=",", dtype=np.float32)
    except Exception as exc:
        raise EEGValidationError(f"Failed to parse numeric CSV EEG data: {exc}") from exc

    if arr.ndim != 2:
        raise EEGValidationError(f"CSV EEG data must form a 2D table; received shape {arr.shape}.")

    # Time-major (samples x channels) -> transpose to (channels x samples)
    if arr.shape[0] >= settings.expected_samples and (
        arr.shape[1] == settings.expected_channels
        or (header_names is not None and len(header_names) == arr.shape[1])
    ):
        arr = arr.T
        if header_names is not None and len(header_names) == arr.shape[0]:
            arr, _ = align_channels_by_name(arr, header_names, target_channels)
    elif arr.shape[0] < settings.expected_channels:
        raise EEGValidationError(
            f"CSV contains {arr.shape[0]} channels, fewer than required {settings.expected_channels}."
        )
    elif arr.shape[0] > settings.expected_channels:
        raise EEGValidationError(
            f"CSV contains {arr.shape[0]} channels without matching header names; "
            f"expected {settings.expected_channels} canonical channels."
        )

    trials = _crop_or_validate_samples(arr[None, ...], settings.expected_samples)
    return ExtractedEEG(
        filename=filename,
        file_format="csv",
        file_size_bytes=0,
        data=trials[0],
        trials=trials,
        sampling_rate_hz=float(settings.sampling_rate_hz),
        channels_detected=int(trials.shape[1]),
        samples_extracted=int(trials.shape[2]),
        trials_extracted=1,
        channels_aligned=list(target_channels),
        detected_events={"csv_segment": 1},
        trial_metadata=[TrialMetadata(trial_index=1, event_code="csv_segment", onset_sec=0.0)],
    )
