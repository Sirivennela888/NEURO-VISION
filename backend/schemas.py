"""Pydantic request and response schemas for NEURO-VISION backend API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str
    version: str
    model_loaded: bool
    model_status: str
    model_architecture: str
    model_path: str


class ExpectedInputSpec(BaseModel):
    """Expected EEG input tensor dimensions and preprocessing spec."""

    n_channels: int
    n_samples: int
    sampling_rate_hz: int
    bandpass_hz: List[float]
    tensor_shape: List[int]


class ModelStatusResponse(BaseModel):
    """Detailed availability and contract of the 7-class EEG Conformer."""

    model_available: bool
    model_loaded: bool
    model_architecture: str
    model_status: str
    num_classes: int
    supported_classes: List[str]
    expected_input: ExpectedInputSpec
    checkpoint_metadata: Dict[str, Any] = Field(default_factory=dict)
    message: str


class EEGPredictRequest(BaseModel):
    """JSON payload for raw EEG epoch prediction."""

    eeg: List[List[float]] = Field(
        ...,
        description="2D EEG array shaped (n_channels, n_samples), e.g. 22 x 512.",
    )
    sampling_rate: Optional[float] = Field(
        default=None,
        gt=0,
        description="Source sampling frequency in Hz. Defaults to backend SAMPLING_RATE_HZ.",
    )
    apply_bandpass: bool = Field(
        default=True,
        description="Whether to apply 4-40 Hz Butterworth bandpass filtering.",
    )


class WaveformPreview(BaseModel):
    """Real EEG waveform preview traces (in microvolts, 4-40 Hz) from the uploaded recording."""

    channels: List[str]
    sampling_rate_hz: int
    duration_sec: float
    unit: str = "uV"
    traces: Dict[str, List[float]]


class TrialPrediction(BaseModel):
    """Per-trial 7-class EEG Conformer prediction."""

    trial_index: int
    event_code: Optional[str] = None
    onset_sec: Optional[float] = None
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]


class PredictionResponse(BaseModel):
    """Standardized 7-class prediction response."""

    success: bool
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    model: str
    status: str
    num_trials: int = 1
    trial_results: List[TrialPrediction] = Field(default_factory=list)
    channels_aligned: Optional[List[str]] = None
    processing_summary: Optional[Dict[str, Any]] = None
    waveform_preview: Optional[WaveformPreview] = None
    history_id: Optional[int] = None
    created_at: Optional[str] = None


class HistoryEntrySummary(BaseModel):
    """Summary of a persisted real EEG prediction record."""

    id: int
    created_at: str
    filename: str
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    num_trials: int
    model: str
    status: str


class HistoryEntryDetail(HistoryEntrySummary):
    """Full persisted EEG prediction record including waveform and trial breakdown."""

    channels_aligned: List[str] = Field(default_factory=list)
    processing_summary: Dict[str, Any] = Field(default_factory=dict)
    waveform_preview: Optional[WaveformPreview] = None
    trial_results: List[TrialPrediction] = Field(default_factory=list)


class HistoryListResponse(BaseModel):
    """List of persisted EEG prediction records."""

    success: bool = True
    count: int
    items: List[HistoryEntrySummary]


class ClearHistoryResponse(BaseModel):
    """Result of clearing persisted prediction history."""

    success: bool = True
    deleted_count: int
    message: str


class UploadEEGResponse(BaseModel):
    """Validation and extraction summary for uploaded EEG files."""

    success: bool
    filename: str
    file_format: str
    file_size_bytes: int
    shape: List[int]
    sampling_rate_hz: float
    channels_detected: int
    samples_extracted: int
    trials_extracted: int = 1
    channels_aligned: Optional[List[str]] = None
    detected_events: Dict[str, int] = Field(default_factory=dict)
    preview_stats: Dict[str, float]
    message: str


class FeatureActionResponse(BaseModel):
    """Decoupled assistive/interaction outputs for a predicted motor-imagery class."""

    success: bool
    predicted_class: str
    class_index: int
    avatar: Dict[str, Any]
    visual: Dict[str, Any]
    voice: Dict[str, Any]
    wheelchair: Dict[str, Any]
    disclaimer: str


class ErrorResponse(BaseModel):
    """Consistent error payload."""

    success: bool = False
    status: str
    detail: str
