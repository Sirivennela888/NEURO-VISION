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


class PredictionResponse(BaseModel):
    """Standardized 7-class prediction response."""

    success: bool
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    model: str
    status: str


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
