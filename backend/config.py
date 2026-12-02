"""Application configuration and seven-class contract for NEURO-VISION backend."""

from pathlib import Path
from typing import Tuple

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent

SEVEN_CLASS_LABELS: Tuple[str, ...] = (
    "Left Fist",
    "Right Fist",
    "Both Fists",
    "Left Hand",
    "Right Hand",
    "Both Feet",
    "Tongue",
)

CANONICAL_CHANNELS: Tuple[str, ...] = (
    "FZ", "FC3", "FC1", "FCZ", "FC2", "FC4",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP3", "CP1", "CPZ", "CP2", "CP4",
    "P1", "PZ", "P2", "POZ",
)

TRIAL_DURATION_SEC: float = 4.0

SUPPORTED_EEG_EXTENSIONS: Tuple[str, ...] = (".edf", ".mat", ".csv", ".fif")


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "NEURO-VISION Backend API"
    app_version: str = "1.0.0"
    host: str = "127.0.0.1"
    port: int = 8000

    model_path: str = Field(default="models/eeg_conformer_7class.pt")
    history_db_path: str = Field(default="backend/data/prediction_history.db")

    expected_channels: int = 22
    expected_samples: int = 512
    sampling_rate_hz: int = 128
    bandpass_low_hz: float = 4.0
    bandpass_high_hz: float = 40.0

    max_upload_mb: int = 64
    max_mat_upload_mb: int = 64
    low_memory_mode: bool = False
    torch_num_threads: int = 1
    allowed_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    )

    def effective_upload_limit_mb(self, extension: str) -> int:
        """Return max allowed upload size in MB for a given EEG extension."""
        if extension.lower() == ".mat":
            return min(int(self.max_upload_mb), int(self.max_mat_upload_mb))
        return int(self.max_upload_mb)

    def resolved_model_path(self) -> Path:
        """Resolve MODEL_PATH relative to the repository root when not absolute."""
        candidate = Path(self.model_path)
        if candidate.is_absolute():
            return candidate
        return (REPO_ROOT / candidate).resolve()

    def resolved_history_db_path(self) -> Path:
        """Resolve HISTORY_DB_PATH relative to the repository root when not absolute."""
        candidate = Path(self.history_db_path)
        if candidate.is_absolute():
            return candidate
        return (REPO_ROOT / candidate).resolve()

    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]
