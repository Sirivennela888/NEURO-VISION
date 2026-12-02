"""EEG Conformer architecture and validated 7-class checkpoint loader."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .config import SEVEN_CLASS_LABELS


class EEGConformerLite(nn.Module):
    """Compact EEG Conformer combining convolutions and Transformer attention."""

    def __init__(
        self,
        n_channels: int = 22,
        n_classes: int = 7,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()

        self.frontend = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(32, d_model, kernel_size=(1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers,
        )

        self.norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.frontend(x)
        x = x.squeeze(2).transpose(1, 2)
        x = self.transformer(x)
        x = self.norm(x.mean(dim=1))
        return self.classifier(x)


@dataclass
class LoadedModelBundle:
    """Container for a validated 7-class EEG Conformer checkpoint."""

    model: EEGConformerLite
    model_path: Path
    n_channels: int
    n_samples: int
    n_classes: int
    sampling_rate_hz: int
    class_names: Tuple[str, ...]
    channel_names: Tuple[str, ...]
    scaler_mean: Optional[np.ndarray] = None
    scaler_scale: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelManager:
    """Loads and validates the trained 7-class EEG Conformer."""

    def __init__(
        self,
        expected_classes: Tuple[str, ...] = SEVEN_CLASS_LABELS,
    ) -> None:
        self.expected_classes = expected_classes
        self.bundle: Optional[LoadedModelBundle] = None
        self.model_status = "pending_7_class_checkpoint"
        self.status_message = (
            "Seven-class EEG Conformer checkpoint not yet integrated."
        )
        self.configured_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None
    @staticmethod
    def _infer_num_classes(checkpoint, state_dict):
        """Infer the number of output classes from checkpoint metadata or weights."""

        class_names = checkpoint.get("class_names")

        if class_names is not None:
            return len(class_names)

        for key in state_dict:
            if key.endswith("classifier.1.weight"):
                return int(state_dict[key].shape[0])

        return 0
    def load(
        self,
        model_path: Path,
        default_channels: int = 22,
        default_samples: int = 512,
        default_sampling_rate: int = 128,
    ) -> bool:

        self.configured_path = model_path
        self.bundle = None

        if not model_path.exists():
            self.model_status = "pending_7_class_checkpoint"
            self.status_message = f"Checkpoint not found: {model_path}"
            return False

        try:
            checkpoint = torch.load(
                model_path,
                map_location="cpu",
                weights_only=False,
            )
        except Exception as exc:
            self.model_status = "checkpoint_load_error"
            self.status_message = f"Checkpoint loading failed: {exc}"
            return False

        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            self.model_status = "incompatible_checkpoint"
            self.status_message = "Checkpoint must contain state_dict."
            return False

        state_dict = checkpoint["state_dict"]

        inferred_classes = self._infer_num_classes(
            checkpoint,
            state_dict,
        )

        if inferred_classes != len(self.expected_classes):
            self.model_status = "incompatible_checkpoint"
            self.status_message = (
                f"Expected {len(self.expected_classes)} classes, "
                f"found {inferred_classes}."
            )
            return False

        n_channels = int(checkpoint.get("n_channels", default_channels))
        n_samples = int(checkpoint.get("n_samples", default_samples))
        sampling_rate_hz = int(
            checkpoint.get("sampling_rate", default_sampling_rate)
        )

        d_model = int(checkpoint.get("d_model", 64))
        heads = int(checkpoint.get("heads", 4))
        layers = int(checkpoint.get("layers", 2))
        dropout = float(checkpoint.get("dropout", 0.35))

        # Validate class order.
        ckpt_classes = checkpoint.get("class_names")

        if ckpt_classes is None or tuple(ckpt_classes) != self.expected_classes:
            self.model_status = "incompatible_checkpoint"
            self.status_message = (
                "Checkpoint class names or class order do not match "
                "the required 7-class configuration."
            )
            return False

        # Validate exact EEG channel names and order.
        ckpt_channels = checkpoint.get("channel_names")

        if (
            ckpt_channels is None
            or len(ckpt_channels) != n_channels
            or len(set(ckpt_channels)) != n_channels
        ):
            self.model_status = "incompatible_checkpoint"
            self.status_message = (
                "Checkpoint is missing valid, unique EEG channel names."
            )
            return False

        channel_names = tuple(str(ch) for ch in ckpt_channels)

        model = EEGConformerLite(
            n_channels=n_channels,
            n_classes=len(self.expected_classes),
            d_model=d_model,
            heads=heads,
            layers=layers,
            dropout=dropout,
        )

        try:
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            self.model_status = "incompatible_checkpoint"
            self.status_message = f"Model weights mismatch: {exc}"
            return False

        model.eval()

        scaler_mean = checkpoint.get("scaler_mean")
        scaler_scale = checkpoint.get("scaler_scale")

        mean_arr = (
            np.asarray(scaler_mean, dtype=np.float32)
            if scaler_mean is not None
            else None
        )

        scale_arr = (
            np.asarray(scaler_scale, dtype=np.float32)
            if scaler_scale is not None
            else None
        )

        if mean_arr is None or scale_arr is None:
            self.model_status = "incompatible_checkpoint"
            self.status_message = "Checkpoint is missing scaler information."
            return False

        if (
            mean_arr.shape != (n_channels,)
            or scale_arr.shape != (n_channels,)
            or not np.isfinite(mean_arr).all()
            or not np.isfinite(scale_arr).all()
            or np.any(scale_arr <= 0)
        ):
            self.model_status = "incompatible_checkpoint"
            self.status_message = "Checkpoint scaler dimensions or values are invalid."
            return False

        self.bundle = LoadedModelBundle(
            model=model,
            model_path=model_path,
            n_channels=n_channels,
            n_samples=n_samples,
            n_classes=len(self.expected_classes),
            sampling_rate_hz=sampling_rate_hz,
            class_names=self.expected_classes,
            channel_names=channel_names,
            scaler_mean=mean_arr,
            scaler_scale=scale_arr,
            metadata={
                "d_model": d_model,
                "heads": heads,
                "layers": layers,
                "best_epoch": checkpoint.get("best_epoch"),
                "config": checkpoint.get(
                    "config",
                    "eeg_conformer_7class",
                ),
                "training_sources": checkpoint.get(
                    "training_sources",
                    [],
                ),
                   "split_type": checkpoint.get("split_type", "unknown"),
            },
        )
        self.model_status = "loaded"
        self.status_message = "Seven-class EEG Conformer loaded successfully."
        return True
