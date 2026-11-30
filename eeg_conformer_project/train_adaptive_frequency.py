import os
import json
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

CLASS_NAMES = [
    "Left hand",
    "Right hand",
    "Feet",
    "Tongue"
]

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET
# ============================================================

def get_dataset(subjects):

    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    dataset = BNCI2014_001()

    paradigm = MotorImagery(
        n_classes=4,
        events=[
            "left_hand",
            "right_hand",
            "feet",
            "tongue"
        ],
        fmin=4,
        fmax=40,
        tmin=0.0,
        tmax=4.0,
        resample=128
    )

    print(
        "Downloading/loading BCI Competition IV-2a "
        "through MOABB..."
    )

    X, y, metadata = paradigm.get_data(
        dataset=dataset,
        subjects=subjects,
        return_epochs=False
    )

    label_map = {
        "left_hand": 0,
        "right_hand": 1,
        "feet": 2,
        "tongue": 3
    }

    if y.dtype.kind in "OUS":
        y = np.array(
            [label_map[str(v).lower()] for v in y],
            dtype=np.int64
        )
    else:
        vals = sorted(np.unique(y).tolist())
        y = np.array(
            [vals.index(v) for v in y],
            dtype=np.int64
        )

    groups = (
        metadata["subject"].to_numpy()
        if "subject" in metadata.columns
        else np.zeros(len(y))
    )

    return (
        np.asarray(X, dtype=np.float32),
        y,
        groups,
        metadata
    )


# ============================================================
# FILTERING
# ============================================================

def filter_band(X, low, high, fs=128.0):

    sos = butter(
        4,
        [low, high],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(
        sos,
        X,
        axis=-1
    ).astype(np.float32)


# ============================================================
# FREQUENCY VIEWS
# ============================================================

def make_frequency_views(X):

    full = X

    mu = filter_band(
        X,
        8,
        14
    )

    beta = filter_band(
        X,
        14,
        30
    )

    return full, mu, beta


# ============================================================
# DATASET
# ============================================================

class MultiFrequencyEEGDataset(Dataset):

    def __init__(
        self,
        full,
        mu,
        beta,
        y
    ):

        self.full = torch.tensor(
            full,
            dtype=torch.float32
        )

        self.mu = torch.tensor(
            mu,
            dtype=torch.float32
        )

        self.beta = torch.tensor(
            beta,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):

        return (
            self.full[i],
            self.mu[i],
            self.beta[i],
            self.y[i]
        )


# ============================================================
# SINGLE-FREQUENCY FEATURE EXTRACTOR
# ============================================================

class EEGFeatureExtractor(nn.Module):

    def __init__(
        self,
        n_channels,
        d_model=64,
        dropout=0.35
    ):

        super().__init__()

        self.frontend = nn.Sequential(

            nn.Conv2d(
                1,
                16,
                kernel_size=(1, 25),
                padding=(0, 12),
                bias=False
            ),

            nn.BatchNorm2d(16),

            nn.ELU(),

            nn.Conv2d(
                16,
                32,
                kernel_size=(n_channels, 1),
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 4)
            ),

            nn.Dropout(dropout),

            nn.Conv2d(
                32,
                d_model,
                kernel_size=(1, 15),
                padding=(0, 7),
                bias=False
            ),

            nn.BatchNorm2d(d_model),

            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 4)
            )
        )

    def forward(self, x):

        # B,C,T
        x = x.unsqueeze(1)

        # B,1,C,T
        x = self.frontend(x)

        # B,D,1,T
        x = x.squeeze(2)

        # B,T,D
        x = x.transpose(1, 2)

        return x


# ============================================================
# ADAPTIVE FREQUENCY EEG CONFORMER
# ============================================================

class AdaptiveFrequencyEEGConformer(nn.Module):

    def __init__(
        self,
        n_channels,
        n_classes=4,
        d_model=64,
        heads=4,
        layers=2,
        dropout=0.35
    ):

        super().__init__()

        # Three independent frequency feature extractors
        self.full_extractor = EEGFeatureExtractor(
            n_channels,
            d_model,
            dropout
        )

        self.mu_extractor = EEGFeatureExtractor(
            n_channels,
            d_model,
            dropout
        )

        self.beta_extractor = EEGFeatureExtractor(
            n_channels,
            d_model,
            dropout
        )

        # ----------------------------------------------------
        # LEARNABLE FREQUENCY WEIGHTS
        # ----------------------------------------------------

        self.frequency_weights = nn.Parameter(
            torch.ones(3)
        )

        # ----------------------------------------------------
        # TRANSFORMER
        # ----------------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.norm = nn.LayerNorm(d_model)

        # ----------------------------------------------------
        # CLASSIFIER
        # ----------------------------------------------------

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(
                d_model,
                n_classes
            )
        )

    def forward(
        self,
        full,
        mu,
        beta
    ):

        # Extract features
        full_features = self.full_extractor(full)

        mu_features = self.mu_extractor(mu)

        beta_features = self.beta_extractor(beta)

        # ----------------------------------------------------
        # ADAPTIVE FREQUENCY FUSION
        # ----------------------------------------------------

        weights = torch.softmax(
            self.frequency_weights,
            dim=0
        )

        fused = (
            weights[0] * full_features
            + weights[1] * mu_features
            + weights[2] * beta_features
        )

        # ----------------------------------------------------
        # TRANSFORMER
        # ----------------------------------------------------

        fused = self.transformer(fused)

        # Global temporal pooling
        fused = fused.mean(dim=1)

        fused = self.norm(fused)

        logits = self.classifier(fused)

        return logits, weights


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_split(
    X_train,
    X_val,
    X_test
):

    ntr, nc, nt = X_train.shape

    scaler = StandardScaler()

    scaler.fit(
        X_train.transpose(
            0, 2, 1
        ).reshape(
            -1,
            nc
        )
    )

    def transform(X):

        return scaler.transform(
            X.transpose(
                0, 2, 1
            ).reshape(
                -1,
                nc
            )
        ).reshape(
            len(X),
            nt,
            nc
        ).transpose(
            0,
            2,
            1
        ).astype(
            np.float32
        )

    return (
        transform(X_train),
        transform(X_val),
        transform(X_test)
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model,
    loader,
    device
):

    model.eval()

    predictions = []
    true_labels = []

    with torch.no_grad():

        for full, mu, beta, y in loader:

            full = full.to(device)
            mu = mu.to(device)
            beta = beta.to(device)

            logits, _ = model(
                full,
                mu,
                beta
            )

            pred = logits.argmax(
                dim=1
            )

            predictions.extend(
                pred.cpu().numpy()
            )

            true_labels.extend(
                y.numpy()
            )

    acc = accuracy_score(
        true_labels,
        predictions
    )

    macro_f1 = f1_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    return (
        acc,
        macro_f1,
        np.array(true_labels),
        np.array(predictions)
    )


# ============================================================
# TRAINING
# ============================================================

def train_model(
    full,
    mu,
    beta,
    y,
    epochs=30,
    batch_size=32,
    lr=3e-4
):

    set_seed(SEED)

    # --------------------------------------------------------
    # SAME SPLIT AS BASELINE
    # --------------------------------------------------------

    idx = np.arange(
        len(y)
    )

    train_idx, temp_idx = train_test_split(
        idx,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=SEED,
        stratify=y[temp_idx]
    )

    # --------------------------------------------------------
    # NORMALIZE EACH FREQUENCY VIEW
    # USING TRAINING DATA ONLY
    # --------------------------------------------------------

    full_train, full_val, full_test = normalize_split(
        full[train_idx],
        full[val_idx],
        full[test_idx]
    )

    mu_train, mu_val, mu_test = normalize_split(
        mu[train_idx],
        mu[val_idx],
        mu[test_idx]
    )

    beta_train, beta_val, beta_test = normalize_split(
        beta[train_idx],
        beta[val_idx],
        beta[test_idx]
    )

    # --------------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------------

    train_dataset = MultiFrequencyEEGDataset(
        full_train,
        mu_train,
        beta_train,
        y[train_idx]
    )

    val_dataset = MultiFrequencyEEGDataset(
        full_val,
        mu_val,
        beta_val,
        y[val_idx]
    )

    test_dataset = MultiFrequencyEEGDataset(
        full_test,
        mu_test,
        beta_test,
        y[test_idx]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "\nDevice:",
        device
    )

    model = AdaptiveFrequencyEEGConformer(
        n_channels=full.shape[1]
    ).to(device)

    print(
        "\nAdaptive Frequency EEG Conformer"
    )

    print(
        "Parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=1e-3
    )

    loss_fn = nn.CrossEntropyLoss()

    best_val = -1
    best_epoch = 0
    best_state = None

    patience = 7
    wait = 0

    history = []

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    for epoch in range(
        1,
        epochs + 1
    ):

        model.train()

        total_loss = 0

        train_predictions = []
        train_true = []

        for (
            full_x,
            mu_x,
            beta_x,
            yb
        ) in train_loader:

            full_x = full_x.to(device)
            mu_x = mu_x.to(device)
            beta_x = beta_x.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits, weights = model(
                full_x,
                mu_x,
                beta_x
            )

            loss = loss_fn(
                logits,
                yb
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += (
                loss.item()
                * len(yb)
            )

            train_predictions.extend(
                logits.argmax(1)
                .detach()
                .cpu()
                .numpy()
            )

            train_true.extend(
                yb.cpu().numpy()
            )

        train_accuracy = accuracy_score(
            train_true,
            train_predictions
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        val_accuracy, val_f1, _, _ = evaluate(
            model,
            val_loader,
            device
        )

        weights_np = (
            torch.softmax(
                model.frequency_weights,
                dim=0
            )
            .detach()
            .cpu()
            .numpy()
        )

        history.append({

            "epoch": epoch,

            "train_loss":
                total_loss / len(train_idx),

            "train_accuracy":
                train_accuracy,

            "val_accuracy":
                val_accuracy,

            "val_macro_f1":
                val_f1,

            "full_weight":
                weights_np[0],

            "mu_weight":
                weights_np[1],

            "beta_weight":
                weights_np[2]
        })

        print(
            f"Epoch {epoch:02d}/{epochs} "
            f"loss={total_loss / len(train_idx):.4f} "
            f"train={train_accuracy:.4f} "
            f"val={val_accuracy:.4f} "
            f"weights="
            f"[{weights_np[0]:.3f}, "
            f"{weights_np[1]:.3f}, "
            f"{weights_np[2]:.3f}]"
        )

        # ----------------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------------

        if val_accuracy > best_val:

            best_val = val_accuracy

            best_epoch = epoch

            best_state = {
                k: v.detach()
                .cpu()
                .clone()

                for k, v
                in model.state_dict().items()
            }

            wait = 0

        else:

            wait += 1

            if wait >= patience:

                print(
                    "Early stopping."
                )

                break

    # --------------------------------------------------------
    # LOAD BEST MODEL
    # --------------------------------------------------------

    model.load_state_dict(
        best_state
    )

    model.to(device)

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    test_accuracy, test_f1, yt, yp = evaluate(
        model,
        test_loader,
        device
    )

    final_weights = (
        torch.softmax(
            model.frequency_weights,
            dim=0
        )
        .detach()
        .cpu()
        .numpy()
    )

    print(
        "\n========================================"
    )

    print(
        "ADAPTIVE FREQUENCY FUSION RESULTS"
    )

    print(
        "========================================"
    )

    print(
        f"Best validation accuracy : "
        f"{best_val:.4f}"
    )

    print(
        f"Best epoch               : "
        f"{best_epoch}"
    )

    print(
        f"Test accuracy            : "
        f"{test_accuracy:.4f}"
    )

    print(
        f"Test macro-F1            : "
        f"{test_f1:.4f}"
    )

    print(
        "\nLearned frequency weights:"
    )

    print(
        f"4-40 Hz : {final_weights[0]:.4f}"
    )

    print(
        f"Mu 8-14 : {final_weights[1]:.4f}"
    )

    print(
        f"Beta 14-30 : {final_weights[2]:.4f}"
    )

    print(
        "\nClassification Report:"
    )

    print(
        classification_report(
            yt,
            yp,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        yt,
        yp,
        labels=[0, 1, 2, 3]
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        OUT /
        "adaptive_frequency_fusion.pt"
    )

    torch.save(
        {
            "state_dict":
                model.state_dict(),

            "n_channels":
                full.shape[1],

            "class_names":
                CLASS_NAMES,

            "best_epoch":
                best_epoch,

            "frequency_weights":
                final_weights.tolist()
        },
        model_path
    )

    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    history_path = (
        OUT /
        "adaptive_frequency_fusion_history.csv"
    )

    pd.DataFrame(
        history
    ).to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    result = {

        "configuration":
            "adaptive_frequency_fusion",

        "n_trials":
            len(y),

        "channels":
            full.shape[1],

        "train_accuracy_at_last_epoch":
            history[-1]["train_accuracy"],

        "best_validation_accuracy":
            float(best_val),

        "best_epoch":
            int(best_epoch),

        "test_accuracy":
            float(test_accuracy),

        "test_macro_f1":
            float(test_f1),

        "learned_frequency_weights": {

            "full_4_40Hz":
                float(final_weights[0]),

            "mu_8_14Hz":
                float(final_weights[1]),

            "beta_14_30Hz":
                float(final_weights[2])
        },

        "confusion_matrix":
            cm.tolist()
    }

    result_path = (
        OUT /
        "adaptive_frequency_fusion_results.json"
    )

    with open(
        result_path,
        "w"
    ) as f:

        json.dump(
            result,
            f,
            indent=2
        )

    print(
        "\nSaved:"
    )

    print(
        model_path
    )

    print(
        history_path
    )

    print(
        result_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(range(1, 10))
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--max-trials",
        type=int,
        default=0
    )

    args = parser.parse_args()

    print(
        "========================================"
    )

    print(
        "ADAPTIVE FREQUENCY EEG CONFORMER"
    )

    print(
        "========================================"
    )

    print(
        "Subjects:",
        args.subjects
    )

    X, y, groups, metadata = get_dataset(
        args.subjects
    )

    print(
        "\nLoaded X:",
        X.shape
    )

    print(
        "Labels:",
        dict(
            zip(
                *np.unique(
                    y,
                    return_counts=True
                )
            )
        )
    )

    # --------------------------------------------------------
    # OPTIONAL QUICK TEST
    # --------------------------------------------------------

    if args.max_trials:

        rng = np.random.default_rng(
            SEED
        )

        keep = []

        for c in np.unique(y):

            idx = np.where(
                y == c
            )[0]

            keep.extend(
                rng.choice(
                    idx,
                    min(
                        args.max_trials,
                        len(idx)
                    ),
                    replace=False
                )
            )

        keep = np.array(
            sorted(keep)
        )

        X = X[keep]
        y = y[keep]
        groups = groups[keep]

        print(
            "\nQuick-run subset:",
            X.shape
        )

    # --------------------------------------------------------
    # CREATE FREQUENCY VIEWS
    # --------------------------------------------------------

    print(
        "\nCreating frequency views..."
    )

    full, mu, beta = make_frequency_views(
        X
    )

    print(
        "Full:",
        full.shape
    )

    print(
        "Mu:",
        mu.shape
    )

    print(
        "Beta:",
        beta.shape
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    train_model(
        full,
        mu,
        beta,
        y,
        epochs=args.epochs,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()