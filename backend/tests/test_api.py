"""Comprehensive automated FastAPI TestClient tests for NEURO-VISION backend."""

import io
import os
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_USE_USER_CONFIG", "false")
os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")

import mne
import numpy as np
import torch
from fastapi.testclient import TestClient
from scipy.io import savemat

from backend.config import CANONICAL_CHANNELS, SEVEN_CLASS_LABELS, Settings
from backend.main import create_app
from backend.model_loader import EEGConformerLite
from backend.preprocessing import EEGValidationError, validate_and_preprocess_eeg


def _make_sample_eeg(channels: int = 22, samples: int = 512, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, samples / 128.0, samples, endpoint=False)
    signal = np.sin(2 * np.pi * 10.0 * t) + 0.5 * np.sin(2 * np.pi * 20.0 * t)
    noise = 0.15 * rng.standard_normal((channels, samples))
    return (signal[None, :] + noise).astype(np.float32)


def _save_temp_7class_checkpoint(path: Path) -> Path:
    torch.manual_seed(7)
    model = EEGConformerLite(n_channels=22, n_classes=7)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_channels": 22,
            "n_samples": 512,
            "n_classes": 7,
            "sampling_rate": 128,
            "class_names": list(SEVEN_CLASS_LABELS),
            "channel_names": list(CANONICAL_CHANNELS),
            "scaler_mean": np.zeros(22, dtype=np.float32),
            "scaler_scale": np.ones(22, dtype=np.float32),
            "best_epoch": 1,
            "config": "test_7class_eeg_conformer",
        },
        path,
    )
    return path


def _save_temp_4class_checkpoint(path: Path) -> Path:
    model = EEGConformerLite(n_channels=22, n_classes=4)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_channels": 22,
            "n_classes": 4,
            "sampling_rate": 128,
        },
        path,
    )
    return path


def test_health_and_model_status_when_checkpoint_missing(tmp_path: Path) -> None:
    missing_ckpt = tmp_path / "does_not_exist.pt"
    settings = Settings(model_path=str(missing_ckpt))
    app = create_app(settings)

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["supported_classes"] == list(SEVEN_CLASS_LABELS)

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is False
        assert health_data["model_status"] == "pending_7_class_checkpoint"

        status_resp = client.get("/model/status")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["model_available"] is False
        assert status_data["model_loaded"] is False
        assert status_data["num_classes"] == 7
        assert status_data["supported_classes"] == list(SEVEN_CLASS_LABELS)
        assert status_data["expected_input"]["n_channels"] == 22
        assert status_data["expected_input"]["n_samples"] == 512
        assert status_data["expected_input"]["sampling_rate_hz"] == 128
        assert status_data["expected_input"]["bandpass_hz"] == [4.0, 40.0]

        # Valid EEG input still reports 503 pending integration when no checkpoint exists
        valid_eeg = _make_sample_eeg().tolist()
        pred_resp = client.post("/predict", json={"eeg": valid_eeg})
        assert pred_resp.status_code == 503
        pred_data = pred_resp.json()
        assert pred_data["success"] is False
        assert pred_data["status"] == "model_integration_pending"


def test_four_class_checkpoint_is_rejected_for_seven_class_backend(
    tmp_path: Path,
) -> None:
    ckpt_4 = _save_temp_4class_checkpoint(tmp_path / "legacy_4class.pt")
    app = create_app(Settings(model_path=str(ckpt_4)))

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is False
        assert health["model_status"] == "incompatible_checkpoint"


def test_real_7class_prediction_and_invalid_inputs(tmp_path: Path) -> None:
    ckpt_7 = _save_temp_7class_checkpoint(tmp_path / "eeg_conformer_7class.pt")
    app = create_app(Settings(model_path=str(ckpt_7)))

    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["model_loaded"] is True
        assert health["model_status"] == "loaded"

        # Invalid channel count (10 instead of 22)
        bad_channels = _make_sample_eeg(channels=10, samples=512).tolist()
        resp_bad_ch = client.post("/predict", json={"eeg": bad_channels})
        assert resp_bad_ch.status_code == 422
        assert resp_bad_ch.json()["status"] == "invalid_eeg_input"

        # Too few samples (100 instead of 512)
        bad_samples = _make_sample_eeg(channels=22, samples=100).tolist()
        resp_bad_len = client.post("/predict", json={"eeg": bad_samples})
        assert resp_bad_len.status_code == 422
        assert resp_bad_len.json()["status"] == "invalid_eeg_input"

        # Valid 22 x 512 prediction
        valid_eeg = _make_sample_eeg(channels=22, samples=512).tolist()
        resp_ok = client.post("/predict", json={"eeg": valid_eeg})
        assert resp_ok.status_code == 200
        body = resp_ok.json()
        assert body["success"] is True
        assert body["model"] == "EEG Conformer"
        assert body["status"] == "real_prediction"
        assert body["predicted_class"] in SEVEN_CLASS_LABELS
        assert list(body["probabilities"].keys()) == list(SEVEN_CLASS_LABELS)
        assert abs(sum(body["probabilities"].values()) - 100.0) < 0.2
        assert body["confidence"] == body["probabilities"][body["predicted_class"]]


def test_file_upload_validation_and_file_prediction(tmp_path: Path) -> None:
    ckpt_7 = _save_temp_7class_checkpoint(tmp_path / "eeg_conformer_7class.pt")
    app = create_app(
        Settings(
            model_path=str(ckpt_7),
            history_db_path=str(tmp_path / "hist_upload.db"),
        )
    )

    with TestClient(app) as client:
        # 1. Unsupported extension
        resp_txt = client.post(
            "/upload-eeg",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert resp_txt.status_code == 415
        assert resp_txt.json()["status"] == "unsupported_file"

        # 2. Empty CSV
        resp_empty = client.post(
            "/upload-eeg",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert resp_empty.status_code == 422

        # 3. Wrong channel count CSV (5 x 512)
        bad_csv_buf = io.StringIO()
        np.savetxt(bad_csv_buf, _make_sample_eeg(channels=5, samples=512), delimiter=",")
        resp_bad_csv = client.post(
            "/upload-eeg",
            files={"file": ("bad.csv", bad_csv_buf.getvalue().encode(), "text/csv")},
        )
        assert resp_bad_csv.status_code == 422

        # 4. Valid CSV (512 x 22 time-major auto-transposed cleanly)
        good_csv_buf = io.StringIO()
        np.savetxt(good_csv_buf, _make_sample_eeg(channels=22, samples=512).T, delimiter=",")
        csv_bytes = good_csv_buf.getvalue().encode()

        resp_upload = client.post(
            "/upload-eeg",
            files={"file": ("trial.csv", csv_bytes, "text/csv")},
        )
        assert resp_upload.status_code == 200
        upload_data = resp_upload.json()
        assert upload_data["success"] is True
        assert upload_data["shape"] == [22, 512]
        assert upload_data["channels_detected"] == 22

        # 5. Predict from uploaded CSV file
        resp_pred_file = client.post(
            "/predict/file",
            files={"file": ("trial.csv", csv_bytes, "text/csv")},
        )
        assert resp_pred_file.status_code == 200
        pred_data = resp_pred_file.json()
        assert pred_data["success"] is True
        assert pred_data["status"] == "real_prediction"
        assert pred_data["predicted_class"] in SEVEN_CLASS_LABELS

        # 6. Valid MAT file
        mat_buf = io.BytesIO()
        savemat(mat_buf, {"eeg": _make_sample_eeg(22, 512), "sfreq": 128})
        resp_mat = client.post(
            "/predict/file",
            files={"file": ("trial.mat", mat_buf.getvalue(), "application/octet-stream")},
        )
        assert resp_mat.status_code == 200
        assert resp_mat.json()["status"] == "real_prediction"

        # 7. Valid MNE FIF file (resampled from 250 Hz to 128 Hz automatically)
        info = mne.create_info(
            ch_names=[f"EEG{i:02d}" for i in range(22)],
            sfreq=250.0,
            ch_types="eeg",
        )
        raw = mne.io.RawArray(_make_sample_eeg(22, 1000) * 1e-5, info, verbose=False)
        fif_path = tmp_path / "sample_raw.fif"
        raw.save(fif_path, overwrite=True, verbose=False)
        resp_fif = client.post(
            "/predict/file",
            files={"file": ("sample_raw.fif", fif_path.read_bytes(), "application/octet-stream")},
        )
        assert resp_fif.status_code == 200
        assert resp_fif.json()["status"] == "real_prediction"


def test_file_size_limit_and_missing_checkpoint_file_predict(tmp_path: Path) -> None:
    app = create_app(
        Settings(model_path=str(tmp_path / "missing.pt"), max_upload_mb=0)
    )
    with TestClient(app) as client:
        resp_big = client.post(
            "/upload-eeg",
            files={"file": ("small.csv", b"1,2,3\n4,5,6\n", "text/csv")},
        )
        assert resp_big.status_code == 413
        assert resp_big.json()["status"] == "file_too_large"

    # Low-memory / Render Free mode rejects >max_mat_upload_mb .mat gracefully while accepting .csv
    ckpt_7 = _save_temp_7class_checkpoint(tmp_path / "eeg_conformer_7class_lowmem.pt")
    app_lowmem = create_app(
        Settings(
            model_path=str(ckpt_7),
            history_db_path=str(tmp_path / "lowmem_hist.db"),
            max_upload_mb=10,
            max_mat_upload_mb=1,
            low_memory_mode=True,
            torch_num_threads=1,
        )
    )
    with TestClient(app_lowmem) as client:
        oversized_mat = b"0" * (1024 * 1024 + 128)
        resp_mat_413 = client.post(
            "/predict/file",
            files={"file": ("large_A03E.mat", oversized_mat, "application/octet-stream")},
        )
        assert resp_mat_413.status_code == 413
        assert resp_mat_413.json()["status"] == "file_too_large"
        assert "512 MB" in resp_mat_413.json()["detail"]

        ok_csv_buf = io.StringIO()
        np.savetxt(ok_csv_buf, _make_sample_eeg(channels=22, samples=512), delimiter=",")
        resp_csv_ok = client.post(
            "/predict/file",
            files={"file": ("single_trial.csv", ok_csv_buf.getvalue().encode(), "text/csv")},
        )
        assert resp_csv_ok.status_code == 200
        assert resp_csv_ok.json()["status"] == "real_prediction"

    app_pending = create_app(Settings(model_path=str(tmp_path / "missing.pt")))
    good_csv_buf = io.StringIO()
    np.savetxt(good_csv_buf, _make_sample_eeg(channels=22, samples=512), delimiter=",")
    with TestClient(app_pending) as client:
        resp_pending = client.post(
            "/predict/file",
            files={"file": ("trial.csv", good_csv_buf.getvalue().encode(), "text/csv")},
        )
        assert resp_pending.status_code == 503
        assert resp_pending.json()["status"] == "model_integration_pending"


def test_cors_and_all_seven_feature_endpoints(tmp_path: Path) -> None:
    app = create_app(Settings(model_path=str(tmp_path / "missing.pt")))

    with TestClient(app) as client:
        cors_resp = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers["access-control-allow-origin"] == "http://localhost:5173"

        for idx, label in enumerate(SEVEN_CLASS_LABELS):
            feat_resp = client.get(f"/features/{label}")
            assert feat_resp.status_code == 200
            payload = feat_resp.json()
            assert payload["success"] is True
            assert payload["predicted_class"] == label
            assert payload["class_index"] == idx
            assert "animation" in payload["avatar"]
            assert "symbol" in payload["visual"]
            assert "spoken_text" in payload["voice"]
            assert payload["wheelchair"]["command"] in {"LEFT", "RIGHT", "FORWARD", "STOP"}
            assert payload["wheelchair"]["simulation_only"] is True
            assert payload["wheelchair"]["hardware_connected"] is False

        # Slug normalization and unknown class check
        assert client.get("/features/left-fist").status_code == 200
        assert client.get("/features/NonExistentClass").status_code == 404


def test_nan_and_inf_rejected_by_preprocessing() -> None:
    arr = _make_sample_eeg(channels=22, samples=512)
    arr[0, 10] = np.nan
    try:
        validate_and_preprocess_eeg(arr)
        raise AssertionError("Expected EEGValidationError for NaN input")
    except EEGValidationError as exc:
        assert "NaN" in str(exc)

    arr_inf = _make_sample_eeg(channels=22, samples=512)
    arr_inf[3, 5] = np.inf
    try:
        validate_and_preprocess_eeg(arr_inf)
        raise AssertionError("Expected EEGValidationError for Inf input")
    except EEGValidationError as exc:
        assert "infinite" in str(exc).lower()


def test_edf_channel_reordering_and_t0_exclusion(tmp_path: Path) -> None:
    ckpt_7 = _save_temp_7class_checkpoint(tmp_path / "eeg_conformer_7class.pt")
    app = create_app(
        Settings(
            model_path=str(ckpt_7),
            history_db_path=str(tmp_path / "hist_edf.db"),
        )
    )

    # Build a synthetic EDF with reversed canonical channels + extra EOG channel + T0/T1/T2 events
    shuffled_channels = list(reversed(CANONICAL_CHANNELS)) + ["EOG1"]
    info = mne.create_info(
        ch_names=shuffled_channels,
        sfreq=160.0,
        ch_types=["eeg"] * 22 + ["eog"],
    )
    rng = np.random.default_rng(12)
    raw = mne.io.RawArray(rng.standard_normal((23, 160 * 18)) * 2e-5, info, verbose=False)
    annotations = mne.Annotations(
        onset=[1.0, 6.0, 12.0],
        duration=[4.0, 4.0, 4.0],
        description=["T0", "T1", "T2"],
    )
    raw.set_annotations(annotations)
    edf_path = tmp_path / "shuffled_S001R04.edf"
    mne.export.export_raw(edf_path, raw, fmt="edf", overwrite=True, verbose=False)

    with TestClient(app) as client:
        resp = client.post(
            "/predict/file",
            files={"file": ("S001R04.edf", edf_path.read_bytes(), "application/octet-stream")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["num_trials"] == 2  # T0 rest excluded; only T1 and T2 extracted
        assert body["channels_aligned"] == list(CANONICAL_CHANNELS)
        assert len(body["trial_results"]) == 2
        assert all("T0" not in (t["event_code"] or "") for t in body["trial_results"])

    # Missing required canonical channels should fail with 422
    bad_info = mne.create_info(ch_names=[f"CH{i}" for i in range(22)], sfreq=160.0, ch_types="eeg")
    bad_raw = mne.io.RawArray(rng.standard_normal((22, 160 * 10)) * 2e-5, bad_info, verbose=False)
    bad_raw.set_annotations(mne.Annotations(onset=[1.0], duration=[4.0], description=["T1"]))
    bad_edf = tmp_path / "missing_ch.edf"
    mne.export.export_raw(bad_edf, bad_raw, fmt="edf", overwrite=True, verbose=False)

    with TestClient(app) as client:
        bad_resp = client.post(
            "/predict/file",
            files={"file": ("missing_ch.edf", bad_edf.read_bytes(), "application/octet-stream")},
        )
        assert bad_resp.status_code == 422
        assert "Missing" in bad_resp.json()["detail"] or "missing" in bad_resp.json()["detail"].lower()

    # Rest-only EDF (only T0) should fail with 422 rather than predicting on rest
    rest_raw = mne.io.RawArray(rng.standard_normal((23, 160 * 10)) * 2e-5, info, verbose=False)
    rest_raw.set_annotations(mne.Annotations(onset=[1.0], duration=[4.0], description=["T0"]))
    rest_edf = tmp_path / "rest_only.edf"
    mne.export.export_raw(rest_edf, rest_raw, fmt="edf", overwrite=True, verbose=False)

    with TestClient(app) as client:
        rest_resp = client.post(
            "/predict/file",
            files={"file": ("rest_only.edf", rest_edf.read_bytes(), "application/octet-stream")},
        )
        assert rest_resp.status_code == 422


def test_real_checkpoint_and_real_datasets_if_available(tmp_path: Path) -> None:
    real_ckpt = Path(__file__).resolve().parents[2] / "models" / "eeg_conformer_7class.pt"
    s047_edf = Path(
        r"C:\Users\Hp\mne_data\PhysioNet_EEGMMIDB\MNE-eegbci-data\files\eegmmidb\1.0.0\S047\S047R04.edf"
    )
    if not real_ckpt.exists() or not s047_edf.exists():
        return

    app = create_app(
        Settings(
            model_path=str(real_ckpt),
            history_db_path=str(tmp_path / "hist_real.db"),
        )
    )
    with TestClient(app) as client:
        status = client.get("/model/status").json()
        assert status["model_loaded"] is True
        assert status["num_classes"] == 7
        assert status["supported_classes"] == list(SEVEN_CLASS_LABELS)

        resp = client.post(
            "/predict/file",
            files={"file": ("S047R04.edf", s047_edf.read_bytes(), "application/octet-stream")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "real_prediction"
        assert body["num_trials"] >= 10
        assert body["predicted_class"] in SEVEN_CLASS_LABELS
        assert body["channels_aligned"] == list(CANONICAL_CHANNELS)
        assert body["waveform_preview"] is not None
        assert body["waveform_preview"]["channels"] == ["FZ", "C3", "CZ", "C4"]
        assert len(body["waveform_preview"]["traces"]["C3"]) == 512
        assert len(body["trial_results"]) == body["num_trials"]


def test_waveform_preview_and_persistent_history(tmp_path: Path) -> None:
    ckpt_7 = _save_temp_7class_checkpoint(tmp_path / "eeg_conformer_7class.pt")
    db_path = tmp_path / "prediction_history.db"
    cfg = Settings(model_path=str(ckpt_7), history_db_path=str(db_path))

    info = mne.create_info(ch_names=list(CANONICAL_CHANNELS), sfreq=160.0, ch_types="eeg")
    rng = np.random.default_rng(77)
    raw = mne.io.RawArray(rng.standard_normal((22, 160 * 14)) * 2e-5, info, verbose=False)
    raw.set_annotations(
        mne.Annotations(onset=[1.0, 6.0], duration=[4.0, 4.0], description=["T1", "T2"])
    )
    edf_path = tmp_path / "history_sample.edf"
    mne.export.export_raw(edf_path, raw, fmt="edf", overwrite=True, verbose=False)

    app1 = create_app(cfg)
    with TestClient(app1) as client:
        # Failed prediction must never be saved
        fail_resp = client.post(
            "/predict/file",
            files={"file": ("bad.csv", b"1,2,3\n4,5,6\n", "text/csv")},
        )
        assert fail_resp.status_code == 422
        assert client.get("/history").json()["count"] == 0

        # Valid prediction creates persisted record with waveform preview
        ok_resp = client.post(
            "/predict/file",
            files={"file": ("history_sample.edf", edf_path.read_bytes(), "application/octet-stream")},
        )
        assert ok_resp.status_code == 200
        ok_body = ok_resp.json()
        assert ok_body["history_id"] is not None
        assert ok_body["created_at"] is not None
        assert ok_body["waveform_preview"]["channels"] == ["FZ", "C3", "CZ", "C4"]
        assert ok_body["waveform_preview"]["unit"] == "uV"
        assert len(ok_body["waveform_preview"]["traces"]["FZ"]) == 512
        first_id = ok_body["history_id"]

    # Simulate backend restart with a brand new FastAPI instance pointing at same DB
    app2 = create_app(cfg)
    with TestClient(app2) as client:
        hist_list = client.get("/history").json()
        assert hist_list["count"] == 1
        assert hist_list["items"][0]["id"] == first_id
        assert hist_list["items"][0]["filename"] == "history_sample.edf"
        assert hist_list["items"][0]["status"] == "real_prediction"

        detail = client.get(f"/history/{first_id}").json()
        assert detail["predicted_class"] == ok_body["predicted_class"]
        assert detail["waveform_preview"]["traces"]["C3"] == ok_body["waveform_preview"]["traces"]["C3"]
        assert len(detail["trial_results"]) == 2

        # Missing item -> 404
        assert client.get("/history/99999").status_code == 404

        # Clear without explicit confirm=true must fail with 400 and leave records intact
        unconfirmed = client.delete("/history")
        assert unconfirmed.status_code == 400
        assert client.get("/history").json()["count"] == 1

        # Clear with explicit confirm=true succeeds
        confirmed = client.delete("/history?confirm=true")
        assert confirmed.status_code == 200
        assert confirmed.json()["deleted_count"] == 1
        assert client.get("/history").json()["count"] == 0
