"""SQLite-backed persistent storage for real EEG Conformer prediction history."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class PredictionHistoryStore:
    """Thread-safe SQLite store persisting verified real EEG prediction results."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        predicted_class TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        probabilities_json TEXT NOT NULL,
                        num_trials INTEGER NOT NULL,
                        model TEXT NOT NULL,
                        status TEXT NOT NULL,
                        channels_aligned_json TEXT NOT NULL,
                        processing_summary_json TEXT NOT NULL,
                        waveform_preview_json TEXT,
                        trial_results_json TEXT NOT NULL
                    )
                    """
                )

    def save_prediction(
        self,
        *,
        filename: str,
        predicted_class: str,
        confidence: float,
        probabilities: Dict[str, float],
        num_trials: int,
        model: str,
        status: str,
        channels_aligned: List[str],
        processing_summary: Dict[str, Any],
        waveform_preview: Optional[Dict[str, Any]],
        trial_results: List[Dict[str, Any]],
    ) -> tuple[int, str]:
        if status != "real_prediction":
            raise ValueError("Only verified real EEG predictions may be saved to history.")

        created_at = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO prediction_history (
                        created_at, filename, predicted_class, confidence,
                        probabilities_json, num_trials, model, status,
                        channels_aligned_json, processing_summary_json,
                        waveform_preview_json, trial_results_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        filename,
                        predicted_class,
                        float(confidence),
                        json.dumps(probabilities),
                        int(num_trials),
                        model,
                        status,
                        json.dumps(channels_aligned),
                        json.dumps(processing_summary),
                        json.dumps(waveform_preview) if waveform_preview is not None else None,
                        json.dumps(trial_results),
                    ),
                )
                return int(cursor.lastrowid), created_at

    def list_predictions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, filename, predicted_class, confidence,
                       probabilities_json, num_trials, model, status
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        return [
            {
                "id": int(row["id"]),
                "created_at": row["created_at"],
                "filename": row["filename"],
                "predicted_class": row["predicted_class"],
                "confidence": float(row["confidence"]),
                "probabilities": json.loads(row["probabilities_json"]),
                "num_trials": int(row["num_trials"]),
                "model": row["model"],
                "status": row["status"],
            }
            for row in rows
        ]

    def get_prediction(self, item_id: int) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM prediction_history WHERE id = ?
                """,
                (int(item_id),),
            ).fetchone()

        if row is None:
            return None

        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "filename": row["filename"],
            "predicted_class": row["predicted_class"],
            "confidence": float(row["confidence"]),
            "probabilities": json.loads(row["probabilities_json"]),
            "num_trials": int(row["num_trials"]),
            "model": row["model"],
            "status": row["status"],
            "channels_aligned": json.loads(row["channels_aligned_json"]),
            "processing_summary": json.loads(row["processing_summary_json"]),
            "waveform_preview": (
                json.loads(row["waveform_preview_json"])
                if row["waveform_preview_json"]
                else None
            ),
            "trial_results": json.loads(row["trial_results_json"]),
        }

    def clear_predictions(self) -> int:
        with closing(self._connect()) as conn:
            with conn:
                cur = conn.execute("DELETE FROM prediction_history")
                return int(cur.rowcount)
