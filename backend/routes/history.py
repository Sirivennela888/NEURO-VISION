"""Prediction history persistence endpoints for the Fifth Novelty dashboard."""

from fastapi import APIRouter, HTTPException, Query, Request

from ..schemas import (
    ClearHistoryResponse,
    HistoryEntryDetail,
    HistoryEntrySummary,
    HistoryListResponse,
)

router = APIRouter(tags=["History"])


@router.get("/history", response_model=HistoryListResponse)
def list_prediction_history(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> HistoryListResponse:
    """Return persisted real EEG prediction history ordered newest-first."""
    history_store = request.app.state.history_store
    items = [HistoryEntrySummary(**row) for row in history_store.list_predictions(limit=limit)]
    return HistoryListResponse(success=True, count=len(items), items=items)


@router.get("/history/{item_id}", response_model=HistoryEntryDetail)
def get_prediction_history_detail(item_id: int, request: Request) -> HistoryEntryDetail:
    """Return full details, waveform preview, and trial breakdown for one history entry."""
    history_store = request.app.state.history_store
    row = history_store.get_prediction(item_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Prediction history record #{item_id} was not found.",
        )
    return HistoryEntryDetail(**row)


@router.delete("/history", response_model=ClearHistoryResponse)
def clear_prediction_history(
    request: Request,
    confirm: bool = Query(
        default=False,
        description="Must be true to explicitly confirm deleting all prediction history.",
    ),
) -> ClearHistoryResponse:
    """Clear all saved prediction history records only when explicitly confirmed."""
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation (confirm=true) is required before clearing prediction history.",
        )
    history_store = request.app.state.history_store
    deleted = history_store.clear_predictions()
    return ClearHistoryResponse(
        success=True,
        deleted_count=deleted,
        message=f"Cleared {deleted} persisted EEG prediction record(s).",
    )
