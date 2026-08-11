"""MedQuAD-backed medical question answering."""
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from routes.deps import current_user
from schemas.prediction import MedicalQueryRequest
from services.rag_service import get_rag

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/medical", tags=["medical"])


@router.post("/query")
async def query(payload: MedicalQueryRequest, user: dict = Depends(current_user)):
    rag = get_rag()
    language = payload.language or user.get("preferred_language", "en")
    try:
        return rag.answer(payload.question, language=language)
    except Exception:
        logger.exception("RAG query failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The medical knowledge search couldn't be completed. Try again.",
        )
