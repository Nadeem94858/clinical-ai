"""Symptom vocabulary endpoints. The list comes from the processed dataset."""
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status

from services.prediction_engine import get_engine
from services.translation_service import LANGUAGE_NAMES, from_english, to_roman

router = APIRouter(prefix="/symptoms", tags=["symptoms"])


def _require_engine():
    engine = get_engine()
    if not engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The prediction model isn't loaded. Run `python train_model.py` on the server.",
        )
    return engine


def _display(name: str) -> str:
    return name[:1].upper() + name[1:] if name else name


@router.get("")
async def list_symptoms(language: str = Query("en"), romanise: bool = Query(False)):
    engine = _require_engine()
    vocabulary = engine.symptom_vocabulary()

    items = []
    for name in vocabulary:
        entry = {"id": name, "name": name, "label": _display(name)}
        if language != "en" and language in LANGUAGE_NAMES:
            translated = from_english(_display(name), language)
            entry["label"] = translated.text
            entry["translated"] = translated.translated
            if romanise and translated.translated:
                entry["roman"] = to_roman(translated.text, language)
        items.append(entry)

    return {"count": len(items), "language": language, "symptoms": items}


@router.get("/search")
async def search_symptoms(
    q: str = Query(min_length=1, max_length=100),
    limit: int = Query(20, ge=1, le=100),
    language: Optional[str] = Query("en"),
):
    engine = _require_engine()
    vocabulary = engine.symptom_vocabulary()
    needle = q.strip().lower().replace("_", " ")

    starts = [s for s in vocabulary if s.startswith(needle)]
    contains = [s for s in vocabulary if needle in s and s not in starts]
    ranked = starts + contains

    if len(ranked) < limit:
        try:
            from rapidfuzz import fuzz, process

            fuzzy = process.extract(
                needle, vocabulary, scorer=fuzz.partial_ratio, limit=limit
            )
            for name, score, _ in fuzzy:
                if score >= 75 and name not in ranked:
                    ranked.append(name)
        except ImportError:
            pass

    results = []
    for name in ranked[:limit]:
        entry = {"id": name, "name": name, "label": _display(name)}
        if language and language != "en":
            translated = from_english(_display(name), language)
            entry["label"] = translated.text
        results.append(entry)

    return {"query": q, "count": len(results), "symptoms": results}
