"""
Retrieval-augmented question answering over MedQuAD.

MedQuAD supplies medical *information*; it is never used for disease
classification - that is Training.csv's job alone.

Guarantees enforced here:
  - References are copied from MedQuAD document metadata. None are generated.
  - If the best retrieval score is below RAG_MIN_SCORE, the service reports
    that nothing relevant was found rather than answering anyway.
  - When an LLM is configured it is instructed to answer strictly from the
    retrieved passages and to say so when they do not contain the answer.
    With no LLM configured the service returns the retrieved passages
    verbatim (extractive mode), which cannot hallucinate.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config import get_settings
from services.safety import GENERAL_DISCLAIMER, NOT_IN_KNOWLEDGE_BASE
from services.translation_service import detect_language, from_english, to_english

logger = logging.getLogger(__name__)

INDEX_FILE = "medquad.index"
META_FILE = "medquad_meta.pkl"

SYSTEM_PROMPT = (
    "You answer general medical questions for a clinical decision-support tool. "
    "Use ONLY the numbered context passages provided. If the passages do not "
    "contain the answer, reply exactly: "
    f"'{NOT_IN_KNOWLEDGE_BASE}'. "
    "Never state a diagnosis for the user. Never recommend a specific "
    "medication or dosage. Keep the answer under 200 words, in plain language. "
    "Do not add citations yourself; they are attached separately."
)


@dataclass
class RetrievedPassage:
    text: str
    question: str
    focus: str
    source: str
    url: str
    score: float


class RAGService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.index = None
        self.metadata: List[Dict] = []
        self.encoder = None
        self._loaded = False

    # ---------------------------------------------------------------- load --
    def load(self) -> bool:
        base = Path(self.settings.VECTOR_DB_PATH)
        index_path, meta_path = base / INDEX_FILE, base / META_FILE

        if not index_path.exists() or not meta_path.exists():
            logger.warning(
                "Vector store not found in %s. Run `python build_vectorstore.py` to "
                "enable medical question answering.", base
            )
            return False
        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self.index = faiss.read_index(str(index_path))
            with meta_path.open("rb") as fh:
                self.metadata = pickle.load(fh)
            self.encoder = SentenceTransformer(self.settings.EMBEDDING_MODEL)
            self._loaded = True
            logger.info("RAG index loaded: %d passages", len(self.metadata))
            return True
        except Exception:
            logger.exception("Failed to load the RAG vector store")
            return False

    @property
    def is_ready(self) -> bool:
        return self._loaded

    # ------------------------------------------------------------ retrieve --
    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[RetrievedPassage]:
        if not self.is_ready:
            raise RuntimeError("RAG index is not loaded.")
        top_k = top_k or self.settings.RAG_TOP_K

        vector = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(vector, top_k)

        passages: List[RetrievedPassage] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            meta = self.metadata[idx]
            passages.append(
                RetrievedPassage(
                    text=meta["answer"],
                    question=meta.get("question", ""),
                    focus=meta.get("focus", ""),
                    source=meta.get("source", "MedQuAD"),
                    url=meta.get("url", ""),
                    score=float(score),
                )
            )
        return passages

    # --------------------------------------------------------------- query --
    def answer(self, question: str, language: Optional[str] = None) -> Dict:
        """Full pipeline: detect -> to English -> retrieve -> answer -> translate."""
        user_language = language or detect_language(question)
        english_question, _ = to_english(question)

        if not self.is_ready:
            return self._empty(
                user_language,
                "The medical knowledge base is not available on this deployment.",
            )

        passages = self.retrieve(english_question)
        if not passages or passages[0].score < self.settings.RAG_MIN_SCORE:
            return self._empty(user_language, NOT_IN_KNOWLEDGE_BASE)

        english_answer = self._generate(english_question, passages)

        translation = from_english(english_answer, user_language) if user_language != "en" else None

        return {
            "answer": translation.text if translation else english_answer,
            "answer_english": english_answer,
            "language": user_language,
            "translated": bool(translation and translation.translated),
            "translation_note": translation.note if translation else None,
            "references": self._references(passages),
            "retrieval_scores": [round(p.score, 4) for p in passages],
            "found": True,
            "disclaimer": GENERAL_DISCLAIMER,
        }

    def _empty(self, language: str, message: str) -> Dict:
        translation = from_english(message, language) if language != "en" else None
        return {
            "answer": translation.text if translation else message,
            "answer_english": message,
            "language": language,
            "translated": bool(translation and translation.translated),
            "translation_note": translation.note if translation else None,
            "references": [],
            "retrieval_scores": [],
            "found": False,
            "disclaimer": GENERAL_DISCLAIMER,
        }

    @staticmethod
    def _references(passages: List[RetrievedPassage]) -> List[Dict]:
        """Copy reference metadata straight from MedQuAD. Nothing is invented."""
        seen, refs = set(), []
        for p in passages:
            key = (p.source, p.url)
            if key in seen:
                continue
            seen.add(key)
            refs.append({
                "title": p.focus or p.question or "MedQuAD entry",
                "source": p.source,
                "url": p.url,
                "dataset": "MedQuAD",
            })
        return refs

    # ------------------------------------------------------------ generate --
    def _generate(self, question: str, passages: List[RetrievedPassage]) -> str:
        provider = self.settings.LLM_PROVIDER.lower()
        if provider == "none" or not self.settings.LLM_API_KEY:
            return self._extractive(passages)
        try:
            context = "\n\n".join(
                f"[{i}] {p.text}" for i, p in enumerate(passages, start=1)
            )
            prompt = f"Context passages:\n{context}\n\nQuestion: {question}"
            if provider == "anthropic":
                return self._anthropic(prompt)
            if provider == "openai":
                return self._openai(prompt)
            logger.warning("Unknown LLM provider '%s'; using extractive mode.", provider)
        except Exception:
            logger.exception("Answer generation failed; falling back to extractive mode.")
        return self._extractive(passages)

    @staticmethod
    def _extractive(passages: List[RetrievedPassage]) -> str:
        """Return retrieved text unchanged - no generation, no hallucination."""
        best = passages[0]
        text = best.text.strip()
        if len(text) > 1200:
            text = text[:1200].rsplit(". ", 1)[0] + "."
        return text

    def _anthropic(self, prompt: str) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.settings.LLM_API_KEY)
        message = client.messages.create(
            model=self.settings.LLM_MODEL,
            max_tokens=600,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in message.content if b.type == "text").strip()

    def _openai(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.LLM_API_KEY)
        completion = client.chat.completions.create(
            model=self.settings.LLM_MODEL,
            max_tokens=600,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return completion.choices[0].message.content.strip()


rag = RAGService()


def get_rag() -> RAGService:
    return rag
