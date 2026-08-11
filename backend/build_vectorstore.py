#!/usr/bin/env python
"""
Build the FAISS vector store from MedQuAD.

    python build_vectorstore.py
    python build_vectorstore.py --medquad ../datasets/MedQuAD --max-chars 1500

MedQuAD ships as XML files grouped by source (NIDDK, NHLBI, GARD, CancerGov,
...). Each file has a <Focus> and a list of <QAPair> entries. This script walks
the tree, extracts real question/answer pairs with their source URL, embeds
the answers, and writes a FAISS index plus metadata.

Reference URLs are copied from the corpus. None are generated.
"""
from __future__ import annotations

import argparse
import logging
import pickle
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterator, List

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
logger = logging.getLogger("vectorstore")


def parse_document(path: Path) -> Iterator[Dict]:
    """Yield {question, answer, focus, source, url, doc_id} per QAPair."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        logger.warning("Skipping unparseable file %s: %s", path.name, exc)
        return

    focus = (root.findtext("Focus") or "").strip()
    url = (root.get("url") or root.findtext("Document/url") or "").strip()
    source = (root.get("source") or path.parent.name or "MedQuAD").strip()
    doc_id = root.get("id") or path.stem

    for i, pair in enumerate(root.iter("QAPair")):
        question = (pair.findtext("Question") or "").strip()
        answer = (pair.findtext("Answer") or "").strip()
        if not answer or len(answer) < 40:
            continue
        yield {
            "doc_id": f"{doc_id}#{i}",
            "question": re.sub(r"\s+", " ", question),
            "answer": re.sub(r"\s+", " ", answer),
            "focus": focus,
            "source": source,
            "url": url,
        }


def chunk(entry: Dict, max_chars: int) -> List[Dict]:
    """Split long answers on sentence boundaries so passages stay retrievable."""
    text = entry["answer"]
    if len(text) <= max_chars:
        return [entry]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for sentence in sentences:
        if len(current) + len(sentence) + 1 > max_chars and current:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current.strip())

    return [
        {**entry, "answer": part, "doc_id": f"{entry['doc_id']}.{n}"}
        for n, part in enumerate(chunks)
    ]


def main() -> int:
    from config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build the MedQuAD FAISS index.")
    parser.add_argument("--medquad", type=Path, default=settings.MEDQUAD_DIR)
    parser.add_argument("--out", type=Path, default=settings.VECTOR_DB_PATH)
    parser.add_argument("--model", default=settings.EMBEDDING_MODEL)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    if not args.medquad.exists():
        logger.error(
            "MedQuAD directory not found: %s\n"
            "Clone https://github.com/abachaa/MedQuAD into datasets/MedQuAD "
            "(see datasets/README.md). The RAG index cannot be built without it.",
            args.medquad,
        )
        return 1

    files = sorted(args.medquad.rglob("*.xml"))
    if not files:
        logger.error("No .xml files found under %s", args.medquad)
        return 1
    logger.info("Found %d MedQuAD XML files", len(files))

    records: List[Dict] = []
    for path in files:
        for entry in parse_document(path):
            records.extend(chunk(entry, args.max_chars))

    if not records:
        logger.error("No usable question/answer pairs were extracted.")
        return 1

    # Some MedQuAD subsets have answers removed for licensing reasons; those
    # files parse but yield nothing, which is why the count is reported.
    logger.info("Extracted %d passages from %d files", len(records), len(files))

    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model: %s", args.model)
    encoder = SentenceTransformer(args.model)

    texts = [f"{r['focus']} {r['question']} {r['answer']}".strip() for r in records]
    logger.info("Embedding %d passages...", len(texts))
    vectors = encoder.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).astype("float32")

    # Inner product on normalised vectors == cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    args.out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out / "medquad.index"))
    with (args.out / "medquad_meta.pkl").open("wb") as fh:
        pickle.dump(records, fh)

    sources = sorted({r["source"] for r in records})
    logger.info("Index written to %s", args.out)
    logger.info("Passages: %d | Dimensions: %d", index.ntotal, vectors.shape[1])
    logger.info("Sources: %s", ", ".join(sources))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
