import json
import csv
import math
from typing import Any, Dict, List, Optional, Union

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

BASE_DIR = "/opt/render/project/src" if False else "."

with open("documents.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    DOCUMENTS = {row["doc_id"]: row for row in reader}

with open("embeddings.json", encoding="utf-8") as f:
    EMBEDDINGS: Dict[str, List[float]] = json.load(f)

with open("reranker_scores.json", encoding="utf-8") as f:
    RERANKER_SCORES: Dict[str, Dict[str, float]] = json.load(f)


class SearchRequest(BaseModel):
    query_id: str
    query_vector: List[float]
    top_k: int
    rerank_top_n: int
    filter: Optional[Dict[str, Any]] = None


def matches_filter(doc: dict, filt: Optional[Dict[str, Any]]) -> bool:
    if not filt:
        return True
    for field, cond in filt.items():
        doc_val = doc.get(field)

        # Try to coerce doc_val to a number if it looks numeric (e.g. "year")
        def coerce(v):
            if v is None:
                return v
            try:
                if isinstance(v, str) and v.strip().lstrip("-").isdigit():
                    return int(v)
                return float(v) if isinstance(v, str) and _is_float(v) else v
            except Exception:
                return v

        def _is_float(s):
            try:
                float(s)
                return True
            except Exception:
                return False

        if isinstance(cond, dict):
            dv = coerce(doc_val)
            for op, target in cond.items():
                if op == "gte":
                    if dv is None or not (dv >= target):
                        return False
                elif op == "lte":
                    if dv is None or not (dv <= target):
                        return False
                elif op == "gt":
                    if dv is None or not (dv > target):
                        return False
                elif op == "lt":
                    if dv is None or not (dv < target):
                        return False
                elif op == "in":
                    if doc_val not in target:
                        return False
                elif op == "eq":
                    if dv != target:
                        return False
                else:
                    # Unknown operator - ignore/fail closed
                    return False
        else:
            # Exact match; compare as string to be safe with CSV types
            if str(doc_val) != str(cond):
                return False
    return True


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


@app.post("/vector-search")
def vector_search(req: SearchRequest):
    # Stage 1: Filter
    candidates = [doc_id for doc_id, doc in DOCUMENTS.items() if matches_filter(doc, req.filter)]

    # Stage 1: Vector similarity
    scored = []
    for doc_id in candidates:
        emb = EMBEDDINGS.get(doc_id)
        if emb is None:
            continue
        sim = cosine_similarity(req.query_vector, emb)
        scored.append((doc_id, sim))

    scored.sort(key=lambda x: (-x[1], x[0]))
    top_k_docs = scored[: req.top_k]
    top_k_ids = [doc_id for doc_id, _ in top_k_docs]

    # Stage 2: Re-ranking
    query_scores = RERANKER_SCORES.get(req.query_id, {})
    reranked = []
    for doc_id in top_k_ids:
        score = query_scores.get(doc_id, float("-inf"))
        reranked.append((doc_id, score))

    reranked.sort(key=lambda x: (-x[1], x[0]))
    top_n_ids = [doc_id for doc_id, _ in reranked[: req.rerank_top_n]]

    return {"matches": top_n_ids}


@app.get("/")
def health():
    return {"status": "ok"}
