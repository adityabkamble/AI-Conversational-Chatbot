"""Chunking and retrieval: FastEmbed embeddings + cosine, keyword fallback.
Primary: lightweight ONNX model (BAAI/bge-small-en-v1.5 default) via
FastEmbed, ranked by in-memory cosine similarity; chunk vectors for the
most recent documents are cached in-process only (no vector database).
If package/model/encoding fails, fall back to keyword-overlap ranking.
Env: EMBEDDING_MODEL overrides model; EMBEDDINGS_DISABLED=1 forces keyword.
"""
from __future__ import annotations
import hashlib, math, os, re
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Optional, Tuple
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
@dataclass(frozen=True)
class RetrievalResult:
    chunks: Tuple[str, ...]
    mode: str
    model: Optional[str] = None
    scores: Tuple[float, ...] = ()
def chunk_text(text, chunk_size=800, overlap=100):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be < chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    step = chunk_size - overlap
    return [text[i:i+chunk_size] for i in range(0, len(text), step)]
def _terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))
def _keyword_rank(query, chunks):
    q = _terms(query)
    scored = [(i, float(len(q & _terms(c)))) for i, c in enumerate(chunks)]
    return sorted(scored, key=lambda x: (-x[1], x[0]))
def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have same dimension")
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(y*y for y in b))
    return 0.0 if na == 0.0 or nb == 0.0 else dot/(na*nb)
def _as_vectors(raw, expected):
    vectors = [[float(v) for v in vec] for vec in raw]
    if len(vectors) != expected:
        raise ValueError("embedder returned wrong number of vectors")
    if vectors and any(len(v) != len(vectors[0]) or not v for v in vectors):
        raise ValueError("embedder returned inconsistent dimensions")
    return vectors
def _encode(embedder, texts, query=False):
    if query and hasattr(embedder, "query_embed"):
        raw = embedder.query_embed(list(texts))
    elif hasattr(embedder, "embed"):
        raw = embedder.embed(list(texts))
    elif hasattr(embedder, "encode"):
        raw = embedder.encode(list(texts))
    elif callable(embedder):
        raw = embedder(list(texts))
    else:
        raise TypeError("embedder must be callable or provide embed()/encode()")
    return _as_vectors(raw, len(texts))
_lock = Lock()
_models = {}
_failures = {}
_vector_cache = OrderedDict()
def embedding_model_name():
    return os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
def embeddings_disabled():
    return os.getenv("EMBEDDINGS_DISABLED", "").strip().lower() in {"1", "true", "yes"}
def _load_embedder(name):
    with _lock:
        if name in _models:
            return _models[name]
        if name in _failures:
            raise _failures[name]
        try:
            from fastembed import TextEmbedding
            model = TextEmbedding(model_name=name)
        except Exception as exc:
            _failures[name] = exc
            raise
        _models[name] = model
        return model
def _cached_vectors(name, embedder, chunks):
    h = hashlib.sha256(name.encode())
    for c in chunks:
        h.update(b"\0" + c.encode())
    key = h.hexdigest()
    with _lock:
        if key in _vector_cache:
            _vector_cache.move_to_end(key)
            return _vector_cache[key]
    vectors = _encode(embedder, chunks)
    with _lock:
        _vector_cache[key] = vectors
        while len(_vector_cache) > 2:
            _vector_cache.popitem(last=False)
    return vectors
def retrieve_detailed(query, chunks, top_k=4, embedder=None, k=None):
    """Top-k chunks; embedder=None=default model, False=keyword only.
    Any embedding failure falls back to keyword-overlap ranking."""
    if k is not None:
        top_k = k
    chunks = [c for c in chunks if c and c.strip()]
    if not chunks or top_k <= 0:
        return RetrievalResult(chunks=(), mode="keyword")
    limit = min(top_k, len(chunks))
    use = embedder is not False and not (embedder is None and embeddings_disabled())
    if use:
        name = embedding_model_name() if embedder is None else None
        try:
            active = _load_embedder(name) if embedder is None else embedder
            if embedder is None:
                vectors = _cached_vectors(name, active, chunks)
            else:
                vectors = _encode(active, chunks)
            qv = _encode(active, [query], query=True)[0]
            ranked = sorted(((i, cosine_similarity(qv, v)) for i, v in enumerate(vectors)), key=lambda x: (-x[1], x[0]))[:limit]
            return RetrievalResult(tuple(chunks[i] for i, _ in ranked), "embeddings", name, tuple(s for _, s in ranked))
        except Exception:
            pass
    ranked = _keyword_rank(query, chunks)[:limit]
    return RetrievalResult(tuple(chunks[i] for i, _ in ranked), "keyword", None, tuple(s for _, s in ranked))
def retrieve(query, chunks, top_k=4, embedder=None, k=None):
    return list(retrieve_detailed(query, chunks, top_k, embedder, k=k).chunks)
