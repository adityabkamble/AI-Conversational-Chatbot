"""Chunking and retrieval with source citations.

How it works, in plain terms:
1. A document is split into overlapping ``Chunk`` objects. A Chunk is a
   normal string plus where it came from: file name, PDF page (if any)
   and chunk number. That metadata is what makes citations possible.
2. FastEmbed (a small ONNX model, BAAI/bge-small-en-v1.5) turns the
   question and each chunk into vectors; chunks are ranked by cosine
   similarity; vectors can be persisted in a local FAISS index (vector_store.py).
3. If FastEmbed is unavailable or fails, ranking falls back to simple
   keyword overlap, and the result says which mode was used.

Env: EMBEDDING_MODEL overrides the model; EMBEDDINGS_DISABLED=1 forces
the keyword fallback (used by tests and offline runs).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Optional, Tuple

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


class Chunk(str):
    """Chunk text that also remembers its source, page and number."""

    def __new__(cls, text, source="document", page=None, index=1):
        chunk = super().__new__(cls, text)
        chunk.source = source
        chunk.page = page
        chunk.index = index
        return chunk

    @property
    def label(self):
        """Citation label, e.g. ``report.pdf, p. 3, chunk 7``."""
        page = f", p. {self.page}" if self.page else ""
        return f"{self.source}{page}, chunk {self.index}"


@dataclass(frozen=True)
class RetrievalResult:
    chunks: Tuple[Chunk, ...]
    mode: str  # "embeddings" or "keyword"
    model: Optional[str] = None
    scores: Tuple[float, ...] = ()

    @property
    def citations(self):
        return tuple(chunk.label for chunk in self.chunks)


def chunk_text(text, chunk_size=800, overlap=120, source="document",
               page=None, start_index=1):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be < chunk_size")
    text = (text or "").strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):  # prefer ending at a word boundary
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(piece, source, page,
                                start_index + len(chunks)))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages, source, chunk_size=800, overlap=120):
    """Chunk ``[(page, text), ...]`` keeping page numbers in citations.

    Chunk numbers run across the whole document, so ``chunk 7`` is
    unique within a file even when it spans several pages.
    """
    chunks = []
    for page, text in pages:
        chunks.extend(chunk_text(text, chunk_size, overlap, source,
                                 page, start_index=len(chunks) + 1))
    return chunks


def embedding_model_name():
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def embeddings_disabled():
    return os.getenv("EMBEDDINGS_DISABLED", "").strip().lower() in {
        "1", "true", "yes", "on"}


def cosine_similarity(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


_STOPWORDS = set("""a an and are as at be by for from how in is it of on
or that the this to was what when where which who why with""".split())


def _tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in _STOPWORDS]


def keyword_scores(query, chunks):
    wanted = set(_tokens(query))
    scores = []
    for chunk in chunks:
        words = _tokens(str(chunk))
        hits = sum(1 for word in words if word in wanted)
        scores.append(hits / math.sqrt(len(words)) if words else 0.0)
    return scores


# Cache chunk vectors for the two most recent document sets so follow-up
# questions do not re-embed the same chunks. In memory only.
_cache = OrderedDict()
_cache_lock = Lock()
_model = None


def _encode(texts, embedder):
    """Encode texts with FastEmbed, or an injected embedder in tests."""
    global _model
    if embedder is None:
        if _model is None:  # load the ONNX model once, then reuse it
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=embedding_model_name())
        embedder = _model
    if hasattr(embedder, "embed"):
        vectors = embedder.embed(list(texts))
    elif hasattr(embedder, "encode"):
        vectors = embedder.encode(list(texts))
    else:
        vectors = embedder(list(texts))
    return [[float(value) for value in vector] for vector in vectors]


def _chunk_vectors(chunks, embedder):
    if embedder is not None:  # injected embedders (tests) are not cached
        return _encode(chunks, embedder)
    key = hashlib.sha256(
        (embedding_model_name() + "\0" + "\0".join(chunks)).encode()
    ).hexdigest()
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    vectors = _encode(chunks, None)
    with _cache_lock:
        _cache[key] = vectors
        while len(_cache) > 2:
            _cache.popitem(last=False)
    return vectors


def _as_chunks(chunks):
    return [chunk if isinstance(chunk, Chunk)
            else Chunk(str(chunk), index=number)
            for number, chunk in enumerate(chunks, start=1)]


def retrieve_detailed(query, chunks, top_k=4, embedder=None, chunk_vectors=None):
    """Rank chunks for a query; embeddings first, keyword as fallback."""
    chunks = _as_chunks(chunks)
    if not chunks or top_k <= 0:
        return RetrievalResult((), "keyword")
    mode, model, scores = "keyword", None, None
    if not embeddings_disabled():
        try:
            vectors = chunk_vectors if chunk_vectors and len(chunk_vectors) == len(chunks) else _chunk_vectors(chunks, embedder); assert len(vectors) == len(chunks), "wrong vector count"
            query_vector = _encode([query], embedder)[0]
            scores = [cosine_similarity(query_vector, v) for v in vectors]
            mode, model = "embeddings", embedding_model_name()
        except Exception:
            scores = None  # any embedding failure -> keyword fallback
    if scores is None:
        scores = keyword_scores(query, chunks)
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i],
                    reverse=True)[:top_k]
    return RetrievalResult(
        chunks=tuple(chunks[i] for i in ranked),
        mode=mode,
        model=model,
        scores=tuple(scores[i] for i in ranked),
    )


def retrieve(query, chunks, top_k=4, embedder=None):
    return list(retrieve_detailed(query, chunks, top_k, embedder).chunks)

def embed_chunks(chunks):
    """Embed chunks for the persistent vector store."""
    return _chunk_vectors(list(chunks), None)

# --- Hybrid retrieval (semantic + BM25-style keyword, RRF fusion) + evaluation ---
import math as _math
from collections import Counter as _Counter

def _bm25_scores(question, chunks):
    docs = [_tokens(c.text) for c in chunks]
    q = _tokens(question)
    if not docs or not q:
        return [0.0] * len(chunks)
    avg_len = sum(len(d) for d in docs) / len(docs) or 1
    df = _Counter()
    for d in docs:
        df.update(set(d))
    scores = []
    for d in docs:
        tf = _Counter(d); score = 0.0
        for term in q:
            idf = _math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + 1.5 * (0.25 + 0.75 * len(d) / avg_len)
            score += idf * (tf[term] * 2.5 / denom if denom else 0)
        scores.append(score)
    return scores

def hybrid_retrieve(question, chunks, k=4, vector_store=None):
    """Fuse semantic ranking with BM25 keyword ranking via reciprocal rank fusion."""
    semantic = retrieve_detailed(question, chunks, k=max(k * 3, k), vector_store=vector_store)
    bm25 = _bm25_scores(question, chunks)
    keyword_order = sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)
    fused = {}
    for rank, (chunk, score, method) in enumerate(semantic):
        fused[id(chunk)] = [chunk, 1 / (60 + rank + 1), method + '+hybrid']
    for rank, i in enumerate(keyword_order):
        if bm25[i] <= 0:
            continue
        entry = fused.setdefault(id(chunks[i]), [chunks[i], 0.0, 'hybrid'])
        entry[1] += 1 / (60 + rank + 1)
    ranked = sorted(fused.values(), key=lambda x: x[1], reverse=True)[:k]
    return [(chunk, score, method) for chunk, score, method in ranked]

def evaluate_retrieval(cases, chunks, k=4, vector_store=None):
    """cases: [{'question': str, 'relevant': [chunk_index, ...]}]. Returns recall@k and MRR."""
    if not cases:
        return {'recall_at_k': 0.0, 'mrr': 0.0, 'cases': 0}
    recalls, rrs = [], []
    index_of = {id(c): i for i, c in enumerate(chunks)}
    for case in cases:
        hits = hybrid_retrieve(case['question'], chunks, k=k, vector_store=vector_store)
        hit_ids = [index_of[id(c)] for c, _, _ in hits]
        relevant = set(case['relevant'])
        recalls.append(len(relevant & set(hit_ids)) / len(relevant) if relevant else 0)
        rr = next((1 / (i + 1) for i, hid in enumerate(hit_ids) if hid in relevant), 0)
        rrs.append(rr)
    return {'recall_at_k': sum(recalls) / len(recalls), 'mrr': sum(rrs) / len(rrs), 'cases': len(cases)}

# Corrected hybrid implementation for Chunk (str subclass) API
def _bm25_scores(question, chunks):  # noqa: F811
    docs = [_tokens(str(c)) for c in chunks]; q = _tokens(question)
    if not docs or not q: return [0.0] * len(chunks)
    avg = sum(len(d) for d in docs) / len(docs) or 1
    df = _Counter()
    for d in docs: df.update(set(d))
    out = []
    for d in docs:
        tf = _Counter(d); score = 0.0
        for term in q:
            idf = _math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + 1.5 * (0.25 + 0.75 * len(d) / avg)
            score += idf * (tf[term] * 2.5 / denom if denom else 0)
        out.append(score)
    return out

def hybrid_retrieve(question, chunks, k=4, embedder=None, chunk_vectors=None):  # noqa: F811
    semantic = retrieve(question, chunks, top_k=max(k * 3, k), embedder=embedder, chunk_vectors=chunk_vectors)
    bm25 = _bm25_scores(question, chunks)
    fused = {}
    for rank, chunk in enumerate(semantic):
        fused[id(chunk)] = [chunk, 1 / (60 + rank + 1)]
    for rank, i in enumerate(sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)):
        if bm25[i] <= 0: continue
        fused.setdefault(id(chunks[i]), [chunks[i], 0.0])[1] += 1 / (60 + rank + 1)
    return [c for c, _ in sorted(fused.values(), key=lambda x: x[1], reverse=True)[:k]]

def evaluate_retrieval(cases, chunks, k=4, embedder=None, chunk_vectors=None):  # noqa: F811
    if not cases: return {'recall_at_k': 0.0, 'mrr': 0.0, 'cases': 0}
    index_of = {id(c): i for i, c in enumerate(chunks)}; recalls = []; rrs = []
    for case in cases:
        hits = hybrid_retrieve(case['question'], chunks, k=k, embedder=embedder, chunk_vectors=chunk_vectors)
        hit_ids = [index_of[id(c)] for c in hits]; relevant = set(case['relevant'])
        recalls.append(len(relevant & set(hit_ids)) / len(relevant) if relevant else 0)
        rrs.append(next((1 / (i + 1) for i, h in enumerate(hit_ids) if h in relevant), 0))
    return {'recall_at_k': sum(recalls) / len(recalls), 'mrr': sum(rrs) / len(rrs), 'cases': len(cases)}

# Final hybrid signature matching retrieve()
def hybrid_retrieve(question, chunks, k=4, embedder=None, chunk_vectors=None):  # noqa: F811
    semantic = retrieve(question, chunks, top_k=max(k * 3, k), embedder=embedder)
    bm25 = _bm25_scores(question, chunks); fused = {}
    for rank, chunk in enumerate(semantic): fused[id(chunk)] = [chunk, 1 / (60 + rank + 1)]
    for rank, i in enumerate(sorted(range(len(chunks)), key=lambda i: bm25[i], reverse=True)):
        if bm25[i] <= 0: continue
        fused.setdefault(id(chunks[i]), [chunks[i], 0.0])[1] += 1 / (60 + rank + 1)
    return [c for c, _ in sorted(fused.values(), key=lambda x: x[1], reverse=True)[:k]]
