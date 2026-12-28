"""Persistent local vector store: FAISS index + chunk metadata on disk.

What is saved, in ``VECTOR_STORE_DIR`` (default ``data/vector_store``):
- ``index.faiss``: a FAISS ``IndexFlatIP`` over L2-normalised chunk
  vectors, so inner product equals cosine similarity.
- ``chunks.json``: chunk text with source file, PDF page and chunk
  number, in the same order as the vectors, so citations survive.

Honest limits: this is a local directory, not a hosted database. On
Streamlit Community Cloud the filesystem is ephemeral - the store
survives new browser sessions while the same app container keeps
running, but a redeploy, reboot, sleep/wake cycle or container reset
can delete it. It is also shared by everyone who opens the app, so do
not store sensitive documents. Locally, the directory persists until
deleted or cleared with the Remove document button.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from retrieval import Chunk


def store_dir(directory=None):
    return Path(directory or os.getenv("VECTOR_STORE_DIR", "data/vector_store"))


def _paths(directory):
    folder = store_dir(directory)
    return folder, folder / "index.faiss", folder / "chunks.json"


def save(chunks, embedder, directory=None):
    """Embed and persist chunks. Returns (saved_to_disk, vectors).

    Metadata is always written; the FAISS index is written when
    embedding succeeds. On any failure the app keeps working in memory
    and ``saved_to_disk`` is False.
    """
    folder, index_path, meta_path = _paths(directory)
    vectors = []
    try:
        folder.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps([
            {"text": str(c), "source": getattr(c, "source", "document"),
             "page": getattr(c, "page", None),
             "index": getattr(c, "index", number)}
            for number, c in enumerate(chunks, start=1)]), encoding="utf-8")
        vectors = embedder(list(chunks))
        if len(vectors) != len(chunks) or not vectors:
            raise ValueError("wrong vector count")
        import faiss
        import numpy as np

        array = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(array)
        index = faiss.IndexFlatIP(array.shape[1])
        index.add(array)
        faiss.write_index(index, str(index_path))
        return True, array.tolist()
    except Exception:
        return False, vectors


def load(directory=None):
    """Return (chunks, vectors) from disk, or ([], []) if none saved."""
    _folder, index_path, meta_path = _paths(directory)
    try:
        records = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks = [Chunk(r["text"], r["source"], r["page"], r["index"])
                  for r in records]
        if not chunks:
            return [], []
        import faiss

        index = faiss.read_index(str(index_path))
        if index.ntotal != len(chunks):
            return chunks, []  # metadata only; keyword fallback still works
        vectors = index.reconstruct_n(0, index.ntotal).tolist()
        return chunks, vectors
    except Exception:
        return [], []


def clear(directory=None):
    """Delete the saved index and metadata. Returns True if removed."""
    _folder, index_path, meta_path = _paths(directory)
    removed = False
    for path in (index_path, meta_path):
        try:
            path.unlink()
            removed = True
        except FileNotFoundError:
            pass
    return removed
