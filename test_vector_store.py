"""Persistent FAISS store: save, reload (restart), clear."""

import pytest

import vector_store
from retrieval import chunk_pages, retrieve_detailed

pytest.importorskip("faiss")


def fake_embedder(texts):
    return [[1.0, 0.0] if "refund" in t else [0.0, 1.0] for t in texts]


def test_save_and_reload_across_restart(tmp_path):
    chunks = chunk_pages([(3, "refund window is thirty days")], "policy.pdf")
    chunks += chunk_pages([(1, "office opens at nine")], "hours.pdf")
    saved, vectors = vector_store.save(chunks, fake_embedder, tmp_path)
    assert saved and len(vectors) == 2
    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "chunks.json").exists()
    # Simulate a restart: only what is on disk is available.
    loaded, loaded_vectors = vector_store.load(tmp_path)
    assert [c.label for c in loaded] == [
        "policy.pdf, p. 3, chunk 1", "hours.pdf, p. 1, chunk 1"]
    assert len(loaded_vectors) == 2
    result = retrieve_detailed(
        "refund", loaded, top_k=1,
        embedder=lambda texts: [[1.0, 0.0] for _ in texts],
        chunk_vectors=loaded_vectors)
    assert result.citations == ("policy.pdf, p. 3, chunk 1",)


def test_clear_removes_store(tmp_path):
    chunks = chunk_pages([(1, "refund policy")], "a.pdf")
    vector_store.save(chunks, fake_embedder, tmp_path)
    assert vector_store.clear(tmp_path)
    assert vector_store.load(tmp_path) == ([], [])


def test_load_missing_store_is_empty(tmp_path):
    assert vector_store.load(tmp_path / "nope") == ([], [])
