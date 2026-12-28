"""Tests for chunking, embedding retrieval and keyword fallback.
No model download: a fake embedder supplies known vectors."""
import math
import pytest
from retrieval import chunk_text, cosine_similarity, retrieve, retrieve_detailed
def test_chunk_text_short_and_empty():
    assert chunk_text("") == []
    assert chunk_text("  hello  ") == ["hello"]
def test_chunk_text_overlap():
    chunks = chunk_text("a" * 2000, chunk_size=800, overlap=100)
    assert len(chunks) == 3 and all(len(c) <= 800 for c in chunks)
def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=10, overlap=10)
def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    assert math.isclose(cosine_similarity([1, 1], [1, 0]), 1 / math.sqrt(2))
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])
VECTORS = {"cats are small mammals": [1.0, 0.0], "dogs are loyal animals": [0.8, 0.6], "stocks fell sharply today": [0.0, 1.0], "feline pets": [0.99, 0.1]}
def fake_embedder(texts):
    return [VECTORS[t] for t in texts]
def test_embedding_retrieval_ranks_semantically():
    chunks = list(VECTORS)
    result = retrieve_detailed("feline pets", chunks, top_k=2, embedder=fake_embedder)
    assert result.mode == "embeddings"
    assert result.chunks == ("feline pets", "cats are small mammals")
    assert result.scores[0] > result.scores[1]
def test_embedding_object_with_embed_method():
    class Model:
        def embed(self, texts):
            return fake_embedder(texts)
    result = retrieve_detailed("feline pets", list(VECTORS), 1, Model())
    assert result.mode == "embeddings" and result.chunks[0] == "feline pets"
def test_keyword_fallback_when_embedder_fails():
    def broken(texts):
        raise RuntimeError("model unavailable")
    result = retrieve_detailed("loyal dogs", list(VECTORS), 1, broken)
    assert result.mode == "keyword"
    assert result.chunks == ("dogs are loyal animals",)
def test_keyword_fallback_when_embedder_returns_garbage():
    result = retrieve_detailed("loyal dogs", list(VECTORS), 1, lambda t: [[1.0]])
    assert result.mode == "keyword"
def test_keyword_only_mode():
    assert retrieve("stocks today", list(VECTORS), 1, embedder=False) == ["stocks fell sharply today"]
def test_retrieve_empty_and_top_k():
    assert retrieve("q", [], embedder=False) == []
    assert retrieve("q", ["a"], top_k=0, embedder=False) == []
    assert len(retrieve("cats", list(VECTORS), top_k=99, embedder=False)) == 4
def test_embeddings_disabled_env(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_DISABLED", "1")
    result = retrieve_detailed("loyal dogs", list(VECTORS), 1)
    assert result.mode == "keyword"

from retrieval import Chunk, evaluate_retrieval, hybrid_retrieve
def test_hybrid_retrieval_and_evaluation():
    chunks = [Chunk('cats are small mammals'), Chunk('dogs are loyal animals'), Chunk('quantum computers use qubits')]
    hits = hybrid_retrieve('cats mammals', chunks, k=2)
    assert hits and 'cats' in str(hits[0])
    metrics = evaluate_retrieval([{'question': 'cats mammals', 'relevant': [0]}, {'question': 'quantum qubits', 'relevant': [2]}], chunks, k=2)
    assert metrics['cases'] == 2 and metrics['recall_at_k'] == 1.0 and metrics['mrr'] > 0
