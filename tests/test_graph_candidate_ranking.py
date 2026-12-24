"""Graph candidates are fused in query-similarity order, not set order."""

from src.retrieval import rank_by_similarity


def test_most_similar_graph_chunk_ranks_first():
    similarity = {"a": 0.2, "b": 0.9, "c": 0.5}
    assert rank_by_similarity({"a", "b", "c"}, similarity) == ["b", "c", "a"]


def test_chunks_outside_the_pool_go_last_in_id_order():
    similarity = {"m": 0.4}
    assert rank_by_similarity({"z", "m", "k"}, similarity) == ["m", "k", "z"]


def test_order_does_not_depend_on_input_order():
    similarity = {"a": 0.3, "b": 0.3, "c": 0.7}
    first = rank_by_similarity(["a", "b", "c"], similarity)
    second = rank_by_similarity(["c", "b", "a"], similarity)
    assert first == second == ["c", "a", "b"]


def test_empty_input():
    assert rank_by_similarity(set(), {"a": 1.0}) == []


def test_retriever_fuses_graph_chunks_in_similarity_order(tmp_path, monkeypatch):
    from src.models import Document
    from src.pipeline import MultiHopGraphRAGSystem

    # Long enough that each document becomes its own chunk.
    topics = ["glacier ice cores and polar climate", "jazz trumpet records in New Orleans", "rail freight timetables in Ohio"]
    docs = [
        Document(doc_id=f"d{i}", title=topic, text=" ".join(f"Note {n} on {topic}." for n in range(120)))
        for i, topic in enumerate(topics)
    ]
    question = "What do ice cores show about polar climate?"
    with MultiHopGraphRAGSystem(storage_dir=str(tmp_path / "store")) as system:
        chunks = system.ingest_documents(docs)
        system.extract_and_index_knowledge(chunks)
        all_ids = {c.chunk_id for c in chunks}
        assert len(all_ids) >= 2
        # Traversal returns every chunk as an unordered set.
        monkeypatch.setattr(system.graph_store, "traverse_paths", lambda *a, **k: ([], set(all_ids)))
        result = system.hybrid_retriever.retrieve(question)
        query_vector = system.embedding_provider.embed_query(question)
        similarity = dict(system.vector_store.search_chunks(query_vector, top_k=200))

    expected = sorted(all_ids, key=lambda cid: -similarity[cid])
    assert result.graph_chunk_ids == expected
