"""Kev client validation and the hop-by-hop stop check, with Kev mocked."""

import io
import json
import urllib.error

import pytest

from src.kev import KevClient, KevSettings, KevUnavailable, MAX_PASSAGES, validate_threshold
from src.models import Document
from src.pipeline import MultiHopGraphRAGSystem


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _opener(payload, captured=None):
    def open_(request, timeout):
        if captured is not None:
            captured.append((request, timeout))
        if isinstance(payload, Exception):
            raise payload
        return _Response(json.dumps(payload).encode("utf-8"))
    return open_


def test_client_sends_one_noul_question_and_reads_probability():
    captured = []
    client = KevClient(KevSettings(url="http://kev.test", api_key="k", timeout_s=3),
                       opener=_opener({"answers": {"answered": {"noul": 0.82}}}, captured))
    probability = client.evidence_answers("Who founded X?", ["John Doe founded X."])
    assert probability == pytest.approx(0.82)
    request, timeout = captured[0]
    body = json.loads(request.data)
    assert request.full_url == "http://kev.test/v1/systemone"
    assert request.headers["Authorization"] == "Bearer k"
    assert timeout == 3
    assert body["questions"]["answered"]["type"] == "noul"
    assert "John Doe founded X." in body["state"]
    assert client.calls == 1


def test_client_caps_passages_sent():
    captured = []
    client = KevClient(KevSettings(), opener=_opener({"answers": {"answered": {"noul": 0.1}}}, captured))
    client.evidence_answers("q", [f"passage {i}" for i in range(MAX_PASSAGES + 4)])
    state = json.loads(captured[0][0].data)["state"]
    assert f"Passage {MAX_PASSAGES}:" in state
    assert f"Passage {MAX_PASSAGES + 1}:" not in state


@pytest.mark.parametrize("payload", [
    {"answers": {"answered": {"noul": 1.5}}},
    {"answers": {"answered": {"noul": True}}},
    {"answers": {"answered": {"noul": "0.4"}}},
    {"answers": {}},
    {"nope": 1},
    [1, 2],
])
def test_client_rejects_malformed_answers(payload):
    client = KevClient(KevSettings(), opener=_opener(payload))
    with pytest.raises(KevUnavailable):
        client.evidence_answers("q", ["p"])


@pytest.mark.parametrize("error", [urllib.error.URLError("down"), TimeoutError(), ConnectionResetError()])
def test_client_maps_network_errors(error):
    client = KevClient(KevSettings(), opener=_opener(error))
    with pytest.raises(KevUnavailable):
        client.evidence_answers("q", ["p"])


def test_client_reports_http_status_without_body():
    error = urllib.error.HTTPError("http://kev.test/v1/systemone", 422, "Unprocessable", {}, io.BytesIO(b"secret state"))
    client = KevClient(KevSettings(), opener=_opener(error))
    with pytest.raises(KevUnavailable, match=r"^Kev request failed: HTTP 422$"):
        client.evidence_answers("q", ["p"])


@pytest.mark.parametrize("kwargs", [{"url": "ftp://kev"}, {"timeout_s": 0}, {"timeout_s": float("nan")}])
def test_settings_validation(kwargs):
    with pytest.raises(ValueError):
        KevSettings(**kwargs)


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("KEV_URL", "https://kev.example/")
    monkeypatch.setenv("KEV_TIMEOUT_S", "4")
    monkeypatch.delenv("KEV_API_KEY", raising=False)
    settings = KevSettings.from_env()
    assert settings.url == "https://kev.example"
    assert settings.timeout_s == 4
    assert settings.api_key is None
    monkeypatch.setenv("KEV_TIMEOUT_S", "soon")
    with pytest.raises(ValueError):
        KevSettings.from_env()


@pytest.mark.parametrize("value", [-0.1, 1.1, float("inf"), True, "0.5"])
def test_threshold_validation(value):
    with pytest.raises(ValueError):
        validate_threshold(value)


DOCS = [
    Document(doc_id="d1", title="Company X", text="John Doe founded Company X in 1998 in Delaware."),
    Document(doc_id="d2", title="John Doe", text="John Doe was born in Chicago, Illinois."),
    Document(doc_id="d3", title="Chicago", text="Chicago is located in the United States."),
]
QUESTION = "Which country is the birthplace of the founder of Company X in?"


def _system(tmp_path, checker, threshold=0.5):
    system = MultiHopGraphRAGSystem(storage_dir=str(tmp_path / "store"), hop_checker=checker, hop_threshold=threshold)
    system.extract_and_index_knowledge(system.ingest_documents(DOCS))
    return system


def test_without_checker_search_is_fixed_three_hops(tmp_path):
    with _system(tmp_path, None) as system:
        result = system.hybrid_retriever.retrieve(QUESTION)
    assert result.hop_limit_used == 3
    assert result.hop_check_status == "off"
    assert result.hop_check_probabilities == []


def test_checker_stops_after_first_hop_when_confident(tmp_path):
    calls = []

    def confident(question, passages):
        calls.append(passages)
        return 0.9

    with _system(tmp_path, confident) as system:
        result = system.hybrid_retriever.retrieve(QUESTION)
    assert result.hop_limit_used == 1
    assert result.hop_check_status == "applied"
    assert result.hop_check_probabilities == [0.9]
    assert len(calls) == 1 and calls[0]


def test_checker_keeps_searching_until_threshold(tmp_path):
    answers = iter([0.2, 0.7])
    with _system(tmp_path, lambda q, p: next(answers), threshold=0.6) as system:
        result = system.hybrid_retriever.retrieve(QUESTION)
    assert result.hop_limit_used == 2
    assert result.hop_check_probabilities == [0.2, 0.7]


def test_checker_never_confident_ends_at_max_hops_without_extra_call(tmp_path):
    calls = []

    def unsure(question, passages):
        calls.append(1)
        return 0.1

    with _system(tmp_path, unsure) as system:
        result = system.hybrid_retriever.retrieve(QUESTION)
    assert result.hop_limit_used == 3
    assert len(calls) == 2  # no check after the last allowed hop


def test_unavailable_checker_falls_back_to_full_search(tmp_path):
    def down(question, passages):
        raise KevUnavailable("Kev request failed: URLError")

    with _system(tmp_path, None) as plain:
        expected = [c.chunk_id for c in plain.hybrid_retriever.retrieve(QUESTION).top_chunks]
    with _system(tmp_path / "b", down) as system:
        result = system.hybrid_retriever.retrieve(QUESTION)
    assert result.hop_check_status == "unavailable"
    assert result.hop_limit_used == 3
    assert sorted(c.chunk_id for c in result.top_chunks) == sorted(expected)


def test_other_checker_errors_are_not_swallowed(tmp_path):
    def broken(question, passages):
        raise RuntimeError("bug")

    with _system(tmp_path, broken) as system:
        with pytest.raises(RuntimeError):
            system.hybrid_retriever.retrieve(QUESTION)


@pytest.mark.parametrize("max_hops", [0, 4, True])
def test_max_hops_validation(tmp_path, max_hops):
    from src.retrieval import HybridRetriever
    with _system(tmp_path, None) as system:
        with pytest.raises(ValueError):
            HybridRetriever(system.graph_store, system.vector_store, system.embedding_provider, max_hops=max_hops)
