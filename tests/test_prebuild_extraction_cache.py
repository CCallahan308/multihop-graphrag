"""Pre-building the extraction cache in parallel, and reading it back cache-only."""

import http.server
import json
import threading

import pytest

from evals import prebuild_extraction_cache as prebuild
from src.llm_extraction import ValidatedLLMExtractor
from src.models import Chunk
from src.synthesis import OllamaProvider


def _record(qid, n):
    return {
        "id": qid,
        "question": f"Question {qid}?",
        "answer": "Answer",
        "paragraphs": [
            {"idx": i, "title": f"Title {qid} {i}", "paragraph_text": " ".join(f"Paragraph {i} of {qid}, sentence {n}, names Person {i}." for n in range(10)), "is_supporting": i == 0}
            for i in range(n)
        ],
        "question_decomposition": [{}, {}],
    }


@pytest.fixture
def dataset(tmp_path):
    data = tmp_path / "musique.jsonl"
    data.write_text("\n".join(json.dumps(_record(q, 3)) for q in ("q1", "q2", "q3")) + "\n", encoding="utf-8")
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"dev": ["q1"], "test": ["q2", "q3"]}), encoding="utf-8")
    return data, sample


@pytest.fixture
def ollama():
    """A stand-in Ollama server; fails the first call for each prompt when told to."""
    state = {"calls": 0, "fail_first": False, "seen": set(), "options": []}
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state["calls"] += 1
                state["options"].append(body.get("options", {}))
                first = body["prompt"] not in state["seen"]
                state["seen"].add(body["prompt"])
            if state["fail_first"] and first:
                self.send_response(500)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"response": '{"entities": [], "relationships": []}'}).encode())

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/api/generate"
    yield state
    server.shutdown()


def _args(dataset, cache_dir, url, *extra):
    data, sample = dataset
    return prebuild.parse_args(["--data-file", str(data), "--sample-file", str(sample), "--model", "m:1",
                                "--ollama-url", url, "--cache-dir", str(cache_dir), "--workers", "3", *extra])


def test_prebuild_caches_every_chunk_once(dataset, ollama, tmp_path):
    summary = prebuild.run(_args(dataset, tmp_path / "cache", ollama["url"]))
    assert summary["questions"] == 3
    assert summary["chunks"] == ollama["calls"] > 0
    assert summary["missing_after_run"] == 0
    assert all(o.get("num_predict") == 768 for o in ollama["options"])
    again = prebuild.run(_args(dataset, tmp_path / "cache", ollama["url"]))
    assert again["missing_after_run"] == 0
    assert ollama["calls"] == summary["chunks"]  # the second run was all cache hits


def test_failed_chunks_are_retried_once(dataset, ollama, tmp_path):
    ollama["fail_first"] = True
    summary = prebuild.run(_args(dataset, tmp_path / "cache", ollama["url"]))
    assert summary["failed_first_pass"] == summary["chunks"]
    assert summary["retried"] == summary["chunks"]
    assert summary["missing_after_run"] == 0


def test_deadline_stops_new_work_and_reports_it(dataset, ollama, tmp_path):
    summary = prebuild.run(_args(dataset, tmp_path / "cache", ollama["url"], "--max-minutes", "0.0000001"))
    assert summary["skipped_at_deadline"] + summary["cached_after_run"] == summary["chunks"]
    assert summary["missing_after_run"] == summary["chunks"] - summary["cached_after_run"]


def test_cache_only_never_calls_the_model(tmp_path):
    calls = []
    extractor = ValidatedLLMExtractor(lambda prompt: calls.append(prompt) or "{}", model_label="ollama:m:1",
                                      cache_dir=tmp_path, cache_only=True)
    result = extractor.extract(Chunk(chunk_id="c1", doc_id="d1", text="Ada Lovelace wrote notes.", token_count=5))
    assert calls == []
    assert extractor.stats.cache_misses == 1
    assert result is not None


def test_cache_only_needs_a_cache_dir():
    with pytest.raises(ValueError):
        ValidatedLLMExtractor(lambda prompt: "{}", model_label="ollama:m", cache_only=True)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_num_predict_validation(value):
    with pytest.raises(ValueError):
        OllamaProvider(model="m", num_predict=value)


@pytest.mark.parametrize("flags", [["--workers", "0"], ["--timeout", "0"], ["--ollama-url", "ftp://x"]])
def test_prebuild_argument_validation(dataset, tmp_path, flags):
    data, sample = dataset
    with pytest.raises(SystemExit):
        prebuild.parse_args(["--data-file", str(data), "--sample-file", str(sample), "--model", "m",
                             "--ollama-url", "http://127.0.0.1:1/api/generate", *flags])


def test_eval_reads_the_prebuilt_cache_without_calling_a_model(dataset, ollama, tmp_path):
    from evals import run_eval

    data, sample = dataset
    cache = tmp_path / "cache"
    summary = prebuild.run(_args(dataset, cache, ollama["url"]))
    calls_after_prebuild = ollama["calls"]
    run_eval.main(["--data-file", str(data), "--sample-file", str(sample), "--extractor", "llm",
                   "--extractor-model", "m:1", "--extraction-cache-only", "--cache-dir", str(cache),
                   "--out-dir", str(tmp_path / "out"), "--run-name", "cached"])
    record = json.loads((tmp_path / "out" / "runs" / "cached.json").read_text())
    stats = record["extraction_stats"]
    assert ollama["calls"] == calls_after_prebuild
    assert stats["cache_misses"] == 0
    assert 0 < stats["cache_hits"] == stats["chunks"] <= summary["chunks"]
