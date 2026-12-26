"""--extractor-model picks the extraction model separately from the answer model."""

import json

import src.llm_extraction
from evals import run_eval
from src.extraction import RuleBasedExtractor


class _Stats:
    def as_dict(self):
        return {"records_kept": 0}


def _fake_extractor(seen):
    class FakeExtractor(RuleBasedExtractor):
        def __init__(self, llm, model_label, cache_dir, cache_only=False):
            super().__init__()
            seen.append((llm.model, model_label))
            self.stats = _Stats()
    return FakeExtractor


def test_extractor_model_is_used_for_extraction(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(src.llm_extraction, "ValidatedLLMExtractor", _fake_extractor(seen))
    run_eval.main(["--smoke", "--extractor", "llm", "--extractor-model", "llama3.2:3b",
                   "--out-dir", str(tmp_path), "--run-name", "extmodel"])
    assert seen == [("llama3.2:3b", "ollama:llama3.2:3b")]
    record = json.loads((tmp_path / "runs" / "extmodel.json").read_text())
    assert record["extractor"] == "LLM (llama3.2:3b), validated and cached"
    assert record["answer_model"] is None


def test_extractor_llm_without_any_model_is_refused(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        run_eval.main(["--smoke", "--extractor", "llm", "--out-dir", str(tmp_path)])
