"""Validated, cached LLM extraction."""

import json

import pytest

from src.llm_extraction import ValidatedLLMExtractor, validate_payload, _first_json_object
from src.models import Chunk

CHUNK = Chunk(chunk_id="abc123", text="Michael Faraday studied at the Royal Institution in London.")
GOOD = {
    "entities": [
        {"name": "Michael Faraday", "type": "Person"},
        {"name": "Royal Institution", "type": "Organization"},
        {"name": "", "type": "Person"},
        {"name": "London", "type": "Planet"},
    ],
    "relationships": [
        {"source_entity": "Michael Faraday", "target_entity": "Royal Institution", "predicate": "STUDIED_AT", "confidence": 0.9},
        {"source_entity": "Michael Faraday", "target_entity": "London", "predicate": "LIVED_IN"},
        {"source_entity": "Michael Faraday", "target_entity": "Royal Institution", "predicate": "X", "confidence": 3},
        "not a record",
    ],
}


class Model:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_validate_payload_keeps_valid_records_and_counts_rejects():
    result, bad_entities, bad_relationships = validate_payload(GOOD)
    assert [e.name for e in result.entities] == ["Michael Faraday", "Royal Institution"]
    assert [r.predicate for r in result.relationships] == ["STUDIED_AT"]
    assert bad_entities == 2  # empty name, invalid type
    assert bad_relationships == 3  # unknown endpoint, confidence out of range, not an object


def test_validate_payload_tolerates_wrong_shapes():
    result, bad_entities, bad_relationships = validate_payload({"entities": "x", "relationships": None})
    assert result.entities == [] and result.relationships == []
    assert (bad_entities, bad_relationships) == (0, 0)


def test_first_json_object_skips_prose_and_broken_braces():
    assert _first_json_object('Sure! {not json} then {"entities": []} trailing') == {"entities": []}
    assert _first_json_object("no json here") is None


def test_extract_uses_cache_on_second_run(tmp_path):
    model = Model("Here you go:\n" + json.dumps(GOOD))
    first = ValidatedLLMExtractor(model, model_label="ollama:test", cache_dir=tmp_path)
    result = first.extract(CHUNK)
    assert model.calls == 1
    assert first.stats.entities_kept == 2 and first.stats.entities_rejected == 2

    second = ValidatedLLMExtractor(model, model_label="ollama:test", cache_dir=tmp_path)
    again = second.extract(CHUNK)
    assert model.calls == 1
    assert second.stats.cache_hits == 1 and second.stats.model_calls == 0
    assert second.stats.relationships_rejected == 3
    assert again == result


def test_cache_is_keyed_by_model_and_text(tmp_path):
    model = Model(json.dumps(GOOD))
    ValidatedLLMExtractor(model, model_label="a", cache_dir=tmp_path).extract(CHUNK)
    ValidatedLLMExtractor(model, model_label="b", cache_dir=tmp_path).extract(CHUNK)
    changed = Chunk(chunk_id=CHUNK.chunk_id, text=CHUNK.text + " Later he lectured there.")
    ValidatedLLMExtractor(model, model_label="a", cache_dir=tmp_path).extract(changed)
    assert model.calls == 3
    assert len(list(tmp_path.glob("*.json"))) == 3


@pytest.mark.parametrize("reply", [ConnectionError("down"), "no json at all"])
def test_failures_fall_back_and_are_not_cached(tmp_path, reply):
    model = Model(reply)
    extractor = ValidatedLLMExtractor(model, model_label="m", cache_dir=tmp_path)
    result = extractor.extract(CHUNK)
    assert extractor.stats.failed_chunks == 1
    assert any(e.name == "Michael Faraday" for e in result.entities)  # rule-based fallback
    assert list(tmp_path.glob("*.json")) == []


def test_unreadable_cache_file_is_ignored(tmp_path):
    model = Model(json.dumps(GOOD))
    extractor = ValidatedLLMExtractor(model, model_label="m", cache_dir=tmp_path)
    extractor.extract(CHUNK)
    for path in tmp_path.glob("*.json"):
        path.write_text("{broken", encoding="utf-8")
    fresh = ValidatedLLMExtractor(model, model_label="m", cache_dir=tmp_path)
    fresh.extract(CHUNK)
    assert model.calls == 2


def test_model_label_required():
    with pytest.raises(ValueError):
        ValidatedLLMExtractor(Model("{}"), model_label="  ")


def test_prompt_contains_passage_and_keeps_json_examples():
    from src.extraction import build_extraction_prompt
    prompt = build_extraction_prompt("Ada {Lovelace} wrote notes.")
    assert "Ada {Lovelace} wrote notes." in prompt
    assert '"entities"' in prompt and "{text}" not in prompt


def test_existing_llm_extractor_now_reaches_the_model():
    from src.extraction import LLMEntityRelationshipExtractor
    model = Model(json.dumps(GOOD))
    LLMEntityRelationshipExtractor(llm_callable=model).extract(CHUNK)
    assert model.calls == 1
