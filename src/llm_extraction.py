"""Schema-validated, disk-cached LLM extraction.

``ValidatedLLMExtractor`` asks a model (for example ``OllamaProvider``) for
entities and relationships as JSON, validates every record on its own, keeps
the valid ones and counts the rest. Results are cached on disk keyed by chunk
ID, model label and prompt version, so a rerun of the same corpus makes no
model calls and gives the same graph.

Failure policy: a model error or unparseable reply counts as a failed chunk
and falls back to the rule-based extractor; it is never cached, so a later
run retries it. The counters in ``stats`` make the run's data quality visible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

from pydantic import ValidationError

from src.extraction import RuleBasedExtractor, build_extraction_prompt
from src.models import Chunk, Entity, ExtractionResult, Relationship

logger = logging.getLogger(__name__)

PROMPT_VERSION = "extract-v1"
MAX_RECORDS_PER_KIND = 50
_SAFE_KEY = re.compile(r"[^A-Za-z0-9_.-]")


@dataclass
class ExtractionStats:
    chunks: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    model_calls: int = 0
    failed_chunks: int = 0
    entities_kept: int = 0
    entities_rejected: int = 0
    relationships_kept: int = 0
    relationships_rejected: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _first_json_object(raw: str) -> Optional[dict]:
    """Return the first decodable JSON object in a model reply, or None."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            value, _ = decoder.raw_decode(raw, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def validate_payload(payload: dict) -> tuple[ExtractionResult, int, int]:
    """Keep valid records; return the result and counts of rejected entities and relationships.

    A relationship is also rejected when either endpoint is not a kept entity,
    because an edge to an unknown node cannot be linked to a passage.
    """
    raw_entities = payload.get("entities", [])
    raw_relationships = payload.get("relationships", [])
    if not isinstance(raw_entities, list):
        raw_entities = []
    if not isinstance(raw_relationships, list):
        raw_relationships = []

    entities: list[Entity] = []
    rejected_entities = max(0, len(raw_entities) - MAX_RECORDS_PER_KIND)
    for record in raw_entities[:MAX_RECORDS_PER_KIND]:
        try:
            entity = Entity.model_validate(record)
        except ValidationError:
            rejected_entities += 1
            continue
        if not entity.name.strip():
            rejected_entities += 1
            continue
        entities.append(entity)

    names = {e.name.strip().lower() for e in entities}
    relationships: list[Relationship] = []
    rejected_relationships = max(0, len(raw_relationships) - MAX_RECORDS_PER_KIND)
    for record in raw_relationships[:MAX_RECORDS_PER_KIND]:
        try:
            rel = Relationship.model_validate(record)
        except ValidationError:
            rejected_relationships += 1
            continue
        if (
            not rel.predicate.strip()
            or rel.source_entity.strip().lower() not in names
            or rel.target_entity.strip().lower() not in names
        ):
            rejected_relationships += 1
            continue
        relationships.append(rel)

    return ExtractionResult(entities=entities, relationships=relationships), rejected_entities, rejected_relationships


class ValidatedLLMExtractor:
    """LLM extraction with per-record validation, rejection counts and a disk cache."""

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        model_label: str,
        cache_dir: Optional[Path] = None,
        fallback_extractor: Optional[RuleBasedExtractor] = None,
        cache_only: bool = False,
    ) -> None:
        if not model_label.strip():
            raise ValueError("model_label is required so cached results stay tied to one model")
        self.llm_callable = llm_callable
        self.model_label = model_label
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.fallback_extractor = fallback_extractor or RuleBasedExtractor()
        self.stats = ExtractionStats()
        # With cache_only, a chunk missing from the cache uses the fallback extractor
        # instead of calling the model; such chunks are counted as cache_misses.
        if cache_only and cache_dir is None:
            raise ValueError("cache_only needs a cache_dir")
        self.cache_only = cache_only
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, chunk: Chunk) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        text_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:16]
        model = _SAFE_KEY.sub("_", self.model_label)
        return self.cache_dir / f"{PROMPT_VERSION}__{model}__{_SAFE_KEY.sub('_', chunk.chunk_id)}__{text_hash}.json"

    def extract(self, chunk: Chunk) -> ExtractionResult:
        self.stats.chunks += 1
        cache_path = self._cache_path(chunk)
        if cache_path is not None and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                result = ExtractionResult.model_validate(cached["result"])
                self.stats.cache_hits += 1
                self.stats.entities_kept += len(result.entities)
                self.stats.relationships_kept += len(result.relationships)
                self.stats.entities_rejected += int(cached.get("entities_rejected", 0))
                self.stats.relationships_rejected += int(cached.get("relationships_rejected", 0))
                return result
            except (OSError, ValueError, KeyError, TypeError, ValidationError):
                logger.warning("Ignoring unreadable extraction cache file %s", cache_path.name)

        if self.cache_only:
            self.stats.cache_misses += 1
            return self.fallback_extractor.extract(chunk)

        self.stats.model_calls += 1
        try:
            raw = self.llm_callable(build_extraction_prompt(chunk.text))
        except Exception as error:  # model adapters raise many transport errors
            logger.warning("LLM extraction failed for chunk %s: %s", chunk.chunk_id, type(error).__name__)
            self.stats.failed_chunks += 1
            return self.fallback_extractor.extract(chunk)

        payload = _first_json_object(str(raw))
        if payload is None:
            self.stats.failed_chunks += 1
            return self.fallback_extractor.extract(chunk)

        result, rejected_entities, rejected_relationships = validate_payload(payload)
        self.stats.entities_kept += len(result.entities)
        self.stats.relationships_kept += len(result.relationships)
        self.stats.entities_rejected += rejected_entities
        self.stats.relationships_rejected += rejected_relationships
        if cache_path is not None:
            cache_path.write_text(json.dumps({
                "chunk_id": chunk.chunk_id,
                "model": self.model_label,
                "prompt_version": PROMPT_VERSION,
                "entities_rejected": rejected_entities,
                "relationships_rejected": rejected_relationships,
                "result": result.model_dump(),
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return result
