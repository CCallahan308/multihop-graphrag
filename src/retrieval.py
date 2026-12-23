"""Hybrid Graph-Plus-Vector Retrieval Engine and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import logging
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.embeddings import BaseEmbeddingProvider
from src.kev import KevUnavailable, validate_threshold
from src.models import Chunk, RetrievalResult, TraversalPath
from src.storage import KuzuGraphStore, LanceVectorStore

logger = logging.getLogger(__name__)


class QueryEntityExtractor:
    """Extracts entity mention spans from natural language multi-hop questions."""

    def __init__(self) -> None:
        # Match capitalized noun sequences, unicode letters, quoted substrings, or phrases with particles
        self._capitalized_pattern = re.compile(
            r"\b[A-Z\u00C0-\u024F][\w\u00C0-\u024F]*(?:\s+(?:du|de|la|le|of|the|and|in|at|van|von|da|di)\s+[A-Z\u00C0-\u024F][\w\u00C0-\u024F]*|\s+[A-Z\u00C0-\u024F][\w\u00C0-\u024F]*)*\b"
        )
        self._stop_mentions = {
            "Which", "What", "Who", "Where", "When", "Why", "How",
            "The", "A", "An", "In", "On", "At", "By", "For", "With",
            "Name", "Find", "Tell", "City", "Country", "Person", "Year",
        }

    def extract_mentions(self, query: str) -> List[str]:
        """Extract candidate seed entity mentions from question."""
        # 1. Quoted terms first
        quoted = re.findall(r"\"([^\"]+)\"|'([^']+)'", query)
        mentions = [q[0] or q[1] for q in quoted if (q[0] or q[1])]

        # 2. Capitalized token sequences
        matches = self._capitalized_pattern.findall(query)
        for m in matches:
            clean = m.strip()
            if clean not in self._stop_mentions and clean not in mentions and len(clean) > 1:
                mentions.append(clean)

        # 3. Fallback: if no mentions found, use significant non-stop query words
        if not mentions:
            words = [w for w in re.findall(r"\w+", query) if len(w) > 3 and w.capitalize() not in self._stop_mentions]
            if words:
                mentions.append(" ".join(words[:3]))

        return mentions


# How many chunks to score against the query when ranking graph candidates.
SIMILARITY_POOL = 200


def rank_by_similarity(chunk_ids: Iterable[str], similarity: Dict[str, float]) -> List[str]:
    """Order graph candidates for fusion: most similar to the query first.

    Traversal returns an unordered set; fusing it in set order gave graph chunks
    arbitrary ranks that changed between runs. Chunks outside the similarity
    pool go last, ordered by ID so the result is deterministic.
    """
    return sorted(chunk_ids, key=lambda cid: (cid not in similarity, -similarity.get(cid, 0.0), cid))


class HybridRetriever:
    """Hybrid Graph-Plus-Vector Retrieval engine with Reciprocal Rank Fusion."""

    def __init__(
        self,
        graph_store: KuzuGraphStore,
        vector_store: LanceVectorStore,
        embedding_provider: BaseEmbeddingProvider,
        rrf_k: int = 60,
        hop_checker: Optional[Callable[[str, Sequence[str]], float]] = None,
        hop_threshold: float = 0.5,
        max_hops: int = 3,
    ) -> None:
        if isinstance(max_hops, bool) or not isinstance(max_hops, int) or not 1 <= max_hops <= 3:
            raise ValueError("max_hops must be an integer from 1 to 3")
        self.graph_store = graph_store
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.rrf_k = rrf_k
        self.query_extractor = QueryEntityExtractor()
        # Optional stop check: called with the question and the current top
        # passages after each hop; must raise KevUnavailable when it cannot answer.
        self.hop_checker = hop_checker
        self.hop_threshold = validate_threshold(hop_threshold)
        self.max_hops = max_hops

    def extract_and_link_seeds(self, query: str, top_k_seeds: int = 3) -> List[str]:
        """Step 1 & 2: Extract query mentions and link to seed entities via hybrid lexical and dense matching."""
        mentions = self.query_extractor.extract_mentions(query)
        if not mentions:
            return []

        seed_candidates: Dict[str, float] = {}
        for mention in mentions:
            # 1. Exact or case-insensitive lexical matching in graph store
            try:
                res_lex = self.graph_store.conn.execute(
                    "MATCH (e:Entity) WHERE lower(e.name) = lower($m) RETURN e.name LIMIT 1;",
                    {"m": mention},
                )
                if res_lex.has_next():
                    matched_name = str(res_lex.get_next()[0])
                    seed_candidates[matched_name] = max(seed_candidates.get(matched_name, 0.0), 2.0)
            except Exception:
                pass

            # 2. Dense semantic similarity matching via LanceDB
            mention_vec = self.embedding_provider.embed_query(mention)
            matched = self.vector_store.search_entities(mention_vec, top_k=top_k_seeds)
            for name, score in matched:
                if name.lower() == mention.lower():
                    score = 2.0
                elif mention.lower() in name.lower() or name.lower() in mention.lower():
                    score = max(score, 1.5)
                if name not in seed_candidates or score > seed_candidates[name]:
                    seed_candidates[name] = score

        # Sort candidate seeds by match score descending
        sorted_seeds = sorted(seed_candidates.items(), key=lambda x: x[1], reverse=True)
        # Prioritize strong lexical/substring matches over distant vector approximations
        strong_matches = [name for name, score in sorted_seeds if score >= 1.5]
        if strong_matches:
            return strong_matches[:top_k_seeds]
        return [name for name, _ in sorted_seeds[:top_k_seeds]]

    def compute_rrf(
        self,
        graph_chunk_ids: Sequence[str],
        vector_chunk_ids: Sequence[str],
        top_k: int = 5,
    ) -> Tuple[List[str], Dict[str, float]]:
        """Step 5: Compute Reciprocal Rank Fusion scores across graph and vector rank lists."""
        rrf_scores: Dict[str, float] = {}

        # 1-based ranks for graph retrieval list
        for rank, cid in enumerate(graph_chunk_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank))

        # 1-based ranks for vector retrieval list
        for rank, cid in enumerate(vector_chunk_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank))

        # Sort descending by fused score
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        top_cids = [cid for cid, _ in sorted_chunks[:top_k]]
        return top_cids, rrf_scores

    def _fused_chunks(
        self, graph_chunk_ids: Sequence[str], vector_chunk_ids: Sequence[str]
    ) -> Tuple[List[Chunk], Dict[str, float]]:
        top_cids, fused_scores = self.compute_rrf(
            graph_chunk_ids=graph_chunk_ids,
            vector_chunk_ids=vector_chunk_ids,
            top_k=5,
        )
        top_chunks: List[Chunk] = []
        for cid in top_cids:
            chunk = self.graph_store.get_chunk_by_id(cid)
            if chunk:
                top_chunks.append(chunk)
        return top_chunks, fused_scores

    def retrieve(self, query: str) -> RetrievalResult:
        """Execute full 6-step hybrid retrieval pipeline.

        Without a hop checker the graph is searched to ``max_hops`` at once.
        With one, the search deepens a hop at a time and stops as soon as the
        checker's probability reaches ``hop_threshold``. If the checker is
        unavailable the fixed-depth search is used and the result says so.
        """
        # 1. Query Entity Extraction & Seed Linking (Top-3 seed entities)
        seed_names = self.extract_and_link_seeds(query, top_k_seeds=3)

        # 2. Dense Semantic Retrieval (Top-10 chunks Rv), shared by every hop
        query_vector = self.embedding_provider.embed_query(query)
        similarity_pool = self.vector_store.search_chunks(query_vector, top_k=SIMILARITY_POOL)
        vector_chunk_ids = [cid for cid, _ in similarity_pool[:10]]
        similarity = {cid: score for cid, score in similarity_pool}

        status = "off"
        probabilities: List[float] = []
        depths = [self.max_hops] if self.hop_checker is None else list(range(1, self.max_hops + 1))
        for depth in depths:
            # 3. Graph traversal to this depth (paths and candidate chunks Rg)
            subgraph_paths, graph_chunks_set = self.graph_store.traverse_paths(
                seed_names, min_weight=0.70, max_hops=depth, limit=20,
            )
            graph_chunk_ids = rank_by_similarity(graph_chunks_set, similarity)
            # 4. Reciprocal Rank Fusion (RRF) -> Top-5 chunks
            top_chunks, fused_scores = self._fused_chunks(graph_chunk_ids, vector_chunk_ids)
            hop_limit_used = depth
            if self.hop_checker is None or depth == self.max_hops:
                break
            try:
                probability = float(self.hop_checker(query, [c.text for c in top_chunks]))
            except KevUnavailable as error:
                logger.warning("Hop check unavailable, searching to %d hops: %s", self.max_hops, error)
                status = "unavailable"
                subgraph_paths, graph_chunks_set = self.graph_store.traverse_paths(
                    seed_names, min_weight=0.70, max_hops=self.max_hops, limit=20,
                )
                graph_chunk_ids = rank_by_similarity(graph_chunks_set, similarity)
                top_chunks, fused_scores = self._fused_chunks(graph_chunk_ids, vector_chunk_ids)
                hop_limit_used = self.max_hops
                break
            status = "applied"
            probabilities.append(probability)
            if probability >= self.hop_threshold:
                break

        return RetrievalResult(
            query=query,
            top_chunks=top_chunks,
            subgraph_paths=subgraph_paths,
            graph_chunk_ids=graph_chunk_ids,
            vector_chunk_ids=vector_chunk_ids,
            fused_scores=fused_scores,
            hop_limit_used=hop_limit_used,
            hop_check_status=status,
            hop_check_probabilities=probabilities,
        )

    @staticmethod
    def linearize_context(result: RetrievalResult) -> str:
        """Step 6: Context Linearization into structured triples and cited passages."""
        parts: List[str] = []

        # 1. Linearized graph triples
        if result.subgraph_paths:
            parts.append("### Structured Relational Paths:")
            for p in result.subgraph_paths:
                triple_1 = f"({p.seed}) -[:{p.predicate_1}]-> ({p.bridge})"
                triple_2 = f"({p.bridge}) -[:{p.predicate_2}]-> ({p.target})"
                parts.append(f"- {triple_1} AND {triple_2}")
            parts.append("")

        # 2. Retrieved text chunks
        parts.append("### Retrieved Passages:")
        for chunk in result.top_chunks:
            title = f" [{chunk.doc_title}]" if chunk.doc_title else ""
            parts.append(f"[Chunk ID: {chunk.chunk_id}]{title}\n{chunk.text}\n")

        return "\n".join(parts)
