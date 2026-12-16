"""Sort wrong answers into the stage that failed first.

Categories, checked in this order:

* ``answer_error``: every supporting passage was retrieved, the answer is still wrong.
* ``extraction_miss``: a supporting passage has no extracted entity, so the graph cannot reach it.
* ``linking_miss``: no question mention linked to an entity in any supporting passage.
* ``wrong_path``: the graph had the passages and a seed, but traversal and fusion ranked others higher.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

CATEGORIES = ("extraction_miss", "linking_miss", "wrong_path", "answer_error")


def classify(
    all_support_retrieved: bool,
    gold_entity_counts: Sequence[int],
    seeds: Sequence[str],
    seed_reaches_gold: bool,
) -> str:
    if all_support_retrieved:
        return "answer_error"
    if any(count == 0 for count in gold_entity_counts):
        return "extraction_miss"
    if not seeds or not seed_reaches_gold:
        return "linking_miss"
    return "wrong_path"


def graph_evidence(system, question: str, gold_chunk_ids: Sequence[str]) -> Dict:
    """Read what the graph knew about a question's supporting passages."""
    conn = system.graph_store.conn
    counts: List[int] = []
    for cid in gold_chunk_ids:
        result = conn.execute(
            "MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) WHERE c.chunk_id = $cid RETURN count(e);",
            {"cid": cid},
        )
        counts.append(int(result.get_next()[0]) if result.has_next() else 0)
    seeds = system.hybrid_retriever.extract_and_link_seeds(question, top_k_seeds=3)
    reaches = False
    if seeds and gold_chunk_ids:
        result = conn.execute(
            "MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk) WHERE e.name IN $seeds AND c.chunk_id IN $gold "
            "RETURN count(*);",
            {"seeds": list(seeds), "gold": list(gold_chunk_ids)},
        )
        reaches = result.has_next() and int(result.get_next()[0]) > 0
    return {"gold_entity_counts": counts, "seeds": list(seeds), "seed_reaches_gold": reaches}


def render_markdown(run_name: str, config: str, failures: Sequence[Dict], shown: int = 20) -> str:
    totals = {name: sum(1 for f in failures if f["category"] == name) for name in CATEGORIES}
    lines = [
        f"# Error analysis: {run_name}",
        "",
        f"Configuration: `{config}`. Wrong answers on the test split: {len(failures)}.",
        "",
        "| Category | Count |",
        "| :--- | ---: |",
    ]
    lines += [f"| {name.replace('_', ' ')} | {totals[name]} |" for name in CATEGORIES]
    lines += ["", f"First {min(shown, len(failures))} failures:", "",
              "| Question ID | Hops | Category | Gold | Predicted |", "| :--- | ---: | :--- | :--- | :--- |"]
    for f in failures[:shown]:
        gold = str(f["gold_answer"]).replace("|", "/")
        predicted = (str(f["predicted_answer"]) or "(empty)").replace("|", "/")
        lines.append(f"| {f['sample_id']} | {f['hop_count']} | {f['category'].replace('_', ' ')} | {gold} | {predicted} |")
    return "\n".join(lines) + "\n"
