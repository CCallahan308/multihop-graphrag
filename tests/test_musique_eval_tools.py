"""Sampler, threshold choice, error categories and summary for the MuSiQue eval."""

import json

import pytest

from evals.error_analysis import CATEGORIES, classify, render_markdown
from evals.run_eval import choose_threshold, parse_args, percentile, write_summary
from evals.sample_musique import draw_sample, hop_count, read_records


def _records(n2=60, n3=30, n4=10):
    rows = []
    for hops, n in ((2, n2), (3, n3), (4, n4)):
        rows += [{"id": f"{hops}hop1__{i}", "answerable": True} for i in range(n)]
    rows.append({"id": "2hop1__unanswerable", "answerable": False})
    rows.append({"id": "5hop__odd", "answerable": True})
    return rows


def test_hop_count_from_id_and_decomposition():
    assert hop_count({"id": "3hop2__1_2_3"}) == 3
    assert hop_count({"id": "x", "question_decomposition": [1, 2]}) == 2
    assert hop_count({"id": "x"}) == 0


def test_sample_is_deterministic_stratified_and_disjoint():
    a = draw_sample(_records(), total=50, dev=10, seed=7)
    b = draw_sample(list(reversed(_records())), total=50, dev=10, seed=7)
    assert a == b
    assert len(a["dev"]) == 10 and len(a["test"]) == 40
    assert not set(a["dev"]) & set(a["test"])
    totals = {h: a["hop_counts"]["dev"][h] + a["hop_counts"]["test"][h] for h in ("2", "3", "4")}
    assert totals == {"2": 30, "3": 15, "4": 5}
    assert "2hop1__unanswerable" not in a["dev"] + a["test"]


def test_sample_errors():
    with pytest.raises(ValueError):
        draw_sample(_records(2, 2, 2), total=50, dev=10)
    with pytest.raises(ValueError):
        draw_sample(_records(), total=50, dev=50)
    duplicated = _records() + [{"id": "2hop1__0"}]
    with pytest.raises(ValueError):
        draw_sample(duplicated, total=50, dev=10)


def test_read_records_reports_bad_lines(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "2hop__1"}\n\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_records(path)
    path.write_text('{"question": "no id"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        read_records(path)


def _dev_row(recall, p1, p2):
    return {"recall_at_depth": {1: recall[0], 2: recall[1], 3: recall[2]}, "kev_p": {1: p1, 2: p2}}


def test_choose_threshold_prefers_fewest_hops_without_losing_recall():
    rows = [_dev_row((1.0, 1.0, 1.0), 0.95, 0.95), _dev_row((0.0, 1.0, 1.0), 0.45, 0.85)]
    threshold, sweep = choose_threshold(rows)
    assert threshold == 0.8  # 0.3 and 0.4 stop the second question too early
    by_t = {round(s["threshold"], 1): s for s in sweep}
    assert by_t[0.3]["dev_all_support_recall"] == 0.5
    assert by_t[0.8]["dev_avg_hops"] == 1.5


def test_choose_threshold_falls_back_to_full_depth_when_kev_never_helps():
    rows = [_dev_row((0.0, 0.0, 1.0), 0.0, 0.0)] * 3
    threshold, sweep = choose_threshold(rows)
    assert threshold == 0.9
    assert all(s["dev_avg_hops"] == 3 for s in sweep)
    assert choose_threshold([]) == (None, [])


def test_percentile():
    assert percentile([], 0.5) is None
    assert percentile([5, 1, 3], 0.5) == 3
    assert percentile([1, 2, 3, 4], 0.95) == 4


@pytest.mark.parametrize("args,expected", [
    ((True, [3, 0], ["a"], True), "answer_error"),
    ((False, [3, 0], ["a"], True), "extraction_miss"),
    ((False, [3, 2], [], False), "linking_miss"),
    ((False, [3, 2], ["a"], False), "linking_miss"),
    ((False, [3, 2], ["a"], True), "wrong_path"),
])
def test_classify(args, expected):
    assert classify(*args) == expected


def test_render_markdown_counts_and_escapes():
    failures = [{"sample_id": "q1", "hop_count": 2, "category": "wrong_path", "gold_answer": "a|b", "predicted_answer": ""}]
    text = render_markdown("smoke", "graph_fixed", failures)
    assert "| wrong path | 1 |" in text
    assert "a/b" in text and "(empty)" in text
    assert all(f"| {c.replace('_', ' ')} |" in text for c in CATEGORIES)


def test_summary_marks_missing_rows_not_yet_run(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    metrics = {"all_support_recall": 1.0, "support_passage_recall": 1.0, "mrr_at_5": 0.5, "exact_match": 0.0,
               "token_f1": 0.25, "avg_hops": 3.0, "kev_calls_per_query": 0.0, "llm_calls_per_query": 0.0,
               "latency_p50_ms": 12.0}
    (runs / "smoke.json").write_text(json.dumps({
        "run_name": "smoke", "dataset": "Synthetic smoke set (3 questions)", "test_questions": 3, "dev_questions": 0,
        "embedding": "hash", "extractor": "rule", "kev_threshold": None, "metrics": {"vector_only": metrics},
        "error_analysis_config": "graph_fixed", "error_categories": {c: 0 for c in CATEGORIES},
    }), encoding="utf-8")
    text = write_summary(tmp_path).read_text(encoding="utf-8")
    assert "MuSiQue: not yet run" in text
    assert "| Vector only | 100.0% |" in text or "100.0%" in text
    assert text.count("not yet run") >= 9
    assert "Kev threshold: not yet run" in text


def test_parse_args_validation(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["--smoke", "--limit", "-1"])
    with pytest.raises(SystemExit):
        parse_args(["--smoke", "--kev-threshold", "2"])
    with pytest.raises(SystemExit):
        parse_args(["--smoke", "--run-name", "../x"])
    with pytest.raises(SystemExit):
        parse_args(["--data-file", str(tmp_path / "missing.jsonl")])
    assert parse_args(["--smoke"]).embedding == "hash"
