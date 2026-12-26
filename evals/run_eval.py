"""Compare vector-only and graph-plus-vector retrieval on MuSiQue.

Each question gets its own fresh Kuzu and LanceDB store holding only that
question's paragraphs, as MuSiQue intends. Five configurations run on the
same questions:

    vector_only          dense retrieval, heuristic answer
    graph_fixed          graph plus vector, 3 hops, heuristic answer
    graph_kev_stop       graph plus vector, Kev hop check, heuristic answer
    graph_fixed_llm      graph_fixed with Ollama answers
    graph_kev_stop_llm   graph_kev_stop with Ollama answers

Kev rows need ``--kev-url``; LLM rows need ``--ollama-model``. Rows that did
not run are written as "not yet run", never estimated. The Kev threshold is
chosen on the dev split only; metrics are reported on the test split.

    python -m evals.run_eval --data-file musique_ans_v1.0_dev.jsonl --sample-file evals/musique_sample.json
    python -m evals.run_eval --smoke          # built-in 3 synthetic questions, harness check only
    python -m evals.run_eval --summary-only   # rebuild results/musique/summary.md from committed runs
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_OUT = ROOT / "results" / "musique"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
RECALL_TOLERANCE = 0.01
STORE_BUFFER_POOL_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class Config:
    name: str
    retrieval: str  # vector | graph | graph_kev
    answers: str  # heuristic | llm


CONFIGS = (
    Config("vector_only", "vector", "heuristic"),
    Config("graph_fixed", "graph", "heuristic"),
    Config("graph_kev_stop", "graph_kev", "heuristic"),
    Config("graph_fixed_llm", "graph", "llm"),
    Config("graph_kev_stop_llm", "graph_kev", "llm"),
)
LABELS = {
    "vector_only": "Vector only",
    "graph_fixed": "Graph + vector, 3 hops",
    "graph_kev_stop": "Graph + vector, Kev stop",
    "graph_fixed_llm": "Graph + vector, 3 hops, LLM answer",
    "graph_kev_stop_llm": "Graph + vector, Kev stop, LLM answer",
}


class Timed:
    """Wrap a model callable to count calls, failures and seconds spent."""

    def __init__(self, fn: Callable) -> None:
        self.fn = fn
        self.calls = 0
        self.failures = 0
        self.seconds = 0.0

    def __call__(self, *args):
        self.calls += 1
        start = time.perf_counter()
        try:
            return self.fn(*args)
        except Exception:
            self.failures += 1
            raise
        finally:
            self.seconds += time.perf_counter() - start


def load_questions(args) -> Tuple[str, Dict[str, list], List, Dict[str, str]]:
    """Return (dataset label, docs by sample id, samples, split by sample id)."""
    from src.dataset import MuSiQueDatasetParser

    parser = MuSiQueDatasetParser()
    docs_by_sample: Dict[str, list] = {}
    samples = []
    split: Dict[str, str] = {}
    if args.smoke:
        docs, mock_samples = MuSiQueDatasetParser.create_mock_musique_benchmark()
        for sample in mock_samples:
            docs_by_sample[sample.sample_id] = [d for d in docs if d.doc_id.startswith(f"{sample.sample_id}_p")]
            samples.append(sample)
            split[sample.sample_id] = "test"
        return "Built-in synthetic smoke test (3 questions)", docs_by_sample, samples, split

    sample_ids = json.loads(args.sample_file.read_text(encoding="utf-8"))
    for name in ("dev", "test"):
        for qid in sample_ids[name]:
            split[str(qid)] = name
    with args.data_file.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if str(record.get("id")) not in split:
                continue
            docs, _, sample = parser.parse_musique_record(record)
            docs_by_sample[sample.sample_id] = docs
            samples.append(sample)
    missing = set(split) - set(docs_by_sample)
    if missing:
        raise SystemExit(f"{len(missing)} sampled IDs are not in {args.data_file.name}; check the file and sample")
    if args.limit:
        keep = {s.sample_id for s in samples if split[s.sample_id] == "dev"}
        keep = set(sorted(keep)[: args.limit]) | set(sorted(s.sample_id for s in samples if split[s.sample_id] == "test")[: args.limit])
        samples = [s for s in samples if s.sample_id in keep]
    return f"MuSiQue answerable validation ({args.data_file.name})", docs_by_sample, samples, split


def build_embedder(name: str):
    from src.embeddings import HashProjectionEmbedding, SentenceTransformerEmbedding

    if name == "hash":
        return HashProjectionEmbedding(dimension=384), "Hash projection, 384 dimensions"
    embedder = SentenceTransformerEmbedding(model_name="BAAI/bge-small-en-v1.5")
    if embedder._fallback_provider is not None and embedder._model is None:
        raise SystemExit("bge-small could not load; refusing to report hash vectors under its name")
    return embedder, "BAAI/bge-small-en-v1.5"


def score(sample, result, answer: str) -> Dict:
    from src.evaluation import MetricCalculator as M

    retrieved = [c.chunk_id for c in result.top_chunks]
    gold = sample.gold_chunk_ids
    found = sum(1 for g in set(gold) if g in set(retrieved))
    return {
        "all_support_recall": M.compute_multi_hop_recall(retrieved, gold),
        "support_passage_recall": found / len(set(gold)) if gold else 1.0,
        "mrr_at_5": M.compute_mrr_at_k(retrieved, gold, k=5),
        "exact_match": M.compute_exact_match(answer, sample.gold_answer),
        "token_f1": M.compute_token_f1(answer, sample.gold_answer),
        "retrieved_chunks": retrieved,
    }


def choose_threshold(dev_rows: Sequence[Dict]) -> Tuple[Optional[float], List[Dict]]:
    """Pick the threshold with the fewest average hops whose dev recall stays
    within RECALL_TOLERANCE of fixed 3-hop recall. Ties go to the higher threshold."""
    if not dev_rows:
        return None, []
    full = statistics.fmean(row["recall_at_depth"][3] for row in dev_rows)
    sweep = []
    for threshold in THRESHOLDS:
        depths = []
        recalls = []
        for row in dev_rows:
            depth = 3
            for d, p in ((1, row["kev_p"][1]), (2, row["kev_p"][2])):
                if p >= threshold:
                    depth = d
                    break
            depths.append(depth)
            recalls.append(row["recall_at_depth"][depth])
        sweep.append({"threshold": threshold, "dev_all_support_recall": statistics.fmean(recalls),
                      "dev_avg_hops": statistics.fmean(depths), "dev_fixed_3_hop_recall": full})
    eligible = [s for s in sweep if s["dev_all_support_recall"] >= full - RECALL_TOLERANCE]
    best = min(eligible, key=lambda s: (s["dev_avg_hops"], -s["threshold"]))
    return best["threshold"], sweep


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[index]


def run(args) -> Path:
    from src.kev import KevClient, KevSettings, KevUnavailable
    from src.llm_extraction import ValidatedLLMExtractor
    from src.pipeline import MultiHopGraphRAGSystem
    from src.synthesis import OllamaProvider, SynthesisGenerator
    from evals.error_analysis import classify, graph_evidence, render_markdown

    dataset_label, docs_by_sample, samples, split = load_questions(args)
    embedder, embedding_label = build_embedder(args.embedding)

    kev = Timed(KevClient(KevSettings(url=args.kev_url.rstrip("/"), timeout_s=args.kev_timeout)).evidence_answers) if args.kev_url else None
    ollama = Timed(OllamaProvider(model=args.ollama_model, endpoint=args.ollama_url, timeout=args.ollama_timeout)) if args.ollama_model else None
    extractor = None
    extractor_label = "Rule-based"
    if args.extractor == "llm":
        extraction_model = args.extractor_model or args.ollama_model
        if extraction_model is None:
            raise SystemExit("--extractor llm needs --extractor-model or --ollama-model")
        # A separate client keeps extraction calls out of the answer-call counts.
        extraction_llm = OllamaProvider(model=extraction_model, endpoint=args.ollama_url,
                                        timeout=args.extractor_timeout or args.ollama_timeout,
                                        num_predict=args.extractor_num_predict)
        extractor = ValidatedLLMExtractor(extraction_llm, model_label=f"ollama:{extraction_model}", cache_dir=args.cache_dir,
                                          cache_only=args.extraction_cache_only)
        extractor_label = f"LLM ({extraction_model}), validated and cached"
        if args.extraction_cache_only:
            extractor_label += "; passages missing from the cache used rule-based extraction"

    active = [c for c in CONFIGS if (c.retrieval != "graph_kev" or kev) and (c.answers != "llm" or ollama)]
    heuristic = SynthesisGenerator()
    llm_generator = SynthesisGenerator(llm_callable=ollama) if ollama else None

    # Dev pass: recall at each depth and Kev probabilities, for threshold choice.
    dev_rows: List[Dict] = []
    per_question: List[Dict] = []
    threshold: Optional[float] = args.kev_threshold
    ordered = sorted(samples, key=lambda s: (split[s.sample_id] != "dev", s.sample_id))

    def build(sample):
        tmp = tempfile.TemporaryDirectory()
        # One small store per question: cap Kuzu's buffer pool, whose default is most of the
        # machine's RAM per database, so hundreds of stores do not exhaust memory.
        system = MultiHopGraphRAGSystem(storage_dir=str(Path(tmp.name) / "store"), embedding_provider=embedder,
                                        clean_start=True, extractor=extractor,
                                        buffer_pool_size=STORE_BUFFER_POOL_BYTES)
        chunks = system.ingest_documents(docs_by_sample[sample.sample_id])
        system.extract_and_index_knowledge(chunks)
        return tmp, system

    dev_kev_failures = 0
    for sample in ordered:
        # The dev pass only serves the Kev threshold choice.
        if split[sample.sample_id] != "dev" or kev is None or args.kev_threshold is not None:
            continue
        tmp, system = build(sample)
        try:
            row = {"sample_id": sample.sample_id, "recall_at_depth": {}, "kev_p": {}}
            retriever = system.hybrid_retriever
            for depth in (1, 2, 3):
                retriever.max_hops = depth
                result = retriever.retrieve(sample.question)
                row["recall_at_depth"][depth] = score(sample, result, "")["all_support_recall"]
                if kev and depth < 3:
                    try:
                        row["kev_p"][depth] = kev(sample.question, [c.text for c in result.top_chunks])
                    except KevUnavailable:
                        dev_kev_failures += 1
                        row["kev_p"][depth] = 0.0  # an unavailable check never stops early
            retriever.max_hops = 3
            dev_rows.append(row)
        finally:
            system.close()
            tmp.cleanup()
            gc.collect()

    sweep: List[Dict] = []
    if kev and threshold is None:
        threshold, sweep = choose_threshold(dev_rows)
    if kev and threshold is None:
        threshold = 0.5  # no dev questions (smoke run): documented default

    # Test pass.
    test_samples = [s for s in ordered if split[s.sample_id] == "test"]
    by_config: Dict[str, List[Dict]] = {c.name: [] for c in active}
    failures: List[Dict] = []
    analysis_config = "graph_kev_stop" if kev else "graph_fixed"
    kev_calls_before = kev.calls if kev else 0
    for sample in test_samples:
        tmp, system = build(sample)
        try:
            for config in active:
                retriever = system.baseline_retriever if config.retrieval == "vector" else system.hybrid_retriever
                if config.retrieval != "vector":
                    retriever.hop_checker = kev if config.retrieval == "graph_kev" else None
                    if threshold is not None:
                        retriever.hop_threshold = threshold
                kev_calls = kev.calls if kev else 0
                llm_calls = ollama.calls if ollama else 0
                llm_failures = ollama.failures if ollama else 0
                start = time.perf_counter()
                result = retriever.retrieve(sample.question)
                context = "\n".join(c.text for c in result.top_chunks)
                generator = llm_generator if config.answers == "llm" else heuristic
                answer = generator.generate(sample.question, context, retrieval_result=result).final_answer
                elapsed = time.perf_counter() - start
                row = {
                    "sample_id": sample.sample_id,
                    "config": config.name,
                    "hop_count": sample.hop_count,
                    "gold_answer": sample.gold_answer,
                    "predicted_answer": answer,
                    "hops_searched": 0 if config.retrieval == "vector" else result.hop_limit_used,
                    "hop_check_status": result.hop_check_status,
                    "hop_check_probabilities": result.hop_check_probabilities,
                    "kev_calls": (kev.calls - kev_calls) if kev else 0,
                    "answer_llm_calls": (ollama.calls - llm_calls) if ollama else 0,
                    "answer_llm_fallbacks": (ollama.failures - llm_failures) if ollama else 0,
                    "latency_ms": elapsed * 1000,
                    **score(sample, result, answer),
                }
                by_config[config.name].append(row)
                per_question.append(row)
                if config.name == analysis_config and row["exact_match"] < 1.0:
                    evidence = graph_evidence(system, sample.question, sample.gold_chunk_ids)
                    category = classify(row["all_support_recall"] == 1.0, evidence["gold_entity_counts"],
                                        evidence["seeds"], evidence["seed_reaches_gold"])
                    failures.append({**row, **evidence, "category": category})
        finally:
            system.close()
            tmp.cleanup()
            gc.collect()

    metrics = {}
    n = len(test_samples)
    for config in CONFIGS:
        rows = by_config.get(config.name)
        if rows is None:
            metrics[config.name] = None
            continue
        metrics[config.name] = {
            "questions": len(rows),
            "all_support_recall": statistics.fmean(r["all_support_recall"] for r in rows) if rows else None,
            "support_passage_recall": statistics.fmean(r["support_passage_recall"] for r in rows) if rows else None,
            "mrr_at_5": statistics.fmean(r["mrr_at_5"] for r in rows) if rows else None,
            "exact_match": statistics.fmean(r["exact_match"] for r in rows) if rows else None,
            "token_f1": statistics.fmean(r["token_f1"] for r in rows) if rows else None,
            "avg_hops": statistics.fmean(r["hops_searched"] for r in rows) if rows else None,
            "kev_calls_per_query": statistics.fmean(r["kev_calls"] for r in rows) if rows else None,
            "llm_calls_per_query": statistics.fmean(r["answer_llm_calls"] for r in rows) if rows else None,
            "llm_fallbacks": sum(r["answer_llm_fallbacks"] for r in rows),
            "latency_p50_ms": percentile([r["latency_ms"] for r in rows], 0.5),
            "latency_p95_ms": percentile([r["latency_ms"] for r in rows], 0.95),
            "kev_cost_per_query_usd": None,
        }
    if kev and args.kev_dollars_per_hour is not None and n:
        # Kev time is spread over the Kev configurations by their share of calls.
        total_kev_calls = kev.calls - kev_calls_before
        for name in ("graph_kev_stop", "graph_kev_stop_llm"):
            m = metrics.get(name)
            if m and total_kev_calls:
                share = (m["kev_calls_per_query"] * n) / total_kev_calls
                m["kev_cost_per_query_usd"] = args.kev_dollars_per_hour * kev.seconds * share / 3600 / n

    run_name = args.run_name or ("smoke" if args.smoke else f"musique_{args.embedding}_{args.extractor}")
    out = args.out_dir
    (out / "runs").mkdir(parents=True, exist_ok=True)
    summary = {
        "run_name": run_name,
        "dataset": dataset_label,
        "dev_questions": sum(1 for s in samples if split[s.sample_id] == "dev"),
        "test_questions": n,
        "embedding": embedding_label,
        "extractor": extractor_label,
        "extraction_stats": extractor.stats.as_dict() if extractor else None,
        "answer_model": f"ollama:{args.ollama_model}" if ollama else None,
        "kev_threshold": threshold if kev else None,
        "dev_kev_failures": dev_kev_failures,
        "threshold_rule": f"fewest average hops with dev all-support recall within {RECALL_TOLERANCE:.2f} of fixed 3 hops",
        "metrics": metrics,
        "error_analysis_config": analysis_config,
        "error_categories": {c: sum(1 for f in failures if f["category"] == c) for c in ("extraction_miss", "linking_miss", "wrong_path", "answer_error")},
    }
    (out / "runs" / f"{run_name}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / f"per_question_{run_name}.jsonl").open("w", encoding="utf-8") as stream:
        for row in per_question:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if sweep:
        with (out / f"threshold_sweep_{run_name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(sweep[0]))
            writer.writeheader()
            writer.writerows(sweep)
    (out / f"error_analysis_{run_name}.md").write_text(render_markdown(run_name, analysis_config, failures), encoding="utf-8")
    write_summary(out)
    return out / "runs" / f"{run_name}.json"


def _pct(value) -> str:
    return "not yet run" if value is None else f"{100 * value:.1f}%"


def _num(value, digits=2) -> str:
    return "not yet run" if value is None else f"{value:.{digits}f}"


def write_summary(out: Path) -> Path:
    runs = sorted((out / "runs").glob("*.json")) if (out / "runs").is_dir() else []
    lines = ["# MuSiQue evaluation results", "",
             "Generated by `python -m evals.run_eval`. Rows marked \"not yet run\" have not been executed; no number here is estimated.", ""]
    if not any(json.loads(p.read_text())["dataset"].startswith("MuSiQue") for p in runs):
        lines += ["MuSiQue: not yet run. The 200-question sample needs the MuSiQue answerable validation file; see the README.", ""]
    for path in runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        lines += [f"## {run['run_name']}", "",
                  f"{run['dataset']}. Test questions: {run['test_questions']}; dev questions: {run['dev_questions']}. "
                  f"Embeddings: {run['embedding']}. Extraction: {run['extractor']}. "
                  f"Kev threshold: {_num(run['kev_threshold'])}.", "",
                  "| Configuration | All-support recall | Support-passage recall | MRR@5 | Exact match | Token F1 | Avg hops | Kev calls / query | LLM calls / query | p50 latency (ms) |",
                  "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for config in CONFIGS:
            m = run["metrics"].get(config.name)
            if m is None:
                lines.append(f"| {LABELS[config.name]} | " + " | ".join(["not yet run"] * 9) + " |")
                continue
            lines.append(
                f"| {LABELS[config.name]} | {_pct(m['all_support_recall'])} | {_pct(m['support_passage_recall'])} | "
                f"{_num(m['mrr_at_5'], 3)} | {_pct(m['exact_match'])} | {_pct(m['token_f1'])} | {_num(m['avg_hops'])} | "
                f"{_num(m['kev_calls_per_query'])} | {_num(m['llm_calls_per_query'])} | {_num(m['latency_p50_ms'], 1)} |"
            )
        cats = run["error_categories"]
        lines += ["", f"Wrong answers on `{run['error_analysis_config']}`: "
                  + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in cats.items()) + ".", ""]
    target = out / "summary.md"
    out.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare vector-only and GraphRAG retrieval on MuSiQue.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-file", type=Path, help="Local MuSiQue answerable validation JSONL")
    source.add_argument("--smoke", action="store_true", help="Run the built-in 3 synthetic questions")
    source.add_argument("--summary-only", action="store_true", help="Rebuild summary.md from committed runs")
    parser.add_argument("--sample-file", type=Path, default=ROOT / "evals" / "musique_sample.json")
    parser.add_argument("--limit", type=int, default=0, help="Use at most N dev and N test questions (quick check)")
    parser.add_argument("--embedding", choices=("hash", "bge-small"), default="hash")
    parser.add_argument("--extractor", choices=("rule", "llm"), default="rule")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "evals" / "extraction_cache")
    parser.add_argument("--kev-url", help="Kev server base URL, for example http://127.0.0.1:8009")
    parser.add_argument("--kev-timeout", type=float, default=10.0)
    parser.add_argument("--kev-threshold", type=float, help="Skip the dev sweep and use this threshold")
    parser.add_argument("--kev-dollars-per-hour", type=float, help="GPU price, to report Kev cost per query")
    parser.add_argument("--ollama-model", help="Ollama model for LLM answers, for example qwen2.5:7b")
    parser.add_argument("--extractor-model", help="Ollama model for --extractor llm; defaults to --ollama-model")
    parser.add_argument("--extractor-timeout", type=float, help="Seconds per extraction call; defaults to --ollama-timeout")
    parser.add_argument("--extractor-num-predict", type=int, help="Cap on tokens per extraction reply")
    parser.add_argument("--extraction-cache-only", action="store_true",
                        help="Never call the model for extraction; uncached passages use rule-based extraction")
    parser.add_argument("--ollama-url", default="http://localhost:11434/api/generate")
    parser.add_argument("--ollama-timeout", type=float, default=60.0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--run-name")
    args = parser.parse_args(argv)
    if args.data_file is not None:
        if not args.data_file.is_file():
            parser.error(f"--data-file is not a readable file: {args.data_file}")
        if not args.sample_file.is_file():
            parser.error("--sample-file is missing; run python -m evals.sample_musique first")
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    if args.extractor_timeout is not None and not 1 <= args.extractor_timeout <= 600:
        parser.error("--extractor-timeout must be between 1 and 600 seconds")
    if args.extractor_num_predict is not None and args.extractor_num_predict < 1:
        parser.error("--extractor-num-predict must be positive")
    if args.extraction_cache_only and args.extractor != "llm":
        parser.error("--extraction-cache-only needs --extractor llm")
    if args.kev_threshold is not None and not 0.0 <= args.kev_threshold <= 1.0:
        parser.error("--kev-threshold must be between 0 and 1")
    if args.kev_dollars_per_hour is not None and args.kev_dollars_per_hour < 0:
        parser.error("--kev-dollars-per-hour must be zero or positive")
    if args.run_name and not args.run_name.replace("_", "").replace("-", "").isalnum():
        parser.error("--run-name may use letters, digits, - and _ only")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.summary_only:
        print(write_summary(args.out_dir))
        return
    print(run(args))


if __name__ == "__main__":
    main()
