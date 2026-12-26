"""Pre-build the LLM extraction cache for the MuSiQue sample, in parallel.

The eval builds one store per question and extracts each passage one call at a
time, which took about three minutes per question on a Kaggle T4. This tool
splits the same passages with the same chunker, then sends them to one or more
Ollama servers from several worker threads and writes the results to the cache
that ``evals.run_eval --extractor llm`` reads. Run the eval afterwards with the
same ``--extractor-model`` and ``--cache-dir``, and ``--extraction-cache-only``
to keep its run time bounded.

    python -m evals.prebuild_extraction_cache --data-file musique_ans_v1.0_dev.jsonl \\
        --model llama3.2:3b --ollama-url http://localhost:11434/api/generate --workers 4

Chunks that fail are retried once at the end. ``--max-minutes`` stops sending
new chunks after that time; chunks not done by then are reported, not guessed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_WORKERS = 32


def unique_chunks(docs_by_sample: Dict[str, list], sample_ids: Sequence[str]) -> list:
    """Chunks of every sampled question, split exactly as the pipeline splits them."""
    from src.pipeline import default_chunker

    chunker = default_chunker()
    seen: Dict[tuple, object] = {}
    for sample_id in sample_ids:
        for chunk in chunker.chunk_documents(docs_by_sample[sample_id]):
            seen.setdefault((chunk.chunk_id, chunk.text), chunk)
    return list(seen.values())


def run(args: argparse.Namespace) -> Dict[str, object]:
    from evals.run_eval import load_questions
    from src.llm_extraction import ValidatedLLMExtractor
    from src.synthesis import OllamaProvider

    loader_args = argparse.Namespace(smoke=False, data_file=args.data_file, sample_file=args.sample_file, limit=args.limit)
    _, docs_by_sample, samples, _ = load_questions(loader_args)
    chunks = unique_chunks(docs_by_sample, [s.sample_id for s in samples])

    label = f"ollama:{args.model}"
    urls = itertools.cycle(args.ollama_url)
    local = threading.local()
    extractors: List[ValidatedLLMExtractor] = []
    lock = threading.Lock()

    def extractor() -> ValidatedLLMExtractor:
        # One extractor per thread: its stats counters are not shared between threads.
        if not hasattr(local, "extractor"):
            with lock:
                url = next(urls)
                local.extractor = ValidatedLLMExtractor(
                    OllamaProvider(model=args.model, endpoint=url, timeout=args.timeout, num_predict=args.num_predict),
                    model_label=label, cache_dir=args.cache_dir,
                )
                extractors.append(local.extractor)
        return local.extractor

    deadline = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    skipped = []

    def work(chunk) -> None:
        if deadline is not None and time.monotonic() > deadline:
            with lock:
                skipped.append(chunk.chunk_id)
            return
        extractor().extract(chunk)

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, chunks))
    first_failed = sum(e.stats.failed_chunks for e in extractors)
    # Retry each failure once; a successful call writes the cache, a failed one does not.
    probe = ValidatedLLMExtractor(lambda prompt: "", model_label=label, cache_dir=args.cache_dir, cache_only=True)
    retry = [c for c in chunks if c.chunk_id not in skipped and not probe._cache_path(c).is_file()]
    if retry and (deadline is None or time.monotonic() < deadline):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(work, retry))
    cached = sum(1 for c in chunks if probe._cache_path(c).is_file())
    summary = {
        "model": label,
        "questions": len(samples),
        "chunks": len(chunks),
        "cached_after_run": cached,
        "missing_after_run": len(chunks) - cached,
        "failed_first_pass": first_failed,
        "retried": len(retry),
        "skipped_at_deadline": len(skipped),
        "workers": args.workers,
        "servers": len(args.ollama_url),
        "minutes": round((time.monotonic() - started) / 60, 1),
    }
    print(json.dumps(summary, indent=2))
    if args.summary_file:
        args.summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-build the LLM extraction cache for the MuSiQue sample.")
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--sample-file", type=Path, default=ROOT / "evals" / "musique_sample.json")
    parser.add_argument("--model", required=True, help="Ollama model, the same as run_eval --extractor-model")
    parser.add_argument("--ollama-url", action="append", required=True,
                        help="Ollama generate endpoint; repeat to spread work over several servers")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--num-predict", type=int, default=768)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "evals" / "extraction_cache")
    parser.add_argument("--limit", type=int, default=0, help="At most N dev and N test questions")
    parser.add_argument("--max-minutes", type=float, default=0.0, help="Stop sending new chunks after this long; 0 for no limit")
    parser.add_argument("--summary-file", type=Path)
    args = parser.parse_args(argv)
    if not args.data_file.is_file():
        parser.error(f"--data-file is not a readable file: {args.data_file}")
    if not args.sample_file.is_file():
        parser.error("--sample-file is missing; run python -m evals.sample_musique first")
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be between 1 and {MAX_WORKERS}")
    if not 1 <= args.timeout <= 600:
        parser.error("--timeout must be between 1 and 600 seconds")
    if args.num_predict < 1:
        parser.error("--num-predict must be positive")
    if args.limit < 0 or args.max_minutes < 0:
        parser.error("--limit and --max-minutes must be zero or positive")
    for url in args.ollama_url:
        if not url.startswith(("http://", "https://")):
            parser.error("--ollama-url must start with http:// or https://")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
