![Multi-Hop GraphRAG project overview](docs/assets/social-preview.png)

# Multi-Hop GraphRAG

An interactive Streamlit project that combines a knowledge graph with vector retrieval to answer questions across multiple documents. Kuzu stores the relationships. LanceDB finds relevant passages. Compare both retrieval paths and inspect the evidence behind an answer.

The report and repository artwork use the visual system of [CGC Labs](https://cgclabs.org/), my consulting firm. This remains an independent engineering demonstration.

[Run the Streamlit app](docs/STREAMLIT.md) · [Architecture & schema](docs/ARCHITECTURE.md) · [Portfolio case study](docs/PORTFOLIO.md)

## The problem

The passage that mentions a company may name its founder. A different passage may name the founder's birthplace. A useful answer needs both.

```text
Company X  ── founded by ──▶  John Doe  ── born in ──▶  Chicago
```

This project keeps those connections alongside the passage index. It retrieves the graph neighborhood, combines it with vector search, and selects an answer from the resulting evidence.

## Pipeline

1. Split documents into overlapping passages with deterministic chunk IDs.
2. Extract entities and relationships with a rule-based parser, or optionally with a local LLM whose output is validated record by record and cached.
3. Canonicalize entity names and write graph and vector indexes.
4. Link query mentions to seed entities and traverse up to three hops. An optional [Kev](https://github.com/jaredpalmer/kev) check can stop after one or two hops once the evidence answers the question.
5. Combine graph and vector candidates with reciprocal rank fusion.
6. Extract an answer span and compare it with the expected answer.

The default run uses deterministic hash-projection embeddings and heuristic answer extraction. It runs without a model download or an API key. Kev, Ollama answers, LLM extraction and bge-small embeddings are optional and off by default; the hosted demo stays CPU-only and uses none of them.

## Engineering and evaluation

This independent project connects data engineering with information-retrieval evaluation.

| Area | Implemented behavior | Evidence |
| :--- | :--- | :--- |
| Ingestion and modeling | Deterministic passage IDs connect typed entities, relationships, and vector records across two stores. | [Storage schema](docs/ARCHITECTURE.md) |
| Runtime controls | Input validation, bounded concurrency, isolated temporary stores, and explicit resource cleanup support interactive queries. | [Demo execution](src/demo.py) and [tests](tests/test_demo.py) |
| Comparative evaluation | The graph-and-vector pipeline and dense baseline report retrieval recall, MRR, exact match, and token F1. | [Evaluation code](src/evaluation.py) and [run records](docs/example-results.json) |
| Error analysis | Regression tests cover entity-ordering errors, irrelevant path extensions, and context headings entering answer candidates. The MuSiQue runner sorts each wrong answer into extraction miss, linking miss, wrong path or answer error. | [Extraction tests](tests/test_extraction.py), [answer tests](tests/test_synthesis.py) and [error analysis](evals/error_analysis.py) |
| Adaptive hop depth | An optional Kev yes/no check after each hop stops traversal early; the stop threshold is chosen on a dev split, and an unreachable Kev falls back to the fixed three-hop search. | [Kev client](src/kev.py) and [tests](tests/test_kev_hop_check.py) |
| Model output validation | LLM extraction keeps only records that pass the schema, counts rejects, drops edges to unknown entities, and caches by prompt version, model and passage hash. | [LLM extraction](src/llm_extraction.py) and [tests](tests/test_llm_extraction.py) |

The local suite includes six Streamlit AppTest flows. These checks establish the behaviors exercised; the three synthetic benchmark cases do not establish general accuracy. See [verification scope](docs/VERIFICATION.md).

## MuSiQue evaluation

The real evaluation is a fixed 200-question sample of the MuSiQue answerable validation set, stratified by hop count (seed 20261214): 50 dev questions to pick the Kev threshold and 150 test questions for the reported numbers. MuSiQue is CC BY 4.0; the data file is not committed, while the sampled question IDs are in [evals/musique_sample.json](evals/musique_sample.json). [notebooks/kaggle_musique_eval.ipynb](notebooks/kaggle_musique_eval.ipynb) reruns everything on Kaggle's free GPUs.

| Configuration | All-support recall | MRR@5 | Exact match | Token F1 | Avg hops | Kev calls / query |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector only | 33.3% | 0.826 | 0.7% | 2.5% | 0.00 | 0.00 |
| Graph + vector, 3 hops | 30.0% | 0.666 | 0.7% | 3.1% | 3.00 | 0.00 |
| Graph + vector, Kev stop | 30.7% | 0.675 | 2.0% | 4.7% | 2.51 | 1.77 |
| Graph + vector, 3 hops, LLM answer | 30.0% | 0.668 | 12.0% | 19.1% | 3.00 | 0.00 |
| Graph + vector, Kev stop, LLM answer | 30.0% | 0.678 | 10.7% | 17.7% | 2.52 | 1.77 |

Run completed on Kaggle by 23 December 2026 (two Tesla T4 GPUs), commit `f87eb65`, 150 test questions: bge-small embeddings, rule-based extraction, Kev-0.8B for the stop check (Kev-4B ran out of GPU memory on a T4 at full input size), Ollama `llama3.2:3b` for the LLM answers. The Kev threshold, 0.40, was the dev-split choice. 8 of 300 LLM answer calls failed or timed out and fell back to the heuristic answer.

What the run shows:

- **Graph traversal did not beat the dense baseline on retrieval here.** Vector only found every supporting passage for 33.3% of questions, against 30.0% for graph + vector, and ranked better (MRR@5 0.826 vs 0.666). With rule-based extraction the graph adds paths that are often wrong: of 147 wrong answers in the Kev-stop configuration, 81 followed a wrong path and 23 failed to link the question to an entity.
- **The Kev stop check cut traversal by 16% without losing recall.** Average hops fell from 3.00 to 2.51, with all-support recall 30.7% against 30.0% for the fixed three hops, at 1.77 Kev calls per question.
- **Answer extraction is the weakest stage.** The heuristic extractor scores 0.7% to 2.0% exact match. An LLM answer on the same retrieved passages raises that to 10.7% to 12.0% and token F1 to 17.7% to 19.1%.

Every number above comes from [results/musique/summary.md](results/musique/summary.md), written by the runner; none is estimated. Per-question rows, the threshold sweep and the error analysis are in [results/musique/](results/musique/). To reproduce, download `musique_ans_v1.0_dev.jsonl` from the [MuSiQue repository](https://github.com/StonyBrookNLP/musique), then:

```bash
python -m evals.sample_musique --data-file path/to/musique_ans_v1.0_dev.jsonl
python -m evals.run_eval --data-file path/to/musique_ans_v1.0_dev.jsonl --embedding bge-small
```

Optional parts, each off unless you pass its flag:

- `--kev-url http://127.0.0.1:8009` adds the Kev-stop rows. Kev needs a GPU and is not on PyPI; install it from its GitHub repository and run its server yourself. On a 16 GB T4, Kev-0.8B fits and Kev-4B runs out of memory at full input size. `--kev-dollars-per-hour` adds a cost-per-query column.
- `--ollama-model llama3.2:3b` adds the LLM-answer rows; with `--extractor llm` the same model also builds the graph, cached under `evals/extraction_cache/`.
- `python -m evals.prebuild_extraction_cache` builds that graph cache up front, in parallel across one or more Ollama servers, with a per-call token cap and an overall time limit. Run the eval afterwards with `--extraction-cache-only` so it never waits on graph building; passages missing from the cache use rule-based extraction and are counted as `cache_misses`.
- `--limit 10` runs a quick slice. `--summary-only` rebuilds `results/musique/summary.md` from saved runs.

Each run writes per-question JSONL, a threshold sweep CSV, an error analysis and `summary.md`.

## Smoke test on the built-in examples

The included demonstration uses **11 documents and three synthetic questions**: two two-hop questions and one three-hop question. `python -m evals.run_eval --smoke` runs the same three questions through the new runner. The table below comes from the original shared-corpus run.

The new runner indexes each question with only its own passages, as MuSiQue does (about 20 per question there, 4 here). With so few passages, vector-only retrieves every supporting passage too (all-support recall 100% for both), so the difference shows in the answer: exact match 100% for graph + vector and 0% for vector only, on the same 3 questions. See [results/musique/summary.md](results/musique/summary.md).

| Metric | Graph + vector | Vector baseline |
| :--- | ---: | ---: |
| All-support retrieval recall | 100% | 0% |
| Answer exact match | 100% | 0% |
| Answer token F1 | 100% | 0% |

These are smoke-test results on three questions written for this corpus, so they show the pipeline works end to end, not that it is accurate. They are not a MuSiQue score or evidence of production performance. Both systems use the same embedding provider and heuristic generator; only the graph system supplies traversal paths.

[Inspect the complete results](docs/example-results.json) or open the [standalone HTML report](docs/example-report.html) locally.

![Streamlit app comparing GraphRAG and dense retrieval](docs/assets/streamlit-desktop.png)

## Run locally

Use Python 3.11 for the Streamlit deployment. Run these commands from the project directory.

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit. Choose a built-in question or ask about the included corpus. Compare answers, inspect graph paths and retrieved passages, and run the three-question benchmark.

The app uses the fixed synthetic corpus. It requires no API key, model download, or uploaded document. For hosting and the existing portfolio integration pattern, see [Streamlit deployment and embedding](docs/STREAMLIT.md).

To run the tests:

```bash
python -m pip install -e ".[app,dev]"
python -m pytest
```

The command-line benchmark remains available with an isolated database directory:

```bash
python scripts/run_musique_eval.py --storage-dir ./data_store/demo-store
```

Open `data_store/report.html` in a browser. Its data, artwork, and interactions are embedded. Brand fonts load from Fontshare when available, with system sans fallbacks offline. `data_store/results.json` preserves both systems' results. Use `--report-file` and `--results-file` to choose other export paths.

Each benchmark rebuilds the selected storage directory. Use a disposable path, as shown above.

For a local MuSiQue-format dataset, add `--data-file path/to/validation.jsonl`. The `--use-hf` option loads the configured Hugging Face dataset and requires network access. Results from those modes must be evaluated separately from this demonstration.

## Repository map

```text
streamlit_app.py    Interactive app entry point
.streamlit/        Theme and server configuration
src/
  demo.py          Bounded demo queries and benchmark execution
  streamlit_ui.py  Native app views and evidence inspection
  chunker.py       Passage boundaries and deterministic IDs
  extraction.py    Rule extraction and entity canonicalization
  storage.py       Kuzu graph and LanceDB vector stores
  retrieval.py     Seed linking, graph traversal, optional hop check, and rank fusion
  kev.py           Optional Kev client for the hop check
  llm_extraction.py Validated, cached LLM extraction
  synthesis.py     Answer extraction and optional model adapters
  evaluation.py    Retrieval and answer metrics
  pipeline.py      End-to-end orchestration
  reporting.py     Validated results and terminal output
  report_html.py   Standalone HTML report
evals/
  sample_musique.py Fixed 200-question MuSiQue sample
  run_eval.py      MuSiQue and smoke-test runner
  error_analysis.py Failure categories for wrong answers
scripts/
  run_musique_eval.py
tests/             Unit and local integration tests
docs/              Architecture, example report, and portfolio copy
```

See the [schema and design decisions](docs/ARCHITECTURE.md) for the stored fields, retrieval defaults, and current limits.

The [JSON results schema](docs/results.schema.json) defines the versioned export format.

## Scope

This repository is an independent engineering demonstration. It does not implement authentication, tenant isolation, or production operations. Extraction rules cover a limited set of relations. The reported faithfulness metric measures token overlap with context; it is not independent factual verification.

The [original specification](SPECIFICATION.md) records the broader design. The source and executable examples describe the current implementation.

For reuse in a portfolio or GitHub listing, see the [project copy](docs/PORTFOLIO.md) and [repository metadata](docs/GITHUB.md).
