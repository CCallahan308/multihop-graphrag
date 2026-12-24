# Verification

Checked locally on 30 October 2026 with Python 3.11.9.

The full test suite was rerun on 31 October 2026 before GitHub publication: 111 passed. The browser checks below were recorded on 30 October.

| Check | Observed result |
| :--- | :--- |
| Full test suite | 111 passed, including six Streamlit AppTest flows. |
| Interactive app | Initial and custom questions, third-example selection, benchmark, architecture view, blank input, and backend failure checked. |
| Streamlit browser checks | Ask view fits at 320, 390, 768, and 1440 pixels; mobile benchmark checked. Query and benchmark JSON downloads contain actual results. |
| Deployment dependencies | Pip dry-run resolves `requirements.txt`; no dependencies were changed by that check. |
| Built-in synthetic run | Three questions evaluated; GraphRAG exact match and token F1 both 100%. |
| Responsive layout | Checked at 320, 390, 768, and 1440 pixels in headless Chrome. |
| Spacing and overflow | Page content and comparison columns fit at all four widths. Titles, answers, and evidence IDs remain within their containers. |
| Query interaction | Mouse and Enter expand and collapse the query details. |
| JSON export | Downloaded data matches the complete run envelope. |
| Browser errors | No JavaScript errors observed during these checks. |
| CGC Labs identity | Live reference checked. Report display and body fonts, canvas, and ink match the site. Original logo bytes and proportions are preserved. |
| Offline fallback | At 390 pixels, embedded data and logo remain available; query expansion works with system sans fonts. |
| Packaging | Wheel builds; a project-local installation imports and renders the report. Final wheel includes the current template. |
| Documentation | Relative links resolve; the JSON schema matches the runtime report model. |

## MuSiQue evaluation branch (15 December 2026)

Checked on Linux with Python 3.13 and the pinned versions in `constraints.txt` (Kuzu 0.11.3, LanceDB 0.41.0).

| Check | Observed result |
| :--- | :--- |
| Full test suite | 166 passed: the original 111 plus 55 new tests for the Kev hop check, LLM extraction, the prompt fix and the MuSiQue tools. |
| Smoke eval (`python -m evals.run_eval --smoke`) | Ran. 3 questions, per-question stores: all-support recall 100% for both systems; exact match 100% graph + vector vs 0% vector only. |
| MuSiQue, Kev, Ollama, LLM extraction, bge-small | Not run. No GPU, and the model and dataset hosts were not reachable from the build environment. |

## MuSiQue run on Kaggle (completed 23 December 2026)

Run by the notebook `notebooks/kaggle_musique_eval.ipynb` at commit `f87eb65` on two Tesla T4 GPUs. The full eval step took 69.9 minutes.

| Check | Observed result |
| :--- | :--- |
| Test suite inside the run | Passed before the eval started (the notebook stops on a failure). |
| Kev | Kev-4B answered a small request but ran out of GPU memory on a full-size one; the notebook fell back to Kev-0.8B, which answered every check (0 dev failures). |
| Full eval | Completed with no error: 50 dev and 150 test questions, five configurations. Results in `results/musique/`. |
| LLM answers | 300 calls; 8 failed or timed out and used the heuristic answer instead. |

The rendering checks cover the layout and interactions listed above. They do not constitute a full accessibility audit. Screen-reader behavior and other browsers were not tested.

Streamlit Cloud, Linux, and the live portfolio iframe remain unverified. See the [deployment and integration guide](STREAMLIT.md) for the hosted checks.

The published [example results](example-results.json) use hash-projection embeddings and heuristic answer extraction. No transformer model or external language-model API was used. The synthetic result does not establish MuSiQue validation or production performance.

Run the test suite with:

```bash
python -m pytest
```

The recorded run disabled unrelated global pytest plugins with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The project does not require third-party pytest plugins.
