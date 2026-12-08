# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`tempo_eval` hosts versioned reference annotations and algorithm estimates for global tempo estimation corpora (as JAMS files under `annotations/`) plus Python code that evaluates estimates against references and renders comprehensive Markdown/HTML reports (beyond single-figure metrics like Accuracy1). Companion paper: Schreiber, Urbano & Müller, TISMIR 2020. The paper state is the `main` branch (v0.1.x); reports must stay numerically identical to it.

## Commands

```bash
uv sync                                          # venv with locked deps (Python 3.13; 3.14 supported, 3.15 best effort)

uv run pytest -n auto -m "not golden"            # unit tests
uv run pytest -n auto -m golden                  # golden tests: compare reports/API with legacy outputs
uv run pytest tests/test_evaluation.py::test_name   # single test
uvx ruff check && uvx ruff format --check        # lint/format (line length 119, single quotes)

uv run --group docs make -C docs html            # Sphinx docs (prose pages: MyST Markdown; API page + docstrings: reST)

uv run tempo_eval -c gtzan -d OUT_DIR -s S       # report for one corpus (sizes S/M/L/XL; -f kramdown|markdown|html; -j workers, default min(CPUs, 8))
uv run tempo_eval -e MY_ESTIMATES -r MY_REFS     # evaluate user-provided JAMS instead of built-in ones
uv run convert2jams --help                       # convert txt/CSV/TSV/JSON tempo annotations to JAMS
```

CI: `.github/workflows/ci.yml` (lint, tests on Ubuntu with 3.13/3.14 + informational 3.15; no macOS runners (scarce and expensive), golden, docs, build). Pushing workflow changes over HTTPS needs a token with `workflow` scope; SSH works.

## Golden (characterization) tests

Refactorings must not change report output. `tools/golden/` contains the harness:
- `generate.py` runs scenarios (corpus reports, index, custom fixtures in `tools/golden/fixtures/`, API JSON) in subprocesses, deterministically (sorted walk, `PYTHONHASHSEED=0`, one BLAS thread).
- `compare.py` compares trees: numbers ±1 in the last printed digit, CSV/JSON rtol 1e-9, GAM outputs rtol 1e-5, tied table rows may be reordered, `error.json` marks known legacy crashes (a fix is allowed).
- `tests/golden.tar.xz` is the slimmed CI set (small corpora), produced by `slim.py`; `tests/test_golden.py` extracts and compares it. Set `TEMPO_EVAL_GOLDEN_KEEP=DIR` to keep candidate output (it is a path, not a flag).
- Full legacy outputs (all corpora, hours to generate) live in `.golden/legacy` (gitignored); the legacy environment is described in `tools/legacy/`.
- pygam (dev/reference only) caps scipy<1.17; uv `override-dependencies` lifts the cap.

## Architecture

- **Data layout**: `annotations/references/<corpus>/` holds the original annotation sources per publication plus a `jams/` folder with one `.jams` per track containing *all* known reference annotations. `annotations/estimates/<corpus>/<system>/<variant>/` holds estimates. Annotations are distinguished by JAMS `annotation_metadata.version` (and `corpus`); the `annotator` sandbox may carry `bibtex` and `ref_url`, used for citations (`src/tempo_eval/references.bib` holds shared entries).
- **Data path resolution** (`_paths.py`): `annotations/` is not packaged; it is found via `TEMPO_EVAL_ANNOTATIONS` or by walking up from the package (source checkout/editable install).
- **`metrics.py`**: scalar comparison functions (`equal1/2`, `pe`, `ape`, `oe`, `aoe`, `p_score`, …) with exact legacy semantics, their vectorized numpy counterparts, `Metric` (evaluates all items × tolerances as arrays) and `EstimatorResults` (dict-like view over a `(n_items, n_tolerances)` array). Keep summation order and legacy NaN/None quirks — golden tests check them.
- **`annotations.py`**: JAMS reading (`read_reference_annotations`, `read_estimate_annotations`, sorted traversal) and value extraction (tempo, MIREX-style tempo pairs+salience, tempo/c_var from beats, tags).
- **`statistics.py`**: basic statistics, subsets (c_var thresholds, tempo intervals, tags), McNemar/t-test significance.
- **`evaluation.py`**: facade re-exporting the above plus the `Metric` instances (`ACC1`, `ACC2`, `PSCORE`, …).
- **`gam.py`**: numpy port of exactly the pygam `LinearGAM().gridsearch()` model used for the GAM figures (~12x faster). Same interface subset as pygam; `TEMPO_EVAL_GAM_BACKEND=pygam` switches back (pygam is an optional extra and a dev dependency; `tests/test_gam.py` checks equivalence). t-quantiles are clamped to ±1e100 like scipy<1.17.
- **`report/`**: `print_report` → `_print_corpus_report` per corpus. `_context.py` (`CorpusData` caches extracted tempi/evaluations per corpus; `ReportContext` bundles writer, size, renderer), `_sections.py` (reference/estimate sections, gated by `Size` S/M/L/XL), `_tables.py`, `_subsets.py`, `_output.py` (data export, bibtex, `FigureRenderer` process pool for `figures.py` renders and GAM fits). Figure/data formats are configurable (`--figure-formats`, `--data-formats`; `ReportContext.figure_formats/data_formats`).
- **`figures.py`**: pygal for SVG bar/line charts, matplotlib (pyplot-free `Figure`) for everything else; `_save_matplotlib` computes the tight bbox once for all formats. Images are not golden-tested. Markdown via `markdown_writer.MarkdownWriter`; optional HTML conversion.
- **`parser/`**: one-off per-corpus scripts (`python -m tempo_eval.parser.<corpus> ...`) that (re)generate the `jams/` folders from original annotations; excluded from coverage. See `docs/contribute.rst`.
- **`commands.py`**: `tempo_eval` and `convert2jams` console scripts.
- **Public API** is whatever `tempo_eval/__init__.py` re-exports; its docstring is the Sphinx autosummary API reference.
- Version lives in `src/tempo_eval/version.py`.

## Sibling repositories (gh-pages outputs)

- `../tempo_eval_pages` — `gh-pages` branch of this repo: the built Sphinx docs (copy of `docs/_build/html`).
- `../tempo_eval_report` — `gh-pages` of `tempoeval/tempo_eval_report`: published reports generated with `tempo_eval` (kramdown format for GitHub Pages).
