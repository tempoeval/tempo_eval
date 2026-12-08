# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`tempo_eval` hosts versioned reference annotations and algorithm estimates for global tempo estimation corpora (as JAMS files under `annotations/`) plus Python code that evaluates estimates against references and renders comprehensive Markdown/HTML reports (beyond single-figure metrics like Accuracy1). Companion paper: Schreiber, Urbano & Müller, TISMIR 2020.

## Commands

```bash
pip install -e .[tests,docs]          # dev install (editable install is required so annotations/ resolves, see below)

python -m pytest                       # all tests (slow: some generate full reports)
python -m pytest tests/test_evaluation.py::test_name   # single test

# CI lint (only syntax errors / undefined names fail the build)
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

cd docs && make html                   # Sphinx docs (Makefile sets NUMBA_DISABLE_JIT=1)

tempo_eval -c gtzan -d OUT_DIR -s S    # generate report for one corpus (sizes S/M/L/XL; -f kramdown|markdown|html)
tempo_eval -e MY_ESTIMATES -r MY_REFS  # evaluate user-provided JAMS instead of built-in ones
convert2jams --help                    # convert txt/CSV/TSV/JSON tempo annotations to JAMS
```

CI (`.github/workflows/build-and-test.yml`) runs on Python 3.6/3.7; dependencies are pinned old (`numba<0.45.2`, `llvmlite<0.30.0`), so a modern Python may not install cleanly. Max line length is 119 (`setup.cfg`). Parsers in `tempo_eval/parser/` are excluded from coverage.

## Architecture

- **Data layout**: `annotations/references/<corpus>/` holds the original annotation sources per publication (e.g. `ismir2004/`, `krebs2013/`) plus a `jams/` folder with one `.jams` per track containing *all* known reference annotations for it. `annotations/estimates/<corpus>/<system>/<variant>/` holds estimates (one `.jams` per track, often alongside the original `.bpm.txt`). Annotations are distinguished by JAMS `annotation_metadata.version` (and `corpus`); the `annotator` sandbox may carry `bibtex` and `ref_url`, which the report uses for citations (`tempo_eval/references.bib` holds shared entries).
- **Data path resolution**: `evaluation.get_data()` resolves `annotations/` relative to the *parent directory of the installed package*. `setup.py` ships `annotations/` as `data_files`, so this works both in an editable checkout and an installed wheel — but moving the package or annotations folder breaks it.
- **`tempo_eval/parser/`**: one-off per-corpus scripts (`python -m tempo_eval.parser.<corpus> ...`) that read original annotations and (re)generate the `jams/` folders. Adding references to a corpus means extending its parser so it writes all annotations into the same JAMS; adding a corpus means a new parser module. Shared helpers in `parser/util.py`. See `docs/contribute.rst`.
- **`evaluation.py`**: core library — tempo comparison functions (`equal1/2`, `pe`, `ape`, `oe`, `aoe`, `p_score`, …), `Metric` objects wrapping them (`ACC1`, `ACC2`, `PSCORE`, …), JAMS reading (`read_reference_annotations`, `read_estimate_annotations`), value extraction (tempo, MIREX-style tempo pairs+salience, tempo from beats, tags), and statistics (McNemar, t-test, tempo-variation via beat `c_var`, per-tag/per-interval subsets).
- **`report.py`**: the large orchestrator. `print_report` → `print_corpus_report` per corpus → many `_print_*` sections. Report content is gated by `Size` (S/M/L/XL). It writes Markdown via `markdown_writer.MarkdownWriter`, renders figures via `figures.py` (matplotlib and pygal backends chosen by file extension), exports underlying data (CSV/JSON) alongside, and optionally converts to HTML.
- **`commands.py`**: argparse entry points for the `tempo_eval` and `convert2jams` console scripts.
- **Public API** is whatever `tempo_eval/__init__.py` re-exports; its docstring is also the Sphinx autosummary API reference, so update it when adding public functions/metrics.
- Version lives in `tempo_eval/version.py` (read by `setup.py` and `docs/conf.py`).

## Sibling repositories (gh-pages outputs)

- `../tempo_eval_pages` — `gh-pages` branch of this repo: the built Sphinx docs (copy of `docs/_build/html`).
- `../tempo_eval_report` — `gh-pages` of `tempoeval/tempo_eval_report`: published reports generated with `tempo_eval` (kramdown format for GitHub Pages).
