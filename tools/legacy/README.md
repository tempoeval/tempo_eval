# Legacy environment (golden generation only)

The goldens in `tests/golden/` (and the full set attached to the GitHub pre-release
`golden-baseline-0.1.2`) were generated from the **unmodified** tempo_eval 0.1.2 code
(commit `814e433`, semantically identical to the published `main`/v0.1.1) in this
environment. It is only needed to regenerate or extend goldens.

```bash
uv venv -p 3.9 .venv-legacy
VIRTUAL_ENV=.venv-legacy uv pip install -r tools/legacy/requirements-legacy.txt

# frozen copy of the legacy code + annotations
mkdir -p /tmp/baseline && git archive 814e433 tempo_eval | tar -x -C /tmp/baseline
ln -s "$PWD/annotations" /tmp/baseline/annotations

# CI set (small corpora, custom scenarios, API) or --set full (all corpora, hours)
.venv-legacy/bin/python -W ignore tools/golden/generate.py --src /tmp/baseline \
    --out .golden/legacy --set ci --jobs 8
```

Notes: `MPLBACKEND=Agg`, `PYTHONHASHSEED=0` and one BLAS thread per process are set by
`generate.py`; directory traversal is sorted (see plan §10 #1).
