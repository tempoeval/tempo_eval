Changelog
=========

v0.2.0 (unreleased)
-------------------

Reports and evaluation results are unchanged, except for cosmetic differences
(e.g., the order of table rows with identical sort keys).

- Require Python 3.13 or later; support Python 3.14 (3.15 best effort).
- Packaging with ``pyproject.toml``, `uv <https://docs.astral.sh/uv/>`_ and a
  lock file; ``src`` layout. Removed ``setup.py``, ``requirements.txt`` and the
  conda environment.
- Removed the ``numba`` dependency; metrics are vectorized with numpy instead.
- Up-to-date dependencies (numpy 2, pandas 2, matplotlib 3.9+, scipy, pygam,
  statsmodels).
- Built-in annotations are located via a source checkout or the environment
  variable ``TEMPO_EVAL_ANNOTATIONS``.
- Faster report generation: values are extracted and metrics evaluated only once
  per corpus; figures are rendered and GAMs are fitted in parallel
  (``tempo_eval --jobs N``, ``print_report(..., jobs=N)``).
- New options ``--figure-formats`` and ``--data-formats`` (``figure_formats``,
  ``data_formats`` in the Python API) to create only some of the figure and data
  formats. Without SVG figures, the report embeds PDF or PNG figures.
- GAMs are fitted with a numpy re-implementation of pyGAM's ``LinearGAM``
  (``tempo_eval.gam``, identical results, ~10x faster). pyGAM is now optional
  (``pip install tempo_eval[pygam]``, ``TEMPO_EVAL_GAM_BACKEND=pygam``), which also
  removes the ``scipy<1.17`` restriction.
- Figures: faster rendering (layout computed once per figure, faster PNG
  compression); the GAM figures use fixed y ticks, so that tick labels of
  neighboring plots no longer overlap. Images may differ slightly from 0.1.x.
- Internal restructuring: ``tempo_eval.evaluation`` re-exports the public API from
  the new modules ``tempo_eval.metrics``, ``tempo_eval.annotations`` and
  ``tempo_eval.statistics``; ``tempo_eval.report`` is a package.
- Evaluation results per estimator are returned as read-only mappings
  (``EstimatorResults``) instead of ``dict`` objects.
- Fixed crashes when generating reports for user-provided estimates without
  references (two estimators: ``IndexError``; all estimator names sharing the same
  prefix: ``ZeroDivisionError``).
- Fixed the smoothed tempo distribution ("Percentage of values in tempo interval")
  for annotation sets that contain ``NaN`` tempi (e.g. some estimates for
  ``fma_small`` and ``fma_medium``): ``NaN`` values broke the sorted search and caused
  too few values to be counted. ``items_in_tempo_intervals`` now ignores ``NaN``
  values as intended.
- CI with GitHub Actions: lint, tests on Linux and macOS, golden report comparison
  against the outputs of v0.1.2, documentation and package builds.

v0.1.2
------

- Switch to GitHub actions for CI.


v0.1.1
------

- Added ``sun2021`` estimates.
- Fixed color indexing issue in violin plots.


v0.1.0
------

- Initial public release.
