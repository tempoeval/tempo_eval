Installation Instructions
=========================

tempo_eval requires Python 3.13 or later (3.14 is supported, 3.15 is tested on a
best-effort basis).

The built-in reference annotations and estimates (several GB of JAMS files) are
*not* part of the Python package. They live in the ``annotations`` folder of the
`source repository <https://github.com/tempoeval/tempo_eval>`_. Therefore the
recommended way to install tempo_eval is from a source checkout.

Source checkout (recommended)
-----------------------------

Using `uv <https://docs.astral.sh/uv/>`_::

    git clone https://github.com/tempoeval/tempo_eval.git
    cd tempo_eval
    uv sync
    uv run tempo_eval --help

``uv sync`` creates a virtual environment in ``.venv`` with the exact, locked
dependency versions from ``uv.lock`` and installs tempo_eval in editable mode.

Alternatively, using pip::

    git clone https://github.com/tempoeval/tempo_eval.git
    cd tempo_eval
    pip install -e .

Installed package
-----------------

You can also install the package itself, e.g. from a release archive or directly
from GitHub::

    pip install git+https://github.com/tempoeval/tempo_eval

In this case, the built-in annotations are not available unless you point the
environment variable ``TEMPO_EVAL_ANNOTATIONS`` to the ``annotations`` folder of a
source checkout::

    export TEMPO_EVAL_ANNOTATIONS=/path/to/tempo_eval/annotations

Evaluating your own annotations (``tempo_eval -e ... -r ...``) works without the
built-in annotations.

Optional dependencies
---------------------

``pip install 'tempo_eval[pygam]'`` installs `pyGAM <https://github.com/dswah/pyGAM>`_,
which can be used instead of tempo_eval's own GAM implementation (see :doc:`usage`).

Development
-----------

Install the development dependencies and run the tests::

    uv sync
    uv run pytest -n auto -m "not golden"   # unit tests
    uv run pytest -n auto -m golden         # compare reports with the reference outputs
    uvx ruff check && uvx ruff format --check

See :doc:`contribute` for details.
