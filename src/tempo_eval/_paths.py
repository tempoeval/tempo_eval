"""
Locations of built-in data.

The built-in annotations (~2.8 GB) are not part of the Python package. They live in the
``annotations`` folder of the source repository. The folder is located via

1. the environment variable ``TEMPO_EVAL_ANNOTATIONS``, or
2. walking up from the package directory (works for source checkouts and editable installs).
"""
import os
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path

ANNOTATIONS_ENV = 'TEMPO_EVAL_ANNOTATIONS'


@cache
def annotations_root() -> Path:
    """
    Root directory of the built-in annotations (containing ``references`` and ``estimates``).

    :raises FileNotFoundError: if the annotations cannot be found
    """
    env = os.environ.get(ANNOTATIONS_ENV)
    if env:
        root = Path(env).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f'{ANNOTATIONS_ENV} does not point to a directory: {root}')
        return root
    for parent in Path(__file__).resolve().parents:
        candidate = parent / 'annotations'
        if (candidate / 'references').is_dir():
            return candidate
    raise FileNotFoundError('Built-in annotations not found. Use a source checkout of tempo_eval '
                            f'or set {ANNOTATIONS_ENV} to the annotations directory.')


def references_bib() -> str:
    """File name of the built-in ``references.bib``."""
    with as_file(files('tempo_eval') / 'references.bib') as path:
        return str(path)
