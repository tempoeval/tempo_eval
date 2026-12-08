"""
Writing report artifacts: data exports, bibtex files, figures (optionally in parallel).
"""

from __future__ import annotations

import logging
import os
import pickle
from collections.abc import Callable, Iterable
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from functools import cache
from os.path import basename, dirname, join

import numpy as np
import pandas as pd
import pybtex.database

from tempo_eval import figures
from tempo_eval._paths import references_bib
from tempo_eval.gam import linear_gam_class

logger = logging.getLogger('tempo_eval')

DATA_FORMATS = ('csv', 'json', 'latex', 'pickle')  #: supported (and default) data export formats
IMAGE_FORMATS = ('svg', 'pdf', 'png')  #: supported (and default) figure formats


# --------------------------------------------------------------------------- files


def create_file(output_dir: str, name: str, format: str = 'csv') -> str:
    """
    Create a file based on the given name and with the given extension.
    Escapes certain characters which are not suitable for file names like ``/``.
    All necessary folders leading to the file will be created.
    The file itself will *not* be created.

    :param output_dir: output dir
    :param name: name
    :param format: format, e.g. ``csv``
    :return: file name
    """
    folder = 'figures' if format in IMAGE_FORMATS else 'data'
    os.makedirs(join(output_dir, folder), exist_ok=True)
    escaped = name.replace('/', '_').replace('\\', '_').replace(' ', '_').replace(':', '').replace(';', '')
    return join(output_dir, folder, f'{escaped}.{format}')


def dir_filename(file_name: str) -> str:
    """
    Return a relative file name consisting only of the last directory name and the
    file name itself.

    :param file_name: path
    :return: e.g. 'data/data.csv'
    """
    return join(basename(dirname(file_name)), basename(file_name))


def export_data(
    name: str, values_df: pd.DataFrame, output_dir: str, formats: Iterable[str] = DATA_FORMATS
) -> dict[str, str]:
    """
    Export the given DataFrame to various formats.

    :param name: base file name without extension or path
    :param values_df: dataframe
    :param output_dir: output dir
    :param formats: array of formats, e.g. ``['csv']``
    :return: dict of format names and filenames
    """
    if not values_df.index.is_unique:
        values_df = values_df.reset_index()
    logger.debug(f"Exporting tabular data for '{name}' using formats: {', '.join(formats)}.")
    tables = {}
    for data_format in formats:
        file_name = create_file(output_dir, name, format=data_format)
        match data_format:
            case 'csv':
                values_df.to_csv(file_name, encoding='utf-8')
            case 'json':
                values_df.to_json(file_name)
            case 'latex':
                values_df.to_latex(file_name)
            case 'pickle':
                values_df.to_pickle(file_name)
            case _:
                getattr(values_df, 'to_' + data_format)(file_name)
        tables[data_format] = dir_filename(file_name)
    return tables


def data_file_names(name: str, output_dir: str, formats: Iterable[str] = DATA_FORMATS) -> dict[str, str]:
    """File names :py:func:`export_data` uses (without writing anything)."""
    return {f: dir_filename(create_file(output_dir, name, format=f)) for f in formats}


def image_file_names(name: str, output_dir: str, formats: Iterable[str] = IMAGE_FORMATS) -> list[str]:
    return [create_file(output_dir, name, format=f) for f in formats]


# --------------------------------------------------------------------------- bibtex


@cache
def _references_database() -> pybtex.database.BibliographyData:
    return pybtex.database.parse_file(references_bib())


def dump_bibtex_entry(output_dir: str, bibtex: str) -> tuple[str, str]:
    """
    Dumps a complete bibtex entry to a file named after the first cite key.

    :param output_dir: output dir
    :param bibtex: complete bibtex entry (not just a cite key)
    :return: name of created file, first cite key
    """
    data = pybtex.database.parse_string(bibtex, bib_format='bibtex')
    first_cite_key = next(iter(data.entries.keys()))
    os.makedirs(join(output_dir, 'bib'), exist_ok=True)
    bib_file_name = join(output_dir, 'bib', f'{first_cite_key}.bib')
    data.to_file(bib_file_name, bib_format='bibtex')
    return bib_file_name, first_cite_key


def extract_bibtex_entry(output_dir: str, cite_key: str) -> tuple[str, str]:
    """
    Extracts a bibtex entry from the built-in ``references.bib`` file
    based on the given cite key and dumps it into a separate file,
    which can be used in the generated report.
    The file will be named after the cite key (``cite_key.bib``).

    :param output_dir: output dir
    :param cite_key: cite key
    :return: name of created file, first cite key
    :raises ValueError: if the cite key cannot be found
    """
    database = _references_database()
    if cite_key not in database.entries:
        raise ValueError(f"Cite key {cite_key} does not exist in 'references.bib'")
    entry_database = pybtex.database.BibliographyData()
    entry_database.add_entry(cite_key, database.entries[cite_key])
    os.makedirs(join(output_dir, 'bib'), exist_ok=True)
    bib_file_name = join(output_dir, 'bib', f'{cite_key}.bib')
    entry_database.to_file(bib_file_name, bib_format='bibtex')
    return bib_file_name, cite_key


# --------------------------------------------------------------------------- figure jobs
#
# Figure jobs are module level functions with picklable arguments, so they can be
# executed in worker processes. DataFrame names are passed via ``DataFrame.attrs``,
# because custom attributes do not survive pickling.


def named(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Attach a (display) name to a data frame."""
    df.name = name
    df.attrs['name'] = name
    return df


def _restore_name(df: pd.DataFrame) -> pd.DataFrame:
    if 'name' in df.attrs:
        df.name = df.attrs['name']
    return df


def render_job(kind: str, file_names: list[str], values_df, **kwargs) -> None:
    """Render one figure (worker entry point)."""
    if isinstance(values_df, dict):
        values_df = {k: _restore_name(v) for k, v in values_df.items()}
    else:
        values_df = _restore_name(values_df)
    stdev_df = kwargs.get('stdev_df')
    if stdev_df is not None:
        kwargs['stdev_df'] = _restore_name(stdev_df)
    {
        'horizontal_bar_chart': figures.render_horizontal_bar_chart,
        'line_graph': figures.render_line_graph,
        'violin_plot': figures.render_violin_plot,
        'tag_violin_plot': figures.render_tag_violin_plot,
    }[kind](file_names, values_df, **kwargs)


def gam_job(
    name: str,
    values_df: pd.DataFrame,
    output_dir: str,
    image_file_names: list[str],
    data_formats: Iterable[str] = DATA_FORMATS,
    confidence_interval: float = 0.95,
    caption: str | None = None,
    y_axis_label: str | None = None,
) -> None:
    """
    Fit generalized additive models (GAMs) to all columns of the data frame, export the
    model predictions and render them (worker entry point).
    """
    values_df = _restore_name(values_df)
    x_grid = None
    gam_values_df = None
    index_values = values_df.index.to_numpy(dtype=np.float64)
    for column in values_df.columns:
        column_values = values_df[column].to_numpy(dtype=np.float64)
        valid = np.isfinite(column_values) & np.isfinite(index_values)
        if not valid.any():
            raise ValueError(f"No valid evaluation values in '{column}'.")
        X = index_values[valid][:, None]
        y = column_values[valid]
        # numpy re-implementation of pygam.LinearGAM, see tempo_eval.gam for how to switch back
        gam = linear_gam_class()().gridsearch(X, y, progress=False)
        if x_grid is None:
            x_grid = gam.generate_X_grid(term=0, n=100)
            gam_values_df = pd.DataFrame(index=x_grid.reshape(x_grid.shape[0]))
            gam_values_df.index.name = values_df.index.name
        gam_values_df[column] = gam.predict(x_grid)
        if confidence_interval:
            cf = gam.confidence_intervals(x_grid)
            gam_values_df[column + '_lowerci'] = cf[:, 0]
            gam_values_df[column + '_upperci'] = cf[:, 1]
    named(gam_values_df, values_df.name)
    figures.render_line_graph(
        image_file_names, gam_values_df, confidence_interval=True, caption=caption, y_axis_label=y_axis_label
    )
    export_data(name, gam_values_df, output_dir, formats=data_formats)


class _ImmediateExecutor(Executor):
    """Executes submitted functions immediately in the calling process."""

    def submit(self, fn, /, *args, **kwargs) -> Future:
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as e:  # noqa: BLE001 - delivered via the future
            future.set_exception(e)
        return future


# Beyond ~8 workers, the serial main process (reading, evaluating, writing markdown) is the
# bottleneck, while every worker costs ~400 MB of memory (measured with smc_mirex, size L).
MAX_DEFAULT_JOBS = 8


def default_jobs() -> int:
    """Default number of worker processes: the number of usable CPUs, but at most 8."""
    return max(1, min(os.process_cpu_count() or 1, MAX_DEFAULT_JOBS))


class FigureRenderer:
    """
    Renders figures either immediately (``jobs=1``) or in a pool of worker processes.
    Use as context manager; leaving the context waits for all jobs and re-raises the
    first error.
    """

    def __init__(self, jobs: int = 1) -> None:
        self.jobs = max(1, jobs)
        self._executor: Executor | None = None
        self._futures: list[Future] = []

    def __enter__(self) -> FigureRenderer:
        if self.jobs > 1:
            self._executor = ProcessPoolExecutor(
                max_workers=self.jobs, initializer=_init_worker, initargs=(logger.getEffectiveLevel(),)
            )
        else:
            self._executor = _ImmediateExecutor()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self.wait()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=exc_type is not None)

    def submit(self, fn: Callable, *args, **kwargs) -> None:
        if isinstance(self._executor, _ImmediateExecutor):
            # raise immediately, like the historic implementation
            self._executor.submit(fn, *args, **kwargs).result()
            return
        # Pickle the job *now*: ProcessPoolExecutor pickles arguments later in a feeder thread,
        # while the main thread may still be using the same DataFrames (e.g. exporting them).
        # pandas is not thread-safe, so this could send corrupted data to the worker.
        payload = pickle.dumps((fn, args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
        self._futures.append(self._executor.submit(_run_pickled, payload))

    def wait(self) -> None:
        futures, self._futures = self._futures, []
        for future in futures:
            future.result()


def _run_pickled(payload: bytes):
    """Run a job pickled by :py:meth:`FigureRenderer.submit` (worker entry point)."""
    fn, args, kwargs = pickle.loads(payload)
    return fn(*args, **kwargs)


def _init_worker(log_level: int) -> None:
    import matplotlib

    matplotlib.use('Agg')
    logging.getLogger('tempo_eval').setLevel(log_level)
