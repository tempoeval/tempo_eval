"""
Shared state of a corpus report: the markdown writer, output settings and the corpus
data with caches for extracted values and evaluation results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd

from tempo_eval.annotations import Annotations, TagAnnotations, extract_c_var_from_beats, extract_tempo
from tempo_eval.markdown_writer import MarkdownWriter
from tempo_eval.metrics import EvalResults, Metric
from tempo_eval.report import _output
from tempo_eval.report._output import FigureRenderer
from tempo_eval.statistics import items_per_tag


class Size(IntEnum):
    """
    Report sizes.
    """

    S = 0  #: Report size "small".
    M = 50  #: Report size "medium".
    L = 100  #: Report size "large".
    XL = 150  #: Report size "extra large". Reserved for experimental metrics.


@dataclass
class CorpusData:
    """
    Annotations of a corpus plus lazily computed, cached derived values, so that each
    value is extracted (and each metric evaluated) only once per report.
    """

    tempo_references: Annotations
    tempo_estimates: Annotations
    beat_references: Annotations
    tag_references: TagAnnotations
    _tempi: dict = field(default_factory=dict, repr=False)
    _results: dict = field(default_factory=dict, repr=False)

    def tempi(self, metric: Metric, estimates: bool = False) -> dict[str, dict[str, Any]]:
        """Tempi extracted with the metric's extract function (cached)."""
        key = (metric.extract_function, estimates)
        if key not in self._tempi:
            self._tempi[key] = metric.extract_tempi(self.tempo_estimates if estimates else self.tempo_references)
        return self._tempi[key]

    @cached_property
    def reference_plain_tempi(self) -> dict[str, dict[str, float]]:
        """Most salient reference tempo per version and item."""
        return {
            version: {item_id: extract_tempo(a) for item_id, a in annotations.items()}
            for version, annotations in self.tempo_references.items()
        }

    def evaluate(self, metric: Metric, tolerances: list[float] | None = None) -> EvalResults:
        """Evaluate estimates against references with the given metric (cached)."""
        key = (metric.name, None if tolerances is None else tuple(tolerances))
        if key not in self._results:
            self._results[key] = metric.eval_tempi(
                self.tempi(metric), self.tempi(metric, estimates=True), tolerances=tolerances
            )
        return self._results[key]

    @cached_property
    def c_vars(self) -> dict[str, dict[str, float]]:
        """Coefficient of variation of the beat-based tempo per beat reference version and item."""
        return extract_c_var_from_beats(self.beat_references)

    @cached_property
    def items_per_tag(self) -> dict[str, dict[str, dict[str, set[str]]]]:
        """Item ids per namespace, tag reference version and tag."""
        return {namespace: items_per_tag(refs) for namespace, refs in self.tag_references.items()}


@dataclass
class ReportContext:
    """Everything a report section needs to write its output."""

    md: MarkdownWriter
    output_dir: str
    size: Size
    corpus: CorpusData
    renderer: FigureRenderer
    figure_formats: tuple[str, ...] = _output.IMAGE_FORMATS
    data_formats: tuple[str, ...] = _output.DATA_FORMATS

    # ------------------------------------------------------------------ figures

    def _figure(self, name: str, images: list[str], caption: Any, tables: dict[str, str] | None = None) -> None:
        self.md.figure(
            tables=tables or {},
            images={fmt: _output.dir_filename(f) for fmt, f in zip(self.figure_formats, images, strict=True)},
            caption=caption,
        )

    def horizontal_bar_chart(
        self,
        name: str,
        values_df: pd.DataFrame,
        stdev_df: pd.DataFrame | None = None,
        caption: Any = None,
        x_axis_label: str | None = None,
    ) -> None:
        """Print a figure featuring horizontal bars with caption etc."""
        images = _output.image_file_names(name, self.output_dir, self.figure_formats)
        self.renderer.submit(
            _output.render_job,
            'horizontal_bar_chart',
            images,
            _with_name(values_df),
            stdev_df=None if stdev_df is None else _with_name(stdev_df),
            caption=caption,
            x_axis_label=x_axis_label,
        )
        df = (
            values_df
            if stdev_df is None
            else pd.merge(values_df, stdev_df, how='left', left_index=True, right_index=True)
        )
        tables = _output.export_data(name, df, self.output_dir, self.data_formats)
        self._figure(name, images, caption, tables)

    def violin_plot(
        self, name: str, values_df: pd.DataFrame, caption: Any = None, axis_label: str | None = None
    ) -> None:
        """Print a figure featuring a violin plot with caption etc."""
        images = _output.image_file_names(name, self.output_dir, self.figure_formats)
        self.renderer.submit(
            _output.render_job, 'violin_plot', images, _with_name(values_df), caption=caption, axis_label=axis_label
        )
        tables = _output.export_data(name, values_df, self.output_dir, self.data_formats)
        self._figure(name, images, caption, tables)

    def tag_violin_plot(
        self, name: str, values_df: dict[str, pd.DataFrame], caption: Any = None, axis_label: str | None = None
    ) -> None:
        """Print a figure featuring tag-specific violin plots with caption etc."""
        images = _output.image_file_names(name, self.output_dir, self.figure_formats)
        self.renderer.submit(
            _output.render_job,
            'tag_violin_plot',
            images,
            {tag: _with_name(df) for tag, df in values_df.items()},
            caption=caption,
            axis_label=axis_label,
        )
        self._figure(name, images, caption)

    def line_graph(
        self, name: str, values_df: pd.DataFrame, caption: Any = None, y_axis_label: str | None = None
    ) -> None:
        """Print a line graph (columns in alphabetical order)."""
        values_df = _output.named(values_df.reindex(sorted(values_df.columns), axis=1), _name(values_df))
        images = _output.image_file_names(name, self.output_dir, self.figure_formats)
        self.renderer.submit(
            _output.render_job, 'line_graph', images, values_df, caption=caption, y_axis_label=y_axis_label
        )
        tables = _output.export_data(name, values_df, self.output_dir, self.data_formats)
        self._figure(name, images, caption, tables)

    def gam_plot(
        self, name: str, values_df: pd.DataFrame, caption: Any = None, y_axis_label: str | None = None
    ) -> None:
        """
        Fit a generalized additive model (GAM) to each column of the given data frame
        and print a figure of the model predictions.
        """
        values_df = _output.named(values_df.reindex(sorted(values_df.columns), axis=1), _name(values_df))
        images = _output.image_file_names(name, self.output_dir, self.figure_formats)
        self.renderer.submit(
            _output.gam_job,
            name,
            values_df,
            self.output_dir,
            images,
            data_formats=self.data_formats,
            caption=caption,
            y_axis_label=y_axis_label,
        )
        self._figure(name, images, caption, _output.data_file_names(name, self.output_dir, self.data_formats))

    def table(self, name: str, values_df: pd.DataFrame, **kwargs) -> dict[str, str]:
        """Export data and print it as markdown table."""
        tables = _output.export_data(name, values_df, self.output_dir, self.data_formats)
        self.md.table(values_df, tables=tables, **kwargs)
        return tables

    def raw_data_links(self, name: str, values_df: pd.DataFrame, formatted_metric_name: str) -> None:
        """Export raw data and print download links."""
        raw_tables = _output.export_data(name, values_df, self.output_dir, self.data_formats)
        self.md.write(f'Raw data {formatted_metric_name}: ')
        for k, v in raw_tables.items():
            self.md.write(f'[{k.upper()}]({v} "Download raw data as {k.upper()}") ')
        self.md.paragraph()

    def cite(self, cite_key: str) -> None:
        """Print a reference to an entry of the built-in bibliography."""
        bib_file_name, cite_key = _output.extract_bibtex_entry(self.output_dir, cite_key)
        self.md.paragraph(f'See [[{cite_key}]({_output.dir_filename(bib_file_name)})].')

    def bib_link(self, cite_key: str) -> tuple[str, str]:
        """Built-in bibliography entry as (cite key, relative file name)."""
        bib_file_name, cite_key = _output.extract_bibtex_entry(self.output_dir, cite_key)
        return cite_key, _output.dir_filename(bib_file_name)


def _name(df: pd.DataFrame) -> str:
    return getattr(df, 'name', None) or df.attrs.get('name', 'No Name')


def _with_name(df: pd.DataFrame) -> pd.DataFrame:
    name = getattr(df, 'name', None)
    if name is not None:
        df.attrs['name'] = name
    return df


def metric_label(metric: Metric, prefix: str = '', suffix: str = '') -> str:
    """Axis label such as ``Mean Accuracy1 (%)``."""
    label = f'{prefix}{metric.name}{suffix}'
    return f'{label} ({metric.unit})' if metric.unit else label


def as_float_list(values: np.ndarray | list) -> list:
    return values.tolist() if isinstance(values, np.ndarray) else list(values)
