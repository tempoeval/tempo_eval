"""
Subset evaluations: metric values for subsets of the reference items, built around
beat stability (coefficient of variation), tempo intervals and tags.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tempo_eval.evaluation import ACC1, ACC2, BOTH_CORRECT, ONE_CORRECT, PSCORE
from tempo_eval.metrics import EstimatorResults, EvalResults, Metric, mean_std
from tempo_eval.report._context import ReportContext, metric_label
from tempo_eval.statistics import tempo_interval_masks

logger = logging.getLogger('tempo_eval')

C_VAR_THRESHOLDS = [round(t, 4) for t in np.arange(0, 0.505, 0.005)]
_MEAN_METRICS = (ACC1, ACC2, PSCORE, BOTH_CORRECT, ONE_CORRECT)


def _subset_mean(results: EstimatorResults, mask: np.ndarray, undefined_value: float) -> float:
    """Mean of the first result column over the masked items (like ``Metric.averages``)."""
    values = results.array[mask]
    if values.shape[0] == 0:
        return undefined_value
    return mean_std(values)[0][0]


def _subset_means(
    results: dict[str, EstimatorResults], legend: Sequence[str], masks: np.ndarray, undefined_value: float
) -> dict[str, list[float]]:
    return {
        estimator: [_subset_mean(results[estimator], mask, undefined_value) for mask in masks] for estimator in legend
    }


def _aligned(values: dict[str, float], item_ids: Sequence[str]) -> np.ndarray:
    """Values for the given items (NaN for unknown items)."""
    return np.array([values.get(i, np.nan) for i in item_ids], dtype=np.float64)


def print_subset_evaluations(
    ctx: ReportContext, base_name: str, metrics: Sequence[Metric], eval_results: Sequence[EvalResults] | None
) -> None:
    """
    Print an evaluation over several subsets built around tags,
    tempo intervals or beat stability.

    :param ctx: report context
    :param base_name: base name for files
    :param metrics: metrics used for reference subsets
    :param eval_results: existing results for the given metrics (same order), computed if ``None``
    """
    corpus = ctx.corpus
    if not corpus.tempo_references:
        return
    if eval_results is None:
        eval_results = [corpus.evaluate(metric) for metric in metrics]

    if corpus.beat_references:
        for metric, result in zip(metrics, eval_results, strict=True):
            print_metric_over_c_var(ctx, base_name, metric, result)

    for metric, result in zip(metrics, eval_results, strict=True):
        print_metric_over_tempo_interval(ctx, base_name, metric, result)

    for metric, result in zip(metrics, eval_results, strict=True):
        print_metric_per_tempo(ctx, base_name, metric, result)

    if corpus.tag_references:
        for metric, result in zip(metrics, eval_results, strict=True):
            print_metric_per_tag(ctx, base_name, metric, result)


def _legend(eval_results: EvalResults) -> list[str]:
    return list(next(iter(eval_results.values())).keys())


def print_metric_over_c_var(ctx: ReportContext, base_name: str, metric: Metric, eval_results: EvalResults) -> None:
    """
    Prints a subset evaluation over items from the reference
    datasets that fall below a certain coefficient of variation (CV).
    """
    logger.debug(f'Printing accuracy over c-var to {base_name} ...')
    md = ctx.md
    md.h3(f'{metric.formatted_name} on c<sub>var</sub>-Subsets')
    md.paragraph(
        'How well does an estimator perform, when only '
        'taking tracks into account that have a c<sub>var</sub>-value '
        'of less than τ, i.e., have a more or less stable beat?'
    )
    legend = _legend(eval_results)
    y_axis_label = metric_label(metric, prefix='Mean ')
    thresholds = np.array(C_VAR_THRESHOLDS)

    for c_var_ref_name in sorted(ctx.corpus.c_vars):
        c_vars = ctx.corpus.c_vars[c_var_ref_name]
        for tempo_ref_name in sorted(eval_results):
            results = eval_results[tempo_ref_name]
            item_ids = next(iter(results.values())).item_ids
            masks = _aligned(c_vars, item_ids)[None, :] < thresholds[:, None]
            values_df = pd.DataFrame(_subset_means(results, legend, masks, np.nan), index=C_VAR_THRESHOLDS)
            values_df.name = f'Mean {metric.name} Depending on Coefficient of Variation'
            values_df.index.name = 'τ'

            md.h4(
                f'{metric.formatted_name} on c<sub>var</sub>-Subsets for {tempo_ref_name} based on '
                f'c<sub>var</sub>-Values from {c_var_ref_name}'
            )
            ctx.line_graph(
                f'{base_name}_{tempo_ref_name}_{c_var_ref_name}_cv_{metric.name.lower()}',
                values_df,
                caption=f'Mean {metric.formatted_name} compared to version {md.to_headline_link(tempo_ref_name)} for '
                f'tracks with c<sub>var</sub> < τ based on beat annotations from '
                f'{md.to_headline_link(tempo_ref_name)}.',  # historic: names the tempo reference
                y_axis_label=y_axis_label,
            )


def print_metric_over_tempo_interval(
    ctx: ReportContext, base_name: str, metric: Metric, eval_results: EvalResults, tol: float = 10.0
) -> None:
    """
    Prints a subset evaluation over reference items that fall
    into a specific tempo interval ``[T-tol,T+tol]``.
    """
    logger.debug(f'Printing {metric.name} over interval to {base_name} ...')
    md = ctx.md
    md.h3(f'{metric.formatted_name} on Tempo-Subsets')
    md.paragraph(
        'How well does an estimator perform, when only '
        'taking a subset of the reference annotations into '
        f'account? The graphs show mean {metric.formatted_name} for reference subsets '
        'with tempi in [T-10,T+10] BPM. '
        'Note that the graphs do not show confidence '
        'intervals and that some values may be based on very '
        'few estimates.'
    )
    intervals = [(s, s + 2 * tol) for s in np.arange(-tol, 300.0 - tol + 1.0, 1.0)]
    interval_centers = [round((hi - lo) / 2 + lo, 4) for lo, hi in intervals]
    legend = _legend(eval_results)
    y_axis_label = metric_label(metric, prefix='Mean ')

    for tempo_ref_name in sorted(eval_results):
        results = eval_results[tempo_ref_name]
        item_ids = next(iter(results.values())).item_ids
        tempi = _aligned(ctx.corpus.reference_plain_tempi[tempo_ref_name], item_ids)
        masks = tempo_interval_masks(tempi, intervals)
        values_df = pd.DataFrame(_subset_means(results, legend, masks, metric.best_value), index=interval_centers)
        values_df.name = f'Mean {metric.name} for Tempo T ±{tol} BPM'
        values_df.index.name = 'T (BPM)'

        md.h4(f'{metric.formatted_name} on Tempo-Subsets for {tempo_ref_name}')
        ctx.line_graph(
            f'{base_name}_{tempo_ref_name}_inter_{metric.name.lower()}',
            values_df,
            caption=f'Mean {metric.formatted_name} for estimates compared '
            f'to version {md.to_headline_link(tempo_ref_name)} '
            f'for tempo intervals around T.',
            y_axis_label=y_axis_label,
        )


def print_metric_per_tempo(ctx: ReportContext, base_name: str, metric: Metric, eval_results: EvalResults) -> None:
    """Prints a GAM-based visualization of metric values depending on the reference tempo."""
    logger.debug(f'Printing estimated {metric.name} on tempo to {base_name} ...')
    md = ctx.md
    md.h3(f'Estimated {metric.formatted_name} for Tempo')
    md.paragraph(
        f'When fitting a generalized additive model (GAM) to {metric.formatted_name}-values '
        f'and a ground truth, what {metric.formatted_name} can we expect with confidence?'
    )
    legend = _legend(eval_results)

    for tempo_ref_name in sorted(eval_results):
        reference_tempi = ctx.corpus.reference_plain_tempi[tempo_ref_name]
        results = eval_results[tempo_ref_name]
        item_ids = list(reference_tempi.keys())
        values = {}
        for estimator in legend:
            r = results[estimator]
            positions = [r._positions.get(i) for i in item_ids]
            if all(p is not None for p in positions):
                values[estimator] = r.array[positions, 0]
            else:
                values[estimator] = [r.array[p, 0] if p is not None else np.nan for p in positions]
        values_df = pd.DataFrame(values, index=[reference_tempi[i] for i in item_ids])
        values_df.name = f'{metric.name} for Tempo in BPM'
        values_df.index.name = 'Tempo (BPM)'

        md.h4(f'Estimated {metric.formatted_name} for Tempo for {tempo_ref_name}')
        md.paragraph(
            f'Predictions of GAMs trained on {metric.formatted_name} '
            f'for estimates for reference {md.to_headline_link(tempo_ref_name)}.'
        )
        ctx.gam_plot(
            f'{base_name}_{tempo_ref_name}_tempo_gam_{metric.name.lower()}',
            values_df,
            caption=f'{metric.formatted_name} predictions of a generalized additive model (GAM) '
            f'fit to {metric.formatted_name} results for {md.to_headline_link(tempo_ref_name)}. '
            'The 95% confidence interval around the prediction is shaded in gray.',
            y_axis_label=metric_label(metric),
        )


def print_metric_per_tag(ctx: ReportContext, base_name: str, metric: Metric, eval_results: EvalResults) -> None:
    """
    Prints a subset evaluation over reference items that are
    tagged with a certain tag from one of the supported tag namespaces.
    """
    logger.debug(f'Printing {metric.name} over tag to {base_name} ...')
    md = ctx.md
    legend = _legend(eval_results)

    for namespace, tag_versions in ctx.corpus.items_per_tag.items():
        logger.debug(f"Using namespace '{namespace}'.")
        md.h3(f"{metric.formatted_name} for '{namespace}' Tags")
        md.paragraph(
            'How well does an estimator perform, '
            'when only taking tracks into account that are '
            'tagged with some kind of label? '
            'Note that some values may be based on very '
            'few estimates.'
        )
        for tag_ref_name, tag_items in tag_versions.items():
            if not tag_items:
                continue
            tags = sorted(tag_items, reverse=True)
            for tempo_ref_name in sorted(eval_results):
                md.h4(f"{metric.formatted_name} for '{namespace}' Tags for {tempo_ref_name}")
                name = f'{base_name}_{tag_ref_name}_{namespace}_{tempo_ref_name}_{metric.name.lower()}'
                caption_start = f'{metric.formatted_name} of estimates compared to version '
                caption_end = f"{md.to_headline_link(tempo_ref_name)} depending on tag from namespace '{namespace}'."
                results = eval_results[tempo_ref_name]
                if metric in _MEAN_METRICS:
                    _print_mean_per_tag(
                        ctx,
                        name,
                        metric,
                        results,
                        legend,
                        tags,
                        tag_items,
                        namespace,
                        'Mean ' + caption_start + caption_end,
                    )
                else:
                    _print_distribution_per_tag(
                        ctx, name, metric, results, tags, tag_items, namespace, caption_start + caption_end
                    )


def _print_distribution_per_tag(ctx, name, metric, results, tags, tag_items, namespace, caption) -> None:
    """Error metrics: plot the error distribution per tag."""
    tag_error_distributions = {}
    for tag in tags:
        item_index = sorted(tag_items[tag])
        raw_columns = {}
        for estimator in sorted(results):
            r = results[estimator]
            raw_columns[estimator] = [r.array[r._positions[i], 0] if i in r._positions else np.nan for i in item_index]
        raw_values_df = pd.DataFrame(raw_columns, index=item_index)
        raw_values_df.index.name = 'Tag'
        raw_values_df.name = f"{metric.name} Distributions for Tracks Tagged with '{namespace}' Tags"
        tag_error_distributions[tag] = raw_values_df
    ctx.tag_violin_plot(
        name, tag_error_distributions, caption=caption, axis_label=metric_label(metric, suffix=' Distribution')
    )


def _print_mean_per_tag(ctx, name, metric, results, legend, tags, tag_items, namespace, caption) -> None:
    """Accuracy-like metrics: plot the mean value per tag."""
    item_ids = next(iter(results.values())).item_ids
    masks = np.array([[i in tag_items[tag] for i in item_ids] for tag in tags], dtype=bool).reshape(len(tags), -1)
    tag_accuracies = _subset_means(results, legend, masks, metric.best_value)
    tag_accuracies_df = pd.DataFrame.from_dict(tag_accuracies, orient='index', columns=tags)
    tag_accuracies_df.name = f"Mean {metric.name} for Tracks Tagged with '{namespace}' Tags"
    tag_accuracies_df.index.name = 'Estimator'
    tag_accuracies_df = tag_accuracies_df.sort_index()
    tag_accuracies_df.name = f"Mean {metric.name} for Tracks Tagged with '{namespace}' Tags"
    ctx.horizontal_bar_chart(
        name, tag_accuracies_df, caption=caption, x_axis_label=metric_label(metric, prefix='Mean ')
    )
