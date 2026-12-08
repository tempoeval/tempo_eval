"""
Report sections that consist mainly of tables: annotation metadata, basic statistics,
result tables, significance matrices and lists of differing items.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from tempo_eval.annotations import Annotations
from tempo_eval.evaluation import ACC1, ACC2, PSCORE, mcnemar
from tempo_eval.metrics import AverageResults, EstimatorResults, EvalResults, Metric
from tempo_eval.report import _output
from tempo_eval.report._context import ReportContext
from tempo_eval.statistics import (
    basic_statistics_from_tempi,
    item_ids_for_differing_annotations,
    significant_difference,
)

logger = logging.getLogger('tempo_eval')


# --------------------------------------------------------------------------- metadata


def _md_table_escape(s: str) -> str:
    return s.replace('|', '\\|').replace('*', '\\*').replace('_', '\\_').replace('\n', '<br>')


def print_annotation_metadata(ctx: ReportContext, annotation_set: Annotations) -> None:
    """
    Print basic annotations metadata contained in
    :py:class:`jams.AnnotationMetadata`.

    Note that we attempt to honor ``bibtex`` and ``ref_url``
    entries in the annotator sandbox. If you are interested
    those showing up, please add them to your jams.
    """
    logger.debug('Printing annotation metadata...')
    md = ctx.md
    for name in sorted(annotation_set):
        md.h3(f'{name}')
        md.writeln('| Attribute | Value |\n| --- | --- |')
        annotations = annotation_set[name]
        if annotations:
            metadata = next(iter(annotations.values())).annotation_metadata
            _print_metadata_rows(ctx, metadata)
        md.writeln()


def _print_metadata_rows(ctx: ReportContext, metadata) -> None:
    md = ctx.md
    md.writeln(f'| **Corpus** | {metadata.corpus} |')
    md.writeln(f'| **Version** | {metadata.version} |')
    curator_name, curator_email = metadata.curator['name'], metadata.curator['email']
    if curator_name and curator_email:
        md.writeln(f'| **Curator** | [{curator_name}](mailto:{curator_email}) |')
    elif curator_name:
        md.writeln(f'| **Curator** | {curator_name} |')
    elif curator_email:
        md.writeln(f'| **Curator** | [{curator_email}](mailto:{curator_email}) |')
    for label, value in (
        ('Validation', metadata.validation),
        ('Data&nbsp;Source', metadata.data_source),
        ('Annotation&nbsp;Tools', metadata.annotation_tools),
        ('Annotation&nbsp;Rules', metadata.annotation_rules),
    ):
        if value:
            md.writeln(f'| **{label}** | {value} |')

    for k in metadata.annotator.keys():
        value = metadata.annotator[k]
        if k.lower() == 'bibtex':
            md.write(f'| **Annotator,&nbsp;{k}** |')
            for entry in [value] if isinstance(value, str) else value:
                _write_bibtex(ctx, entry, value)
            md.writeln()
        elif k.lower() == 'ref_url':
            md.writeln(f'| **Annotator,&nbsp;{k}** | [{_md_table_escape(value)}]({value}) |')
        else:
            md.writeln(f'| **Annotator,&nbsp;{k}** | {_md_table_escape(value)} |')


def _write_bibtex(ctx: ReportContext, bibtex_entry: str, annotator_value) -> None:
    try:
        bib_file_name, first_cite_key = _output.dump_bibtex_entry(ctx.output_dir, bibtex_entry)
        ctx.md.write(f'[{_md_table_escape(first_cite_key)}]({_output.dir_filename(bib_file_name)}) |')
    except Exception as e:  # noqa: BLE001 - fall back to the raw value
        logger.error(f'Failed to parse annotator bibtex field: {e}\nbibtex: {bibtex_entry}')
        ctx.md.writeln(f'{_md_table_escape(annotator_value)} |')


def print_basic_statistics(ctx: ReportContext, name: str, tempi: dict[str, dict[str, float]], estimates: bool) -> None:
    """Print basic statistics."""
    logger.debug(f'Printing basic statistics to {name} ...')
    ctx.md.h2('Basic Statistics')
    values_df = basic_statistics_from_tempi({v: t.values() for v, t in tempi.items()}, estimates=estimates)
    ctx.table(name, values_df, caption='Basic statistics.', float_format=':.2f')


# --------------------------------------------------------------------------- result tables


def _raw_values(results: dict[str, EstimatorResults], column: int) -> pd.DataFrame:
    """Raw (per item) values of all estimators for one tolerance, items sorted by id."""
    first = next(iter(results.values()))
    order = sorted(range(len(first.item_ids)), key=first.item_ids.__getitem__)
    raw_values_df = pd.DataFrame(
        {estimator: r.array[order, column] for estimator, r in results.items()},
        index=[first.item_ids[i] for i in order],
    )
    raw_values_df.index.name = 'Item'
    return raw_values_df


def print_accuracy_table(
    ctx: ReportContext,
    name: str,
    acc1_eval_results: EvalResults,
    acc2_eval_results: EvalResults,
    acc1_averages: AverageResults,
    acc2_averages: AverageResults,
    ref_name: str,
    tolerances: Sequence[float],
    tolerance: float,
) -> None:
    """Print accuracy results as table."""
    logger.debug(f'Printing accuracy table to {name} ...')
    md = ctx.md
    md.h3(f'Accuracy Results for {ref_name}')
    tolerance_index = list(tolerances).index(tolerance)

    index = list(acc1_averages[ref_name].keys())
    values_df = pd.DataFrame(
        {
            ACC1.name: [acc1_averages[ref_name][i][0][tolerance_index] for i in index],
            ACC2.name: [acc2_averages[ref_name][i][0][tolerance_index] for i in index],
        },
        index=index,
    )
    values_df.index.name = 'Estimator'
    values_df = values_df.sort_values(by=[ACC1.name], ascending=False, kind='stable')
    ctx.table(
        f'{name}_{ref_name}_accuracy_tol04',
        values_df,
        column_strong=pd.Series.max,
        caption=f'Mean accuracy of estimates compared to version {md.to_headline_link(ref_name)} '
        f'with 4% tolerance ordered by {ACC1.formatted_name}.',
    )
    for results, metric in ((acc1_eval_results, ACC1), (acc2_eval_results, ACC2)):
        ctx.raw_data_links(
            f'{name}_{ref_name}_raw_{metric.name.lower()}_tol04',
            _raw_values(results[ref_name], tolerance_index),
            metric.formatted_name,
        )


def print_mirex_table(
    ctx: ReportContext,
    name: str,
    metrics: Sequence[Metric],
    results: Sequence[EvalResults],
    averages: Sequence[AverageResults],
    ref_name: str,
    tolerances: Sequence[float],
    tolerance: float,
) -> None:
    """Print MIREX results (P-Score, One Correct, Both Correct) as table."""
    logger.debug(f'Printing tolerance table to {name} ...')
    md = ctx.md
    md.h3(f'MIREX Results for {ref_name}')
    tolerance_index = list(tolerances).index(tolerance)

    index = list(averages[0][ref_name].keys())
    values_df = pd.DataFrame(
        {
            metric.name: [result[ref_name][i][0][tolerance_index] for i in index]
            for metric, result in zip(metrics, averages, strict=True)
        },
        index=index,
    )
    values_df.index.name = 'Estimator'
    values_df = values_df.sort_values(by=[PSCORE.name], ascending=False, kind='stable')
    ctx.table(
        f'{name}_{ref_name}_tolerance',
        values_df,
        column_strong=pd.Series.max,
        caption=f'Compared to {md.to_headline_link(ref_name)} with {tolerance:.1%} tolerance.',
    )
    # note: raw data is exported for the first tolerance (historic behavior)
    for metric, result in zip(metrics, results, strict=True):
        ctx.raw_data_links(
            f'{name}_{ref_name}_raw_{metric.name.lower()}', _raw_values(result[ref_name], 0), metric.formatted_name
        )


def _closest_to_zero(series: pd.Series) -> float:
    """Value closest to zero."""
    am = series.abs().min()
    return am if am in series.values else -am


def print_mean_stdev_table(
    ctx: ReportContext,
    name: str,
    metric1: Metric,
    metric2: Metric,
    results1: EvalResults,
    results2: EvalResults,
    average_results1: AverageResults,
    average_results2: AverageResults,
    ref_name: str,
) -> None:
    """Print mean/stdev results table."""
    logger.debug(f'Printing M{metric1.name} table to {name} ...')
    md = ctx.md
    md.h3(f'Mean {metric1.formatted_name}/{metric2.formatted_name} Results for {ref_name}')

    scale_factor = 100.0 if metric1.unit == '%' else 1.0
    index = list(average_results1[ref_name].keys())
    values_df = pd.DataFrame(
        {
            metric1.name + '_MEAN': [average_results1[ref_name][e][0][0] for e in index],
            metric1.name + '_STDEV': [average_results1[ref_name][e][1][0] for e in index],
            metric2.name + '_MEAN': [average_results2[ref_name][e][0][0] for e in index],
            metric2.name + '_STDEV': [average_results2[ref_name][e][1][0] for e in index],
        },
        index=index,
    ).map(lambda x: x * scale_factor)  # make sure we have percent values!
    values_df.index.name = 'Estimator'

    # sort by absolute value of either mean or stdev
    if metric1.signed:
        order_column = metric1.name + '_STDEV'
        caption = (
            f'Mean {metric1.name}/{metric2.name} for estimates compared to version '
            f'{md.to_headline_link(ref_name)} ordered by standard deviation.'
        )
    else:
        order_column = metric1.name + '_MEAN'
        caption = (
            f'Mean {metric1.name}/{metric2.name} for estimates compared to version '
            f'{md.to_headline_link(ref_name)} ordered by mean.'
        )
    values_df = values_df.sort_values(by=order_column, key=abs, kind='stable')

    ctx.table(f'{name}_{ref_name}_m{metric1.name.lower()}', values_df, column_strong=_closest_to_zero, caption=caption)
    for results, metric in ((results1, metric1), (results2, metric2)):
        ctx.raw_data_links(
            f'{name}_{ref_name}_raw_{metric.name.lower()}', _raw_values(results[ref_name], 0), metric.formatted_name
        )


# --------------------------------------------------------------------------- significance

_MCNEMAR_CAPTION = (
    'McNemar p-values, using reference annotations {early} as groundtruth with {metric} '
    '[[{cite}]({bibtex})]. H<sub>0</sub>: both estimators disagree with the groundtruth to '
    'the same amount. If p<=ɑ, reject H<sub>0</sub>, i.e. we have a significant '
    'difference in the disagreement with the groundtruth. In the table, p-values<0.05 '
    'are set in bold.'
)
_TTEST_CAPTION = (
    'Paired t-test p-values, using reference annotations {early} as groundtruth with {metric}. '
    'H<sub>0</sub>: the true mean difference between paired samples is zero. If p<=ɑ, reject '
    'H<sub>0</sub>, i.e. we have a significant difference between estimates from the two algorithms. '
    'In the table, p-values<0.05 are set in bold.'
)


def print_significance_matrix(
    ctx: ReportContext,
    base_name: str,
    results: EvalResults,
    metric: Metric,
    tolerances: Sequence[float] = (0.0,),
    tolerance: float = 0.0,
) -> None:
    """Print significance matrix (t-test or McNemar p-values) for comparison results."""
    logger.debug(f'Printing significance difference matrix ({metric.name}) to {base_name} ...')
    md = ctx.md
    tolerance_index = list(tolerances).index(tolerance)
    cite_key, bibtex = ctx.bib_link('Gouyon2006')
    # only the column for the tolerance of interest is needed
    selected = {
        groundtruth: {
            estimator: EstimatorResults(r.item_ids, r.array[:, tolerance_index : tolerance_index + 1])
            for estimator, r in estimators.items()
        }
        for groundtruth, estimators in results.items()
    }
    p_values = significant_difference(metric, selected)

    if metric.significant_difference_function == mcnemar:
        df_name, caption_template = 'McNemar p-values', _MCNEMAR_CAPTION
    else:
        df_name, caption_template = 't-test p-values', _TTEST_CAPTION

    for groundtruth, rows in p_values.items():
        legend = sorted(rows)
        values_df = pd.DataFrame({e1: [rows[e1][e2][0] for e2 in legend] for e1 in legend}, index=legend)
        values_df.name = df_name
        values_df.index.name = 'Estimator'
        # note: the file name does not contain the ground truth (historic behavior)
        ctx.table(
            f'{base_name}_{metric.name.lower()}_significance',
            values_df,
            caption=caption_template.format(
                early=md.to_headline_link(groundtruth), metric=metric.formatted_name, cite=cite_key, bibtex=bibtex
            ),
            strong=lambda p: p <= 0.05,
        )


# --------------------------------------------------------------------------- differing items


def _escape_item(item_id: str) -> str:
    return item_id.replace('_', '\\_').replace('.jams', '')


def print_differing_items(
    ctx: ReportContext,
    base_name: str,
    comparison_results: EvalResults,
    metric: Metric,
    tolerances: Sequence[float],
    tolerance: float,
) -> None:
    """
    Print lists of items that have been annotated differently by
    either different estimators or references.
    """
    logger.debug(f'Printing differing items ({metric.name}) to {base_name} ...')
    md = ctx.md
    corpus = ctx.corpus
    reference_tempi = corpus.reference_plain_tempi
    estimated_tempi = corpus.tempi(ACC1, estimates=True)
    tolerance_index = list(tolerances).index(tolerance)

    md.h4(f'Differing Items {metric.formatted_name}')
    md.paragraph(
        f'Items with different tempo annotations ({metric.formatted_name}, 4% tolerance) in different versions:'
    )
    diff = item_ids_for_differing_annotations(comparison_results)

    diff_in_all = None
    for groundtruth in sorted(diff):
        for estimate in sorted(diff[groundtruth]):
            differing_item_ids = sorted(diff[groundtruth][estimate][tolerance_index])
            csv_file_name = _output.create_file(
                ctx.output_dir, f'{base_name}_{groundtruth}_{estimate}_diff_items_tol04_{metric.name.lower()}'
            )
            with open(csv_file_name, 'w', newline='', encoding='UTF-8') as csv_file:
                w = csv.writer(csv_file)
                w.writerow(['Item', 'Reference', 'Estimate'])
                for item_id in differing_item_ids:
                    w.writerow(
                        [
                            item_id,
                            reference_tempi[groundtruth].get(item_id, np.nan),
                            estimated_tempi[estimate].get(item_id, np.nan),
                        ]
                    )

            if differing_item_ids:
                md.writeln(
                    f'{md.to_headline_link(groundtruth)} compared with {md.to_headline_link(estimate)} '
                    f'({len(differing_item_ids)} differences):',
                    emphasize=True,
                )
                _write_item_list(md, differing_item_ids)
                md.writeln()
                md.paragraph(f'[CSV]({_output.dir_filename(csv_file_name)} "Download list as CSV")')
            else:
                md.paragraph(
                    f'{md.to_headline_link(groundtruth)} compared with {md.to_headline_link(estimate)}: '
                    'No differences.',
                    emphasize=True,
                )
            ids = set(differing_item_ids)
            diff_in_all = ids if diff_in_all is None else diff_in_all & ids

    if diff_in_all is None:
        return
    if not diff_in_all:
        md.writeln("All tracks were estimated 'correctly' by at least one system.", strong=True)
        return

    # simply take the first beat reference for now
    first_cvs = next(iter(corpus.c_vars.values()), {})
    csv_file_name = _output.create_file(ctx.output_dir, f'{base_name}_all_diff_items_tol04_{metric.name.lower()}')
    references = list(corpus.tempo_references)
    estimates = list(corpus.tempo_estimates)
    with open(csv_file_name, 'w', newline='', encoding='UTF-8') as csv_file:
        w = csv.writer(csv_file)
        w.writerow(['Item', 'cvar', *references, *estimates])
        for item_id in sorted(diff_in_all):
            w.writerow(
                [
                    item_id,
                    first_cvs.get(item_id, ''),
                    *(reference_tempi[version].get(item_id, np.nan) for version in references),
                    *(estimated_tempi[version].get(item_id, np.nan) for version in estimates),
                ]
            )

    count = '' if len(diff_in_all) == 1 else f'{len(diff_in_all)} '
    noun = 'item' if len(diff_in_all) == 1 else 'items'
    md.writeln(
        f"None of the estimators estimated the following {count}{noun} 'correctly' using {metric.formatted_name}:",
        strong=True,
    )
    _write_item_list(md, sorted(diff_in_all))
    md.writeln()
    md.paragraph(f'[CSV]({_output.dir_filename(csv_file_name)} "Download list as CSV")')


def _write_item_list(md, item_ids: Sequence[str]) -> None:
    # never print more than 11 items...
    for i, item_id in enumerate(item_ids):
        md.write(f"'{_escape_item(item_id)}' ")
        if i == 10:
            md.write('...')
            break
