"""
Report sections for references and estimates.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from tempo_eval.annotations import read_reference_annotations
from tempo_eval.evaluation import (
    ACC1,
    ACC2,
    AOE1,
    AOE2,
    APE1,
    APE2,
    BOTH_CORRECT,
    OE1,
    OE2,
    ONE_CORRECT,
    PE1,
    PE2,
    PSCORE,
    extract_c_var_from_beats,
)
from tempo_eval.metrics import EvalResults, Metric
from tempo_eval.report._context import ReportContext, Size, metric_label
from tempo_eval.report._subsets import C_VAR_THRESHOLDS, print_subset_evaluations
from tempo_eval.report._tables import (
    print_accuracy_table,
    print_annotation_metadata,
    print_basic_statistics,
    print_differing_items,
    print_mean_stdev_table,
    print_mirex_table,
    print_significance_matrix,
)
from tempo_eval.statistics import fraction_lt_c_var, tempo_interval_masks

logger = logging.getLogger('tempo_eval')


# --------------------------------------------------------------------------- references


def print_reference_eval(ctx: ReportContext, corpus_name: str) -> None:
    """Basic report part for reference annotations."""
    logger.info(f'Printing reference report {corpus_name}...')
    md = ctx.md
    corpus = ctx.corpus
    md.h1(f"References for '{corpus_name}'")
    md.h2('References')
    print_annotation_metadata(ctx, corpus.tempo_references)

    base_name = f'{corpus_name}_reference'
    print_basic_statistics(ctx, f'{base_name}_basic_stats', corpus.reference_plain_tempi, estimates=False)
    if ctx.size >= Size.M:
        print_percentage_over_interval(ctx, base_name, corpus.reference_plain_tempi)
        print_percentage_for_tag(ctx, base_name)
    if corpus.beat_references and ctx.size >= Size.L:
        print_tempo_variation(ctx, corpus_name)


def print_tempo_variation(ctx: ReportContext, corpus_name: str) -> None:
    """Print line graph for fraction of dataset with certain tempo variation (measured in CV)."""
    ctx.md.h2('Beat-Based Tempo Variation')
    fractions = fraction_lt_c_var(ctx.corpus.c_vars, thresholds=C_VAR_THRESHOLDS)
    values_df = pd.DataFrame(fractions, index=C_VAR_THRESHOLDS)
    values_df.name = 'Fraction of Dataset Below Coefficient of Variation-Threshold'
    values_df.index.name = 'τ'
    ctx.line_graph(
        f'{corpus_name}_variation',
        values_df,
        caption='Fraction of the dataset with beat-annotated tracks with c<sub>var</sub> < τ.',
        y_axis_label='Fraction of Dataset (%)',
    )


def print_all_corpora_tempo_variation(ctx: ReportContext, reference_names: list[str], validate: bool) -> None:
    """Print diagram displaying tempo variations in all reference corpora."""
    ctx.md.h1('Beat-Based Tempo Variation')
    y_values = {}
    for corpus_name in reference_names:
        try:
            annotations = read_reference_annotations(corpus_name, namespace='beat', validate=validate)
            if 'beat' in annotations:
                fractions = fraction_lt_c_var(
                    extract_c_var_from_beats(annotations['beat']), thresholds=C_VAR_THRESHOLDS
                )
                y_values.update({f'{corpus_name} {version}': values for version, values in fractions.items()})
        except FileNotFoundError as fnfe:
            logger.warning(f"Failed to read built-in beat estimates for corpus '{corpus_name}' ({fnfe})")

    values_df = pd.DataFrame(y_values, index=C_VAR_THRESHOLDS)
    values_df.name = 'Fraction of Dataset Below Coefficient of Variation-Threshold'
    values_df.index.name = 'τ'
    ctx.line_graph(
        'all_variation',
        values_df,
        caption='Fraction of the dataset with beat-annotated tracks with c<sub>var</sub> < τ.',
        y_axis_label='Fraction of Dataset (%)',
    )


def print_percentage_for_tag(ctx: ReportContext, base_name: str) -> None:
    """Print information about what percentage of items/tracks are tagged with a given tag."""
    logger.debug(f'Printing percentage for tag to {base_name} ...')
    md = ctx.md
    tag_references = ctx.corpus.tag_references
    for namespace in sorted(tag_references):
        logger.debug(f"Using namespace '{namespace}'.")
        md.h2(f"Tag Distribution for '{namespace}'")
        for version in sorted(tag_references[namespace]):
            annotations = tag_references[namespace][version]
            tag_items = ctx.corpus.items_per_tag[namespace][version]
            size = len(annotations)
            tag_counts = {tag: [len(tag_items[tag]) / size] for tag in sorted(tag_items)}
            tag_counts_df = pd.DataFrame.from_dict(tag_counts, orient='index', columns=['Count'])
            tag_counts_df.name = f"Percentage of Tracks Tagged With '{namespace}' Tags"
            tag_counts_df.index.name = 'Tag'
            ctx.horizontal_bar_chart(
                f'{base_name}_{version}_{namespace}',
                tag_counts_df,
                caption=f"Percentage of tracks tagged with tags from namespace '{namespace}'. "
                f'Annotations are from reference {md.to_headline_link(version)}.',
                x_axis_label='Tracks (%)',
            )


def print_percentage_over_interval(ctx: ReportContext, base_name: str, tempi: dict[str, dict[str, float]]) -> None:
    """Print smoothed tempo distribution."""
    logger.debug(f'Printing percent over interval to {base_name} ...')
    tol, step = 5.0, 1.0
    intervals = [(s, s + 2 * tol) for s in np.arange(-tol, 300.0 - tol + step, step)]
    interval_centers = [round((hi - lo) / 2 + lo, 4) for lo, hi in intervals]
    y_values = {}
    for version, version_tempi in tempi.items():
        masks = tempo_interval_masks(np.array(list(version_tempi.values()), dtype=np.float64), intervals)
        count = float(len(version_tempi))
        y_values[version] = [int(n) / count for n in masks.sum(axis=1)]

    ctx.md.h2('Smoothed Tempo Distribution')
    values_df = pd.DataFrame(y_values, index=interval_centers)
    values_df.name = f'Percentage of Annotations for T ±{tol} BPM'
    values_df.index.name = 'T (BPM)'
    ctx.line_graph(
        f'{base_name}_dist', values_df, caption='Percentage of values in tempo interval.', y_axis_label='Values (%)'
    )
    logger.debug('Printing percent over interval... Done.')


# --------------------------------------------------------------------------- estimates


def print_estimates_eval(ctx: ReportContext, corpus_name: str) -> None:
    """
    Print basic statistics and descriptions for the estimates and
    an evaluation for the estimates w.r.t. reference values.
    """
    base_name = f'{corpus_name}_estimates'
    logger.info(f'Printing estimates report {corpus_name}...')
    md = ctx.md
    corpus = ctx.corpus

    md.h1(f"Estimates for '{corpus_name}'")
    md.h2('Estimators')
    print_annotation_metadata(ctx, corpus.tempo_estimates)
    estimated_tempi = corpus.tempi(ACC1, estimates=True)
    print_basic_statistics(ctx, f'{base_name}_basic_stats', estimated_tempi, estimates=True)
    if ctx.size >= Size.M:
        print_percentage_over_interval(ctx, base_name, estimated_tempi)

    logger.debug('Printing eval...')
    # only eval, when there's something to compare, i.e. we have both estimates and references
    if not (corpus.tempo_estimates and corpus.tempo_references):
        return
    print_accuracy_evaluation(ctx, base_name)
    print_mirex_evaluation(ctx, base_name)
    error_metrics = [(OE1, OE2), (AOE1, AOE2)]
    if ctx.size >= Size.XL:
        error_metrics += [(PE1, PE2), (APE1, APE2)]
    for metric1, metric2 in error_metrics:
        print_error_metric_evaluation(ctx, base_name, metric1, metric2)


def _tolerances(size: Size, step: float, upper: float, standard_tolerance: float) -> list[float]:
    if size >= Size.M:
        return [round(t, 5) for t in np.arange(0.0, upper, step)]
    return [standard_tolerance]


def print_accuracy_evaluation(ctx: ReportContext, base_name: str) -> None:
    """Print evaluation using the traditional accuracy metrics accuracy 1 and accuracy 2."""
    md = ctx.md
    corpus = ctx.corpus
    md.h2('Accuracy')
    md.paragraph(ACC1.description)
    md.paragraph(ACC2.description)
    ctx.cite('Gouyon2006')
    md.paragraph(
        'Note: When comparing accuracy values for different algorithms, '
        'keep in mind that an algorithm may have been trained on the '
        'test set or that the test set may have even been created using '
        'one of the tested algorithms.',
        emphasize=True,
    )

    standard_tolerance = 0.04
    tolerances = _tolerances(ctx.size, 0.0005, 0.0505, standard_tolerance)
    acc1_results = corpus.evaluate(ACC1, tolerances)
    acc2_results = corpus.evaluate(ACC2, tolerances)
    acc1_averages = ACC1.averages(acc1_results)
    acc2_averages = ACC2.averages(acc2_results)

    for ref_name in sorted(acc1_averages):
        print_accuracy_table(
            ctx,
            base_name,
            acc1_results,
            acc2_results,
            acc1_averages,
            acc2_averages,
            ref_name,
            tolerances,
            standard_tolerance,
        )
        if len(tolerances) > 1:
            print_tolerance_chart(ctx, base_name, ACC1, ref_name, acc1_averages, tolerances)
            print_tolerance_chart(ctx, base_name, ACC2, ref_name, acc2_averages, tolerances)

    if ctx.size >= Size.L:
        md.h3('Differing Items')
        md.paragraph(
            'For which items did a given estimator not estimate '
            'a correct value with respect to a given ground truth? '
            'Are there items which are either very difficult, '
            'not suitable for the task, or incorrectly annotated and '
            'therefore never estimated correctly, regardless which '
            'estimator is used?'
        )
        print_differing_items(ctx, base_name, acc1_results, ACC1, tolerances, standard_tolerance)
        print_differing_items(ctx, base_name, acc2_results, ACC2, tolerances, standard_tolerance)

    if len(corpus.tempo_estimates) > 1 and ctx.size >= Size.M:
        # pick out significance for tolerance = 0.04
        md.h3('Significance of Differences')
        for metric, results in ((ACC1, acc1_results), (ACC2, acc2_results)):
            print_significance_matrix(ctx, base_name, results, metric, tolerances, standard_tolerance)

    if ctx.size >= Size.L:
        print_subset_evaluations(ctx, base_name, [ACC1, ACC2], None)


def print_mirex_evaluation(ctx: ReportContext, base_name: str) -> None:
    """
    Print `MIREX <https://www.music-ir.org/mirex/wiki/>`_-style evaluation,
    i.e., p-score, one correct, both correct and 8% tolerance.

    .. seealso:: `MIREX Audio Tempo Extraction 2006
        <https://www.music-ir.org/mirex/wiki/2006:Audio_Tempo_Extraction>`_

    .. seealso:: McKinney, M. F., Moelants, D., Davies, M. E., and Klapuri, A. P. (2007).
        `Evaluation of audio beat tracking and music tempo extraction algorithms.
        <http://www.cs.tut.fi/sgn/arg/klap/mckinney_jnmr07.pdf>`_
        Journal of New Music Research, 36(1):1–16.
    """
    logger.debug(f'Printing MIREX to {base_name} ...')
    md = ctx.md
    corpus = ctx.corpus
    reference_tempi = corpus.tempi(PSCORE)
    if not any(PSCORE.are_tempi_suitable(ref) for ref in reference_tempi.values()):
        return

    md.h2('MIREX-Style Evaluation')
    md.paragraph(PSCORE.description)
    md.paragraph(ONE_CORRECT.description)
    md.paragraph(BOTH_CORRECT.description)
    ctx.cite('McKinney2007')
    md.paragraph(
        'Note: Very few datasets actually have multiple '
        'annotations per track along with a salience distributions. '
        'References without suitable annotations are not shown.',
        emphasize=True,
    )

    standard_tolerance = 0.08
    tolerances = _tolerances(ctx.size, 0.001, 0.101, standard_tolerance)
    mirex_metrics = [PSCORE, ONE_CORRECT, BOTH_CORRECT]
    mirex_results = [corpus.evaluate(metric, tolerances) for metric in mirex_metrics]
    mirex_averages = [metric.averages(r) for metric, r in zip(mirex_metrics, mirex_results, strict=True)]

    for ref_name in sorted(mirex_averages[0]):
        if not PSCORE.are_tempi_suitable(reference_tempi[ref_name]):
            continue
        print_mirex_table(
            ctx, base_name, mirex_metrics, mirex_results, mirex_averages, ref_name, tolerances, standard_tolerance
        )
        if len(tolerances) > 1:
            for metric, averages in zip(mirex_metrics, mirex_averages, strict=True):
                print_tolerance_chart(ctx, base_name, metric, ref_name, averages, tolerances)

    if ctx.size >= Size.L:
        print_subset_evaluations(ctx, base_name, mirex_metrics, None)


def print_error_metric_evaluation(ctx: ReportContext, base_name: str, metric1: Metric, metric2: Metric) -> None:
    """Print an evaluation based on an error metric like PE."""
    logger.debug(f'Printing {metric1.name}/{metric2.name} to {base_name} ...')
    md = ctx.md
    md.h2(f'{metric1.formatted_name} and {metric2.formatted_name}')
    md.paragraph(metric1.description)
    md.paragraph(metric2.description)

    results1 = ctx.corpus.evaluate(metric1)
    results2 = ctx.corpus.evaluate(metric2)
    averages1 = metric1.averages(results1)
    averages2 = metric2.averages(results2)

    for ref_name in sorted(averages1):
        print_mean_stdev_table(ctx, base_name, metric1, metric2, results1, results2, averages1, averages2, ref_name)
        print_error_distribution(ctx, base_name, ref_name, results1, metric1)
        print_error_distribution(ctx, base_name, ref_name, results2, metric2)
        if ctx.size >= Size.XL:
            for metric, averages in ((metric1, averages1), (metric2, averages2)):
                if not metric.signed:
                    print_mean_metric_results(ctx, base_name, ref_name, averages, metric)

    if len(ctx.corpus.tempo_estimates) > 1 and ctx.size >= Size.M:
        md.h3('Significance of Differences')
        for metric, results in ((metric1, results1), (metric2, results2)):
            if metric.significant_difference_function is not None:
                print_significance_matrix(ctx, base_name, results, metric)

    if ctx.size >= Size.L:
        print_subset_evaluations(ctx, base_name, [metric1, metric2], [results1, results2])


def print_error_distribution(
    ctx: ReportContext, base_name: str, ref_name: str, results: EvalResults, metric: Metric
) -> None:
    """Print error distribution as descriptive violin plot."""
    md = ctx.md
    md.h3(f'{metric.formatted_name} distribution for {ref_name}')
    scores_df = pd.DataFrame({name: results[ref_name][name].array[:, 0] for name in sorted(results[ref_name])})
    scores_df.name = f'{metric.name} for {ref_name}'
    scores_df.index.name = 'Estimator'
    ctx.violin_plot(
        f'{base_name}_{ref_name}_distribution_{metric.name.lower()}',
        scores_df,
        caption=f'{metric.formatted_name} for estimates compared to version {md.to_headline_link(ref_name)}. '
        f'Shown are the mean {metric.formatted_name} and an empirical distribution of the sample, '
        'using kernel density estimation (KDE).',
        axis_label=metric_label(metric),
    )


def print_mean_metric_results(
    ctx: ReportContext, base_name: str, ref_name: str, average_results, metric: Metric
) -> None:
    """Print mean metric results."""
    md = ctx.md
    md.h3(f'Mean {metric.formatted_name} for {ref_name}')
    names = sorted(average_results[ref_name])
    scores_df = pd.DataFrame.from_dict(
        {name: [average_results[ref_name][name][0][0]] for name in names}, orient='index', columns=[metric.name]
    )
    scores_df.name = f'Mean {metric.name} for {ref_name}'
    scores_df.index.name = 'Estimator'
    ctx.horizontal_bar_chart(
        f'{base_name}_{ref_name}_mean_{metric.name.lower()}',
        scores_df,
        caption=f'Mean {metric.formatted_name} compared to version {md.to_headline_link(ref_name)}.',
        x_axis_label=metric_label(metric, prefix='Mean '),
    )


def print_tolerance_chart(
    ctx: ReportContext, base_name: str, metric: Metric, ref_name: str, values, tolerances: list[float]
) -> None:
    """Print tolerance chart."""
    values = values[ref_name]
    ctx.md.h3(f'{metric.formatted_name} for {ref_name}')
    values_df = pd.DataFrame({name: values[name][0] for name in sorted(values)}, index=tolerances)
    values_df.name = f'Mean {metric.name} Depending on Tolerance'
    values_df.index.name = 'Tolerance (%)'
    ctx.line_graph(
        f'{base_name}_{ref_name}_{metric.name.lower().replace(" ", "_")}',
        values_df,
        caption=f'Mean {metric.formatted_name} for estimates compared to version '
        f'{ctx.md.to_headline_link(ref_name)} depending on tolerance.',
        y_axis_label=metric_label(metric, prefix='Mean '),
    )
