"""
Statistics over annotations and evaluation results: descriptive statistics,
subsets (by tempo, beat stability or tag) and significance tests.
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Mapping, Sequence
from statistics import mean, stdev
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.stats.contingency_tables
from scipy.stats import ttest_rel

from tempo_eval.annotations import (
    Annotations,
    extract_c_var_from_beats,
    extract_tags,
    extract_tempo,
    extract_tempo_from_beats,
)
from tempo_eval.metrics import EstimatorResults, EvalResult, EvalResults, Metric

logger = logging.getLogger('tempo_eval')

DEFAULT_C_VAR_THRESHOLDS = np.arange(0, 0.5, 0.005)


# --------------------------------------------------------------------------- descriptive


def sweet_octave(tempi: Sequence[float]) -> tuple[float, float]:
    """
    Calculate the *sweet octave*, i.e. the tempo interval ``[j,2j)`` that contains
    more of the dataset’s songs than any other octave, and its coverage of the dataset.
    If more than one such interval exists, the one with the lowest ``j`` is returned.
    Infinity and NaN values are ignored when calculating the *sweet octave*, but
    are taken into consideration when calculating coverage.

    .. seealso:: Hendrik Schreiber, Meinard Müller. `A Post-Processing Procedure for
        Improving Music Tempo Estimates Using Supervised Learning.
        <https://www.audiolabs-erlangen.de/content/05-fau/professor/00-mueller/03-publications/2017_SchreiberM_TempoEstimation_ISMIR.pdf>`_
        In Proceedings of the 18th International Society for Music Information
        Retrieval Conference (ISMIR), pages 235–242, Suzhou, China, October 2017.

    :param tempi: list of tempi
    :return: sweet octave start, dataset coverage
    """
    values = np.asarray(tempi, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError('sweet_octave() requires at least one finite tempo')
    starts = np.arange(1, math.ceil(finite.max()), dtype=np.float64)
    if starts.size == 0:
        return 0, 0 / float(len(values))
    ordered = np.sort(values)
    counts = np.searchsorted(ordered, 2 * starts, side='left') - np.searchsorted(ordered, starts, side='left')
    best = int(np.argmax(counts))
    if counts[best] == 0:
        return 0, 0 / float(len(values))
    return int(starts[best]), int(counts[best]) / float(len(values))


def basic_statistics(tempo_annotation_set: Annotations, estimates: bool = False) -> pd.DataFrame:
    """
    Calculate basic statistics about a set of annotations, incl.
    number of tracks, min BPM value, max BPM value, sweet octave start
    (:py:func:`~tempo_eval.evaluation.sweet_octave`), etc.

    :param tempo_annotation_set: set of tempo annotations
    :param estimates: boolean flag indicating whether the annotations are
        estimates or reference annotations
    :return: a DataFrame with the desired values
    """
    tempi = {
        version: [extract_tempo(annotation) for annotation in annotations.values()]
        for version, annotations in tempo_annotation_set.items()
    }
    return basic_statistics_from_tempi(tempi, estimates=estimates)


def basic_statistics_from_tempi(
    tempi_per_version: Mapping[str, Iterable[float]], estimates: bool = False
) -> pd.DataFrame:
    """
    Like :py:func:`basic_statistics`, but for already extracted tempi.

    :param tempi_per_version: dict of versions and their tempi
    :param estimates: boolean flag indicating whether the annotations are
        estimates or reference annotations
    :return: a DataFrame with the desired values
    """
    columns: dict[str, list] = {name: [] for name in _BASIC_STATISTICS_COLUMNS}
    index = sorted(tempi_per_version)
    for version in index:
        # ignore 0.0 BPM estimates.
        tempi = [t for t in tempi_per_version[version] if t > 0.0]
        octave, percentage = sweet_octave(tempi)
        avg = mean(tempi)
        # Python < 3.12 returned NaN for the stdev of infinite values, newer versions raise
        sdev = stdev(tempi, xbar=avg) if len(tempi) > 1 and np.isfinite(tempi).all() else np.nan
        for name, value in zip(
            _BASIC_STATISTICS_COLUMNS,
            (
                len(tempi),
                float(min(tempi)),
                float(max(tempi)),
                float(avg),
                float(sdev),
                float(octave),
                float(percentage),
            ),
            strict=True,
        ):
            columns[name].append(value)
    values_df = pd.DataFrame(columns, index=index)
    values_df.name = 'Basic Statistics'
    values_df.index.name = 'Estimator' if estimates else 'Reference'
    return values_df


_BASIC_STATISTICS_COLUMNS = ('Size', 'Min', 'Max', 'Avg', 'Stdev', 'Sweet Oct. Start', 'Sweet Oct. Coverage')


# --------------------------------------------------------------------------- subsets


def fraction_lt_thresholds(
    values: Iterable[float], thresholds: Iterable[float], key: Callable[[Any], Any] = None
) -> list[float]:
    """
    Calculates what fraction of items is less than a given
    threshold for a list of thresholds.

    :param values: values
    :param thresholds: iterable of thresholds
    :param key: key function to extract the attribute to sort by
    :return: list of fractions corresponding to the given thresholds
    """
    values_list = list(values)
    sorted_list = sorted(values_list, key=key)
    return [float(bisect_left(sorted_list, threshold)) / len(values_list) for threshold in thresholds]


def fraction_lt_c_var(
    norm_c_vars: Mapping[str, Mapping[str, float]], thresholds: Iterable[float] = None
) -> dict[str, list[float]]:
    """
    Fraction of coefficient of variation values below a threshold (lt == less than).

    :param norm_c_vars: dict with coefficient of variation values per named set
    :param thresholds: list of thresholds
    :return: dict with set name as key and list of fractions as value
    """
    if thresholds is None:
        thresholds = DEFAULT_C_VAR_THRESHOLDS
    return {version: fraction_lt_thresholds(c_vars.values(), thresholds) for version, c_vars in norm_c_vars.items()}


def items_lt_c_var(beat_annotations: Annotations, thresholds: Iterable[float] = None) -> dict[str, list[set[str]]]:
    """
    Find item ids of those items with a coefficient of variation
    below a given threshold. If no thresholds are specified, the following
    expression is used::

    thresholds = np.arange(0, 0.5, 0.005)

    :param beat_annotations: dict of annotations with annotation name as key
    :param thresholds: list of coefficient of variation-thresholds
    :return: dict with set names as keys and item lists as values
    """
    if thresholds is None:
        thresholds = DEFAULT_C_VAR_THRESHOLDS
    result = {}
    for version, annotations in beat_annotations.items():
        c_vars = []
        for item_id, annotation in annotations.items():
            try:
                c_vars.append((item_id, extract_tempo_from_beats(annotation)[3]))
            except Exception:  # noqa: BLE001 - log and skip broken annotations
                logger.error(f'Failed to extract normalized tempo std from annotation {annotation}')
        result[version] = [{item_id for item_id, c_var in c_vars if c_var < threshold} for threshold in thresholds]
    return result


def items_in_tempo_intervals(
    tempo_annotation_set: Annotations, intervals: Iterable[tuple[float, float]] = None
) -> dict[str, list[set[str]]]:
    """
    Find item ids with tempo values in given intervals.
    If no intervals are specified, the following expression is used::

    intervals = [(s, s + 11) for s in range(0, 289)]

    :param tempo_annotation_set: dict of annotations with annotation name as key
    :param intervals: list of intervals, given as tuples
    :return: dict with set names as keys and item lists as values
    """
    if intervals is None:
        intervals = [(s, s + 11) for s in range(0, 289)]
    intervals = list(intervals)
    result = {}
    for version, annotations in tempo_annotation_set.items():
        item_ids = list(annotations.keys())
        tempi = np.array([extract_tempo(annotation) for annotation in annotations.values()], dtype=np.float64)
        result[version] = [
            {item_ids[i] for i in np.flatnonzero(mask)} for mask in tempo_interval_masks(tempi, intervals)
        ]
    return result


def tempo_interval_masks(tempi: np.ndarray, intervals: Sequence[tuple[float, float]]) -> np.ndarray:
    """
    Boolean masks (one row per interval) marking the tempi that lie within ``[lo, hi]``.

    :param tempi: array of tempi
    :param intervals: list of ``(lo, hi)`` tuples
    :return: boolean array of shape ``(len(intervals), len(tempi))``
    """
    bounds = np.asarray(intervals, dtype=np.float64).reshape(-1, 2)
    return (tempi[None, :] >= bounds[:, 0:1]) & (tempi[None, :] <= bounds[:, 1:2])


def items_per_tag(tag_reference_set: Annotations) -> dict[str, dict[str, set[str]]]:
    """
    Find list of item ids per tag.

    :param tag_reference_set: tag reference set
    :return: nested dicts with annotations name and tag name as
        keys and list of item ids as values
    """
    result = {}
    for version, annotations in tag_reference_set.items():
        tags = result.setdefault(version, {})
        for item_id, annotation in annotations.items():
            for tag in extract_tags(annotation):
                tags.setdefault(tag, set()).add(item_id)
    return result


# --------------------------------------------------------------------------- significance


def item_ids_for_differing_annotations(eval_results: EvalResults) -> dict[str, dict[str, list[list[str]]]]:
    """
    Find item ids for differing annotations according the results of an evaluation
    that returns boolean values, like Accuracy1 or Accuracy2.

    :param eval_results: results as returned by
        :py:func:`~tempo_eval.evaluation.Metric.eval_tempi`
    :return: item ids of differing annotations as a nested dict with
        references and estimator names as keys.
    """
    result = {}
    for reference_version, estimators in eval_results.items():
        per_estimator = result.setdefault(reference_version, {})
        for estimator, results in estimators.items():
            items, values = _items_and_values(results)
            if not items:
                continue
            per_estimator[estimator] = [[items[i] for i in np.flatnonzero(column == 0)] for column in values.T]
    return result


def significant_difference(
    metric: Metric, eval_results: EvalResults, item_id_filter: Callable[[str], bool] = lambda x: True
) -> dict[str, dict[str, dict[str, list[float]]]]:
    """
    Calculate p-values of McNemar's test (binary metrics like Accuracy1 or Accuracy2) or
    t-tests (e.g. APE), depending on the metric's ``significant_difference_function``.

    .. seealso:: Fabien Gouyon, Anssi P. Klapuri, Simon Dixon, Miguel Alonso,
        George Tzanetakis, Christian Uhle, and Pedro Cano. `An experimental
        comparison of audio tempo induction algorithms.
        <https://www.researchgate.net/profile/Fabien_Gouyon/publication/3457642_An_experimental_comparison_of_audio_tempo_induction_algorithms/links/0fcfd50d982025360f000000/An-experimental-comparison-of-audio-tempo-induction-algorithms.pdf>`_
        IEEE Transactions on Audio, Speech, and Language Processing,
        14(5):1832– 1844, 2006.

    :param metric: metric
    :param eval_results: results as returned by
        :py:func:`~tempo_eval.evaluation.Metric.eval_tempi`
    :param item_id_filter: boolean function that filters item ids
    :return: p-values in nested dicts with the ground truth,
        estimator 1 and estimator 2 as keys
    """
    pvalues = {}
    for groundtruth_key, algorithms in eval_results.items():
        per_ground_truth = pvalues.setdefault(groundtruth_key, {})
        filtered = {name: _filter_results(results, item_id_filter) for name, results in algorithms.items()}
        for estimator1 in algorithms:
            row = per_ground_truth.setdefault(estimator1, {})
            results1 = filtered[estimator1]
            for estimator2 in algorithms:
                if estimator1 == estimator2 and len(results1):
                    # diagonal is always 1
                    row[estimator2] = [1.0] * _value_count(results1)
                elif estimator2 in per_ground_truth:
                    # exploit symmetry
                    row[estimator2] = per_ground_truth[estimator2][estimator1]
                else:
                    row[estimator2] = metric.significant_difference_function(
                        results1, filtered[estimator2], estimator1_name=estimator1, estimator2_name=estimator2
                    )
    return pvalues


def mcnemar(
    estimator1_results: Mapping[str, Sequence[EvalResult]],
    estimator2_results: Mapping[str, Sequence[EvalResult]],
    estimator1_name: str = 'unknown_estimator1',
    estimator2_name: str = 'unknown_estimator2',
) -> list[float]:
    """
    Calculate McNemar's p-value for the results of two algorithms.

    .. seealso:: Fabien Gouyon, Anssi P. Klapuri, Simon Dixon, Miguel Alonso,
        George Tzanetakis, Christian Uhle, and Pedro Cano. `An experimental
        comparison of audio tempo induction algorithms.
        <https://www.researchgate.net/profile/Fabien_Gouyon/publication/3457642_An_experimental_comparison_of_audio_tempo_induction_algorithms/links/0fcfd50d982025360f000000/An-experimental-comparison-of-audio-tempo-induction-algorithms.pdf>`_
        IEEE Transactions on Audio, Speech, and Language Processing,
        14(5):1832– 1844, 2006.

    .. seealso:: `How to Calculate McNemar’s Test to Compare Two Machine Learning Classifiers
        <https://machinelearningmastery.com/mcnemars-test-for-machine-learning/>`_.

    :param estimator1_results: estimator 1 eval results
    :param estimator2_results: estimator 2 eval results
    :param estimator1_name: name for estimator 1
    :param estimator2_name: name for estimator 2
    :return: p values
    """
    a, b = _paired_values(estimator1_results, estimator2_results, estimator1_name, estimator2_name)
    if a.shape[0] == 0:
        return []
    a, b = a.astype(int).astype(bool), b.astype(int).astype(bool)
    result = []
    for column in range(a.shape[1]):
        x, y = a[:, column], b[:, column]
        table = [
            [int(np.count_nonzero(~x & ~y)), int(np.count_nonzero(~x & y))],
            [int(np.count_nonzero(x & ~y)), int(np.count_nonzero(x & y))],
        ]
        # use binomial or chi_square distribution (threshold=25),
        # see e.g. https://machinelearningmastery.com/mcnemars-test-for-machine-learning/
        smallest = np.min(table)
        result.append(
            statsmodels.stats.contingency_tables.mcnemar(table, exact=smallest <= 25, correction=smallest > 25).pvalue
        )
    return result


def ttest(
    estimator1_results: Mapping[str, Sequence[EvalResult]],
    estimator2_results: Mapping[str, Sequence[EvalResult]],
    estimator1_name: str = 'unknown_estimator1',
    estimator2_name: str = 'unknown_estimator2',
) -> list[float]:
    """
    Calculate t-test p-value for the results of two algorithms.

    :param estimator1_results: estimator 1 eval results
    :param estimator2_results: estimator 2 eval results
    :param estimator1_name: name for estimator 1
    :param estimator2_name: name for estimator 2
    :return: p values
    """
    a, b = _paired_values(estimator1_results, estimator2_results, estimator1_name, estimator2_name)
    ps = []
    for column in range(a.shape[1]):
        a1, b1 = a[:, column], b[:, column]
        valid = np.isfinite(a1) & np.isfinite(b1)
        a_valid, b_valid = a1[valid], b1[valid]
        if np.array_equal(a_valid, b_valid):
            ps.append(1.0)
        else:
            # ensure that we compare only valid values
            ps.append(ttest_rel(a_valid, b_valid).pvalue)
    return ps


def _paired_values(results1, results2, name1, name2) -> tuple[np.ndarray, np.ndarray]:
    """Values of two estimators for the items they have in common (in the order of ``results1``)."""
    if (
        isinstance(results1, EstimatorResults)
        and isinstance(results2, EstimatorResults)
        and results1.item_ids == results2.item_ids
    ):
        return results1.array, results2.array
    a, b = [], []
    for item_id in results1:
        if item_id not in results2:
            logger.warning(f"Item only occurs in set '{name1}', but not in '{name2}': {item_id}")
            continue
        a.append(results1[item_id])
        b.append(results2[item_id])
    if not a:
        return np.zeros((0, 0)), np.zeros((0, 0))
    return np.vstack(a), np.vstack(b)


def _filter_results(results, item_id_filter: Callable[[str], bool]):
    if isinstance(results, EstimatorResults):
        keep = [i for i, item_id in enumerate(results.item_ids) if item_id_filter(item_id)]
        if len(keep) == len(results.item_ids):
            return results
        return EstimatorResults(tuple(results.item_ids[i] for i in keep), results.array[keep])
    return {item_id: value for item_id, value in results.items() if item_id_filter(item_id)}


def _value_count(results) -> int:
    if isinstance(results, EstimatorResults):
        return results.array.shape[1]
    return len(next(iter(results.values())))


def _items_and_values(results) -> tuple[Sequence[str], np.ndarray]:
    if isinstance(results, EstimatorResults):
        return results.item_ids, results.array
    items = list(results.keys())
    return items, np.array([results[i] for i in items]) if items else np.zeros((0, 0))


__all__ = [
    'DEFAULT_C_VAR_THRESHOLDS',
    'basic_statistics',
    'basic_statistics_from_tempi',
    'extract_c_var_from_beats',
    'fraction_lt_c_var',
    'fraction_lt_thresholds',
    'item_ids_for_differing_annotations',
    'items_in_tempo_intervals',
    'items_lt_c_var',
    'items_per_tag',
    'mcnemar',
    'significant_difference',
    'sweet_octave',
    'tempo_interval_masks',
    'ttest',
]
