"""
Core functions for evaluating tempo annotations.

This module bundles the evaluation API (metrics, reading annotations, statistics).
The implementation lives in :py:mod:`tempo_eval.metrics`, :py:mod:`tempo_eval.annotations`
and :py:mod:`tempo_eval.statistics`; everything is re-exported here for backwards compatibility.

This module must not contain any formatting or printing logic.
"""

from tempo_eval.annotations import (
    Annotations,
    TagAnnotations,
    _get_version,
    extract_c_var_from_beats,
    extract_tags,
    extract_tempi_and_salience,
    extract_tempo,
    extract_tempo_from_beats,
    get_data,
    get_estimates_path,
    get_references_path,
    list_estimate_corpus_names,
    list_reference_corpus_names,
    read_annotations,
    read_estimate_annotations,
    read_reference_annotations,
    read_reference_tags,
    timestamps_to_bpm,
)
from tempo_eval.metrics import (
    AverageResults,
    EstimatorResults,
    EvalResult,
    EvalResults,
    Metric,
    MirexTempo,
    PlainTempo,
    Tempi,
    Tempo,
    ape1,
    ape2,
    aoe1,
    aoe2,
    both_correct,
    equal1,
    equal2,
    is_mirex_style,
    is_single_bpm,
    oe1,
    oe2,
    one_correct,
    p_score,
    pe1,
    pe2,
)
from tempo_eval.statistics import (
    basic_statistics,
    fraction_lt_c_var,
    fraction_lt_thresholds,
    item_ids_for_differing_annotations,
    items_in_tempo_intervals,
    items_lt_c_var,
    items_per_tag,
    mcnemar,
    significant_difference,
    sweet_octave,
    ttest,
)

__all__ = [
    'ACC1',
    'ACC2',
    'AOE1',
    'AOE2',
    'APE1',
    'APE2',
    'BOTH_CORRECT',
    'ONE_CORRECT',
    'OE1',
    'OE2',
    'PE1',
    'PE2',
    'PSCORE',
    'Annotations',
    'AverageResults',
    'EstimatorResults',
    'EvalResult',
    'EvalResults',
    'Metric',
    'MirexTempo',
    'PlainTempo',
    'TagAnnotations',
    'Tempi',
    'Tempo',
    '_get_version',
    'aoe1',
    'aoe2',
    'ape1',
    'ape2',
    'basic_statistics',
    'both_correct',
    'equal1',
    'equal2',
    'extract_c_var_from_beats',
    'extract_tags',
    'extract_tempi_and_salience',
    'extract_tempo',
    'extract_tempo_from_beats',
    'fraction_lt_c_var',
    'fraction_lt_thresholds',
    'get_data',
    'get_estimates_path',
    'get_references_path',
    'is_mirex_style',
    'is_single_bpm',
    'item_ids_for_differing_annotations',
    'items_in_tempo_intervals',
    'items_lt_c_var',
    'items_per_tag',
    'list_estimate_corpus_names',
    'list_reference_corpus_names',
    'mcnemar',
    'oe1',
    'oe2',
    'one_correct',
    'p_score',
    'pe1',
    'pe2',
    'read_annotations',
    'read_estimate_annotations',
    'read_reference_annotations',
    'read_reference_tags',
    'significant_difference',
    'sweet_octave',
    'timestamps_to_bpm',
    'ttest',
]

ACC1 = Metric(
    'Accuracy1',
    formatted_name='Accuracy<sub>1</sub>',
    description='Accuracy<sub>1</sub> is defined as the percentage '
    'of correct estimates, allowing a 4% tolerance for '
    'individual BPM values.',
    suitability_function=is_single_bpm,
    eval_function=equal1,
    extract_function=extract_tempo,
    significant_difference_function=mcnemar,
)
"""Accuracy 1."""

ACC2 = Metric(
    'Accuracy2',
    formatted_name='Accuracy<sub>2</sub>',
    description='Accuracy<sub>2</sub> additionally permits '
    'estimates to be wrong by a factor of 2, 3, '
    '1/2 or 1/3 '
    '(so-called *octave errors*).',
    suitability_function=is_single_bpm,
    eval_function=equal2,
    extract_function=extract_tempo,
    significant_difference_function=mcnemar,
)
"""Accuracy 2."""

APE1 = Metric(
    'APE1',
    formatted_name='APE<sub>1</sub>',
    description='APE<sub>1</sub> is defined as absolute '
    'percentage error between an estimate '
    'and a reference value: '
    '<code>APE<sub>1</sub>(E) = |(E-R)/R|</code>.',
    best_value=0.0,
    suitability_function=is_single_bpm,
    eval_function=ape1,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Absolute percentage error 1 (APE1)."""

APE2 = Metric(
    'APE2',
    formatted_name='APE<sub>2</sub>',
    description='APE<sub>2</sub> is the minimum of '
    'APE<sub>1</sub> allowing the octave '
    'errors 2, 3, 1/2, and 1/3: '
    '<code>APE<sub>2</sub>(E) = min('
    'APE<sub>1</sub>(E), APE<sub>1</sub>(2E), '
    'APE<sub>1</sub>(3E), APE<sub>1</sub>(&frac12;E), '
    'APE<sub>1</sub>(&frac13;E))</code>.',
    best_value=0.0,
    suitability_function=is_single_bpm,
    eval_function=ape2,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Absolute percentage error 2 (APE2), allowing octave errors."""

PE1 = Metric(
    'PE1',
    formatted_name='PE<sub>1</sub>',
    description='PE<sub>1</sub> is defined as percentage '
    'error between an estimate <code>E</code> and a '
    'reference value <code>R</code>: '
    '<code>PE<sub>1</sub>(E) = (E-R)/R</code>.',
    best_value=0.0,
    suitability_function=is_single_bpm,
    eval_function=pe1,
    signed=True,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Percentage error 1 (PE1)."""

PE2 = Metric(
    'PE2',
    formatted_name='PE<sub>2</sub>',
    description='PE<sub>2</sub> is the signed PE<sub>1</sub> '
    'corresponding to the minimum absolute '
    'PE<sub>1</sub> allowing the octave'
    'errors 2, 3, 1/2, and 1/3: '
    '<code>PE<sub>2</sub>(E) = arg min<sub>x</sub>(|x|) with x ∈ '
    '{PE<sub>1</sub>(E), PE<sub>1</sub>(2E), '
    'PE<sub>1</sub>(3E), PE<sub>1</sub>(&frac12;E), '
    'PE<sub>1</sub>(&frac13;E)}</code>',
    best_value=0.0,
    suitability_function=is_single_bpm,
    eval_function=pe2,
    signed=True,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Percentage error 2 (PE2), allowing octave errors."""

OE1 = Metric(
    'OE1',
    formatted_name='OE<sub>1</sub>',
    description='OE<sub>1</sub> is defined as octave '
    'error between an estimate <code>E</code> and a '
    'reference value <code>R</code>.'
    'This means that the most common errors'
    '&mdash;by a factor of 2 or &frac12;&mdash;'
    'have the same magnitude, namely 1: '
    '<code>OE<sub>2</sub>(E) = log<sub>2</sub>(E/R)</code>.',
    best_value=0.0,
    unit='TO',
    suitability_function=is_single_bpm,
    eval_function=oe1,
    signed=True,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Octave error 1 (OE1)."""

OE2 = Metric(
    'OE2',
    formatted_name='OE<sub>2</sub>',
    description='OE<sub>2</sub> is the signed OE<sub>1</sub> '
    'corresponding to the minimum absolute '
    'OE<sub>1</sub> allowing the octave'
    'errors 2, 3, 1/2, and 1/3: '
    '<code>OE<sub>2</sub>(E) = '
    'arg min<sub>x</sub>(|x|) with x ∈ '
    '{OE<sub>1</sub>(E), OE<sub>1</sub>(2E), '
    'OE<sub>1</sub>(3E), OE<sub>1</sub>(&frac12;E), '
    'OE<sub>1</sub>(&frac13;E)}</code>',
    best_value=0.0,
    unit='TO',
    suitability_function=is_single_bpm,
    eval_function=oe2,
    signed=True,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Octave error 2 (OE2)."""

AOE1 = Metric(
    'AOE1',
    formatted_name='AOE<sub>1</sub>',
    description='AOE<sub>1</sub> is defined as absolute '
    'octave error between an estimate '
    'and a reference value: '
    '<code>AOE<sub>1</sub>(E) = '
    '|log<sub>2</sub>(E/R)|</code>.',
    best_value=0.0,
    unit='TO',
    suitability_function=is_single_bpm,
    eval_function=aoe1,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Absolute octave error 1 (AOE1)."""

AOE2 = Metric(
    'AOE2',
    formatted_name='AOE<sub>2</sub>',
    description='AOE<sub>2</sub> is the minimum of '
    'AOE<sub>1</sub> allowing the octave '
    'errors 2, 3, 1/2, and 1/3: '
    '<code>AOE<sub>2</sub>(E) = min('
    'AOE<sub>1</sub>(E), AOE<sub>1</sub>(2E), '
    'AOE<sub>1</sub>(3E), AOE<sub>1</sub>(&frac12;E), '
    'AOE<sub>1</sub>(&frac13;E))</code>.',
    best_value=0.0,
    unit='TO',
    suitability_function=is_single_bpm,
    eval_function=aoe2,
    extract_function=extract_tempo,
    significant_difference_function=ttest,
)
"""Absolute octave error 2 (AOE2)."""

PSCORE = Metric(
    'P-Score',
    eval_function=p_score,
    description='P-Score is defined as the average of two tempi weighted by '
    'their perceptual strength, allowing an 8% tolerance for '
    'both tempo values '
    '[[MIREX 2006 Definition]'
    '(https://www.music-ir.org/mirex/wiki/2006:Audio_Tempo_Extraction#Evaluation_Procedures)].',
    unit=None,
    suitability_function=is_mirex_style,
    extract_function=extract_tempi_and_salience,
    significant_difference_function=ttest,
)
"""P-Score."""

ONE_CORRECT = Metric(
    'One Correct',
    description='One Correct is the fraction of estimate '
    'pairs of which at least one of the two '
    'values is equal to a reference value '
    '(within an 8% tolerance).',
    eval_function=one_correct,
    suitability_function=is_mirex_style,
    extract_function=extract_tempi_and_salience,
    unit=None,
    significant_difference_function=mcnemar,
)
"""One of two estimates correct."""

BOTH_CORRECT = Metric(
    'Both Correct',
    description='Both Correct is the fraction of estimate '
    'pairs of which both '
    'values are equal to the reference values '
    '(within an 8% tolerance).',
    eval_function=both_correct,
    extract_function=extract_tempi_and_salience,
    suitability_function=is_mirex_style,
    unit=None,
    significant_difference_function=mcnemar,
)
"""Both correct."""
