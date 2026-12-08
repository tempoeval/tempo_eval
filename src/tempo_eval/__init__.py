"""
API Reference
=============

Print Reports
-------------

.. autosummary::
    :toctree: generated/

    print_report
    print_corpus_report


Compare Tempo Values
--------------------

.. autosummary::
    :toctree: generated_functions/

    equal1
    equal2
    ape1
    ape2
    pe1
    pe2
    oe1
    oe2
    aoe1
    aoe2
    p_score
    one_correct
    both_correct


Access Annotations
------------------

.. autosummary::
    :toctree: generated/

    list_estimate_corpus_names
    list_reference_corpus_names
    read_estimate_annotations
    read_reference_annotations
    read_annotations
    read_reference_tags
    get_estimates_path
    get_references_path


Extract Values From JAMS
------------------------

.. autosummary::
    :toctree: generated/

    extract_tempo
    extract_tempi_and_salience
    extract_tempo_from_beats
    extract_c_var_from_beats
    extract_tags
    is_mirex_style
    is_single_bpm

Metrics
--------
.. autosummary::
    :toctree: generated/

    Metric
    ACC1
    ACC2
    APE1
    APE2
    PE1
    PE2
    OE1
    OE2
    AOE1
    AOE2
    PSCORE
    ONE_CORRECT
    BOTH_CORRECT

"""

from .evaluation import (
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
    Metric,
    aoe1,
    aoe2,
    ape1,
    ape2,
    both_correct,
    equal1,
    equal2,
    extract_c_var_from_beats,
    extract_tags,
    extract_tempi_and_salience,
    extract_tempo,
    extract_tempo_from_beats,
    get_estimates_path,
    get_references_path,
    is_mirex_style,
    is_single_bpm,
    list_estimate_corpus_names,
    list_reference_corpus_names,
    oe1,
    oe2,
    one_correct,
    p_score,
    pe1,
    pe2,
    read_annotations,
    read_estimate_annotations,
    read_reference_annotations,
    read_reference_tags,
)
from .report import print_corpus_report, print_report
