"""
Tempo comparison functions and metrics.

Every comparison function works on scalars (the public, documented API) and has a
vectorized counterpart (``_v`` suffix) operating on numpy arrays, which is used to
evaluate whole corpora at once. Both implement *exactly* the same arithmetic, so
results are bit-identical.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger('tempo_eval')

# type aliases (kept for documentation and backwards compatibility)
MirexTempo = tuple[float, float, float]
PlainTempo = float
Tempo = Any | MirexTempo | PlainTempo
Tempi = dict[str, dict[str, Tempo]]
EvalResult = Any

# Octave factors in the order used by the "2"-variants of the error metrics.
# The order matters for ties (see _argmin_abs_last).
ERROR_FACTORS = (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0)
# Octave factors in the order used by equal2 (only relevant for short-circuiting).
ACCURACY2_FACTORS = (1.0, 2.0, 3.0, 1.0 / 2.0, 1.0 / 3.0)


def _check_tolerance(tolerance: float, message: str = 'Tolerance must be in [0, 1]') -> None:
    if tolerance < 0 or tolerance > 1:
        raise ValueError(message)


# --------------------------------------------------------------------------- scalar API


def equal1(
    reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, tolerance: float = 0.04, factor: float = 1.0
) -> bool:
    """
    Determines whether two tempi are considered *equal*, given an allowed tolerance
    and factor.

    When averaged, results correspond to *Accuracy 1*.

    See also :py:func:`~tempo_eval.equal2`.

    :param reference_tempo: references tempo
    :param estimated_tempo: estimated tempo
    :param tolerance: tolerance, default is 0.04, i.e., 4%
    :param factor: allowed deviation factor
    :return: ``True`` or ``False``
    :rtype: bool

    .. seealso:: Fabien Gouyon, Anssi P. Klapuri, Simon Dixon, Miguel Alonso,
        George Tzanetakis, Christian Uhle, and Pedro Cano. `An experimental
        comparison of audio tempo induction algorithms.
        <https://www.researchgate.net/profile/Fabien_Gouyon/publication/3457642_An_experimental_comparison_of_audio_tempo_induction_algorithms/links/0fcfd50d982025360f000000/An-experimental-comparison-of-audio-tempo-induction-algorithms.pdf>`_
        IEEE Transactions on Audio, Speech, and Language Processing,
        14(5):1832– 1844, 2006.
    """
    if estimated_tempo is None:
        return False
    _check_tolerance(tolerance)
    return abs(reference_tempo * factor - estimated_tempo) <= (reference_tempo * factor * tolerance)


def equal2(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, tolerance: float = 0.04) -> bool:
    """
    Determines whether two tempi are considered *equal*, given an allowed tolerance
    and the factors 1, 2, 3, 1/2, and 1/3.

    When averaged, results correspond to *Accuracy 2*.

    See also :py:func:`~tempo_eval.equal1`.

    :param reference_tempo: reference tempo
    :param estimated_tempo: estimated tempo
    :param tolerance: tolerance, default is ``0.04``, i.e., 4%
    :return: ``True`` or ``False``
    :rtype: bool

    .. seealso:: Fabien Gouyon, Anssi P. Klapuri, Simon Dixon, Miguel Alonso,
        George Tzanetakis, Christian Uhle, and Pedro Cano. `An experimental
        comparison of audio tempo induction algorithms.
        <https://www.researchgate.net/profile/Fabien_Gouyon/publication/3457642_An_experimental_comparison_of_audio_tempo_induction_algorithms/links/0fcfd50d982025360f000000/An-experimental-comparison-of-audio-tempo-induction-algorithms.pdf>`_
        IEEE Transactions on Audio, Speech, and Language Processing,
        14(5):1832– 1844, 2006.
    """
    return any(equal1(reference_tempo, estimated_tempo, tolerance, f) for f in ACCURACY2_FACTORS)


def p_score(reference_tempo: MirexTempo, estimated_tempo: MirexTempo | None, tolerance: float = 0.08) -> float:
    r"""
    P-Score is the weighted average of two tempi values.
    The weighting is based on a salience value (part of the ground truth).

    See also :py:func:`~tempo_eval.one_correct` and
    :py:func:`~tempo_eval.both_correct`.

    :param reference_tempo: (t1, t2, s1)
    :param estimated_tempo: (t1, t2, s1)
    :param tolerance: tolerance, e.g., ``0.08``
    :return: score :math:`\in [0,1]`
    :rtype: float

    .. seealso::
        * McKinney, M. F., Moelants, D., Davies, M. E., and Klapuri, A. P. (2007).
          `Evaluation of audio beat tracking and music tempo extraction algorithms.
          <http://www.cs.tut.fi/sgn/arg/klap/mckinney_jnmr07.pdf>`_
          Journal of New Music Research, 36(1):1–16.
        * `MIREX Audio Tempo Extraction 2006
          <https://www.music-ir.org/mirex/wiki/2006:Audio_Tempo_Extraction>`_
    """
    return _mirex(reference_tempo, estimated_tempo, tolerance=tolerance)[0]


def one_correct(reference_tempo: MirexTempo, estimated_tempo: MirexTempo | None, tolerance: float = 0.08) -> bool:
    r"""
    Fraction of estimates with at least one correct tempo value.

    See also :py:func:`~tempo_eval.p_score` and
    :py:func:`~tempo_eval.both_correct`.

    :param reference_tempo: (t1, t2, s1)
    :param estimated_tempo: (t1, t2, s1)
    :param tolerance: tolerance, e.g., ``0.08``
    :return: fraction :math:`\in [0,1]`
    :rtype: float
    """
    return _mirex(reference_tempo, estimated_tempo, tolerance=tolerance)[1]


def both_correct(reference_tempo: MirexTempo, estimated_tempo: MirexTempo | None, tolerance: float = 0.08) -> bool:
    r"""
    Fraction of estimates with two correct tempo values.

    See also :py:func:`~tempo_eval.p_score` and
    :py:func:`~tempo_eval.one_correct`.

    :param reference_tempo: (t1, t2, s1)
    :param estimated_tempo: (t1, t2, s1)
    :param tolerance: tolerance, e.g., ``0.08``
    :return: fraction :math:`\in [0,1]`
    :rtype: float
    """
    return _mirex(reference_tempo, estimated_tempo, tolerance=tolerance)[2]


def _mirex(
    reference_tempo: MirexTempo, estimated_tempo: MirexTempo | None, tolerance: float = 0.08
) -> tuple[float, bool, bool]:
    """
    P-Score, one correct, both correct.

    Same as ``mir_eval.tempo.detection`` minus the validation, so that 0-tempi are
    allowed (see https://github.com/craffel/mir_eval/issues/298).
    """
    if estimated_tempo is None:
        return 0.0, False, False
    _check_tolerance(tolerance, f'invalid tolerance {tolerance}: must lie in the range [0, 1]')
    hits = [False, False]
    for i, ref_t in enumerate(reference_tempo[0:2]):
        if ref_t > 0:
            relative_error = min(abs(ref_t - estimated_tempo[0]), abs(ref_t - estimated_tempo[1])) / float(ref_t)
            hits[i] = relative_error <= tolerance
    weight = reference_tempo[2]
    score = weight * hits[0] + (1.0 - weight) * hits[1]
    return score, hits[0] or hits[1], hits[0] == hits[1] and hits[0]


def pe1(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, factor: float = 1.0) -> float:
    """
    Percentage error for two tempi values allowing for a given factor.
    If a reference tempo of 0 is given, this function returns NaN.
    If an estimate of None is given, this function returns NaN.

    See also :py:func:`~tempo_eval.pe2`.

    :param reference_tempo: a reference tempo, should not be 0
    :param estimated_tempo: an estimated tempo
    :param factor: multiplication factor
    :return: the percentage error
    :rtype: float
    """
    if estimated_tempo is None or reference_tempo == 0.0:
        return np.nan
    return (estimated_tempo * factor - reference_tempo) / reference_tempo


def pe2(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None) -> float:
    """
    Percentage error for two tempi values allowing the factors
    1, 2, 3, 1/2, and 1/3 with the smallest absolute value.
    If an estimate of None is given, this function returns NaN.

    See also :py:func:`~tempo_eval.pe1`.

    :param reference_tempo: a references tempo, must not be 0
    :param estimated_tempo: an estimated tempo
    :return: the percentage error for the factors 1, 2, 3, 1/2, and 1/3 with the smallest absolute value
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return _min_abs([pe1(reference_tempo, estimated_tempo, factor=f) for f in ERROR_FACTORS])


def ape1(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, factor: float = 1.0) -> float:
    """
    Absolute percentage error for two tempi values allowing for a given factor.
    If a reference tempo of 0 is given, this function returns NaN.
    If an estimate of None is given, this function returns NaN.

    When averaged, results correspond to *MAPE1*.

    See also :py:func:`~tempo_eval.ape2`.

    :param reference_tempo: a reference tempo, should not be 0
    :param estimated_tempo: an estimated tempo
    :param factor: multiplication factor
    :return: the absolute percentage error
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return abs(pe1(reference_tempo, estimated_tempo, factor=factor))


def ape2(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None) -> float:
    """
    Minimum of the absolute percentage error for two tempi values allowing the factors
    1, 2, 3, 1/2, and 1/3.
    If an estimate of None is given, this function returns NaN.

    When averaged, results correspond to *MAPE2*.

    See also :py:func:`~tempo_eval.ape1`.

    :param reference_tempo: a references tempo, must not be 0
    :param estimated_tempo: an estimated tempo
    :return: the minimal absolute percentage error for the factors 1, 2, 3, 1/2, and 1/3.
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return _py_min([ape1(reference_tempo, estimated_tempo, factor=f) for f in ERROR_FACTORS])


def oe1(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, factor: float = 1.0) -> float:
    """
    Octave error for two tempi values allowing for a given factor.
    If a reference or estimated tempo of 0 is given, this function returns NaN.
    If an estimate of None is given, this function returns NaN.

    See also :py:func:`~tempo_eval.oe2`.

    :param reference_tempo: a reference tempo, should not be 0
    :param estimated_tempo: an estimated tempo
    :param factor: multiplication factor
    :return: the octave error
    :rtype: float
    """
    if estimated_tempo is None or reference_tempo == 0.0 or estimated_tempo == 0.0:
        return np.nan
    return np.log2((estimated_tempo * factor) / reference_tempo)


def oe2(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None) -> float:
    """
    Octave error for two tempi values allowing the factors
    1, 2, 3, 1/2, and 1/3 with the smallest absolute value.
    If an estimate of None is given, this function returns NaN.

    See also :py:func:`~tempo_eval.oe1`.

    :param reference_tempo: a references tempo, must not be 0
    :param estimated_tempo: an estimated tempo
    :return: the percentage error for the factors 1, 2, 3, 1/2, and 1/3 with the smallest absolute value
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return _min_abs([oe1(reference_tempo, estimated_tempo, factor=f) for f in ERROR_FACTORS])


def aoe1(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None, factor: float = 1.0) -> float:
    """
    Absolute octave error for two tempi values allowing for a given factor.
    If a reference or estimated tempo of 0 is given, this function returns NaN.
    If an estimate of None is given, this function returns NaN.

    When averaged, results correspond to *MAOE1*.

    See also :py:func:`~tempo_eval.aoe2`.

    :param reference_tempo: a reference tempo, should not be 0
    :param estimated_tempo: an estimated tempo, should not be 0
    :param factor: multiplication factor
    :return: the absolute octave error
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return abs(oe1(reference_tempo, estimated_tempo, factor=factor))


def aoe2(reference_tempo: PlainTempo, estimated_tempo: PlainTempo | None) -> float:
    """
    Minimum of the absolute octave error for two tempi values allowing the factors
    1, 2, 3, 1/2, and 1/3.
    If an estimate of None is given, this function returns NaN.

    When averaged, results correspond to *MAOE2*.

    See also :py:func:`~tempo_eval.aoe1`.

    :param reference_tempo: a references tempo, must not be 0
    :param estimated_tempo: an estimated tempo, must not be 0
    :return: the minimal absolute percentage error for the factors 1, 2, 3, 1/2, and 1/3.
    :rtype: float
    """
    if estimated_tempo is None:
        return np.nan
    return _py_min([aoe1(reference_tempo, estimated_tempo, factor=f) for f in ERROR_FACTORS])


def _min_abs(values: Sequence[float]) -> float:
    """
    Value with the smallest absolute value. Among values with the same absolute value,
    the *last* one wins. NaN values behave like in the historic dict-based
    implementation: a leading NaN wins, later NaNs are ignored.
    """
    by_abs = {}
    for v in values:
        by_abs[abs(v)] = v
    return by_abs[min(by_abs)]


def _py_min(values: Sequence[float]) -> float:
    """Python's ``min``: a leading NaN wins, later NaNs are ignored."""
    return min(values)


def is_mirex_style(t: Tempo) -> bool:
    """
    Does the given tempo have MIREX style, i.e., ``(t1, t2, s1)`` with
    t1 and t2 not equal to 0 and s1 neither 0 or 1.
    Returns ``False`` for values equal to or less than 0 and greater than 5000.
    The upper bound is chosen somewhat arbitrarily.
    Note that a value like ``(0, 100, 0)`` is not good enough.

    :param t: tempo list-like object
    :return: ``True`` or ``False``
    :rtype: bool
    """
    try:
        return len(t) == 3 and 0.0 < t[0] <= 5000.0 and 0.0 < t[1] <= 5000.0 and t[0] < t[1] and 0.0 < t[2] < 1.0
    except Exception:  # noqa: BLE001 - anything that is not tempo-like
        return False


def is_single_bpm(t: Tempo) -> bool:
    """
    Is the given tempo a plausible BPM value?
    Returns ``False`` for values less than 0 and greater than 5000.
    The upper bound is chosen somewhat arbitrarily.

    :param t: tempo
    :return: ``True`` or ``False``
    :rtype: bool
    """
    try:
        return 0.0 <= t <= 5000.0
    except Exception:  # noqa: BLE001 - anything that is not tempo-like
        return False


# --------------------------------------------------------------------------- vectorized API
#
# Conventions: ``ref`` and ``est`` have shape (n,) (plain tempi) or (n, 3) (MIREX tempi),
# ``missing`` (n,) marks estimates that are ``None``, ``tol`` has shape (t,).
# Results have shape (n, t).


def _equal1_v(ref, est, missing, tol, factor=1.0):
    rf = (ref * factor)[:, None]
    with np.errstate(invalid='ignore'):
        result = np.abs(rf - est[:, None]) <= (rf * tol[None, :])
    result[missing] = False
    return result


def _equal2_v(ref, est, missing, tol):
    result = np.zeros((ref.shape[0], tol.shape[0]), dtype=bool)
    for f in ACCURACY2_FACTORS:
        result |= _equal1_v(ref, est, missing, tol, f)
    return result


def _mirex_v(ref, est, missing, tol):
    n = ref.shape[0]
    hits = np.zeros((2, n, tol.shape[0]), dtype=bool)
    est0, est1 = est[:, 0], est[:, 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        for i in range(2):
            ref_t = ref[:, i]
            a, b = np.abs(ref_t - est0), np.abs(ref_t - est1)
            relative_error = np.where(b < a, b, a) / ref_t  # Python's min(a, b)
            hits[i] = (ref_t > 0)[:, None] & (relative_error[:, None] <= tol[None, :])
    weight = ref[:, 2][:, None]
    score = weight * hits[0] + (1.0 - weight) * hits[1]
    one = hits[0] | hits[1]
    both = hits[0] & hits[1]
    score[missing] = 0.0
    one[missing] = False
    both[missing] = False
    return score, one, both


def _pe1_v(ref, est, factor=1.0):
    with np.errstate(invalid='ignore', divide='ignore'):
        result = (est * factor - ref) / ref
    result[ref == 0.0] = np.nan
    return result


def _ape1_v(ref, est, factor=1.0):
    return np.abs(_pe1_v(ref, est, factor))


def _oe1_v(ref, est, factor=1.0):
    with np.errstate(invalid='ignore', divide='ignore'):
        result = np.log2((est * factor) / ref)
    result[(ref == 0.0) | (est == 0.0)] = np.nan
    return result


def _aoe1_v(ref, est, factor=1.0):
    return np.abs(_oe1_v(ref, est, factor))


def _min_abs_v(candidates: np.ndarray) -> np.ndarray:
    """Vectorized :py:func:`_min_abs` over axis 0."""
    best = candidates[0].copy()
    for c in candidates[1:]:
        take = ~np.isnan(best) & ~np.isnan(c) & (np.abs(c) <= np.abs(best))
        best = np.where(take, c, best)
    return best


def _py_min_v(candidates: np.ndarray) -> np.ndarray:
    """Vectorized :py:func:`_py_min` over axis 0."""
    best = candidates[0].copy()
    for c in candidates[1:]:
        best = np.where(c < best, c, best)
    return best


def _error_v(single, combine=None, name=None):
    """Create a vectorized error metric from a single-factor function and a combiner."""

    def evaluate(ref, est, missing, tol, explicit_tolerances):
        if combine is None:
            # historically, "tolerances" were passed on as factor
            factors = tol if explicit_tolerances else np.array([1.0])
            values = np.stack([single(ref, est, f) for f in factors], axis=1)
        else:
            if explicit_tolerances:
                raise TypeError(f'{name}() takes 2 positional arguments but 3 were given')
            values = combine(np.stack([single(ref, est, f) for f in ERROR_FACTORS]))[:, None]
        values = values.astype(np.float64, copy=False)
        values[missing] = np.nan
        return values

    return evaluate


def _tolerance_v(function, index=None):
    def evaluate(ref, est, missing, tol, explicit_tolerances):
        result = function(ref, est, missing, tol)
        return result if index is None else result[index]

    return evaluate


_VECTORIZED: dict[Callable, Callable] = {
    equal1: _tolerance_v(_equal1_v),
    equal2: _tolerance_v(_equal2_v),
    p_score: _tolerance_v(_mirex_v, 0),
    one_correct: _tolerance_v(_mirex_v, 1),
    both_correct: _tolerance_v(_mirex_v, 2),
    pe1: _error_v(_pe1_v),
    pe2: _error_v(_pe1_v, _min_abs_v, 'pe2'),
    ape1: _error_v(_ape1_v),
    ape2: _error_v(_ape1_v, _py_min_v, 'ape2'),
    oe1: _error_v(_oe1_v),
    oe2: _error_v(_oe1_v, _min_abs_v, 'oe2'),
    aoe1: _error_v(_aoe1_v),
    aoe2: _error_v(_aoe1_v, _py_min_v, 'aoe2'),
}
_TOLERANCE_CHECKED = {equal1, equal2, p_score, one_correct, both_correct}


# --------------------------------------------------------------------------- results


class EstimatorResults(Mapping[str, list]):
    """
    Evaluation results of one estimator compared to one reference version.

    Behaves like the historic ``dict`` of item ids to lists of values (one value per
    tolerance), but stores the values as a numpy array of shape
    ``(number of items, number of tolerances)``, aligned with the reference items.
    """

    __slots__ = ('_positions', 'array', 'item_ids')

    def __init__(self, item_ids: tuple[str, ...], array: np.ndarray, positions: dict[str, int] | None = None):
        self.item_ids = item_ids
        self.array = array
        self._positions = positions if positions is not None else {item: i for i, item in enumerate(item_ids)}

    def __getitem__(self, item_id: str) -> list:
        return self.array[self._positions[item_id]].tolist()

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._positions

    def __iter__(self) -> Iterator[str]:
        return iter(self.item_ids)

    def __len__(self) -> int:
        return len(self.item_ids)

    def __repr__(self) -> str:
        return f'EstimatorResults({len(self.item_ids)} items, {self.array.shape[1]} values each)'

    def positions(self, item_ids: Iterable[str]) -> np.ndarray:
        """Sorted positions of the given item ids (unknown ids are ignored)."""
        pos = self._positions
        return np.array(sorted(pos[i] for i in item_ids if i in pos), dtype=np.intp)


EvalResults = dict[str, dict[str, EstimatorResults]]
AverageResults = dict[str, dict[str, tuple[list[float] | np.ndarray, list[float] | np.ndarray]]]


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Column-wise mean and (population) standard deviation ignoring NaN and infinite values.

    Arithmetically identical to ``np.mean``/``np.std`` of ``np.ma.masked_invalid(values)``
    (``axis=0``), including the result ``0.0`` for columns without any valid value.

    :param values: array of shape ``(n, t)``
    :return: means and standard deviations, each of shape ``(t,)``
    """
    v = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(v)
    count = finite.sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(finite, v, 0.0).sum(axis=0) * 1.0 / count
        anomaly = np.where(finite, v - mean, 0.0)
        std = np.sqrt((anomaly * anomaly).sum(axis=0) / count)
    empty = count == 0
    mean[empty] = 0.0
    std[empty] = 0.0
    return mean, std


@dataclass(frozen=True, eq=False)
class Metric:
    """
    Metric.

    Structured collection of logic and injected functions for different metrics.

    :Example:

    >>> from tempo_eval import OE1, read_reference_annotations, read_estimate_annotations
    >>> gt_ref = read_reference_annotations('giantsteps_tempo', validate=False)
    >>> gt_est = read_estimate_annotations('giantsteps_tempo', validate=False)
    # evaluate estimates using the reference values and Metric OE1:
    >>> res = OE1.eval_annotations(gt_ref['tempo'], gt_est['tempo'])
    # show result of ref '1.0' and est 'davies2009/mirex_qm_tempotracker'
    # for file '3453642.LOFI.jams':
    >>> res['1.0']['davies2009/mirex_qm_tempotracker']['3453642.LOFI.jams']
    [-0.02271693594286862]

    :param name: name
    :param formatted_name: HTML-formatted name
    :param description: HTML-formatted, high level description
    :param eval_function: function that compares two tempi,
        may also accept a tolerance parameter, e.g. :py:func:`~tempo_eval.equal1`.
    :param extract_function: function to extract tempo values
        from annotation, e.g. :py:func:`~tempo_eval.extract_tempo`.
    :param suitability_function: function to determine whether
        a tempo value is suitable for this metric, e.g.
        :py:func:`~tempo_eval.is_single_bpm`.
    :param significant_difference_function: function to determine significant differences.
        E.g. :py:func:`~tempo_eval.evaluation.mcnemar`.
    :param best_value: best value (to show, if no values are available)
    :param signed: is the metric signed (e.g. percentage error)
        or absolute (e.g. Accuracy1)?
    :param unit: unit, e.g., ``'%'``
    """

    name: str
    formatted_name: str | None = None
    description: str | None = None
    eval_function: Callable[..., EvalResult] | None = None
    extract_function: Callable[[Any], Tempo] | None = None
    suitability_function: Callable[[Tempo], bool] = field(default=lambda x: True)
    significant_difference_function: Callable[..., list[float]] | None = None
    best_value: float = 1.0
    signed: bool = False
    unit: str | None = '%'

    def __post_init__(self) -> None:
        if not self.formatted_name:
            object.__setattr__(self, 'formatted_name', self.name)
        if not self.description:
            object.__setattr__(self, 'description', self.formatted_name)
        if not self.eval_function:
            raise ValueError('eval_function must not be None')
        if not self.extract_function:
            raise ValueError('extract_function must not be None')

    def __repr__(self) -> str:
        return self.name

    def is_tempo_suitable(self, tempo) -> bool:
        """
        Indicates whether a given tempo is suitable for this metric.
        This is determined with the instance's suitability function.

        :param tempo: tempo value
        :return: ``True`` or ``False``
        """
        return self.suitability_function(tempo)

    def are_tempi_suitable(self, tempi: Mapping[str, Tempo]) -> bool:
        """
        Is at least one tempo *meant* for this metric?

        :param tempi: collection of tempi (values of a dict as provided by
            :py:func:`~tempo_eval.evaluation.Metric.extract_tempi`)
        :return: ``True``, if *any* tempi are suitable
        """
        return any(self.is_tempo_suitable(t) for t in tempi.values())

    def extract_tempi(self, annotation_set: Mapping[str, Mapping[str, Any]]) -> Tempi:
        """
        Extracts tempi from the given annotation set. This possibly
        extracts multiple values per track.
        Uses the ``extract_function`` provided at initialization.

        :param annotation_set: annotation set
        :return: dict of dicts with the version/annotationset name on
            the first level and item ids and their
            tempi on the second level
        """
        return {
            version: {item_id: self.extract_function(annotation) for item_id, annotation in annotations.items()}
            for version, annotations in annotation_set.items()
        }

    def eval_annotations(
        self,
        reference_annotation_set: Mapping[str, Mapping[str, Any]],
        estimates_annotation_set: Mapping[str, Mapping[str, Any]],
        tolerances: Iterable[float] | None = None,
    ) -> EvalResults:
        """
        Evaluates annotations.

        :param reference_annotation_set: reference annotations
        :param estimates_annotation_set: estimates
        :param tolerances: array of tolerances (for metrics that need such a thing)
        :return: evaluation results (per track)
        """
        return self.eval_tempi(
            self.extract_tempi(reference_annotation_set), self.extract_tempi(estimates_annotation_set), tolerances
        )

    def eval_tempi(
        self, reference_tempi: Tempi, estimated_tempi: Tempi, tolerances: Iterable[float] | None = None
    ) -> EvalResults:
        """
        Evaluates tempi for all provided tempi for each track.

        Estimates that are missing or are (float) values ``<= 0`` are treated as "no value"
        (``None``).

        :param reference_tempi: tempi as provided by
            :py:func:`~tempo_eval.evaluation.Metric.extract_tempi`
        :param estimated_tempi: tempi as provided by
            :py:func:`~tempo_eval.evaluation.Metric.extract_tempi`
        :param tolerances: array of tolerances to pass to the eval
            function as third parameter
        :return: evaluation results (per track) as nested mapping with
            ground truth version, estimator name and item id as keys
        """
        vectorized = _VECTORIZED.get(self.eval_function)
        if vectorized is None:
            return self._eval_tempi_scalar(reference_tempi, estimated_tempi, tolerances)

        tol = np.array([0.0] if tolerances is None else list(tolerances), dtype=np.float64)
        if tolerances is None:
            # the default tolerance of the eval function applies
            defaults = self.eval_function.__defaults__ or ()
            tol = np.array([defaults[0] if defaults else 0.0], dtype=np.float64)
        if self.eval_function in _TOLERANCE_CHECKED:
            for t in tol:
                _check_tolerance(t)

        result: EvalResults = {}
        for groundtruth_version, specific_reference_tempi in reference_tempi.items():
            items = tuple(specific_reference_tempi)
            positions = {item: i for i, item in enumerate(items)}
            ref = np.array(list(specific_reference_tempi.values()), dtype=np.float64)
            per_estimator = result.setdefault(groundtruth_version, {})
            for estimator, specific_estimated_tempi in estimated_tempi.items():
                est, missing = self._align_estimates(
                    items, specific_reference_tempi, specific_estimated_tempi, estimator, groundtruth_version, ref
                )
                if items:
                    values = vectorized(ref, est, missing, tol, tolerances is not None)
                else:
                    values = np.zeros((0, tol.shape[0]))
                self._warn_nan(values, missing, items, estimator, groundtruth_version, est, ref)
                per_estimator[estimator] = EstimatorResults(items, values, positions)
        return result

    def _align_estimates(self, items, reference, estimates, estimator, groundtruth_version, ref):
        """Estimates aligned with the reference items plus a mask for "no value"."""
        mirex = ref.ndim == 2
        est = np.full((len(items), 3) if mirex else len(items), np.nan, dtype=np.float64)
        missing = np.zeros(len(items), dtype=bool)
        for i, item_id in enumerate(items):
            if item_id not in estimates:
                logger.warning(f"Failed to find item '{item_id}' in estimates by '{estimator}'.")
                missing[i] = True
                continue
            estimated_tempo = estimates[item_id]
            if isinstance(estimated_tempo, float) and estimated_tempo <= 0.0:
                logger.warning(
                    f"Estimate {estimated_tempo} BPM by '{estimator}' for '{item_id}' is <= 0.0 BPM. "
                    f"Reference tempo in '{groundtruth_version}' is {reference[item_id]} BPM. "
                    "We will ignore this estimate and treat it as 'no value'."
                )
                missing[i] = True
                continue
            est[i] = estimated_tempo
        return est, missing

    def _warn_nan(self, values, missing, items, estimator, groundtruth_version, est, ref) -> None:
        if values.dtype == bool or not items:
            return
        nan_rows = np.isnan(values).any(axis=1) & ~missing
        for i in np.flatnonzero(nan_rows):
            estimate = est[i].tolist() if est.ndim == 2 else est[i]
            reference = ref[i].tolist() if ref.ndim == 2 else ref[i]
            logger.warning(
                f'Metric {self.name} returned nan: item={items[i]}, estimator={estimator}, '
                f'estimate={_tempo_str(estimate)} BPM, reference_version={groundtruth_version}, '
                f'reference={_tempo_str(reference)} BPM'
            )

    def _eval_tempi_scalar(self, reference_tempi, estimated_tempi, tolerances) -> EvalResults:
        """Fallback for custom (non-vectorized) eval functions."""
        if tolerances is None:
            functions = [self.eval_function]
        else:
            functions = [lambda a, b, t=t: self.eval_function(a, b, t) for t in tolerances]
        result: EvalResults = {}
        for groundtruth_version, specific_reference_tempi in reference_tempi.items():
            items = tuple(specific_reference_tempi)
            positions = {item: i for i, item in enumerate(items)}
            per_estimator = result.setdefault(groundtruth_version, {})
            for estimator, specific_estimated_tempi in estimated_tempi.items():
                rows = []
                for item_id, reference_tempo in specific_reference_tempi.items():
                    estimated_tempo = specific_estimated_tempi.get(item_id)
                    if isinstance(estimated_tempo, float) and estimated_tempo <= 0.0:
                        estimated_tempo = None
                    rows.append([f(reference_tempo, estimated_tempo) for f in functions])
                values = np.array(rows) if rows else np.zeros((0, len(functions)))
                per_estimator[estimator] = EstimatorResults(items, values, positions)
        return result

    def averages(
        self,
        eval_results: EvalResults,
        item_id_filter: Callable[[str, str], bool] = lambda x, y: True,
        undefined_value: float | None = None,
    ) -> AverageResults:
        """
        Calculate means and standard deviations for the given evaluation results.
        Possible INF and NaN values will be masked, i.e., ignored.
        This means that if an algorithms did not produce a valid estimate, averages
        and standard deviations will be computed without that value.

        :param undefined_value: value to use, if no data is available. Defaults to
            ``self.best_value``.
        :param eval_results: results as returned by
            :py:func:`~tempo_eval.evaluation.Metric.eval_tempi`
        :param item_id_filter: function taking reference name and item id as arguments to filter item ids
        :return: mean and standard deviation as nested dict with
            ground truth version and estimator name as keys
        """
        if undefined_value is None:
            undefined_value = self.best_value
        averages: AverageResults = {}
        for groundtruth_version, algorithms in eval_results.items():
            per_estimator = averages.setdefault(groundtruth_version, {})
            for estimator, results in algorithms.items():
                values = _as_array(results)
                keep = [i for i, item_id in enumerate(_items(results)) if item_id_filter(groundtruth_version, item_id)]
                per_estimator[estimator] = self._average(
                    values[keep] if len(keep) != len(values) else values, undefined_value
                )
        return averages

    def averages_for_items(
        self,
        results: Mapping[str, EstimatorResults],
        item_ids: Iterable[str] | None,
        undefined_value: float | None = None,
    ) -> dict[str, tuple]:
        """
        Fast variant of :py:meth:`averages` for the results of a single reference version,
        restricted to the given item ids (``None`` means all items).

        :param results: estimator results for one reference version
        :param item_ids: item ids to consider
        :param undefined_value: value to use, if no data is available. Defaults to ``self.best_value``.
        :return: dict of estimator names and (means, standard deviations)
        """
        if undefined_value is None:
            undefined_value = self.best_value
        averages = {}
        positions = None
        for estimator, estimator_results in results.items():
            values = estimator_results.array
            if item_ids is not None:
                if positions is None:
                    positions = estimator_results.positions(item_ids)
                values = values[positions]
            averages[estimator] = self._average(values, undefined_value)
        return averages

    @staticmethod
    def _average(values: np.ndarray, undefined_value: float) -> tuple:
        if values.shape[0] == 0:
            return [undefined_value], [undefined_value]
        return mean_std(values)


def _as_array(results) -> np.ndarray:
    if isinstance(results, EstimatorResults):
        return results.array
    return np.array(list(results.values()))


def _items(results) -> Sequence[str]:
    if isinstance(results, EstimatorResults):
        return results.item_ids
    return list(results.keys())


def _tempo_str(value) -> str:
    if isinstance(value, list):
        return str(tuple(value))
    return str(value)
