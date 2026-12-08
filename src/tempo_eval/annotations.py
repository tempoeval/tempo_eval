"""
Reading JAMS annotations and extracting values (tempi, beats, tags) from them.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Callable, Iterable, Iterator
from os.path import basename, isdir, join

import sys
from statistics import mean, median, stdev

import jams
import numpy as np

from tempo_eval._paths import annotations_root
from tempo_eval.metrics import MirexTempo, PlainTempo

logger = logging.getLogger('tempo_eval')

Annotations = dict[str, dict[str, jams.Annotation]]
TagAnnotations = dict[str, Annotations]

TAG_NAMESPACES = ('tag_open', 'tag_gtzan', 'tag_fma_genre')


# --------------------------------------------------------------------------- locations


def get_data(file_name: str) -> str:
    """
    Get real path for a data file relative to the repository root
    (e.g. ``annotations/references/...``).

    :param file_name: file name
    :return: full path
    """
    return join(str(annotations_root().parent), file_name)


def get_references_path(dataset: str = None, folder_name: str = None, file_name: str = None) -> str:
    """
    Get real path for a reference data set.

    :param dataset: dataset name
    :param folder_name: folder name
    :param file_name: file name
    :return: path
    """
    path = join(str(annotations_root()), 'references', dataset, folder_name)
    return join(path, file_name) if file_name is not None else path + os.sep


def get_estimates_path(dataset: str = None, folder_name: str = None, file_name: str = None) -> str:
    """
    Get real path for an estimates data set.

    :param dataset: dataset name
    :param folder_name: folder name
    :param file_name: file name
    :return: path
    """
    path = join(str(annotations_root()), 'estimates', dataset)
    if folder_name is not None:
        path = join(path, folder_name)
    return join(path, file_name) if file_name is not None else path + os.sep


def _list_corpus_names(kind: str) -> list[str]:
    path = annotations_root() / kind
    return sorted(e.name for e in path.iterdir() if not e.name.startswith('.') and e.is_dir())


def list_reference_corpus_names() -> list[str]:
    """
    List of corpus names for (built-in) references datasets.
    Instead of the actual jam annotation_metadata corpus name,
    we use the names of the base directories of the references
    repository, as this allows us listing them without parsing
    the whole tree.

    Additionally, using directory names lets us better control
    the spelling of corpus names, as we don't have to rely on
    what's in many many jam files.

    :return: sorted list of corpus names for reference datasets

    :Example:

    >>> from tempo_eval import list_reference_corpus_names
    >>> list_reference_corpus_names()
    ['acm_mirum', 'ballroom', 'beatles', 'fma_medium', 'fma_small',
    'giantsteps_mtg_key', 'giantsteps_tempo', 'gtzan', 'hainsworth',
    'ismir2004songs', 'klapuri', 'lmd_tempo', 'rwc_mdb_c', 'rwc_mdb_g',
    'rwc_mdb_j', 'rwc_mdb_p', 'rwc_mdb_r', 'smc_mirex', 'wjd']

    .. seealso:: To actually read annotations, use
        :py:func:`~tempo_eval.read_reference_annotations`.
    """
    return _list_corpus_names('references')


def list_estimate_corpus_names() -> list[str]:
    """
    List of corpus names for (built-in) estimates.
    Instead of the actual jam annotation_metadata corpus name,
    we use the names of the base directories of the estimates
    repository, as this allows us listing them without parsing
    the whole tree.

    :return: sorted list of corpus names for estimate datasets

    :Example:

    >>> from tempo_eval import list_estimate_corpus_names
    >>> list_estimate_corpus_names()
    ['acm_mirum', 'ballroom', 'beatles', 'fma_medium', 'fma_small',
    'giantsteps_mtg_key', 'giantsteps_tempo', 'gtzan', 'hainsworth',
    'ismir2004songs', 'lmd_tempo', 'queen', 'rwc_mdb_c', 'rwc_mdb_g',
    'rwc_mdb_j', 'rwc_mdb_p', 'rwc_mdb_r', 'smc_mirex', 'wjd']

    .. seealso:: To actually read estimates, use
        :py:func:`~tempo_eval.read_estimate_annotations`.
    """
    return _list_corpus_names('estimates')


# --------------------------------------------------------------------------- reading


def walk(path: str) -> Iterator[tuple[str, list[str], list[str]]]:
    """
    :py:func:`os.walk` with deterministic (sorted) order of directories and files,
    so that results do not depend on the file system.
    """
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        yield dirpath, dirnames, sorted(filenames)


def _jam_files(path: str) -> Iterator[str]:
    for dirpath, _, file_names in walk(path):
        for file_name in file_names:
            if file_name.endswith('.jams'):
                yield join(dirpath, file_name)


def read_annotations(
    path: str,
    derive_version: Callable[[str, jams.Annotation], str] = None,
    namespace: str | Iterable[str] = 'tempo',
    derive_item_id: Callable[[str, jams.JAMS], str] = lambda file, jam: basename(file),
    validate: bool = True,
    split_by_corpus: bool = False,
) -> dict[str, Annotations] | dict[str, dict[str, Annotations]]:
    """
    Recursively read all jam files from the given directory.

    Files are read in sorted order, i.e., the result does not depend on the file system.

    :param path: base directory
    :param derive_version: function that derives a version a given annotation
    :param namespace: one or more jam annotation namespace(s), e.g., ``tempo`` for tempo annotations
    :param derive_item_id: function that returns an id given a file name and jams
    :param validate: validate jam while reading (validation impacts performance negatively)
    :param split_by_corpus: wrap results in a dict with corpus names (extracted from jams) as keys
    :return: jam annotation objects, organized as nested dicts with namespace, version and item ids as keys,
        if ``split_by_corpus`` the outermost dict uses corpus names as keys
    :raises FileNotFoundError: if ``path`` does not exist or is not a directory
    """
    logger.debug(f"Reading annotations from '{path}' ...")

    if not os.path.exists(path):
        raise FileNotFoundError(f'Annotations path does not exist: {path}')
    if not isdir(path):
        raise FileNotFoundError(f'Annotations path is not a directory: {path}')

    namespaces = [namespace] if isinstance(namespace, str) else list(namespace)
    annotations: dict = {}
    for jam_file_name in _jam_files(path):
        try:
            jam = jams.load(jam_file_name, validate=validate)
            item_id = derive_item_id(jam_file_name, jam)
            for ns in namespaces:
                for annotation in jam.annotations[ns]:
                    # normalize corpus name slightly..
                    corpus = annotation.annotation_metadata.corpus.lower().replace(' ', '_')
                    base = annotations.setdefault(corpus, {}) if split_by_corpus else annotations
                    if derive_version is None:
                        version = _get_version(annotation, split_by_corpus)
                    else:
                        version = derive_version(jam_file_name, annotation)
                    items = base.setdefault(ns, {}).setdefault(version, {})
                    if item_id in items:
                        logger.warning(
                            f"Found multiple '{ns}'-annotations with the same version ({version}) for "
                            f"item '{item_id}'. Ignoring all but the first one."
                        )
                    else:
                        items[item_id] = annotation
        except Exception as e:
            logger.error(f'Error while parsing JAMS file {jam_file_name}: {e}')
            raise
    return annotations


def read_reference_annotations(
    corpus_name: str, namespace: str | Iterable[str] = 'tempo', validate: bool = True
) -> dict[str, Annotations]:
    """
    Read annotations for reference datasets.

    :param corpus_name: corpus name (corresponds to folder name).
        See :py:func:`~tempo_eval.list_reference_corpus_names` to get a list of valid names.
    :param namespace: one or more jam annotation namespace(s), e.g., ``tempo`` for tempo annotations
        (see `jams namespaces <https://jams.readthedocs.io/en/stable/namespace.html#namespace>`_)
    :param validate: validate jam while reading (validation impacts performance negatively)
    :return: jam annotation objects, organized as nested dicts with version and item ids as keys

    .. note:: By default, `validate` is `True` in order to stay safe.
        But since it affects performance quite a bit, you might want to turn
        validation off when using this function to keep your sanity.

    :Example:

    >>> from tempo_eval import read_reference_annotations, extract_tempo
    >>> smc_ground_truth = read_reference_annotations('smc_mirex', validate=False)  # turn validation off for speed
    >>> smc_1_0_205 = smc_ground_truth['tempo']['1.0']['SMC_205.jams']  # choose reference version '1.0'
    >>> tempo = extract_tempo(smc_1_0_205)
    >>> print(tempo)
    78.74015748031492

    .. seealso:: To read estimates, use :py:func:`~tempo_eval.read_estimate_annotations`.
    """
    path = get_references_path(corpus_name, 'jams')
    return read_annotations(
        path, namespace=namespace, derive_item_id=lambda file_name, _: file_name.replace(path, ''), validate=validate
    )


def read_estimate_annotations(
    corpus_name: str, namespace: str | Iterable[str] = 'tempo', validate: bool = True
) -> dict[str, Annotations]:
    """
    Read annotations for estimates.

    :param corpus_name: corpus name (corresponds to folder name).
        See :py:func:`~tempo_eval.list_estimate_corpus_names` to get a list of valid names.
    :param namespace: one or more jam annotation namespace(s), e.g., ``tempo`` for tempo annotations
        (see `jams namespaces <https://jams.readthedocs.io/en/stable/namespace.html#namespace>`_)
    :param validate: validate jam while reading (validation impacts performance negatively)
    :return: jam annotation objects, organized as nested dicts with version and item ids as keys

    .. note:: By default, `validate` is `True` in order to stay safe.
        But since it affects performance quite a bit, you might want to turn
        validation off when using this function to keep your sanity.

    :Example:

    >>> from tempo_eval import read_estimate_annotations, extract_tempo
    >>> smc_estimates = read_estimate_annotations('smc_mirex', validate=False)  # turn validation off for speed
    >>> smc_schreiber2014_205 = smc_estimates['tempo']['schreiber2014/default']['SMC_205.jams']
    >>> tempo = extract_tempo(smc_schreiber2014_205)
    >>> print(tempo)
    79.7638

    .. seealso:: To read *reference* values, use :py:func:`~tempo_eval.read_reference_annotations`.
    """
    path = get_estimates_path(corpus_name)

    def relative_parts(file_name: str) -> list[str]:
        return file_name.replace(path, '').split(os.sep)

    return read_annotations(
        path,
        namespace=namespace,
        derive_version=lambda file_name, _: os.sep.join(relative_parts(file_name)[0:2]),
        derive_item_id=lambda file_name, _: os.sep.join(relative_parts(file_name)[2:]),
        validate=validate,
    )


def read_reference_tags(corpus_name: str, validate: bool = True) -> TagAnnotations:
    """
    Read reference tags from the namespaces 'tag_open', 'tag_gtzan', and 'tag_fma_genre'.

    :param corpus_name: corpus
        See :py:func:`~tempo_eval.list_reference_corpus_names` to get a list of valid names.
    :param validate: validate jam while reading (validation impacts performance negatively)
    :return: jam annotation objects, organized as nested dicts with namespace, version and item ids as keys

    .. note:: By default, `validate` is `True` in order to stay safe.
        But since it affects performance quite a bit, you might want to turn
        validation off when using this function to keep your sanity.

    :Example:

    >>> from tempo_eval import read_reference_tags, extract_tags
    >>> gtzan = read_reference_tags('gtzan', validate=False)
    >>> gtzan_hh_691694 = gtzan['tag_open']['GTZAN-Rhythm_v2_ismir2015_lbd_2015-10-28']['hiphop.00086.jams']
    >>> tags = extract_tags(gtzan_hh_691694)
    >>> print(tags)
    {'4/4', 'no_ternary', 'no_swing'}

    .. seealso:: To extract tag values, use :py:func:`~tempo_eval.extract_tags`.
    """
    return read_reference_annotations(corpus_name, namespace=list(TAG_NAMESPACES), validate=validate)


def _get_version(annotation: jams.Annotation, include_corpus: bool = False) -> str:
    """
    Get the annotation's version.
    If the version is missing, an id is artificially generated by
    creating a hash from the annotation metadata object.

    :param include_corpus: include corpus name
    :param annotation: jams annotation instance
    :return: a corpus id identifying corpus and version
    """
    v = annotation.annotation_metadata.version
    if not v:
        logger.warning(
            'For a reference dataset, a version should be present to uniquely identify it. '
            f'{annotation.annotation_metadata}'
        )
        # artificial version name, based on the hash value of the json dump
        v = f'unknown_version({hash(annotation.annotation_metadata.dumps())})'
    if include_corpus and annotation.annotation_metadata.corpus:
        v = annotation.annotation_metadata.corpus + '/' + v
    return v


# --------------------------------------------------------------------------- extraction


def extract_tags(tag_annotations: jams.Annotation) -> set[str]:
    """
    Extract tags from annotations object as set.

    :param tag_annotations: annotations
    :return: set of tags

    :Example:

    >>> from tempo_eval import read_reference_annotations, extract_tags
    # choose namespace 'tag_gtzan'!
    >>> gtzan = read_reference_annotations('gtzan', namespace='tag_gtzan', validate=False)
    >>> gtzan_hh_691694 = gtzan['tag_gtzan']['1.0']['hiphop.00086.jams']
    >>> tags = extract_tags(gtzan_hh_691694)
    >>> print(tags)
    {'hip-hop'}
    """
    return {observation.value for observation in tag_annotations['data']}


def _tempo_observations(tempo_annotations: jams.Annotation):
    observations = tempo_annotations['data']
    if len(observations) == 0:
        raise ValueError(f'Encountered tempo annotation with no observation in {tempo_annotations}')
    if len(observations) > 2:
        raise ValueError(f"Don't know what to do with more than two tempo annotations. Jams: {tempo_annotations}")
    return observations


def extract_tempo(tempo_annotations: jams.Annotation) -> PlainTempo:
    """
    Extract the most salient (greatest confidence) tempo value from the annotation.

    :param tempo_annotations: annotations
    :return: a tempo value (typically in BPM)

    :Example:

    >>> from tempo_eval import read_reference_annotations, extract_tempo
    >>> smc_ground_truth = read_reference_annotations('smc_mirex', validate=False)  # turn validation off for speed
    >>> smc_1_0_205 = smc_ground_truth['tempo']['1.0']['SMC_205.jams']  # choose reference version '1.0'
    >>> tempo = extract_tempo(smc_1_0_205)  # extract single tempo from JAMS annotation
    >>> print(tempo)
    78.74015748031492
    """
    observations = _tempo_observations(tempo_annotations)
    if len(observations) == 1:
        return observations[0].value
    o0, o1 = observations[0], observations[1]
    return o0.value if o0.confidence >= o1.confidence else o1.value


def extract_tempi_and_salience(tempo_annotations: jams.Annotation) -> MirexTempo:
    """
    Extract MIREX-style values from the annotations. I.e. ``(t1, t2, s1)``
    --- tempo 1, tempo 2 and the salience value for tempo1.
    Tempo values are ordered: ``t1 < t2``.

    :param tempo_annotations: annotations
    :return: ``t1, t2, s1``

    :Example:

    >>> from tempo_eval import read_reference_annotations, extract_tempi_and_salience
    >>> gt = read_reference_annotations('smc_mirex', validate=False)  # turn validation off for speed
    >>> gt_691694 = gt['tempo']['2.0']['691694.LOFI.jams']  # choose reference version '2.0'
    >>> tempo = extract_tempi_and_salience(gt_691694)  # extract single tempo from JAMS annotation
    >>> print(tempo)
    (73.0, 144.0, 0.04228329809725159)
    """
    observations = _tempo_observations(tempo_annotations)
    tempo2 = 0.0
    salience1 = 1.0
    tempo1 = observations[0].value
    if len(observations) == 2:
        tempo2 = observations[1].value
        salience1 = observations[0].confidence
    # MIREX ordering rule
    if tempo1 < tempo2:
        return tempo1, tempo2, salience1
    return tempo2, tempo1, 1.0 - salience1


def timestamps_to_bpm(timestamps: Iterable[float], meter: int = 1) -> tuple[float, float, float, float]:
    """
    Convert beat timestamps to tempo statistics. For a meter ``m > 1``, inter-beat intervals
    are computed between every ``m``-th beat (i.e. per beat position in the bar) and scaled
    accordingly.

    :param timestamps: beat timestamps in seconds
    :param meter: number of beats per bar
    :return: median, mean, standard deviation and coefficient of variation of the
        inter-beat-interval based tempi (in BPM)
    :raises ValueError: if ``meter < 1``
    """
    if meter < 1:
        raise ValueError(f'meter must be greater than 0: {meter}')
    timestamps = np.asarray(list(timestamps), dtype=np.float64)
    ibis = []
    for position in range(meter):
        intervals = np.diff(timestamps[position::meter])
        ibis.extend(((60.0 / intervals) * meter).tolist())
    if not ibis:
        print(f'No IBIs found for timestamps {timestamps.tolist()}', file=sys.stderr)
    ibis_mean = mean(ibis)
    c_var = float(np.std(np.array(ibis) / ibis_mean))
    return median(ibis), ibis_mean, stdev(ibis), c_var


def extract_tempo_from_beats(beat_annotations: jams.Annotation) -> tuple[PlainTempo, PlainTempo, float, float]:
    """
    Extract tempo values from beat annotations using :py:func:`~tempo_eval.annotations.timestamps_to_bpm`.

    :param beat_annotations: annotations
    :return: median, mean, standard deviation and coefficient of variation of the beat-based tempo
    """
    observations = beat_annotations['data']
    timestamps = [o.time for o in observations]
    values = [int(round(o.value)) for o in observations if not math.isnan(o.value)]
    if len(values) > 20:
        meter = max(1, max(values[:20]))
    elif values:
        meter = max(1, max(values))
    else:
        meter = 1
    return timestamps_to_bpm(timestamps, meter=meter)


def extract_c_var_from_beats(annotation_set: Annotations) -> dict[str, dict[str, float]]:
    """
    Extract coefficient of variations for the beats in the annotation set.

    :param annotation_set: dict of annotations with annotation name as key
    :return: nested dicts with set and item names as key and normalized
        tempo standard deviations as value
    """
    result = {}
    for version, annotations in annotation_set.items():
        c_vars = {}
        for item_id, annotation in annotations.items():
            try:
                c_vars[item_id] = extract_tempo_from_beats(annotation)[3]
            except Exception as e:  # noqa: BLE001 - log and skip broken annotations
                logger.error(f'Failed to extract normalized tempo std from annotation {annotation}: {e}')
        result[version] = c_vars
    return result
