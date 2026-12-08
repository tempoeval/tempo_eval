"""
Generate golden (characterization) outputs of tempo_eval.

This script is intentionally written to run against *both* the legacy code base
(Python 3.9, tempo_eval 0.1.2) and the modernized one, so it must only use the
public/report API that exists in both and keep Python 3.9 compatible syntax.

Goldens are generated ONCE from the unmodified legacy code (see tools/legacy/README.md)
and are never regenerated from the new code.

Usage::

    python tools/golden/generate.py --out OUT_DIR [--src SRC_DIR] [--jobs N]
        [--set ci|full] [--only report|custom|api|index] [--corpus NAME ...]

Each report scenario runs in its own subprocess, writes into its own directory
``OUT_DIR/reports/<scenario>/`` and captures the ``tempo_eval`` log into ``log.txt``.
"""

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from os.path import join, dirname, abspath, exists

HERE = dirname(abspath(__file__))

# Corpora used for the committed CI golden set: small, but together they cover
# beats (c_var), tags (tag_open), MIREX-style references (giantsteps_tempo 2.0),
# corpora without references (queen), and corpora without estimates (klapuri).
CI_CORPORA = ['giantsteps_tempo', 'hjdb', 'klapuri', 'queen', 'rwc_mdb_j', 'rwc_mdb_r']

# (corpus or None, size, format) scenarios in addition to "every corpus at XL kramdown"
EXTRA_SCENARIOS = [
    ('hjdb', 'S', 'kramdown'),
    ('hjdb', 'M', 'kramdown'),
    ('hjdb', 'L', 'kramdown'),
    ('rwc_mdb_r', 'XL', 'html'),
    ('rwc_mdb_r', 'S', 'markdown'),
]

API_CORPORA = ['giantsteps_tempo', 'hjdb', 'queen', 'rwc_mdb_r', 'smc_mirex']


def _deterministic_walk():
    """Make directory traversal order deterministic (sorted), independent of the
    file system. With TEMPO_EVAL_GOLDEN_SHUFFLE=1 the order is *reversed* instead,
    which is used to detect order-dependent output (determinism check)."""
    import tempo_eval.evaluation as ev

    reverse = os.environ.get('TEMPO_EVAL_GOLDEN_SHUFFLE') == '1'
    original_walk = os.walk

    def walk(top, *args, **kwargs):
        for dirpath, dirnames, filenames in original_walk(top, *args, **kwargs):
            dirnames.sort(reverse=reverse)
            yield dirpath, dirnames, sorted(filenames, reverse=reverse)

    ev.walk = walk


def _setup_logging(log_file):
    _deterministic_walk()
    handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(levelname)s %(message)s'))
    logger = logging.getLogger('tempo_eval')
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logging.captureWarnings(True)
    pw = logging.getLogger('py.warnings')
    pw.handlers = [handler]
    pw.propagate = False


def _size(name):
    from tempo_eval.report import Size

    return Size[name]


# ---------------------------------------------------------------- workers


def worker_report(corpus, size, fmt, out_dir):
    """Run in a subprocess: one corpus report."""
    from tempo_eval.report import print_corpus_report

    os.makedirs(out_dir, exist_ok=True)
    _setup_logging(join(out_dir, 'log.txt'))
    t0 = time.time()
    print_corpus_report(corpus, output_dir=out_dir, validate=False, format=fmt, size=_size(size))
    with open(join(out_dir, 'timing.json'), 'w') as f:
        json.dump({'seconds': time.time() - t0}, f)


def worker_index(size, out_dir):
    """Run in a subprocess: index page incl. all-corpora tempo variation,
    without re-generating every corpus report."""
    import tempo_eval.report as report

    os.makedirs(out_dir, exist_ok=True)
    _setup_logging(join(out_dir, 'log.txt'))

    def fake_corpus_report(corpus_name, output_dir='./', **kwargs):
        return join(output_dir, corpus_name + '.md')

    report.print_corpus_report = fake_corpus_report
    if hasattr(report, '_print_corpus_report'):  # refactored report package
        report._print_corpus_report = fake_corpus_report
    t0 = time.time()
    report.print_report(output_dir=out_dir, validate=False, size=_size(size))
    with open(join(out_dir, 'timing.json'), 'w') as f:
        json.dump({'seconds': time.time() - t0}, f)


def worker_custom(scenario, out_dir):
    """Run in a subprocess: report on user-provided annotation directories.
    Scenarios listed in KNOWN_LEGACY_ERRORS record the raised exception in ``error.json``
    instead of failing."""
    from tempo_eval.report import print_report

    os.makedirs(out_dir, exist_ok=True)
    _setup_logging(join(out_dir, 'log.txt'))
    try:
        _worker_custom(scenario, out_dir, print_report)
    except Exception as e:  # noqa
        if scenario not in KNOWN_LEGACY_ERRORS:
            raise
        with open(join(out_dir, 'error.json'), 'w') as f:
            json.dump({'type': type(e).__name__, 'message': str(e)}, f)


def _worker_custom(scenario, out_dir, print_report):
    fixtures = join(HERE, 'fixtures')
    spec = CUSTOM_SCENARIOS[scenario]
    kwargs = dict(spec)
    for key in ('estimates_dir', 'references_dir'):
        if key in kwargs:
            kwargs[key] = join(fixtures, kwargs[key])
    if 'size' in kwargs:
        kwargs['size'] = _size(kwargs['size'])
    print_report(output_dir=out_dir, validate=False, **kwargs)


# Scenarios that crash in the legacy code (bugs). The golden records the exception;
# the modernized code is allowed to fix them (documented in docs/changes.rst).
KNOWN_LEGACY_ERRORS = {
    'custom_two_estimators',  # IndexError: list(tempo_references.keys())[1] on a 1-element dict
    'custom_three_estimators',  # ZeroDivisionError in _highest_mma_split: corpus prefix makes all
    # user-provided versions "similar"
}

CUSTOM_SCENARIOS = {
    # user estimates + references for a new corpus, all sizes
    'custom_new_corpus_S': dict(estimates_dir='new_corpus/est', references_dir='new_corpus/ref', size='S'),
    'custom_new_corpus_XL': dict(estimates_dir='new_corpus/est', references_dir='new_corpus/ref', size='XL'),
    'custom_new_corpus_basename_ids': dict(
        estimates_dir='new_corpus/est',
        references_dir='new_corpus/ref',
        size='L',
        include_relative_dir_in_item_id=False,
    ),
    # only estimates, two estimators -> alphanumeric split
    'custom_two_estimators': dict(estimates_dir='two_estimators', size='XL'),
    # only estimates, three estimators -> highest MMA split
    'custom_three_estimators': dict(estimates_dir='three_estimators', size='XL'),
    # additional estimates for a built-in corpus (merge with built-in annotations)
    'custom_merge_builtin': dict(estimates_dir='merge_builtin/est', size='L'),
    # edge cases: zero/negative estimates, missing items, tempo_eval_id, mirex style
    'custom_edge_cases': dict(estimates_dir='edge_cases/est', references_dir='edge_cases/ref', size='XL'),
}


# ---------------------------------------------------------------- API goldens


def _enc(o):
    """JSON-encode with exact float round trip and NaN/inf as strings."""
    from collections.abc import Mapping

    import numpy as np

    if isinstance(o, Mapping):
        return {str(k): _enc(v) for k, v in sorted(o.items(), key=lambda kv: str(kv[0]))}
    if isinstance(o, (set, frozenset)):
        return sorted(_enc(v) for v in o)
    if isinstance(o, (list, tuple)):
        return [_enc(v) for v in o]
    if isinstance(o, np.ndarray):
        return _enc(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        if math.isnan(f):
            return 'NaN'
        if math.isinf(f):
            return 'Infinity' if f > 0 else '-Infinity'
        return f
    if o is None:
        return None
    if hasattr(o, 'to_dict'):
        return {
            '__frame__': _enc(o.reset_index().to_dict(orient='list')),
            'index_name': o.index.name,
            'columns': [str(c) for c in o.columns],
        }
    return repr(o)


def worker_api(out_dir):
    import numpy as np
    import tempo_eval as te
    from tempo_eval import evaluation as ev

    os.makedirs(out_dir, exist_ok=True)
    _setup_logging(join(out_dir, 'log.txt'))

    results = {}

    # scalar metric functions on an edge-case grid
    refs = [0.0, 1e-3, 30.0, 60.0, 100.0, 120.0, 133.33, 200.0, 300.0]
    ests = [
        None,
        -10.0,
        0.0,
        1e-3,
        15.0,
        29.0,
        30.0,
        40.0,
        50.0,
        59.0,
        60.0,
        61.2,
        62.5,
        100.0,
        104.0,
        104.1,
        120.0,
        180.0,
        200.0,
        240.0,
        300.0,
        333.0,
        360.0,
        400.0,
        600.0,
        float('inf'),
    ]
    tols = [0.0, 0.04, 0.08, 0.5, 1.0]
    for name in ['equal1', 'equal2', 'ape1', 'ape2', 'pe1', 'pe2', 'oe1', 'oe2', 'aoe1', 'aoe2']:
        fn = getattr(te, name)
        rows = []
        for r in refs:
            for e in ests:
                if name.startswith('equal'):
                    for t in tols:
                        try:
                            rows.append([r, e, t, fn(r, e, t)])
                        except Exception as ex:  # noqa
                            rows.append([r, e, t, 'EXC:' + type(ex).__name__])
                else:
                    try:
                        rows.append([r, e, fn(r, e)])
                    except Exception as ex:  # noqa
                        rows.append([r, e, 'EXC:' + type(ex).__name__])
        results['scalar_' + name] = rows

    mirex_refs = [(60.0, 120.0, 0.3), (0.0, 120.0, 0.0), (80.0, 160.0, 1.0), (100.0, 100.0, 0.5)]
    mirex_ests = [None, (60.0, 120.0, 0.5), (0.0, 0.0, 1.0), (121.0, 240.0, 0.5), (55.0, 125.0, 0.1), (80.0, 0.0, 1.0)]
    for name in ['p_score', 'one_correct', 'both_correct']:
        fn = getattr(te, name)
        rows = []
        for r in mirex_refs:
            for e in mirex_ests:
                for t in tols:
                    try:
                        rows.append([r, e, t, fn(r, e, t)])
                    except Exception as ex:  # noqa
                        rows.append([r, e, t, 'EXC:' + type(ex).__name__])
        results['scalar_' + name] = rows

    for name in ['is_single_bpm', 'is_mirex_style']:
        fn = getattr(te, name)
        results['scalar_' + name] = [
            [repr(v), fn(v)]
            for v in [
                None,
                0.0,
                120.0,
                -1.0,
                6000.0,
                'x',
                (1.0, 2.0, 0.5),
                (1.0, 2.0),
                [1.0, 2.0, 0.5],
                (1.0, 2.0, 1.5),
                (-1.0, 2.0, 0.5),
            ]
        ]

    results['sweet_octave'] = [
        list(ev.sweet_octave(t))
        for t in [
            [100.0],
            [60.0, 120.0, 121.0, 240.0],
            [1.5, 2.5, 3.5, 300.0, float('nan')],
            [50.0, 99.9, 100.0, 199.9, 200.0, float('inf')],
            list(np.linspace(30, 300, 97)),
        ]
    ]

    from tempo_eval.parser.util import timestamps_to_bpm

    rng = np.random.RandomState(0)
    ts_cases = []
    for meter in [1, 2, 3, 4]:
        ts = list(np.cumsum(0.5 + 0.02 * rng.randn(40)))
        ts_cases.append([meter, list(timestamps_to_bpm(ts, meter=meter))])
    results['timestamps_to_bpm'] = ts_cases

    results['fraction_lt_thresholds'] = ev.fraction_lt_thresholds(
        [0.1, 0.2, 0.2, 0.5, float('inf')], [0.0, 0.1, 0.15, 0.2, 0.5, 1.0]
    )

    metrics = [
        te.ACC1,
        te.ACC2,
        te.APE1,
        te.APE2,
        te.PE1,
        te.PE2,
        te.OE1,
        te.OE2,
        te.AOE1,
        te.AOE2,
        te.PSCORE,
        te.ONE_CORRECT,
        te.BOTH_CORRECT,
    ]
    tolerances = list(np.arange(0.0, 0.11, 0.01))

    for corpus in API_CORPORA:
        c = {}
        est = te.read_estimate_annotations(corpus, validate=False)
        try:
            ref = te.read_reference_annotations(
                corpus, namespace=['tempo', 'beat', 'tag_open', 'tag_gtzan', 'tag_fma_genre'], validate=False
            )
        except FileNotFoundError:
            ref = {}
        tempo_ref = ref.get('tempo', {})
        tempo_est = est.get('tempo', {})
        c['estimate_versions'] = sorted(tempo_est.keys())
        c['reference_versions'] = sorted(tempo_ref.keys())
        c['estimate_item_ids'] = {k: sorted(v.keys()) for k, v in tempo_est.items()}
        c['basic_statistics_est'] = ev.basic_statistics(tempo_est, estimates=True)
        if tempo_ref:
            c['basic_statistics_ref'] = ev.basic_statistics(tempo_ref)
            c['items_in_tempo_intervals'] = ev.items_in_tempo_intervals(tempo_ref)
            c['extract_tempo'] = {
                v: {i: te.extract_tempo(a) for i, a in items.items()} for v, items in tempo_ref.items()
            }
            c['extract_tempi_and_salience'] = {
                v: {i: te.extract_tempi_and_salience(a) for i, a in items.items()} for v, items in tempo_ref.items()
            }
            for m in metrics:
                mr = {}
                ref_tempi = m.extract_tempi(tempo_ref)
                est_tempi = m.extract_tempi(tempo_est)
                mr['suitable_ref'] = m.are_tempi_suitable(ref_tempi[sorted(ref_tempi)[0]])
                res = m.eval_tempi(ref_tempi, est_tempi)
                mr['eval'] = res
                mr['averages'] = m.averages(res)
                mr['averages_filtered'] = m.averages(
                    res, item_id_filter=lambda v, i: hash(i) % 2 == 0 if False else i[:1] < 'm'
                )
                if m.significant_difference_function is not None:
                    mr['significance'] = ev.significant_difference(m, res)
                if m.name.startswith('Accuracy') or m.unit is None and m.name != 'P-Score':
                    mr['differing'] = ev.item_ids_for_differing_annotations(res)
                if m in (te.ACC1, te.ACC2, te.PSCORE, te.APE2, te.OE2):
                    res_t = (
                        m.eval_tempi(ref_tempi, est_tempi, tolerances=tolerances)
                        if m.name in ('Accuracy1', 'Accuracy2', 'P-Score')
                        else None
                    )
                    if res_t is not None:
                        mr['eval_tolerances'] = res_t
                        mr['averages_tolerances'] = m.averages(res_t)
                c['metric_' + m.name] = mr
        beat = ref.get('beat', {})
        if beat:
            c['c_var'] = ev.extract_c_var_from_beats(beat)
            c['fraction_lt_c_var'] = ev.fraction_lt_c_var(c['c_var'])
            c['items_lt_c_var'] = ev.items_lt_c_var(beat)
            c['extract_tempo_from_beats'] = {
                v: {i: list(te.extract_tempo_from_beats(a)) for i, a in items.items()} for v, items in beat.items()
            }
        tags = {k: ref[k] for k in ('tag_open', 'tag_gtzan', 'tag_fma_genre') if k in ref}
        if tags:
            c['items_per_tag'] = {k: ev.items_per_tag(v) for k, v in tags.items()}
        results['corpus_' + corpus] = c

    results['list_reference_corpus_names'] = te.list_reference_corpus_names()
    results['list_estimate_corpus_names'] = te.list_estimate_corpus_names()

    with open(join(out_dir, 'api.json'), 'w', encoding='utf-8') as f:
        json.dump(_enc(results), f, indent=0, sort_keys=True, allow_nan=False)


# ---------------------------------------------------------------- driver


def _run(cmd_args, src, env_extra=None):
    env = dict(os.environ)
    env['PYTHONPATH'] = src + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('MPLBACKEND', 'Agg')
    # avoid BLAS oversubscription when running scenarios in parallel
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env.setdefault(v, '1')
    env['PYTHONHASHSEED'] = '0'
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    p = subprocess.run(
        [sys.executable, abspath(__file__), '--worker'] + cmd_args,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return cmd_args, p.returncode, time.time() - t0, p.stdout[-3000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=False)
    ap.add_argument('--src', default=None, help='directory containing the tempo_eval package to characterize')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--set', choices=['ci', 'full'], default='ci')
    ap.add_argument('--only', nargs='*', choices=['report', 'custom', 'api', 'index'])
    ap.add_argument('--corpus', nargs='*')
    ap.add_argument('--worker', nargs='*')
    args = ap.parse_args()

    if args.worker is not None:
        kind, *rest = args.worker
        {'report': worker_report, 'index': worker_index, 'custom': worker_custom, 'api': worker_api}[kind](*rest)
        return

    src = abspath(args.src) if args.src else dirname(dirname(HERE))
    out = abspath(args.out)
    only = set(args.only or ['report', 'custom', 'api', 'index'])

    if args.corpus:
        corpora = args.corpus
    elif args.set == 'ci':
        corpora = CI_CORPORA
    else:
        sys.path.insert(0, src)
        from tempo_eval import list_reference_corpus_names, list_estimate_corpus_names

        corpora = sorted(set(list_reference_corpus_names()) | set(list_estimate_corpus_names()))

    jobs = []
    if 'report' in only:
        scenarios = [(c, 'XL', 'kramdown') for c in corpora]
        scenarios += [s for s in EXTRA_SCENARIOS if s[0] in corpora or args.set == 'full']
        # biggest first for better load balancing
        big = ['fma_medium', 'fma_small', 'lmd_tempo', 'acm_mirum', 'gtzan', 'ballroom', 'giantsteps_mtg_key']
        scenarios.sort(key=lambda s: big.index(s[0]) if s[0] in big else len(big))
        for corpus, size, fmt in scenarios:
            d = join(out, 'reports', '{}__{}__{}'.format(corpus, size, fmt))
            jobs.append(['report', corpus, size, fmt, d])
    if 'index' in only:
        jobs.append(['index', 'XL', join(out, 'reports', '_index__XL__kramdown')])
    if 'custom' in only:
        for name in CUSTOM_SCENARIOS:
            jobs.append(['custom', name, join(out, 'reports', name)])
    if 'api' in only:
        jobs.append(['api', join(out, 'api')])

    failures = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for cmd_args, rc, secs, tail in pool.map(lambda j: _run(j, src), jobs):
            status = 'OK ' if rc == 0 else 'ERR'
            print('{} {:8.1f}s {}'.format(status, secs, ' '.join(cmd_args[:-1])), flush=True)
            if rc != 0:
                failures += 1
                print(tail, flush=True)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
