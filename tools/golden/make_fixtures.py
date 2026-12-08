"""
Create deterministic JAMS fixtures for the "user-provided annotations" golden scenarios
(see generate.py: CUSTOM_SCENARIOS). The generated files are committed; this script
only documents how they were made.

Usage: python tools/golden/make_fixtures.py [OUT_DIR]
"""

import os
import shutil
import sys
from os.path import join, dirname, abspath

import jams
import numpy as np

HERE = dirname(abspath(__file__))


def _tempo_annotation(values, corpus, version, confidences=None, bibtex=None, ref_url=None):
    a = jams.Annotation(namespace='tempo')
    if confidences is None:
        confidences = [1.0] * len(values)
    for v, c in zip(values, confidences):
        a.append(time=0.0, duration=0.0, value=float(v), confidence=float(c))
    annotator = {'name': 'annotator ' + version}
    if bibtex:
        annotator['bibtex'] = bibtex
    if ref_url:
        annotator['ref_url'] = ref_url
    a.annotation_metadata = jams.AnnotationMetadata(
        corpus=corpus,
        version=version,
        annotator=annotator,
        curator={'name': 'curator', 'email': 'curator@example.com'},
        data_source='synthetic',
        annotation_tools='make_fixtures.py',
    )
    return a


def _beat_annotation(bpm, corpus, version, n=48, meter=4, jitter=0.0, rng=None):
    a = jams.Annotation(namespace='beat')
    period = 60.0 / bpm
    t = 0.5
    for i in range(n):
        a.append(time=float(t), duration=0.0, value=float(i % meter + 1), confidence=1.0)
        t += period * (1.0 + (jitter * rng.randn() if rng is not None else 0.0))
    a.annotation_metadata = jams.AnnotationMetadata(corpus=corpus, version=version)
    return a


def _tag_annotation(tags, corpus, version, namespace='tag_open'):
    a = jams.Annotation(namespace=namespace)
    for tag in tags:
        a.append(time=0.0, duration=0.0, value=tag, confidence=1.0)
    a.annotation_metadata = jams.AnnotationMetadata(corpus=corpus, version=version)
    return a


def _save(annotations, path, duration=30.0, identifiers=None):
    jam = jams.JAMS()
    jam.file_metadata.duration = duration
    if identifiers:
        jam.file_metadata.identifiers = identifiers
    for a in annotations:
        jam.annotations.append(a)
    os.makedirs(dirname(path), exist_ok=True)
    jam.save(path, strict=False)


def new_corpus(out):
    """A new corpus with awkward name; 2 reference versions (one MIREX-style), beats, tags;
    3 estimators stored in one file per item, plus one estimator in a sub directory."""
    rng = np.random.RandomState(42)
    corpus = 'corpus spaces and slash /'
    tags = ['rock', 'jazz', 'no_swing', 'swing']
    n = 40
    ref_tempi = np.round(rng.uniform(55, 210, n), 2)
    for i in range(n):
        item = 'track_{:03d}.jams'.format(i)
        t = ref_tempi[i]
        refs = [
            _tempo_annotation([t], corpus, '1.0', bibtex='@article{ref1, title={Ref One}, year={2001}}'),
            _tempo_annotation(
                [t / 2.0, t],
                corpus,
                '2.0',
                confidences=[0.3 + 0.01 * i, 0.7 - 0.01 * i],
                ref_url='http://example.com/ref2',
            ),
            _beat_annotation(t, corpus, '1.0', jitter=0.002 * (i % 7), rng=rng),
            _tag_annotation([tags[i % 2], tags[2 + (i % 3 == 0)]], corpus, '1.0'),
        ]
        _save(refs, join(out, 'new_corpus', 'ref', item))

        factors = [1.0, 2.0, 0.5, 1.03, 3.0, 1.0 / 3.0, 1.1, 0.97]
        est = [
            _tempo_annotation([t * factors[i % len(factors)]], corpus, 'algo_a'),
            _tempo_annotation([t * factors[(i + 3) % len(factors)] + rng.randn()], corpus, 'algo_b'),
            _tempo_annotation([t * 0.5, t], corpus, 'algo_mirex', confidences=[0.4, 0.6]),
        ]
        _save(est, join(out, 'new_corpus', 'est', item))
        if i % 4 != 0:  # sparse estimator in a sub directory -> missing items
            _save(
                [_tempo_annotation([t * (1.0 + 0.01 * (i % 9))], corpus, 'algo_sparse')],
                join(out, 'new_corpus', 'est', 'sub', item),
                identifiers={'tempo_eval_id': item},
            )


def estimators_only(out, name, versions):
    rng = np.random.RandomState(len(versions))
    corpus = name
    for i in range(25):
        item = 'song{:02d}.jams'.format(i)
        base = rng.uniform(70, 180)
        anns = []
        for j, v in enumerate(versions):
            f = [1.0, 2.0, 0.5, 1.02][(i + j) % 4] if j else 1.0
            anns.append(_tempo_annotation([base * f], corpus, v))
        _save(anns, join(out, name, item))


def merge_builtin(out):
    """Additional estimates for the built-in hjdb corpus (non-clashing version name)."""
    ref_dir = join(dirname(dirname(HERE)), 'annotations', 'references', 'hjdb', 'jams')
    items = sorted(f for f in os.listdir(ref_dir) if f.endswith('.jams'))
    for k, item in enumerate(items):
        jam = jams.load(join(ref_dir, item), validate=False)
        t = [a for a in jam.annotations['tempo'] if a.annotation_metadata.version == '1.0'][0].data[0].value
        f = [1.0, 2.0, 1.05, 0.5][k % 4]
        _save([_tempo_annotation([t * f], 'hjdb', 'my_new_algorithm')], join(out, 'merge_builtin', 'est', item))


def edge_cases(out):
    corpus = 'edge'
    refs = {
        'a.jams': [120.0],
        'b.jams': [60.0],
        'c.jams': [90.0],
        'd.jams': [100.0],
        'e.jams': [140.0],
        'only_in_ref.jams': [80.0],
        'pair.jams': [70.0, 140.0],
    }
    for item, vals in refs.items():
        anns = [
            _tempo_annotation(vals, corpus, 'ref', confidences=[0.25, 0.75][: len(vals)] if len(vals) == 2 else None)
        ]
        _save(anns, join(out, 'edge_cases', 'ref', item))
    ests = {
        'a.jams': [0.0],  # zero estimate -> ignored with warning
        'b.jams': [-5.0],  # negative
        'c.jams': [180.0],  # octave-ish
        'd.jams': [100.0],
        'e.jams': [139.0],
        'only_in_est.jams': [99.0],  # item missing from references
        'pair.jams': [72.0, 140.0],  # MIREX-style estimate
    }
    for item, vals in ests.items():
        anns = [
            _tempo_annotation(vals, corpus, 'est1', confidences=[0.5, 0.5][: len(vals)] if len(vals) == 2 else None),
            _tempo_annotation([v * 2 for v in vals[:1]], corpus, 'est2'),
        ]
        _save(anns, join(out, 'edge_cases', 'est', item))
    # estimate file stored elsewhere but mapped via tempo_eval_id
    _save(
        [_tempo_annotation([121.0], corpus, 'est3')],
        join(out, 'edge_cases', 'est', 'deep', 'x', 'renamed.jams'),
        identifiers={'tempo_eval_id': 'a.jams'},
    )


def main():
    out = abspath(sys.argv[1]) if len(sys.argv) > 1 else join(HERE, 'fixtures')
    if os.path.exists(out):
        shutil.rmtree(out)
    new_corpus(out)
    estimators_only(out, 'two_estimators', ['est_b', 'est_a'])
    estimators_only(out, 'three_estimators', ['x', 'y', 'z'])
    merge_builtin(out)
    edge_cases(out)
    print('fixtures written to', out)


if __name__ == '__main__':
    main()
