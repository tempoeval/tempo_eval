import logging
import os
from os import listdir
from os.path import basename, dirname, exists, join

import jams
import pytest

from tempo_eval.report import Size, print_corpus_report, print_report


def test_print_report_basic(tmpdir):

    dir = str(tmpdir)

    ref_dir = join(dir, 'ref')
    est_dir = join(dir, 'est')

    os.makedirs(ref_dir)
    os.makedirs(est_dir)

    # create two jam files
    version = '1.0'
    item_id = 'jam0.jams'

    corpus = 'corpus spaces and slash /'
    _create_jam_file(ref_dir, version, item_id, 100, corpus=corpus)
    _create_jam_file(est_dir, version, item_id, 100.1, corpus=corpus)

    # expected artifacts
    expected_data_files = {
        Size.L.name: [
            'all_variation',
            '{corpus}_estimates_{corpus}_1.0_accuracy1',
            '{corpus}_estimates_{corpus}_1.0_accuracy2',
            '{corpus}_estimates_{corpus}_1.0_accuracy_tol04',
            '{corpus}_estimates_{corpus}_1.0_p-score',
            '{corpus}_estimates_{corpus}_1.0_one_correct',
            '{corpus}_estimates_{corpus}_1.0_both_correct',
            '{corpus}_estimates_{corpus}_1.0_maoe1',
            '{corpus}_estimates_{corpus}_1.0_moe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe2',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe2',
            '{corpus}_estimates_{corpus}_1.0_inter_accuracy1',
            '{corpus}_estimates_{corpus}_1.0_inter_accuracy2',
            '{corpus}_estimates_{corpus}_1.0_inter_aoe1',
            '{corpus}_estimates_{corpus}_1.0_inter_aoe2',
            '{corpus}_estimates_{corpus}_1.0_inter_oe1',
            '{corpus}_estimates_{corpus}_1.0_inter_oe2',
            '{corpus}_estimates_{corpus}_1.0_inter_p-score',
            '{corpus}_estimates_{corpus}_1.0_inter_one_correct',
            '{corpus}_estimates_{corpus}_1.0_inter_both_correct',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_accuracy1',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_accuracy2',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_aoe1',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_aoe2',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_oe1',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_oe2',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_p-score',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_one_correct',
            '{corpus}_estimates_{corpus}_1.0_tempo_gam_both_correct',
            '{corpus}_estimates_{corpus}_1.0_{corpus}_1.0_diff_items_tol04_accuracy1',
            '{corpus}_estimates_{corpus}_1.0_{corpus}_1.0_diff_items_tol04_accuracy2',
            '{corpus}_estimates_{corpus}_1.0_tolerance',
            '{corpus}_estimates_basic_stats',
            '{corpus}_estimates_dist',
            '{corpus}_reference_basic_stats',
            '{corpus}_reference_dist',
        ],
        Size.M.name: [
            '{corpus}_estimates_{corpus}_1.0_accuracy1',
            '{corpus}_estimates_{corpus}_1.0_accuracy2',
            '{corpus}_estimates_{corpus}_1.0_accuracy_tol04',
            '{corpus}_estimates_{corpus}_1.0_p-score',
            '{corpus}_estimates_{corpus}_1.0_one_correct',
            '{corpus}_estimates_{corpus}_1.0_both_correct',
            '{corpus}_estimates_{corpus}_1.0_maoe1',
            '{corpus}_estimates_{corpus}_1.0_moe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe2',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe2',
            '{corpus}_estimates_{corpus}_1.0_tolerance',
            '{corpus}_estimates_basic_stats',
            '{corpus}_estimates_dist',
            '{corpus}_reference_basic_stats',
            '{corpus}_reference_dist',
        ],
        Size.S.name: [
            '{corpus}_estimates_{corpus}_1.0_accuracy_tol04',
            '{corpus}_estimates_{corpus}_1.0_maoe1',
            '{corpus}_estimates_{corpus}_1.0_moe1',
            '{corpus}_estimates_{corpus}_1.0_tolerance',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_aoe2',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe1',
            '{corpus}_estimates_{corpus}_1.0_distribution_oe2',
            '{corpus}_estimates_basic_stats',
            '{corpus}_reference_basic_stats',
        ],
    }
    for size in Size:
        if size == Size.XL:
            logging.warning('XL output is not tested')
            continue

        out_dir = join(dir, f'out_{size.name}')

        report = print_report(
            output_dir=out_dir, estimates_dir=est_dir, references_dir=ref_dir, validate=False, size=size
        )
        assert exists(report)
        escaped_corpus = corpus.replace(' ', '_').replace('/', '_')
        corpus_report_file = join(dirname(report), escaped_corpus + '.md')
        assert exists(corpus_report_file)
        with open(report, encoding='utf-8') as r:
            content = r.read()
            assert basename(corpus_report_file) in content

        for f in expected_data_files[size.name]:
            file = join(dirname(report), 'data', f.format(corpus=escaped_corpus) + '.csv')
            assert exists(file)
        # TODO: other formats? figures?


def test_print_html_report_basic(tmpdir):
    dir = str(tmpdir)

    ref_dir = join(dir, 'ref')
    est_dir = join(dir, 'est')
    out_dir = join(dir, 'out')

    os.makedirs(ref_dir)
    os.makedirs(est_dir)

    # create two jam files
    version = '1.0'
    item_id = 'jam0.jams'

    corpus = 'corpus spaces and slash /'
    _create_jam_file(ref_dir, version, item_id, 100, corpus=corpus)
    _create_jam_file(est_dir, version, item_id, 100.1, corpus=corpus)

    expected_data_files = [
        '{corpus}_estimates_{corpus}_1.0_accuracy_tol04',
        '{corpus}_estimates_{corpus}_1.0_maoe1',
        '{corpus}_estimates_{corpus}_1.0_moe1',
        '{corpus}_estimates_{corpus}_1.0_tolerance',
        '{corpus}_estimates_{corpus}_1.0_distribution_aoe1',
        '{corpus}_estimates_{corpus}_1.0_distribution_aoe2',
        '{corpus}_estimates_{corpus}_1.0_distribution_oe1',
        '{corpus}_estimates_{corpus}_1.0_distribution_oe2',
        '{corpus}_estimates_basic_stats',
        '{corpus}_reference_basic_stats',
    ]
    report = print_report(
        output_dir=out_dir, estimates_dir=est_dir, references_dir=ref_dir, validate=False, format='html', size=Size.S
    )

    assert exists(report)
    assert report.endswith('.html')
    escaped_corpus = corpus.replace(' ', '_').replace('/', '_')
    corpus_report_file = join(dirname(report), escaped_corpus + '.html')
    assert exists(corpus_report_file)
    with open(report, encoding='utf-8') as r:
        content = r.read()
        assert basename(corpus_report_file) in content

    for f in expected_data_files:
        file = join(dirname(report), 'data', f.format(corpus=escaped_corpus) + '.csv')
        assert exists(file)


def _create_jam_file(dir, version, item_id, bpm, corpus='corpus a'):
    jam = jams.JAMS()
    jam.file_metadata.duration = 100
    tempo = jams.Annotation(namespace='tempo')
    tempo.append(time=0.0, duration='nan', value=bpm, confidence=0.9)
    tempo.append(time=0.0, duration='nan', value=bpm * 2, confidence=0.1)
    tempo.annotation_metadata = jams.AnnotationMetadata(
        corpus=corpus,
        annotation_rules='rules',
        annotation_tools='tools',
        data_source='data source',
        validation='validation method',
        annotator={
            'name': 'annotator name',
            'email': 'email@somewhere.com',
            'bibtex': '@inproceedings{}',
            'ref_url': 'http://www.someurl.com/',
        },
        curator={
            'name': 'curator name',
            'email': 'curator@mir.com',
        },
        version=version,
    )
    jam.annotations.append(tempo)
    # add beats and tags
    jam.save(join(dir, item_id))


def test_print_report(tmpdir):

    output_dir = str(tmpdir)

    print_report(output_dir=output_dir, validate=False, corpus_names=['gtzan'])


def test_print_report_format(tmpdir):

    output_dir = str(tmpdir)

    with pytest.raises(ValueError):
        print_report(output_dir=output_dir, validate=False, corpus_names=['gtzan'], format='nonsense')

    with pytest.raises(ValueError):
        print_report(output_dir=output_dir, validate=False, corpus_names=['gtzan'], format=None)


def test_print_corpus_report(tmpdir):

    output_dir = str(tmpdir)

    print_corpus_report('ballroom', output_dir=output_dir, validate=False, size=Size.S)

    # print_corpus_report('gtzan',
    #                     output_dir=output_dir,
    #                     validate=False)

    # print_corpus_report('giantsteps_tempo',
    #                     output_dir=output_dir,
    #                     validate=False)

    # print_corpus_report('beatles', output_dir=output_dir, validate=False)
    # print_corpus_report('fma_small', output_dir=output_dir, validate=False)
    # print_corpus_report('giantsteps_tempo', output_dir=output_dir, validate=False)
    # print_corpus_report('hainsworth', output_dir=output_dir, validate=False)
    # print_corpus_report('ismir2004songs', output_dir=output_dir, validate=False)
    # print_corpus_report('lmd_tempo', output_dir=output_dir, validate=False)
    # print_corpus_report('smc_mirex', output_dir=output_dir, validate=False)
    # print_corpus_report('wjd', output_dir=output_dir, validate=False)


FIXTURES = join(dirname(dirname(__file__)), 'tools', 'golden', 'fixtures')


@pytest.mark.parametrize(
    ('fixture', 'expected'),
    [
        # used to fail with IndexError (fixed in 0.2.0)
        ('two_estimators', 'Because reference annotations are not available, we treat the *estimate*'),
        # used to fail with ZeroDivisionError (fixed in 0.2.0)
        ('three_estimators', 'It has the highest Mean Mutual Agreement (MMA)'),
    ],
)
def test_print_report_estimates_only(tmpdir, fixture, expected):
    output_dir = str(tmpdir)
    report = print_report(
        output_dir=output_dir, validate=False, estimates_dir=join(FIXTURES, fixture), size=Size.S, format='markdown'
    )
    assert exists(report)
    corpus_reports = [f for f in listdir(output_dir) if f.endswith('.md') and f != 'index.md']
    assert len(corpus_reports) == 1
    with open(join(output_dir, corpus_reports[0]), encoding='utf-8') as r:
        assert expected in r.read().replace('\n', ' ')


def test_highest_mma_split_similar_names():
    from tempo_eval.report import _highest_mma_split

    def annotations(*tempi):
        result = {}
        for i, tempo in enumerate(tempi):
            jam = jams.JAMS()
            jam.file_metadata.duration = 10.0
            annotation = jams.Annotation(namespace='tempo')
            annotation.append(time=0.0, duration=10.0, value=tempo, confidence=1.0)
            result[f'item{i}'] = annotation
        return result

    # all versions share the same prefix, so all are "similar" -> compare with all others
    estimates = {
        'corpus/a': annotations(100.0, 120.0, 90.0),
        'corpus/b': annotations(100.0, 120.0, 91.0),
        'corpus/c': annotations(100.0, 60.0, 200.0),
    }
    references, rest = _highest_mma_split(estimates)
    assert list(references) == ['corpus/a']
    assert sorted(rest) == ['corpus/b', 'corpus/c']


def test_print_report_output_formats(tmpdir):
    output_dir = str(tmpdir)
    print_corpus_report(
        'hjdb', output_dir=output_dir, validate=False, size=Size.M, figure_formats=['png'], data_formats=['json']
    )
    figures = os.listdir(join(output_dir, 'figures'))
    assert figures and all(f.endswith('.png') for f in figures)
    data = [f for f in os.listdir(join(output_dir, 'data')) if not f.endswith('.csv')]  # csv: lists of items
    assert data and all(f.endswith('.json') for f in data)
    with open(join(output_dir, 'hjdb.md'), encoding='utf-8') as f:
        content = f.read()
    assert '<img src="figures/' in content
    assert 'image/svg+xml' not in content
    assert '[JSON](data/' in content and '[CSV](data/hjdb_reference_basic_stats' not in content


@pytest.mark.parametrize(
    ('figure_formats', 'data_formats'),
    [([], ['csv']), (['gif'], ['csv']), (['svg'], ['xlsx'])],
)
def test_print_report_unsupported_output_formats(tmpdir, figure_formats, data_formats):
    with pytest.raises(ValueError):
        print_corpus_report(
            'hjdb', output_dir=str(tmpdir), validate=False, figure_formats=figure_formats, data_formats=data_formats
        )


def test_default_jobs(monkeypatch):
    from tempo_eval.report import _output, default_jobs

    monkeypatch.setattr(_output.os, 'process_cpu_count', lambda: 64)
    assert default_jobs() == _output.MAX_DEFAULT_JOBS == 8
    monkeypatch.setattr(_output.os, 'process_cpu_count', lambda: 4)
    assert default_jobs() == 4
    monkeypatch.setattr(_output.os, 'process_cpu_count', lambda: None)
    assert default_jobs() == 1


def test_figure_renderer_snapshots_arguments(tmpdir):
    # jobs must see the data as it was when submitted, even if the caller changes it afterwards
    import pandas as pd

    from tempo_eval.report._output import FigureRenderer, export_data

    output_dir = str(tmpdir)
    with FigureRenderer(jobs=2) as renderer:
        for i in range(20):
            df = pd.DataFrame({'a': range(100), 'b': range(100)})
            renderer.submit(export_data, f'job{i}', df, output_dir, ('csv',))
            df.columns = [0, 1]  # mutate right after submission
            df.iloc[:, :] = -1
    for i in range(20):
        written = pd.read_csv(join(output_dir, 'data', f'job{i}.csv'), index_col=0)
        assert list(written.columns) == ['a', 'b']
        assert written['a'].tolist() == list(range(100))
