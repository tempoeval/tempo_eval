"""
Report generator.

This package primarily deals with formatting and printing/writing:

- :py:mod:`._context` holds the per-corpus data caches and output helpers,
- :py:mod:`._sections` writes the reference and estimate sections,
- :py:mod:`._tables` writes tables, :py:mod:`._subsets` subset evaluations,
- :py:mod:`._output` writes files and renders figures (optionally in parallel).
"""

from __future__ import annotations

import getpass
import logging
import os
import random
import time
from collections.abc import Callable, Sequence
from os.path import basename, join, relpath

import jams
import markdown as mdown

from tempo_eval.annotations import (
    Annotations,
    list_estimate_corpus_names,
    list_reference_corpus_names,
    read_annotations,
    read_estimate_annotations,
    read_reference_annotations,
)
from tempo_eval.evaluation import ACC1
from tempo_eval.markdown_writer import MarkdownWriter
from tempo_eval.report._context import CorpusData, ReportContext, Size
from tempo_eval.report._output import (
    DATA_FORMATS,
    IMAGE_FORMATS,
    FigureRenderer,
    create_file,
    default_jobs,
    dir_filename,
    export_data,
)
from tempo_eval.report._sections import print_all_corpora_tempo_variation, print_estimates_eval, print_reference_eval
from tempo_eval.version import version

__all__ = [
    'DATA_FORMATS',
    'IMAGE_FORMATS',
    'HTML_TEMPLATE',
    'Size',
    'convert_md_to_html',
    'create_file',
    'default_jobs',
    'dir_filename',
    'export_data',
    'print_corpus_report',
    'print_report',
]

logger = logging.getLogger('tempo_eval')

FORMATS = ('kramdown', 'markdown', 'html')
TAG_NAMESPACES = ('tag_open', 'tag_gtzan', 'tag_fma_genre')

HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="description" content="Tempo estimation evaluation report by tempo_eval.">
    <meta name="keywords" content="MIR music information retrieval tempo estimation evaluation">
    <meta name="generator" content="tempo_eval $VERSION">
    <link rel="stylesheet" href="https://stackpath.bootstrapcdn.com/bootstrap/4.3.1/css/bootstrap.min.css"
        integrity="sha384-ggOyR0iXCbMQv3Xipma34MD+dH/1fQ784/j6cY/iJTQUOhcWr7x9JvoRxT2MZw1T"
        crossorigin="anonymous">
    <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
    <style>
        body {
            font-family: sans-serif;
        }
        code, pre {
            font-family: monospace;
        }
        h1, h2, h3 {
            margin-top: 1.5em;
        }
        h4, h5, h6 {
            margin-top: 1em;
        }
        h1 code,
        h2 code,
        h3 code,
        h4 code,
        h5 code,
        h6 code {
            font-size: inherit;
        }
        div.container {
            width: 75%;
            margin: 0 auto;
        }
        figure {
            text-align: center;
        }
        embed {
            max-width: 800px;
        }
        tr:nth-child(even) {
            background: #FFF;
        }
        thead {
            border-top: 2px solid #BBB;
            border-bottom: 1px solid #BBB;
        }
        tbody {
            border-bottom: 2px solid #BBB;
        }
        td, th {
            padding:0 15px 0 15px;
        }
        </style>
</head>
<body>
<div class="container">
$CONTENT
</div>
</body>
</html>
"""


def _check_format(format: str) -> None:
    if format not in FORMATS:
        raise ValueError(f'Unsupported output format: {format}')


def _check_output_formats(
    figure_formats: Sequence[str], data_formats: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Validate and normalize figure/data formats (keeping the canonical order)."""
    figure_formats = {f.lower() for f in figure_formats}
    data_formats = {f.lower() for f in data_formats}
    if unknown := figure_formats - set(IMAGE_FORMATS):
        raise ValueError(f'Unsupported figure format(s): {", ".join(sorted(unknown))}')
    if not figure_formats:
        raise ValueError('At least one figure format is required.')
    if unknown := data_formats - set(DATA_FORMATS):
        raise ValueError(f'Unsupported data format(s): {", ".join(sorted(unknown))}')
    return (
        tuple(f for f in IMAGE_FORMATS if f in figure_formats),
        tuple(f for f in DATA_FORMATS if f in data_formats),
    )


def _markdown_writer(f, format: str) -> MarkdownWriter:
    kramdown = format == 'kramdown'
    return MarkdownWriter(f, jekyll=kramdown, kramdown=kramdown)


def print_report(
    output_dir: str = './',
    validate: bool = True,
    corpus_names: list[str] | None = None,
    estimates_dir: str | None = None,
    references_dir: str | None = None,
    include_relative_dir_in_item_id: bool = True,
    format: str = 'kramdown',
    size: Size = Size.L,
    jobs: int = 1,
    figure_formats: Sequence[str] = IMAGE_FORMATS,
    data_formats: Sequence[str] = DATA_FORMATS,
) -> str | None:
    """
    Print reports for references and estimates and make
    them accessible via an index page.

    By default the report covers all built-in references and estimates.
    When providing an estimates or reference directory, which must
    contain jams, the report covers only corpora that occur in the
    provided annotations or are specified in the ``corpus_names`` argument.
    By convention, tempo_eval uses the file's :py:func:`os.path.relpath`
    as item id (relative to the estimates or references directory).
    You can change this behavior to use :py:func:`os.path.basename`
    by setting ``include_relative_dir_in_item_id`` to ``False``.
    You can override either of these two mechanisms by adding a
    ``jam.file_metadata.identifiers['tempo_eval_id']``-value to your jams.

    :param size: size of evaluation report---choose "L" for a
        comprehensive version, choose "S" for a shorter version
        with just the essentials
    :param format: ``kramdown``, ``markdown`` or ``html``
    :param corpus_names: list of corpora to generate reports for.
        See :py:func:`~tempo_eval.list_reference_corpus_names` to get a list of valid names.
    :param output_dir: output directory
    :param validate: validate jam while reading (has major performance impact)
    :param references_dir: directory to search for reference jams
    :param estimates_dir: directory to search for estimate jams
    :param include_relative_dir_in_item_id: when using an extra reference or
        estimate directory, use the relative directory name as part of the
        item id or not.
    :param jobs: number of worker processes used to render figures and fit models
    :param figure_formats: figure formats to create (subset of ``svg``, ``pdf``, ``png``; at least one)
    :param data_formats: formats to export the data underlying tables and figures in
        (subset of ``csv``, ``json``, ``latex``, ``pickle``; may be empty)
    :return: output file name for the index page
    :raises ValueError: if the given format, figure format or data format is not supported

    .. note:: By default, `validate` is `True` in order to stay safe.
        But since it affects performance quite a bit, you might want to turn
        validation off when using this function to keep your sanity.
    """
    _check_format(format)
    figure_formats, data_formats = _check_output_formats(figure_formats, data_formats)

    corpora = []
    if corpus_names:
        corpora.extend(corpus_names)
        logger.debug(f'Explicitly specified corpora: {corpus_names}')

    additional_estimates = {}
    if estimates_dir is not None:
        additional_estimates = read_annotations(
            estimates_dir,
            namespace='tempo',
            validate=validate,
            derive_item_id=_derive_item_id_fn(estimates_dir, include_relative_dir_in_item_id),
            split_by_corpus=True,
        )
        corpora.extend(additional_estimates)
        logger.debug(f'Found corpora in specified estimates: {list(additional_estimates)}')

    additional_references = {}
    if references_dir is not None:
        additional_references = read_annotations(
            references_dir,
            namespace='tempo',
            validate=validate,
            derive_item_id=_derive_item_id_fn(references_dir, include_relative_dir_in_item_id),
            split_by_corpus=True,
        )
        corpora.extend(additional_references)
        logger.debug(f'Found corpora in specified references: {list(additional_references)}')

    # fall back to built-in corpus references
    if not corpora:
        corpora = list_reference_corpus_names() + list_estimate_corpus_names()
        logger.debug(f'Found corpora in built-in annotations: {corpora}')

    corpora = sorted(set(corpora))
    if not corpora:
        logger.error('No corpora found.')
        return None
    logger.debug(f'Effective corpora: {corpora}')

    with FigureRenderer(jobs) as renderer:
        corpus_files = [
            _print_corpus_report(
                corpus_name,
                output_dir=output_dir,
                validate=validate,
                additional_references=additional_references.get(corpus_name),
                additional_estimates=additional_estimates.get(corpus_name),
                format=format,
                size=size,
                renderer=renderer,
                figure_formats=figure_formats,
                data_formats=data_formats,
            )
            for corpus_name in corpora
        ]

        os.makedirs(output_dir, exist_ok=True)
        file_name = join(output_dir, 'index.md')
        with open(file_name, 'w', encoding='UTF-8') as f:
            md = _markdown_writer(f, format)
            md.h1('tempo_eval_report')
            md.paragraph(
                'Detailed global tempo estimation evaluations created with '
                '[tempo_eval](https://tempoeval.github.io/tempo_eval/).'
            )
            md.paragraph('Evaluated corpora:')
            for corpus_name, corpus_file in zip(corpora, corpus_files, strict=True):
                md.write('- ')
                md.link(corpus_name, basename(corpus_file))
                md.writeln()
            md.writeln()

            if size >= Size.L:
                ctx = ReportContext(
                    md, output_dir, size, CorpusData({}, {}, {}, {}), renderer, figure_formats, data_formats
                )
                print_all_corpora_tempo_variation(ctx, corpora, validate)

            _print_generation_date(md, size=size)

    if format == 'html':
        file_name = convert_md_to_html(file_name)

    logger.info(f'Done. The main report page can be found at {file_name}')
    return file_name


def print_corpus_report(
    corpus_name: str,
    output_dir: str = './',
    validate: bool = True,
    additional_estimates: dict[str, Annotations] | None = None,
    additional_references: dict[str, Annotations] | None = None,
    format: str = 'kramdown',
    size: Size = Size.L,
    jobs: int = 1,
    figure_formats: Sequence[str] = IMAGE_FORMATS,
    data_formats: Sequence[str] = DATA_FORMATS,
) -> str:
    """
    Print report for the given named corpus.

    :param size: Size of evaluation report. Choose "L" for the
        most comprehensive version, choose "S" for a shorter version
        with just the essentials.
    :param format: ``kramdown``, ``markdown`` or ``html``
    :param corpus_name: corpus name.
        See :py:func:`~tempo_eval.list_reference_corpus_names` to get a list of valid names.
    :param output_dir: output directory
    :param validate: validate jam while reading (has major performance impact)
    :param additional_references: additional, user-provided reference annotations
    :param additional_estimates: additional, user-provided estimate annotations
    :param jobs: number of worker processes used to render figures and fit models
    :param figure_formats: figure formats to create (subset of ``svg``, ``pdf``, ``png``; at least one)
    :param data_formats: formats to export the data underlying tables and figures in
        (subset of ``csv``, ``json``, ``latex``, ``pickle``; may be empty)
    :return: output file name
    :raises ValueError: if the given format, figure format or data format is not supported

    .. note:: By default, `validate` is `True` in order to stay safe.
        But since it affects performance quite a bit, you might want to turn
        validation off when using this function to keep your sanity.
    """
    _check_format(format)
    figure_formats, data_formats = _check_output_formats(figure_formats, data_formats)
    with FigureRenderer(jobs) as renderer:
        file_name = _print_corpus_report(
            corpus_name,
            output_dir=output_dir,
            validate=validate,
            additional_estimates=additional_estimates,
            additional_references=additional_references,
            format=format,
            size=size,
            renderer=renderer,
            figure_formats=figure_formats,
            data_formats=data_formats,
        )
    return file_name


def _merge_annotations(existing: dict[str, Annotations], additional: dict[str, Annotations]) -> dict[str, Annotations]:
    """Merge additional annotations into existing ones, renaming clashing versions."""
    merged = {}
    for ns in set(existing) | set(additional):
        if not existing.get(ns):
            merged[ns] = additional[ns]
            continue
        if not additional.get(ns):
            merged[ns] = existing[ns]
            continue
        # namespace occurs in both, let's see...
        ex = merged[ns] = existing[ns]
        for annotation_version, items in additional[ns].items():
            if annotation_version in ex:
                user = getpass.getuser()
                new_version = f'{user}_{annotation_version}'.replace(' ', '_')
                if new_version in ex:
                    new_version = f'{user}_{annotation_version}_{random.randint(10000, 99999)}'.replace(' ', '_')
                logger.info(
                    f"Annotations with version '{annotation_version}' already exists and will be replaced with "
                    f"'{new_version}'."
                )
                ex[new_version] = items
            else:
                ex[annotation_version] = items
    return merged


def _load_corpus(
    corpus_name: str,
    validate: bool,
    additional_estimates: dict[str, Annotations] | None,
    additional_references: dict[str, Annotations] | None,
) -> CorpusData:
    estimates = {}
    try:
        estimates = read_estimate_annotations(corpus_name, validate=validate)
        logger.info(f'Found built-in estimates: {list(estimates)}')
    except FileNotFoundError as fnfe:
        logger.warning(f"Failed to read built-in estimates for corpus '{corpus_name}' ({fnfe})")
    if additional_estimates:
        estimates = _merge_annotations(estimates, additional_estimates)

    # read multiple kinds of annotations ("namespaces") in one go
    # in order to avoid reading and parsing jams multiple times.
    references = {}
    try:
        references = read_reference_annotations(
            corpus_name, namespace=[*TAG_NAMESPACES, 'tempo', 'beat'], validate=validate
        )
        logger.info(f'Found built-in references: {list(references)}')
    except FileNotFoundError as fnfe:
        logger.warning(f"Failed to read built-in references for corpus '{corpus_name}' ({fnfe})")
    if additional_references:
        references = _merge_annotations(references, additional_references)

    return CorpusData(
        tempo_references=references.get('tempo', {}),
        tempo_estimates=estimates.get('tempo', {}),
        beat_references=references.get('beat', {}),
        tag_references={ns: references[ns] for ns in TAG_NAMESPACES if ns in references},
    )


def _report_file_name(output_dir: str, corpus_name: str) -> str:
    escaped = corpus_name.replace(' ', '_').replace('/', '_').replace('\\', '_').replace(':', '').replace(';', '')
    return join(output_dir, f'{escaped}.md')


def _print_corpus_report(
    corpus_name: str,
    output_dir: str,
    validate: bool,
    additional_estimates: dict[str, Annotations] | None,
    additional_references: dict[str, Annotations] | None,
    format: str,
    size: Size,
    renderer: FigureRenderer,
    figure_formats: tuple[str, ...] = IMAGE_FORMATS,
    data_formats: tuple[str, ...] = DATA_FORMATS,
) -> str:
    logger.info(f"Creating report for corpus '{corpus_name}' ...")
    logger.debug('Loading annotations...')
    corpus = _load_corpus(corpus_name, validate, additional_estimates, additional_references)
    logger.debug('Annotations loaded.')

    os.makedirs(output_dir, exist_ok=True)
    file_name = _report_file_name(output_dir, corpus_name)
    html = format == 'html'
    with open(file_name, 'w', encoding='utf-8') as f:
        md = _markdown_writer(f, format)
        md.h1(corpus_name if html else corpus_name + '\n{:.no_toc}')
        md.paragraph(
            f"This is the [tempo_eval](https://tempoeval.github.io/tempo_eval/) report for the '{corpus_name}' corpus."
        )
        if html:
            md.paragraph('Reports for other corpora may be found [here](index.html).')
            md.h2('Table of Contents')
            md.paragraph('[TOC]')  # will be replaced by the toc markdown extension
        else:
            md.paragraph('Reports for other corpora may be found [here](index.md).')
            # see https://kramdown.gettalong.org/converter/html.html#toc
            md.h2('Table of Contents' + '\n{:.no_toc}')
            md.paragraph('- TOC\n{:toc}')

        if not corpus.tempo_references and len(corpus.tempo_estimates) > 1:
            _estimates_as_references(md, corpus)

        ctx = ReportContext(md, output_dir, size, corpus, renderer, figure_formats, data_formats)
        if corpus.tempo_references:
            print_reference_eval(ctx, corpus_name)
        else:
            md.blockquote('No reference JAMS found.')
            logger.warning(f'No reference JAMS found for corpus {corpus_name}')
        if corpus.tempo_estimates:
            print_estimates_eval(ctx, corpus_name)
        else:
            md.blockquote('No estimate JAMS found.')
            logger.warning(f"No estimate JAMS found for corpus '{corpus_name}'.")
        _print_generation_date(md, size=size)

    if html:
        # figures must exist before the html page is finished
        renderer.wait()
        file_name = convert_md_to_html(file_name)
    return file_name


def _estimates_as_references(md: MarkdownWriter, corpus: CorpusData) -> None:
    """Without references, treat one of the estimates as reference."""
    if len(corpus.tempo_estimates) == 2:
        # two estimates, but no reference: pick the alphanumerically first one
        corpus.tempo_references, corpus.tempo_estimates = _alphanumeric_split(corpus.tempo_estimates)
        md.paragraph(
            'Because reference annotations are not available, we treat the *estimate* '
            f'{md.to_headline_link(next(iter(corpus.tempo_references)))} as reference.',
            strong=True,
        )
    else:
        # pick the estimate with the highest mean mutual agreement as reference
        corpus.tempo_references, corpus.tempo_estimates = _highest_mma_split(corpus.tempo_estimates)
        md.blockquote(
            'Because reference annotations are not '
            'available, we treat the *estimate* '
            f'{md.to_headline_link(next(iter(corpus.tempo_references)))} as '
            'reference. It has the highest Mean '
            'Mutual Agreement (MMA), based on Accuracy1 with '
            '4% tolerance.'
        )


def _alphanumeric_split(tempo_annotations: Annotations) -> tuple[Annotations, Annotations]:
    """
    Split annotations into two parts (alphanumerically).

    :param tempo_annotations: annotations
    :return: first annotation, other annotations
    """
    first_version, *later_versions = sorted(tempo_annotations)
    return {first_version: tempo_annotations[first_version]}, {v: tempo_annotations[v] for v in later_versions}


def _similar_names(est0: str, est1: str) -> bool:
    """Same algorithm (same name before the first ``/``), different variant?"""
    slash0 = est0.find('/')
    return slash0 != -1 and est1.find('/') == slash0 and est0[:slash0] == est1[:slash0]


def _highest_mma_split(tempo_estimates: Annotations) -> tuple[Annotations, Annotations]:
    """
    Split annotations into two parts.
    The first part contains the annotations with
    the highest mean mutual agreement (MMA) based
    on accuracy 1.

    Agreement between variants of the same algorithm (recognized by the
    name before the first ``/``) is ignored, unless all estimates are
    variants of the same algorithm.

    :param tempo_estimates: annotations
    :return: annotations with highest MMA, other annotations
    """
    tempi = ACC1.extract_tempi(tempo_estimates)
    acc = ACC1.averages(ACC1.eval_tempi(tempi, tempi))
    names = list(tempo_estimates)
    avg_acc = {}
    for est0 in names:
        others = [est1 for est1 in names if est1 != est0]
        dissimilar = [est1 for est1 in others if not _similar_names(est0, est1)]
        for est1 in others:
            if est1 not in dissimilar and dissimilar:
                logger.debug(
                    'MMA: Detected similar algorithm based on name similarity. '
                    f"Ignoring agreement of '{est0}' with '{est1}'."
                )
        compared = dissimilar or others
        avg_acc[est0] = sum(acc[est0][est1][0][0] for est1 in compared) / len(compared)
    mma_sorted = sorted(avg_acc.items(), key=lambda kv: kv[1], reverse=True)
    logger.debug(f'MMA: {mma_sorted}')
    reference_name, reference_mma = mma_sorted[0]
    logger.info(f'MMA: Highest mean mutual agreement (MMA): {reference_name} ({reference_mma})')
    return (
        {k: v for k, v in tempo_estimates.items() if k == reference_name},
        {k: v for k, v in tempo_estimates.items() if k != reference_name},
    )


def _print_generation_date(md: MarkdownWriter, size: Size = Size.L) -> None:
    md.rule()
    md.writeln(
        f'Generated by [tempo_eval](https://tempoeval.github.io/tempo_eval/) {version} '
        f'on {time.strftime("%Y-%m-%d %H:%M")}. Size {size.name}.'
    )


def convert_md_to_html(md_file_name: str, template: str | None = None, delete: bool = True) -> str:
    """
    Converts a markdown file to html.

    :param delete: delete source markdown file after conversion
    :param template: HTML skeleton containing the string ``$CONTENT``,
        which is replaced with the rendered HTML,  ``$VERSION``
        is replaced with the tempo_eval version
    :param md_file_name: markdown file name
    :return: html file name
    """
    logger.debug(f'Converting file {md_file_name} from markdown to HTML.')
    if template is None:
        template = HTML_TEMPLATE
    with open(md_file_name, encoding='utf-8') as r:
        content = r.read()
    html = mdown.markdown(content, extensions=['toc', 'tables', 'smarty'], output_format='html')
    html_file_name = md_file_name[:-2] + 'html'
    with open(html_file_name, mode='w', encoding='utf-8') as w:
        w.write(template.replace('$CONTENT', html).replace('$VERSION', version))
    if delete:
        logger.debug(f'Deleting {md_file_name}.')
        os.remove(md_file_name)
    logger.debug(f'Created HTML file {html_file_name}.')
    return html_file_name


def _derive_item_id_fn(base_dir: str, include_relative_dir_in_item_id: bool) -> Callable[[str, jams.JAMS], str]:
    """
    Create a function that derives an item id given a base directory.
    The returned function will **always** try to return the identifier
    ``jam.file_metadata.identifiers['tempo_eval_id']``, if it is available.

    :param include_relative_dir_in_item_id: use relpath starting with base_dir or just the file name.
    :param base_dir: base dir
    :return: function to compute item id with
    """
    use_relpath = include_relative_dir_in_item_id and base_dir is not None

    def item_id(file: str, jam: jams.JAMS) -> str:
        tempo_eval_id = (
            jam.file_metadata.identifiers['tempo_eval_id']
            if ('tempo_eval_id' in jam.file_metadata.identifiers)
            else None
        )
        if tempo_eval_id:
            return tempo_eval_id
        return relpath(file, base_dir) if use_relpath else basename(file)

    return item_id
