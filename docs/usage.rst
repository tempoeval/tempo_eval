Usage
=====

After `installation <install.html>`_ you may call tempo_eval from
the command line using the ``tempo_eval`` command. Calling it without
arguments will generate a `Markdown
<https://en.wikipedia.org/wiki/Markdown>`_-formatted evaluation
report in the *current* directory *for all* built-in datasets and
annotations.

.. code-block:: console

    $ tempo_eval


Help
----

Most likely that is not what you want. To learn about command line
options, you may pass the parameter ``--help``.

.. code-block:: console

    $ tempo_eval --help


Output Directory
----------------

You can change the output directory using the ``--dir`` option:

.. code-block:: console

    $ tempo_eval --dir MY_OUTPUT_DIR


Specify the Corpus
------------------

To specify the datasets for which you want to create evaluation
reports, you can pass one or more corpus names using the
``--corpus`` parameter:

.. code-block:: console

    $ tempo_eval --corpus [CORPUS0 [CORPUS1 [...]]]

Possible corpus names are for example ``gtzan`` or ``ballroom`` and
correspond to the folder names of the built-in annotations.


Output Format
-------------

tempo_eval is designed to create Markdown reports which can easily be
hosted on `GitHub Pages <https://pages.github.com>`_. While Markdown
is very readable even without having been rendered,
sometimes it is preferable to have an HTML version. This can be
generated simply by specifying ``html`` as format:

.. code-block:: console

    $ tempo_eval --format html

Alternatively, Markdown can be viewed in Chrome with the help of
an extension (e.g. with `Markdown Preview Plus
<https://chrome.google.com/webstore/detail/markdown-preview-plus/febilkbfcbhebfnokafefeacimjdckgl>`_).


Report Size
-----------

By default, tempo_eval generates a very comprehensive report. Not
all report elements are always needed (or wanted). To create shorter versions,
pass the ``--size`` parameter:

.. code-block:: console

    $ tempo_eval --size S

Valid values are ``S``, ``M``, and ``L`` (the default).
``XL`` is reserved for experimental use.


Parallel Execution
------------------

Rendering figures and fitting generalized additive models dominates the
runtime of large reports. By default, tempo_eval uses one worker process per
CPU for these tasks. Use ``--jobs`` to change the number of worker processes:

.. code-block:: console

    $ tempo_eval --jobs 4

The generated reports do not depend on the number of jobs.
When calling :py:func:`~tempo_eval.print_report` from Python, pass ``jobs=...``
(the default is ``1``).


Output Formats
--------------

Every figure is created as SVG, PDF and PNG by default, and the data underlying
tables and figures is exported as CSV, JSON, LaTeX and pickled pandas DataFrame.
If you do not need all of them, restrict the formats to save time and disk space:

.. code-block:: console

    $ tempo_eval --figure-formats svg --data-formats csv

``--figure-formats``
    Comma-separated list of ``svg``, ``pdf`` and ``png`` (default: all three).
    At least one format is required, because figures are embedded in the report.
    The report embeds SVG if available, otherwise PDF, otherwise PNG, and links to
    all created files.

``--data-formats``
    Comma-separated list of ``csv``, ``json``, ``latex`` and ``pickle``
    (default: all four), or ``none`` to skip data exports. Lists of items that
    are referenced by the report (e.g., items that no estimator estimated
    correctly) are always written as CSV.

Generating only SVG figures and CSV data is typically about three times faster
than generating all formats. From Python, pass ``figure_formats=...`` and
``data_formats=...`` to :py:func:`~tempo_eval.print_report` or
:py:func:`~tempo_eval.print_corpus_report`.


Generalized Additive Models
---------------------------

Large reports show the expected value of a metric depending on the reference tempo,
estimated with generalized additive models (GAMs). tempo_eval fits these models with
its own implementation in :py:mod:`tempo_eval.gam`, which reproduces
`pyGAM <https://github.com/dswah/pyGAM>`_'s ``LinearGAM().gridsearch()`` (as used by
tempo_eval 0.1.x) up to floating point rounding, but is considerably faster.
To use pyGAM instead, install it and set an environment variable:

.. code-block:: console

    $ pip install 'tempo_eval[pygam]'
    $ TEMPO_EVAL_GAM_BACKEND=pygam tempo_eval


Custom Datasets
---------------

In order to generate reports for your custom annotations and estimates
you may specify either one on the command line using the ``--estimates``
and ``--references`` parameters:

.. code-block:: console

    $ tempo_eval --references FOLDER_WITH_REFERENCE_JAMS \
                 --estimates FOLDER_WITH_ESTIMATE_JAMS

Both the given reference and estimates folders are walked recursively
and any found JAMS are read. To make comparison with built-in reference
annotations easy, make sure to always specify an
``annotation_metadata.version`` and ``corpus`` (see also `here
<https://jams.readthedocs.io/en/stable/jams_structure.html#annotation-metadata>`_).
In essence, you want to match the used corpus names of the built-in reference
annotations, which are lowercase and contain underscores ``_`` instead of
spaces.
