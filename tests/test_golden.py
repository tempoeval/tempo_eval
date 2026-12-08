"""
Characterization tests: generated reports and API results must match the goldens
produced by the legacy (published) code base. See docs/dev/modernization-plan.md.

Goldens: ``tests/golden/`` (CI subset of tools/golden/generate.py output, md/csv/json only).
Set ``TEMPO_EVAL_GOLDEN_KEEP=<dir>`` to keep the candidate output for inspection.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / 'tests' / 'golden'
TOOLS = ROOT / 'tools' / 'golden'

sys.path.insert(0, str(TOOLS))
import compare  # noqa: E402

pytestmark = pytest.mark.golden


def _scenarios():
    reports = GOLDEN / 'reports'
    if not reports.exists():
        return []
    return sorted(p.name for p in reports.iterdir() if p.is_dir())


def _worker_args(scenario: str, out: Path) -> list[str]:
    if scenario.startswith('custom_'):
        return ['custom', scenario, str(out)]
    corpus, size, fmt = scenario.split('__')
    if corpus == '_index':
        return ['index', size, str(out)]
    return ['report', corpus, size, fmt, str(out)]


def _candidate_root(tmp_path_factory) -> Path:
    keep = os.environ.get('TEMPO_EVAL_GOLDEN_KEEP')
    if keep:
        path = Path(keep)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return tmp_path_factory.mktemp('golden-candidate')


def _run_worker(args: list[str]) -> None:
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONHASHSEED='0', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1')
    proc = subprocess.run([sys.executable, str(TOOLS / 'generate.py'), '--worker', *args],
                          env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]


@pytest.mark.parametrize('scenario', _scenarios())
def test_report_matches_golden(scenario, tmp_path_factory):
    root = _candidate_root(tmp_path_factory)
    out = root / 'reports' / scenario
    _run_worker(_worker_args(scenario, out))
    result = compare.compare_scenario(GOLDEN / 'reports' / scenario, out)
    assert result.ok, '\n'.join(result.failures)


@pytest.mark.skipif(not (GOLDEN / 'api' / 'api.json').exists(), reason='no API goldens')
def test_api_matches_golden(tmp_path_factory):
    root = _candidate_root(tmp_path_factory)
    _run_worker(['api', str(root / 'api')])
    result = compare.compare_api(GOLDEN, root)
    assert result.ok, '\n'.join(result.failures)
