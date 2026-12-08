"""
Create the slim, committed CI golden set (``tests/golden``) from a full golden tree:
keeps md/html/csv/json/log/error files of the selected scenarios and writes a
``MANIFEST.txt`` with the complete list of produced files (figures, latex, pickle)
so that their existence is still verified.

Usage: python tools/golden/slim.py FULL_GOLDEN_DIR OUT_DIR SCENARIO_PATTERN...
       tar -C OUT_DIR/.. -cf - golden | xz -9 > tests/golden.tar.xz
"""

import fnmatch
import shutil
import sys
from pathlib import Path

KEEP_SUFFIXES = {'.md', '.html', '.csv'}  # json/latex/pickle duplicate the csv content
KEEP_NAMES = {'log.txt', 'error.json'}


def main():
    src, dst, patterns = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    if (dst / 'reports').exists():
        shutil.rmtree(dst / 'reports')
    for scenario in sorted(p for p in (src / 'reports').iterdir() if p.is_dir()):
        if not any(fnmatch.fnmatch(scenario.name, p) for p in patterns):
            continue
        out = dst / 'reports' / scenario.name
        listing = []
        for f in sorted(scenario.rglob('*')):
            if not f.is_file() or f.name == 'timing.json':
                continue
            rel = f.relative_to(scenario)
            if f.name not in ('log.txt',):
                listing.append(rel.as_posix())
            if f.suffix in KEEP_SUFFIXES or f.name in KEEP_NAMES:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / rel)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'MANIFEST.txt').write_text('\n'.join(listing) + '\n', encoding='utf-8')
        print(scenario.name, len(listing))
    if (src / 'api' / 'api.json').exists() and any(fnmatch.fnmatch('api', p) for p in patterns):
        (dst / 'api').mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / 'api' / 'api.json', dst / 'api' / 'api.json')
        print('api')


if __name__ == '__main__':
    main()
