"""Construct one G1 working copy below runs/, without touching the shared launcher."""
from pathlib import Path
from hashlib import sha256
import json
import shutil
import sys

BASE = Path.cwd().resolve()
STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent / 'gb_feature_selection'
C1 = Path('runs/full3_20270101_165113_1990691')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def prepare():
    assert STAGE.parent.parent == BASE/'runs' and STAGE.name == 'incoming'
    assert not ROOT.exists() and not (ROOT.parent/'datasets').exists()
    cfg = json.loads((C1/'config.json').read_text())
    pins = cfg['sha256']
    assert all(digest(BASE/n)==h for n,h in pins.items() if n!='scripts/run_a100.sh')
    upload = json.loads((STAGE/'files.json').read_text())
    for n,h in upload.items():
        assert Path(n).name==n and digest(STAGE/n)==h,n
    files = [Path('data_io.py'),Path('scripts/safe_counts.cpp'),Path('docs/c1_candidate_ablation.md')]
    for folder in ('gbfs','scripts'):
        files += sorted(p for p in Path(folder).glob('*.py') if not p.name.startswith('g1_'))
    for f in files:
        (ROOT/f).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(BASE/f,ROOT/f)
    for name in upload:
        dest = 'docs' if name.endswith('.md') else 'tests' if name.startswith('test_') else 'scripts'
        target = ROOT/dest/('run_a100.sh' if name=='g1_run_a100.sh' else name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(STAGE/name,target)
        assert digest(target)==upload[name]
    (ROOT.parent/'datasets').symlink_to((BASE.parent/'datasets').resolve(),target_is_directory=True)
    (ROOT/'runs').mkdir()
    for name in [C1,*map(Path,(cfg['source'],cfg['p1'],cfg['p2']))]:
        assert name.parent==Path('runs') and (BASE/name).is_dir()
        (ROOT/name).symlink_to((BASE/name).resolve(),target_is_directory=True)
    print('G1 staging verified',ROOT,len(upload),'new files,',len(pins)-1,'pinned C1 dependencies')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('assertions are required')
    prepare()

