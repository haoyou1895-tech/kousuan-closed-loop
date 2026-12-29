"""Train a new candidate only from a frozen, reviewed live dataset."""
import os,shutil,sys,re
from live_export import read,BASE,OUT,sha,dump
from phase5_train import ROOT,run_path,run_stages

def prepare(key):
    if not re.fullmatch('[a-f0-9]{16}',key):raise ValueError('Invalid version')
    src=OUT/key
    base=read(BASE/'manifest.json')
    manifest=read(src/'manifest.json')
    if manifest[:len(base)]!=base or len(manifest)<=len(base):raise ValueError('No valid additions')
    if any(p['split']!='train' for p in manifest[len(base):]):raise ValueError('Validation split changed')
    os.environ.update(R0_SEED='44',PHASE5_RUN=f'live_{key}_s44',POLARS_SKIP_CPU_CHECK='1',YOLO_OFFLINE='true')
    run=run_path(ROOT)
    data=run/'dataset'
    run.mkdir(parents=True,exist_ok=True)
    if not data.exists():shutil.copytree(src,data)
    checks=read(src/'checksums.json')
    for name,h in checks.items():
        if sha(src/name)!=h or sha(data/name)!=h:raise ValueError(name)
    code=run/'source'
    code.mkdir(exist_ok=True)
    for file in (ROOT/'src').glob('*.py'):
        if not (code/file.name).exists():shutil.copyfile(file,code/file.name)
        if sha(file)!=sha(code/file.name):raise ValueError('Source changed')
    dump(run/'snapshot.json',dict(version=key,checks=checks,source={p.name:sha(p) for p in code.glob('*.py')}))
    return run

if __name__=='__main__':
    run=prepare(sys.argv[1])
    if '--prepare-only' not in sys.argv:run_stages(run,44)
