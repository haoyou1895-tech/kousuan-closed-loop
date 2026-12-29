"""Resume the actual reviewed version, reusing only unchanged frozen features."""
import sys,shutil,json
from pathlib import Path
from live_retrain import prepare,run_stages
from live_decide import decide,digest,load
key=sys.argv[1]
if __name__=='__main__':
 run=prepare(key)
 old=Path('models/phase5/r3_feedback_s44')
 for name in ['r0_rec.py','phase3_rec_probe.py']:
  assert digest(run/'source'/name)==digest(old/'source'/name)
 a=load(old/'dataset/manifest.json')
 b=load(run/'dataset/manifest.json')
 assert b[:len(a)]==a
 (run/'rec').mkdir(exist_ok=True)
 for page in a:
  path=Path('dataset/images')/page['split']/page['file']
  assert digest(run/path)==digest(old/path)
  f=Path('rec')/(page['file']+'.npy')
  if (old/f).exists() and not (run/f).exists():shutil.copyfile(old/f,run/f)
 run_stages(run,44)
 decide(key)
