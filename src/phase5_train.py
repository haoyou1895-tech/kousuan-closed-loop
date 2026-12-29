"""Prepare and run cumulative paired development experiments after feedback is frozen."""
from pathlib import Path
import os,sys,subprocess,shutil,json,hashlib
from phase5_pool import D,dump,sha
from phase5_items import freeze,load
from phase5_paths import run_path
ROOT=Path(__file__).resolve().parents[1]
def plan(n,arm,seed):
    assert n in (1,2,3) and arm in ('random','feedback') and seed in (42,43,44)
    for i in range(1,n+1):freeze(i)
    pages={p['id']:p for p in load()}
    chosen=[]
    for i in range(1,n+1):
        ids=json.loads((D/f'r{i}_s{seed}.json').read_text())[arm]
        assert len(set(ids))==len(ids)==8 and all(pages[j]['split']==f'pool{i}' for j in ids)
        chosen.extend(pages[j] for j in ids)
    return chosen
def prepare(run,chosen):
    import yaml
    from phase3_prepare import read
    data=run/'dataset'
    base=ROOT/'models/r0_s42/dataset'
    pages=json.loads((base/'manifest.json').read_text())
    alloc={Path(p['path']).stem:p for p in read('allocation.csv')}
    refs=read('reference_only.csv')
    for item in chosen:
        name=item['file'];stem=Path(name).stem
        a=alloc[stem]
        assert a['role']==item['split'] and a['sha256']==item['source_hash']==sha(ROOT/a['path'])
        truth=[]
        for r in refs:
            if r['page']!=stem:continue
            assert r['review']=='0' and r['text'] and set(r['text'])<=set('0123456789+-*/=.,()')
            truth.append(dict(box=[float(r[k]) for k in ('x1','y1','x2','y2')],text=r['text'],origin=r['origin']))
        assert truth
        from phase5_reconcile import resolve
        truth=resolve(item,truth)
        if not truth:raise ValueError("Pending question review for "+name)
        pages.append(dict(file=name,split='train',source=a,truth=truth))
    assert len(pages)==len({p['source']['group'] for p in pages})==48+len(chosen)
    assert sum(p['split']=='val' for p in pages)==24
    data.mkdir(parents=True,exist_ok=True)
    dump(data/'manifest.json',pages)
    files={}
    for p in pages:
        name=p['file'];split=p['split']
        img=data/'images'/split/name
        label=data/'labels'/split/(Path(name).stem+'.txt')
        img.parent.mkdir(exist_ok=True,parents=True);label.parent.mkdir(exist_ok=True,parents=True)
        src=base/'images'/split/name
        if not src.exists():
            item=next(a for a in chosen if a['file']==name)
            src=D/'images'/item['split']/name
            assert sha(src)==item['image_hash']
        if not img.exists():shutil.copyfile(src,img)
        assert sha(img)==sha(src)
        lines=[]
        for row in p['truth']:
            x,y,u,v=row['box']
            assert 0<=x<u<=1 and 0<=y<v<=1
            lines.append(f'0 {(x+u)/2:.8f} {(y+v)/2:.8f} {u-x:.8f} {v-y:.8f}')
        label.write_text('\n'.join(lines)+'\n')
        files[str(img.relative_to(run))]=sha(img)
        files[str(label.relative_to(run))]=sha(label)
    cfg=dict(path=data.as_posix(),train='images/train',val='images/val',names=['formula_row'])
    (data/'data.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
    for f in [data/'manifest.json',data/'data.yaml',ROOT/'weights/yolov8n.pt',ROOT/'reports/r0_review/review.csv']:
        files[str(f.relative_to(ROOT))]=sha(f)
    src=run/'source';src.mkdir(exist_ok=True)
    for pattern in ('phase5*.py','phase3*.py','r0*.py','phase2_metrics.py'):
        for f in (ROOT/'src').glob(pattern):
            dest=src/f.name
            if not dest.exists():shutil.copyfile(f,dest)
            assert sha(dest)==sha(f)
            files['source/'+f.name]=sha(dest)
    dump(run/'snapshot.json',files)
def train_detector(run,seed):
    os.environ['YOLO_OFFLINE']='true'
    from ultralytics import YOLO
    YOLO(ROOT/'weights/yolov8n.pt').train(data=str(run/'dataset/data.yaml'),project=str(run),name='det',
        epochs=80,imgsz=1280,batch=2,device=0,workers=0,seed=seed,amp=False,fliplr=0,flipud=0,degrees=8,
        scale=.4,mosaic=1,close_mosaic=10,optimizer='AdamW',lr0=.001,plots=False,verbose=False)
def execute(n,arm,seed,chosen=None):
    if chosen is None:
        chosen=plan(n,arm,seed)
    os.environ.update(R0_SEED=str(seed),PHASE5_RUN=f'r{n}_{arm}_s{seed}')
    run=run_path(ROOT)
    prepare(run,chosen)
    run_stages(run,seed)

def run_stages(run,seed):
    det=ROOT/'.venv-det/Scripts/python.exe';rec=ROOT/'.venv-rec/Scripts/python.exe'
    stages=[(det,'phase5_train.py','det'),(det,'r0_eval.py','det'),(rec,'r0_rec.py'),
        (rec,'r0_features.py','--predicted','--workers','3'),(rec,'r0_eval.py','rec'),(sys.executable,'r0_eval.py','score')]
    for j,(exe,script,*args) in enumerate(stages):
        done=run/f'stage{j}.done'
        if done.exists():continue
        if j==0 and (run/'det').exists():raise RuntimeError('Inspect incomplete detector run before resuming')
        with (run/f'stage{j}.log').open('ab') as log:
            subprocess.run([exe,ROOT/'src'/script,*args],check=True,stdout=log,stderr=subprocess.STDOUT)
        done.touch()
    from r0_compare import compare
    dump(run/'reviewed.json',compare(seed,run))
    dump(run/'output_hashes.json',{f:sha(run/f) for f in ['det/weights/best.pt','det/results.csv','rec/best.pdparams','recognized.json','scores.json','reviewed.json']})
if __name__=='__main__':
    if sys.argv[1]=='det':
        assert os.environ.get('PHASE5_RUN')
        train_detector(run_path(ROOT),int(os.environ['R0_SEED']))
    else:
        from phase5_reconcile import audit
        for i in range(1,int(sys.argv[1])+1):audit(i)
        for seed in [42,43,44]:
            for arm in ['random','feedback']:execute(int(sys.argv[1]),arm,seed)
