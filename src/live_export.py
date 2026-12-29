"""Export approved Label Studio annotations and freeze a retraining dataset."""
from pathlib import Path
import csv,hashlib,io,json,shutil,sys,tempfile
from PIL import Image
from phase4_ls import client
from phase4_report import convert
from phase5_reconcile import norm
from phase5_pool import sha,dump
from phase2_metrics import boxes
import yaml

BASE=Path('models/phase5/r3_feedback_s44/dataset')
OUT=Path('data/live_versions')
def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def parse(items):
    rects={}
    texts={}
    for item in items:
        key=item['id']
        if item['type']=='rectanglelabels' and key not in rects:
            rects[key]=convert([item])[0]['box']
        elif item['type']=='textarea' and key not in texts:
            text,=item['value']['text']
            texts[key]=norm(text)
        else:
            raise ValueError('duplicate or unknown region')
    if not rects or set(rects)!=set(texts):raise ValueError('missing region text')
    if len(set(map(tuple,rects.values())))!=len(rects):raise ValueError('duplicate box')
    rows=[]
    for k,b in rects.items():
        if not texts[k] or set(texts[k])-set('0123456789+-*/=.,()'):
            raise ValueError('invalid transcript')
        rows.append(dict(box=b,text=texts[k],origin='Label Studio'))
    boxes(rows)
    return rows

def collect(store=Path('data/live')):
    api=client()
    with open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig') as f:
        known={r['sha256'] for r in csv.DictReader(f)}
    known.update(r['sha256'] for r in read(Path('data/test_locked/hash_manifest.json'))['entries'])
    known.update(sha(p) for p in BASE.glob('images/*/*jpg'))
    from blind_intake import existing,images,fingerprint
    fingerprints=[h for _,_,h in existing()]+[fingerprint(path)[1] for path in images()]
    seen=set()
    pending={}
    accepted=[]
    for receipt in sorted(store.glob('*/delivery.json')):
        link=read(receipt)
        if 'task' not in link:
            pending[receipt.parent.name]='retry delivery'
            continue
        tid=link['task']
        if tid in seen:continue
        seen.add(tid)
        task=api.request('GET',f'/api/tasks/{tid}/')
        try:
            annotations=[a for a in task['annotations'] if not a.get('was_cancelled')]
            if len(annotations)!=1:raise ValueError('needs one final review')
            a=annotations[0]
            truth=parse(a['result'])
            pred=read(receipt.parent/'prediction.json')
            image=receipt.parent/'images/page.png'
            digest=sha(image)
            if task['project']!=link['project'] or digest!=pred['snapshot'] or hashlib.sha256(api.request('GET',task['data']['image'],raw=True)).hexdigest()!=digest:
                raise ValueError('image mismatch')
            if pred['original'] in known or digest in known:raise ValueError('existing image')
            ph=fingerprint(image)[1]
            if any((ph^h).bit_count()<=6 for h in fingerprints):raise ValueError('manual similarity review')
            fingerprints.append(ph)
            known.update([digest,pred['original']])
            accepted.append(dict(file=digest+'.png',split='train',source=dict(group=digest,path=image.as_posix(),sha256=digest,input_source=pred.get('input_source','upload'),
                task=tid,project=link['project'],annotation=a['id'],updated=a['updated_at'],reports=task['data']['reports']),truth=truth))
        except (KeyError,ValueError,TypeError) as e:pending[str(tid)]=str(e)
    return accepted,pending

def build(added,root=OUT):
    base=read(BASE/'manifest.json')
    manifest=base+added
    key=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()[:16]
    dest=root/key
    if dest.exists():
        if read(dest/'manifest.json')!=manifest:raise ValueError('snapshot mismatch')
        return dest
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        data=Path(tmp)/'dataset'
        for sub in ['images','labels']:
            shutil.copytree(BASE/sub,data/sub,ignore=shutil.ignore_patterns('*.cache'))
        for p in added:
            image=data/'images/train'/p['file']
            shutil.copyfile(p['source']['path'],image)
            if sha(image)!=p['source']['sha256']:raise ValueError('image changed')
            lines=[]
            for r in p['truth']:
                x,y,u,v=r['box']
                lines.append(f'0 {(x+u)/2:.8f} {(y+v)/2:.8f} {u-x:.8f} {v-y:.8f}')
            (data/'labels/train'/(image.stem+'.txt')).write_text('\n'.join(lines)+'\n')
        dump(data/'manifest.json',manifest)
        cfg=yaml.safe_load((BASE/'data.yaml').read_text(encoding='utf8'))
        cfg['path']=dest.resolve().as_posix()
        (data/'data.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True),encoding='utf8')
        for split in ['train','val']:
            with (data/f'{split}_rec.txt').open('w',encoding='utf8') as f:
                for page in manifest:
                    if page['split']!=split:continue
                    with Image.open(data/'images'/split/page['file']) as im:
                        for i,row in enumerate(page['truth']):
                            path=Path('crops')/split/f"{Path(page['file']).stem}_{i}.png"
                            (data/path).parent.mkdir(parents=True,exist_ok=True)
                            im.crop(tuple(round(x*d) for x,d in zip(row['box'],im.size*2))).save(data/path)
                            f.write(path.as_posix()+'\t'+row['text']+'\n')
        dump(data/'checksums.json',{p.relative_to(data).as_posix():sha(p) for p in data.rglob('*') if p.is_file()})
        data.rename(dest)
    return dest

if __name__=='__main__':
    accepted,pending=collect()
    status=dict(ready=len(accepted),pending=pending)
    if accepted:status['dataset']=str(build(accepted))
    Path('reports/phase6/export.json').write_text(json.dumps(status,indent=2))
    print(status)
