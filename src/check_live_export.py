"""Replay a reference as a synthetic round-trip in isolation, never register it."""
import tempfile
from phase4_ls import regions
from live_export import BASE,Path,read,build,parse,sha
from PIL import Image
import live_retrain as training
with tempfile.TemporaryDirectory(dir='reports/phase6') as tmp:
    root=Path(tmp).resolve()
    sample=read(BASE/'manifest.json')[0]
    image=BASE/'images'/sample['split']/sample['file']
    w,h=Image.open(image).size
    results=[]
    for box,row in zip(regions(dict(width=w,height=h,boxes=[r['box'] for r in sample['truth']])),sample['truth']):
        results.append(box)
        results.append(dict(box,type='textarea',value={'text':[row['text']]}))
    try:parse(results[:-1])
    except ValueError:pass
    else:raise AssertionError('Missing text accepted')
    truth=parse(results[::-1])
    assert sorted(r['text'] for r in truth)==sorted(r['text'] for r in sample['truth'])
    training.OUT=root/'datasets'
    training.ROOT=root
    added=dict(file='fixture.jpg',split='train',truth=truth,source=dict(path=str(image),sha256=sha(image)))
    dest=build([added],training.OUT)
    assert len(read(dest/'manifest.json'))==73
    assert len((dest/'val_rec.txt').read_text().splitlines())==957
    run=training.prepare(dest.name)
    print('PASS isolated conversion, missing text rejection, 957 validation crops, training preflight')
