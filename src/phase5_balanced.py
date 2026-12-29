"""Exploratory policy fixed before fitting. Compare only on development pages.
Use the original per-round density quotas. Never rank by corrected labels or eval scores.
"""
from phase5_train import ROOT,D,prepare,run_stages,load,sha,dump
from phase5_items import read
from collections import Counter
from pathlib import Path
import json,math,csv,sys,os,shutil
report=Path('reports/strategy_v1')
report.mkdir(exist_ok=True)
def features(page):
    a=read(page)
    counts=Counter(t for x in a['items'] for t in x['types'])
    # Uncertain writing should not be used as a definitive transcription error.
    counts.pop('看不清',None)
    rows=page['rows']
    risk=sum(1-r['confidence'] for r in rows)/max(1,len(rows))
    tokens=set()
    for row in rows:
        txt=row['text']
        for i in range(len(txt)-1):tokens.add(txt[i:i+2])
    return counts,risk,tokens
def choose():
    with open('reports/phase2/repair_v1/reference_only.csv',encoding='utf-8-sig') as f:
        counts=Counter(x['page'] for x in csv.DictReader(f))
    pages=load()
    density={p['id']:counts[Path(p['file']).stem] for p in pages}
    assert len(pages)==48 and all(density.values())
    feat={p['id']:features(p) for p in pages}
    chosen=[];ledger=[]
    for n in [1,2,3]:
        original=json.loads((D/f'r{n}_s44.json').read_text())
        assert all(sha(D/'items'/f'{k}.json')==v for k,v in original['responses'].items())
        pool=[p['id'] for p in pages if p['split']=='pool'+str(n)]
        quota=Counter(density[k] for k in original['feedback'])
        history=Counter()
        for step in range(8):
            allowed=[k for k in pool if k not in chosen and quota[density[k]]]
            def metric(k):
                c,risk,tokens=feat[k]
                # Downweight repeated reports in the same category, including adjacent-page clusters.
                gain=sum(math.log1p(min(value,5))/(1+history[t])**.5 for t,value in c.items())
                diversity=min((1-len(tokens&feat[j][2])/max(1,len(tokens|feat[j][2])) for j in chosen),default=1.)
                return gain,risk,diversity
            stats={k:metric(k) for k in allowed}
            def score(k):
                gain,risk,div=stats[k]
                return gain+2*risk+div
            k=max(allowed,key=lambda k:(score(k),-k))
            history.update(feat[k][0].keys());quota[density[k]]-=1;chosen.append(k)
            ledger.append(dict(round=n,step=step+1,id=k,density=density[k],score=score(k),components=stats[k]))
        assert not +quota
    assert len(set(chosen))==24 and sum(density[k] for k in chosen)==972
    dump(report/'policy.json',dict(source=sha(Path(__file__)),ids=chosen,ledger=ledger,primary='development edits per page',seeds=[42,43,44],frozen_test='excluded'))
    print('plan',chosen,flush=True)
    by_id={p['id']:p for p in pages}
    return [by_id[k] for k in chosen]
def prep(seed,chosen):
    run=ROOT/f'models/phase5/r3_balanced_s{seed}'
    prepare(run,chosen)
    def manifest(r):return json.loads((r/'dataset/manifest.json').read_text())
    pages=manifest(run)
    assert len(pages)==72 and sum(len(x['truth']) for x in pages[48:])==972
    assert pages[:48]==manifest(ROOT/f'models/phase5/r3_feedback_s{seed}')[:48]
    # Reuse frozen visual features only for byte-identical images and reference crops.
    cache=run/'rec';cache.mkdir(exist_ok=True)
    for arm in ['feedback','random','matched']:
        old=ROOT/f'models/phase5/r3_{arm}_s{seed}'
        previous={p['file']:p for p in manifest(old)}
        for file in ['r0_rec.py','phase3_rec_probe.py']:
            assert sha(old/'source'/file)==sha(ROOT/'src'/file)
        for p in pages:
            name=p['file'];candidate=old/'rec'/(name+'.npy');target=cache/candidate.name
            if not candidate.exists() or target.exists() or p!=previous.get(name):continue
            path=Path('dataset/images')/p['split']/name
            assert sha(run/path)==sha(old/path)
            shutil.copyfile(candidate,target)
    return run
if __name__=='__main__':
    chosen=choose()
    for seed in (44,42,43):
        run=prep(seed,chosen)
        if '--prepare' not in sys.argv:
            os.environ.update(R0_SEED=str(seed),PHASE5_RUN=run.name)
            run_stages(run,seed)
            print('completed',seed,flush=True)

