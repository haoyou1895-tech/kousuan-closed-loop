"""Post-hoc control matched by page density within each round."""
from collections import Counter
import csv,random,sys
from phase5_train import ROOT,D,load,prepare,execute,dump,json,Path
from r0_compare import compare
out=ROOT/'reports/phase5/matched'
out.mkdir(exist_ok=True)
def build(seed):
    with open('reports/phase2/repair_v1/reference_only.csv',encoding='utf-8-sig') as stream:
        counts=Counter(row['page'] for row in csv.DictReader(stream))
    pages=load()
    selected=[]
    for n in [1,2,3]:
        feedback=json.loads((D/f'r{n}_s{seed}.json').read_text())['feedback']
        candidates=[p for p in pages if p['split']==f'pool{n}']
        size=lambda p:counts[Path(p['file']).stem]
        targets=Counter(size(p) for p in candidates if p['id'] in feedback)
        rng=random.Random(seed*100+n)
        batch=[]
        for length,k in sorted(targets.items()):
            batch.extend(rng.sample([p for p in candidates if size(p)==length],k))
        rng.shuffle(batch)
        assert len(batch)==8 and Counter(map(size,batch))==targets
        selected.extend(batch)
    run=ROOT/f'models/phase5/r3_matched_s{seed}'
    dump(out/f's{seed}.json',[p['id'] for p in selected])
    prepare(run,selected)
    def manifest(folder):
        return json.loads((folder/'dataset/manifest.json').read_text())
    ref=manifest(ROOT/f'models/phase5/r3_feedback_s{seed}')
    control=manifest(run)
    assert sum(len(p['truth']) for p in control[48:])==sum(len(p['truth']) for p in ref[48:])==972
    assert control[:48]==ref[:48]
    print(seed,'matched',len(selected),flush=True)
    return selected
if __name__=='__main__':
    plans={s:build(s) for s in (42,43,44)}
    if 'prepare' not in sys.argv:
        rows=[]
        for seed,chosen in plans.items():
            execute(3,'matched',seed,chosen)
            for arm in ['matched','feedback']:
                results=[r for r in compare(seed,ROOT/f'models/phase5/r3_{arm}_s{seed}') if r['version']=='reviewed']
                rows.append(dict(seed=seed,arm=arm,edits_page=sum(r['edits'] for r in results)/24,accuracy=sum(r['correct'] for r in results)/957))
            dump(out/f'pair{seed}.json',rows[-2:])
        dump(out/'results.json',rows)
