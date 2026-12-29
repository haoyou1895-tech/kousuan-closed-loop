"""Score a reviewed live candidate against R3 without touching the locked set."""
from pathlib import Path
import json,hashlib,sys,re
from r0_compare import compare
def load(f):return json.loads(f.read_text(encoding='utf8'))
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def evaluate(run):
    for k,v in load(run/'output_hashes.json').items():
        if digest(run/k)!=v:raise ValueError(k)
    actual=compare(44,run)
    if actual!=load(run/'reviewed.json'):raise ValueError('scores changed')
    rows=[p for p in actual if p['version']=='reviewed']
    assert len(rows)==24 and sum(p['total'] for p in rows)==957
    return {k:sum(p[k] for p in rows) for k in ['correct','missed','extra','wrong_text','edits']}
def decision(ref,new):
    return new['edits']<ref['edits'] and new['missed']<=ref['missed'] and new['correct']>=ref['correct']
def decide(key):
    assert re.fullmatch('[a-f0-9]{16}',key)
    base=Path('models/phase5/r3_feedback_s44')
    run=Path('models/live')/f'live_{key}_s44'
    old=load(base/'dataset/manifest.json')
    new=load(run/'dataset/manifest.json')
    assert new[:len(old)]==old and len(new)>len(old)
    assert hashlib.sha256(json.dumps(new,sort_keys=True).encode()).hexdigest()[:16]==key
    refs=[]
    for item in new[len(old):]:
        src=item['source']
        assert item['split']=='train' and src['task'] and src['annotation']
        assert digest(run/'dataset/images/train'/item['file'])==src['sha256']
        refs.append({k:src.get(k) for k in ('task','project','annotation','input_source','sha256')})
    ref,now=evaluate(base),evaluate(run)
    result=dict(dataset=key,candidate=run.name,feedback=refs,baseline=ref,actual=now,
                policy='strictly fewer edits; no more misses; no fewer correct; fixed 24 development pages',
                eligible=decision(ref,now),automatic_deployment=False)
    (run/'decision.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':decide(sys.argv[1])
