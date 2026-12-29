"""Validate the matched budget, compare per-seed costs and retain negative results."""
from pathlib import Path
import json,csv,hashlib
from r0_compare import compare
from collections import Counter
output=Path('reports/strategy_v1')
rows=[]
for seed in [42,43,44]:
    reference=None
    for arm in ('feedback','matched','balanced'):
        r=Path(f'models/phase5/r3_{arm}_s{seed}')
        def read(k):return json.loads((r/k).read_text())
        for k,h in read('output_hashes.json').items():
            assert hashlib.sha256((r/k).read_bytes()).hexdigest()==h
        pages=read('dataset/manifest.json')
        signature=[Counter(len(a['truth']) for a in pages[i:i+8]) for i in (48,56,64)]
        if reference is None:reference=pages[:48],signature
        assert (pages[:48],signature)==reference
        assert sum(len(x['truth']) for x in pages[48:])==972
        val=[x for x in compare(seed,r) if x['version']=='reviewed']
        totals={k:sum(x[k] for x in val) for k in ['total','correct','missed','extra','wrong_text','edits']}
        assert len(val)==24 and totals['total']==957
        rows.append(dict(seed=seed,arm=arm,**totals))
with (output/'results.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for arm in ('feedback','matched','balanced'):
    subset=[r for r in rows if r['arm']==arm]
    print(arm,[r['edits'] for r in subset],sum(r['edits'] for r in subset),sum(r['correct'] for r in subset))

