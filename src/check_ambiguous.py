import json
import r0_rec as r
from phase3_rec_probe import Recognizer
from phase5_pool import D,M,Path
p=json.loads((D/'predictions.json').read_text())[43]
r.DATA=D
x=r.feature_page(r.pretrained(),p,[p['rows'][15]])
results={}
for seed in (42,43,44):
 for run in [Path(f'models/r0_s{seed}'),Path(f'models/phase5/r1_random_s{seed}'),Path(f'models/phase5/r1_feedback_s{seed}')]:
    model=Recognizer()
    model.set_state_dict(r.paddle.load(str(run/'rec/best.pdparams')))
    model.eval()
    results[run.name]=r.decode(model.head.ctc_head,x)[0]
print(results)
Path('reports/phase5/hard_negatives/ambiguous.json').write_text(json.dumps(results,indent=2))
