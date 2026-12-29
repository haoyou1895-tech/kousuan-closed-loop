"""Keep one verified OCR model in a separate Paddle environment."""
import json,sys,time,traceback
from pathlib import Path
from functools import lru_cache
vendor=Path(__file__).resolve().parents[1]/'vendor/PaddleOCR'
if vendor.is_dir():
    sys.path.insert(0,str(vendor))
import r0_rec as r
from phase3_rec_probe import Recognizer

@lru_cache(maxsize=1)
def recognizer(root,digest):
    model=Recognizer()
    model.set_state_dict(r.paddle.load(str(Path(root)/'rec/best.pdparams')))
    model.eval()
    return model

def process(folder):
    job=json.loads((folder/'job.json').read_text())
    model=recognizer(job['root'],job.get('digest'))
    r.DATA=folder
    if job['rows']:
        features=r.feature_page(model,dict(split='',file='page.png'),job['rows'])
        for row,text in zip(job['rows'],r.decode(model.head.ctc_head,features),strict=True):
            row['text']=text
    (folder/'ocr.json').write_text(json.dumps(job['rows']))

if __name__=='__main__':
    if len(sys.argv)>1:
        process(Path(sys.argv[1]))
    else:
        for line in sys.stdin:
            folder=Path(json.loads(line))
            try:
                process(folder)
            except Exception:
                traceback.print_exc()
                (folder/'ocr.failed').touch()
