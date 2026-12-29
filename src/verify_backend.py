"""Offline contract checks from an actual, archived recognition request."""
from pathlib import Path
import json
from PIL import Image
from ls_prediction_backend import convert
def verify(folder):
    pred=json.loads((folder/'prediction.json').read_text())
    with Image.open(folder/'images/page.png') as im:w,h=im.size
    for mode in [False,True]:
        result=convert(pred,w,h,mode)['result']
        boxes=[x for x in result if x['type']=='rectanglelabels']
        texts=[x for x in result if x['type']=='textarea']
        assert len(boxes)==len(pred['rows'])==46
        assert len(texts)==(sum(bool(x['text']) for x in pred['rows']) if mode else 0)
        assert all(x['id'] in {b['id'] for b in boxes} for x in texts)
        print(mode,len(boxes),len(texts))
if __name__=='__main__':
    verify(Path('reports/phase6/acceptance/3711466749039158'))

