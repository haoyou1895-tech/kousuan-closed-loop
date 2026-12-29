"""Screen new, unlabelled pages before independent transcription."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
import cv2
INBOX=Path('data/blind_inbox')

def fingerprint(path):
    raw=path.read_bytes()
    img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if img is None:raise ValueError('unreadable')
    thumb=cv2.resize(img,(32,32),interpolation=cv2.INTER_AREA)
    coeff=cv2.dct(thumb.astype(np.float32))[:8,:8].flatten()[1:]
    return hashlib.sha256(raw).hexdigest(),int(np.packbits(coeff>np.median(coeff)).tobytes().hex(),16)

def existing():
    with open('reports/phase2/repair_v1/allocation.csv',encoding='utf-8-sig') as f:
        return [(a['file'],a['sha256'],int(a['phash'],16)) for a in csv.DictReader(f)]
def images():
    return sorted(p for p in INBOX.rglob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'} and p.is_file())
def screen():
    INBOX.mkdir(exist_ok=True)
    known=existing()
    for path in Path('data/live').glob('*/images/page.png'):
        known.append((str(path),*fingerprint(path)))
    rows=[]
    for p in images():
        digest,ph=fingerprint(p)
        distance,name=min(((ph^h).bit_count(),name) for name,_,h in known)
        status='duplicate' if any(x==digest for _,x,_ in known) else 'check_similarity' if distance<=6 else 'needs_review'
        rows.append(dict(path=str(p),sha256=digest,status=status,closest=name,distance=distance))
        known.append((str(p),digest,ph))
    Path('reports/phase6/blind_intake.json').write_text(json.dumps(rows,indent=2))
    print(len(rows),'incoming pages')
if __name__=='__main__':screen()
