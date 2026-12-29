"""Build a clean-room copy, avoiding credentials, environment files and raw task logs."""
from pathlib import Path
import shutil,json
base=Path('reports/isolated_replay')
r=Path('models/phase5/r3_feedback_s44')
def cp(src,dest=None):
 f=base/(dest or src);f.parent.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(src,f)
for config in ['snapshot.json','output_hashes.json']:
 cp(r/config)
 for k in json.loads((r/config).read_text()):
  p=Path(k)
  cp(p if p.parts[0] in ('reports','models','weights') else r/p)
cp(r/'det/args.yaml')
cp('src/history_rebuild.py')
exp=Path('../实验3/exp3_ocr_yolo')
for file in ['pretrain_models/PP-OCRv5_mobile_rec_pretrained.pdparams']:
 cp(exp/file,Path('vendor')/file)
repo=exp/'third_party/PaddleOCR'
for f in [repo/'LICENSE',repo/'ppocr/utils/dict/ppocrv5_dict.txt',*(repo/'ppocr').rglob('*.py')]:
 cp(f,Path('vendor/PaddleOCR')/f.relative_to(repo))

