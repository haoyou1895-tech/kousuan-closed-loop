"""Collect versions only, without local wheel paths, tokens or pip indexes."""
import importlib.metadata as m
import sys,platform
from pathlib import Path
modules={'det':'torch torchvision ultralytics opencv-python numpy pillow PyYAML matplotlib scipy psutil','rec':'paddlepaddle numpy pillow opencv-python PyYAML scipy shapely lmdb pyclipper tqdm six scikit-image packaging rapidfuzz requests','main':'numpy scipy pillow requests opencv-python matplotlib fastapi pydantic python-multipart uvicorn ultralytics torch torchvision pyyaml python-docx PyMuPDF'}
lines=['# Python '+platform.python_version()]
for name in modules[sys.argv[1]].split():
 try:lines.append(name+'=='+m.version(name))
 except m.PackageNotFoundError:pass
Path('reports/submission/requirements-'+sys.argv[1]+'.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
