from pathlib import Path
import requests,concurrent.futures as cf
from PIL import Image
from io import BytesIO
p=Path('data/external_candidates');p.mkdir(exist_ok=True)
urls=['Nexdata-AI/17561-Images-of-Primary-School-Mathematics-Papers/HEAD/%s.jpg'%i for i in range(1,6)]+['divya1211/math-expression-detection/master/images/1.png','harry0519/MentalArithmetic/master/demo/ui.jpg']
def fetch(t):
 i,u=t
 r=requests.get('https://raw.githubusercontent.com/'+u,timeout=20)
 if r.ok:
  im=Image.open(BytesIO(r.content));print(i,im.size);(p/(str(i)+Path(u).suffix)).write_bytes(r.content)
 else:print(i,r.status_code)
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(fetch,enumerate(urls)))
