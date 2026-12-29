"""Inspect the actual Word-rendered submission, including a pixel comparison of page one."""
from pathlib import Path
import pymupdf,sys,re
from PIL import Image
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('提交文件')
d=pymupdf.open(base/'口算作业识别_完整报告.pdf')
cover=pymupdf.open(base/'口算作业识别_评分首页.pdf')
m=Image.new('RGB',(950,274*((len(d)+4)//5)),'#DDD')
for i,p in enumerate(d):
 pm=p.get_pixmap(matrix=pymupdf.Matrix(.315,.315));m.paste(Image.frombytes('RGB',(pm.width,pm.height),pm.samples),(190*(i%5),274*(i//5)))
 if i in [0,17,18,19]:p.get_pixmap(matrix=pymupdf.Matrix(1.17,1.17)).save('reports/submission/page%d.png'%(i+1))
 print(i+1,p.get_text().splitlines()[1][:12])
m.save('reports/submission/layout.jpg',quality=95)
print('cover',len(cover),'pages',len(d),'Chinese characters',len(re.findall('[一-龥]',''.join(p.get_text() for p in d)[300:])))
assert len(cover)==1 and len(d)==20
assert '2024156016' in cover[0].get_text()
assert d[0].get_pixmap().samples==cover[0].get_pixmap().samples
print('identical cover OK')
