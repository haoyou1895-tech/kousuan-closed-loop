from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
r=Path('models/phase5/r3_feedback_s44/dataset/images')
imgs=sorted(p for p in r.rglob('*') if p.is_file())
for side in ['top','bottom']:
 m=Image.new('RGB',(960,18*54),'white')
 for i,p in enumerate(imgs):
  im=Image.open(p);w,h=im.size
  y=0 if side=='top' else int(.85*h)
  a=ImageOps.contain(im.crop((0,y,w,min(h,y+int(.15*h)))),(214,53))
  x=i%4*240;b=i//4*54
  m.paste(a,(x+25,b));ImageDraw.Draw(m).text((x,b),p.stem,fill='black')
 m.save('reports/submission/'+side+'.jpg',quality=90)
