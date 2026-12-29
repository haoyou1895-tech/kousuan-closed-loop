import pymupdf
from PIL import Image
d=pymupdf.open('报告/口算闭环_外部评估版.pdf')
m=Image.new('RGB',(850,242*((len(d)+4)//5)),'#ddd')
for i,p in enumerate(d):
 pm=p.get_pixmap(matrix=pymupdf.Matrix(.28,.28));m.paste(Image.frombytes('RGB',(pm.width,pm.height),pm.samples),(170*(i%5),242*(i//5)))
 print(i+1,len(p.get_text()),p.get_text().splitlines()[1][:8])
m.save('报告/外部评估校样.png')
