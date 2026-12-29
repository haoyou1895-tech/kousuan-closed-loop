from pathlib import Path
s=Path('src/test_classroom.py').read_text(encoding='utf-8-sig').replace('8791','8792')
s=s[:s.index('        ev("steps')]+"""
        from PIL import Image
        import io,pymupdf
        m=Image.new('RGB',(800,600))
        ev("labels.map((s,i)=>{show(i);return document.documentElement.scrollHeight})")
        ev("show(1);document.querySelector('#extra')?.click();document.querySelector('aside button.go').click();marked")
        for i in range(6):
            call('Runtime.evaluate',expression=f"show({i})")
            time.sleep(.18)
            pic=Image.open(io.BytesIO(base64.b64decode(call('Page.captureScreenshot',format='png')['data'])))
            m.paste(pic.resize((400,198)),(400*(i%2),200*(i//2)))
        m.save('reports/projection.jpg')
        ev("forwardCheck=1;show(0);q('#next').click();n")
        call('Page.navigate',url=Path('reports/projector_script.html').resolve().as_uri())
        time.sleep(1)
        b=base64.b64decode(call('Page.printToPDF',printBackground=True,preferCSSPageSize=True,displayHeaderFooter=False)['data'])
        Path('课堂演示_投影版/03_行动演说稿.pdf').write_bytes(b)
        d=pymupdf.open(stream=b,filetype='pdf')
        print('pages',len(d),[len(p.get_text()) for p in d])
        m=Image.new('RGB',(len(d)*210,300),'white')
        for i,p in enumerate(d):
            pm=p.get_pixmap(matrix=pymupdf.Matrix(.35,.35));m.paste(Image.frombytes('RGB',(pm.width,pm.height),pm.samples),(i*210,0))
        m.save('reports/speaker.jpg')
"""+s[s.index("        ws.send(json.dumps(dict(id=2"):]
exec(s)
