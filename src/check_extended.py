from pathlib import Path
s=Path('src/test_classroom.py').read_text(encoding='utf-8-sig').replace('8791','8792')
s=s[:s.index('        ev("steps')]+"""
        from PIL import Image
        import io,pymupdf
        m=Image.new('RGB',(800,1000))
        ev("labels.map((s,i)=>{show(i);return document.documentElement.scrollHeight})")
        ev("show(1);document.querySelector('#extra')?.click();document.querySelector('aside button.go').click();marked")
        ev("filterChoice(3);budgetChoice(2);contextChoice(1);epochChoice(1);[n,document.querySelectorAll('nav button').length]")
        for i in range(10):
            call('Runtime.evaluate',expression=f"show({i})")
            time.sleep(.18)
            pic=Image.open(io.BytesIO(base64.b64decode(call('Page.captureScreenshot',format='png')['data'])))
            m.paste(pic.resize((400,198)),(400*(i%2),200*(i//2)))
        m.save('reports/newshow.jpg')
        ev("forwardCheck=1;show(0);q('#next').click();n")
"""+s[s.index("        ws.send(json.dumps(dict(id=2"):]
exec(s)
