import requests,re,concurrent.futures as cf
repos=['Nexdata-AI/17561-Images-of-Primary-School-Mathematics-Papers','divya1211/math-expression-detection','harry0519/MentalArithmetic','Zhiw-Zhang/Calculator','divyaprabha123/Autograding-handwritten-mathematical-worksheets','Oliveeez/OCR_Grading_Agent']
def see(repo):
 r=requests.get('https://github.com/'+repo,timeout=12)
 print(repo,r.status_code,re.findall('"path":"([^"]+)"',r.text)[:14],re.findall('src="([^"]+\\.(?:jpg|png|jpeg))"',r.text)[:4])
with cf.ThreadPoolExecutor(6) as pool:list(pool.map(see,repos))
