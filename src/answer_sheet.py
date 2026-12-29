from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt
from copy import deepcopy
from io import BytesIO
from pathlib import Path

root=Path('报告')
d=Document(root/'答题纸底稿.docx')
src=Document(root/'数据闭环实测版.docx')
title=src.paragraphs[0].text
for row,col,value in [(1,1,'2024156016'),(1,4,'黄桀豪'),(1,8,'人工智能 2024级'),(10,2,title)]:
    p=d.tables[0].cell(row,col).paragraphs[0]
    p.clear()
    p.add_run(value).font.size=Pt(10.5 if row==1 else 12)
ps=d.paragraphs
for p in ps[4:]:p._p.getparent().remove(p._p)
ps[3].runs[1].text=title
ps[3].runs[2].text=''
for style in src.styles:
    if style.name not in d.styles:d.styles.element.append(deepcopy(style.element))
def insert(el):
    d._element.body.insert_element_before(el,'w:sectPr')
def para(i,text):
    element=deepcopy(src.paragraphs[i]._p)
    nodes=element.findall('.//'+qn('w:t'))
    nodes[0].text=text
    for t in nodes[1:]:t.text=''
    insert(element)
idx=-1
for el in src.element.body:
    if el.tag==qn('w:p'):idx+=1
    if idx<2 or el.tag==qn('w:sectPr'):continue
    if el.tag==qn('w:p'):
        if idx==5:
            para(5,'【正文】')
            para(5,'1 简介')
            para(21,'1.1 研究问题')
            continue
        if idx==7:para(21,'1.2 相关工作')
        if idx==47:
            para(21,'5.1 封存集检测与跨版式试验')
            para(6,'为考察模型在开发验证集之外的表现，固定种子 44，在历史封存集 58 页、1942 个标注框上进行一次检测重放，评估前后文件摘要一致。冷启动、第三轮随机组、第三轮反馈组的漏框数依次为 15、13、11，多框数为 208、144、164。相应总检测错误为 223、157、175。反馈组漏框较少，随机组多框较少。该结果仅衡量定位表现。历史数据曾用于早期项目评估，独立新页的端到端表现仍待检验。')
            para(6,'另从 AutoMark 的 examples 目录取得两张含手写答案的竖式练习纸照片[5]。两图与本地原始库最近的感知哈希距离为 18 和 20，均超过筛重阈值 6。两图疑似来自同一原页，按一个版式案例分析。三个模型在置信度阈值 0.35 下均输出零框。由于训练目标为完整横式，竖式题干与答案分行排列时，现有定位方式失效。该案例提供了跨版式失败证据。')
        if idx in (2,20,49,54):
            if idx==54:
                para(50,'[5] Levin A. AutoMark [CP/OL]. 2018. https://github.com/adamzev/AutoMark/tree/54b87a664b398f9746704d549ae9efdeb76c99c8/examples')
            para(idx,{2:'【摘要】',20:'4 性能分析与实验结果',49:'【参考文献】',54:'AI 协作说明'}[idx])
            continue
    copy=deepcopy(el)
    for b in copy.iter(qn('a:blip')):
        rid=b.get(qn('r:embed'))
        new,_=d.part.get_or_add_image(BytesIO(src.part.related_parts[rid].blob))
        b.set(qn('r:embed'),new)
    insert(copy)
for paragraph in d.paragraphs[4:]:
    if paragraph.text.startswith('6 讨论'):
        paragraph.paragraph_format.page_break_before=True
    if paragraph.text.startswith(('图 1','图 2','图 3')):
        paragraph.paragraph_format.keep_together=True
for t in d.tables[1:]:
    for row in t.rows[:-1]:
        for cell in row.cells:
            for para in cell.paragraphs:para.paragraph_format.keep_with_next=True
for shape in d.inline_shapes:
    shape.width=int(shape.width*.92)
    shape.height=int(shape.height*.92)
d.save(root/'深圳大学答题纸_口算识别.docx')