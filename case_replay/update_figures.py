"""Replace the plotted layers of the two single-slide figure templates while preserving all other drawing groups."""
from pathlib import Path
from lxml import etree as xml
import json
import zipfile
import argparse

SVG = "http://schemas.microsoft.com/office/drawing/2016/SVG/main"
XLINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
DRAW = "http://schemas.openxmlformats.org/drawingml/2006/main"
COLORS=("293986","C38123","008576","AA267B")
dashes=("dash","sysDash","dashDot","sysDot")


def raw(x):
    return xml.tostring(x,encoding="UTF-8",xml_declaration=True,standalone=True)


def package(src,dest,updates):
    if src.resolve()==dest.resolve():
        raise ValueError("Supply a different output directory.")
    with zipfile.ZipFile(src) as s,zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7)as z:
        for n in s.namelist():
            z.writestr(n,updates.pop(n) if n in updates else s.read(n))
        for n,b in updates.items():z.writestr(n,b)


def replace(n,source,data,plots,out):
    system="long" if n==5 else "short"
    rows=json.loads((data/"comparison"/system/"summary.json").read_text(encoding="utf8"))["examples"]
    assert [r['display'] for r in rows]==[1,2,3,4] and rows[1]["target_rank"]==1
    stem=f'fig{n}'
    src=source/(stem+'.pptx')
    slide='ppt/slides/slide1.xml'
    rels='ppt/slides/_rels/slide1.xml.rels'
    notes='ppt/notesSlides/notesSlide1.xml'
    with zipfile.ZipFile(src) as z:
        x=xml.fromstring(z.read(slide));rs=xml.fromstring(z.read(rels))
        note=xml.fromstring(z.read(notes))
    ns=x.nsmap
    def shape(num):
        item,=x.xpath(f'//p:cNvPr[@id="{num}"]',namespaces=ns)
        return item.getparent().getparent()
    def label(num,words,size=None):
        node=shape(num)
        ts=node.xpath('./p:txBody//a:t',namespaces=ns)
        assert ts,num
        ts[0].text=words
        for t in ts[1:]:t.text=''
        if size:
            for x0 in node.xpath('.//a:rPr|.//a:endParaRPr',namespaces=ns):
                x0.set('sz',str(int(100*size)))
        node.find('.//p:cNvPr',ns).set('name',words)
    updates={}
    files={k.get('Id'):k.get('Target').split('/')[-1] for k in rs}
    def plot(id,title):
        s=shape(id);meta=s.find('.//p:cNvPr',ns)
        meta.set('name',title+' vector plot');meta.set('descr',title)
        b=s.find('.//a:blip',ns)
        png=files[b.get('{'+XLINK+'}embed')]
        svg=b.find('.//{'+SVG+'}svgBlip')
        if svg is None:
            extlst=xml.SubElement(b,'{'+DRAW+'}extLst')
            ext=xml.SubElement(extlst,'{'+DRAW+'}ext',uri='{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
            svg=xml.SubElement(ext,'{'+SVG+'}svgBlip',nsmap={'asvg':SVG})
            rid='rIdPlot'+str(id)
            svg.set('{'+XLINK+'}embed',rid)
            files[rid]=title+'.svg'
            xml.SubElement(rs,rs[0].tag,Id=rid,Type=XLINK+'/image',Target='../media/'+files[rid])
        dest=files[svg.get('{'+XLINK+'}embed')]
        assert png.endswith('.png') and dest.endswith('.svg')
        updates['ppt/media/'+png]=(plots/(title+'.png')).read_bytes()
        updates['ppt/media/'+dest]=(plots/(title+'.svg')).read_bytes()
    plot(448 if n==5 else 150129,stem+'b')
    plot(449,stem+'c')
    for j,ttl in enumerate(['(i) ACF vs target','(ii) Spectrum vs target','(iii) ACF vs record','(iv) Spectrum vs record']):
        plot(450+j,stem+'d'+str(j+1))
        label(116+j,ttl,15.5)
    assert len(updates)==12
    def tag(row):
        return row['model']+' #'+str(row['number'])
    for j,row in enumerate(rows):
        label(90003+3*j,f"{j+1} · {tag(row)} · OC {row['OC']:.0%}",13.65)
    first=150088 if n==5 else 150109
    words=['(i–ii) Target']+[tag(g) for g in rows]+['(iii–iv) Configuration 1','Measured']
    for k,(text,color,style) in enumerate(zip(words,['363940',*COLORS,COLORS[0],'363940'],['solid',*dashes,dashes[0],'solid'])):
        j=first+3*k
        label(j,text,11.55)
        ln=shape(j-1).find('.//a:ln',ns)
        ln.set('w','19050')
        col=ln.find('.//a:srgbClr',ns)
        col.set("val",color)
        ds=ln.find("a:prstDash",ns)
        if ds is None:ds=xml.SubElement(ln,"{"+DRAW+"}prstDash")
        ds.set('val',style)
        shape(j+1).find('.//p:cNvPr',ns).set('name','Trace legend '+str(k+1))
    for k in (584,585):
        shape(k).find('.//p:cNvPr',ns).set('name','Configuration 1 and recorded '+('autocorrelation' if k==584 else 'spectrum'))
    # Archive numerical descriptions in the slide notes, without author workstation paths.
    nt=note.xpath('//p:sp[p:nvSpPr/p:nvPr/p:ph[@type="body"]]/p:txBody',namespaces=ns)
    assert len(nt)==1
    body=nt[0]
    for old in body.findall("a:p",ns):body.remove(old)
    sentences=[f"Fig. {n}. Compiled target and simulation of {system}-cavity proposals.",
        "Panel a is the original schematic. The compiler uses only analytic profiles and scalar inputs.",
        "M1 and M6b-C each generate 50 candidates. All 100 undergo three independent cold starts.",
        "Panel b shows ten training neighbours. Panel c shows the four settings listed below.",
        "Configuration 1 is selected retrospectively at the recorded OC. Configuration 2 ranks first against the target. Configurations 3 and 4 illustrate different settings.",
        "In d, dashed curves give pointwise medians. Panels i and ii compare with the compiled target. Panels iii and iv compare configuration 1 with the recorded outputs.",
        "Candidate numbering starts at one. All 200 proposals and 600 seed records accompany the article."]
    for r in rows:
        sentences.append(f"{r['display']}   {tag(r)}   EDF {r['EDF_m']:.5f} m   SMF {r['SMF_m']:.5f} m   pump {r['pump_mW']:.5f} mW   OC {r['OC']:.0%}")
    for line in sentences:
        p=xml.SubElement(body,'{'+DRAW+'}p')
        r=xml.SubElement(p,'{'+DRAW+'}r')
        xml.SubElement(r,'{'+DRAW+'}t').text=line
    updates.update({slide:raw(x),rels:raw(rs),notes:raw(note)})
    out.mkdir(exist_ok=True,parents=True)
    dest=out/src.name
    package(src,dest,updates)
    with zipfile.ZipFile(dest)as h:
        assert h.testzip() is None
        for a in rs:
            if a.get('Type').endswith('/image'):
                assert 'ppt/media/'+a.get('Target').split('/')[-1] in h.namelist()
        assert len([a for a in h.namelist()if a.startswith('ppt/slides/slide') and a.endswith('.xml')])==1
    print(stem,[tag(r)for r in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['templates','data','plots','out']:p.add_argument(key,type=Path)
    a=p.parse_args()
    for n in (5,6):replace(n,a.templates,a.data,a.plots,a.out)

