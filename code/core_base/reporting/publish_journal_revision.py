"""Journal-sized vectors from unchanged frozen CSVs; no simulation is run."""
import importlib.util
import json
import hashlib
import os
from pathlib import Path
os.environ['MPLCONFIGDIR'] = '/private/tmp/journal_revision_mpl'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
from lxml import etree as E
from zipfile import ZipFile

ROOT = Path('/Users/lsk/Desktop/论文')
OUT = ROOT/'experiment/results/中文黑白矢量图_精炼排版版_20261013'
PRE = Path('/private/tmp/journal_revision_figures')
OUT.mkdir(exist_ok=True); PRE.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('publisher',ROOT/'experiment/reporting/publish_monochrome.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p);p.UI_LANGUAGE='zh'
ZH='/Applications/Microsoft Word.app/Contents/Resources/DFonts/STZHONGS.ttf'
EN='/System/Library/Fonts/Supplemental/Times New Roman.ttf'
font_manager.fontManager.addfont(ZH);font_manager.fontManager.addfont(EN)
zhname=font_manager.FontProperties(fname=ZH).get_name()
plt.rcParams.update({'font.family':['Times New Roman',zhname], 'font.size':7.5,
 'axes.labelsize':7.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'axes.linewidth':.2/25.4*72,'xtick.direction':'in','ytick.direction':'in',
 'axes.unicode_minus':False,'svg.fonttype':'path','pdf.fonttype':42,'figure.facecolor':'white'})
manifest={'font_chinese':zhname,'font_latin':'Times New Roman','final_font_pt':7.5,
 'width_mm':166,'data_changed':False,'figures':[]}
names=['平均端到端时延','T类业务吞吐量','关键业务失败率','策略表项更新数量','请求迁移比例','调度震荡指标']
for number,group,metrics,height in [(4,'01_scheduling',p.STANDARD+p.STABILITY,111),
                                  (5,'02_cpu_dpu',p.STANDARD,62),
                                  (6,'04_burst',p.STANDARD,67)]:
    source=p.SCHEDULING if number==4 else p.EXPERIMENT/f'results/final_delivery/{group}/summary.csv'
    table=p.RELEASE/('results/publication_final_experiment1_control_aware/01_scheduling_table.csv' if number==4 else f'results/publication/{group}_table.csv')
    rows=p.read_csv(source);verified=p.validate_table(group,rows,metrics,table)
    fig,axes=plt.subplots(2 if number==4 else 1,3,figsize=(166/25.4,height/25.4),squeeze=False)
    record={'figure':number,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'verified_values':verified,'panels':[]}
    for i,metric in enumerate(metrics):
        ax=axes.flat[i];cases,series=p.draw(ax,group,rows,metric,small=True,legend=False)
        for line in ax.lines:
            line.set_linewidth((.3 if 'PG-LB' in line.get_label() else .2)/25.4*72)
            line.set_markersize(3.1);line.set_markeredgewidth(.2/25.4*72)
        for patch in ax.patches:patch.set_linewidth(.2/25.4*72)
        ax.grid(False);ax.tick_params(direction='in',width=.2/25.4*72,length=2.5,pad=2)
        ylabel=p.ui(metric[1]).replace('平均端到端时延','平均时延').replace('T类业务吞吐量','T类吞吐量').replace('关键业务失败率','关键失败率').replace('策略表项更新数量/(个/周期)','更新数量/(个/周期)').replace('请求迁移比例','迁移比例')
        ax.set_ylabel(ylabel,labelpad=2)
        ax.set_xlabel(p.ui(p.XLABEL[group]).replace('突发负载强度系数','突发强度系数'),labelpad=2)
        ax.text(.5,-.43 if number==4 else -.40,f'({chr(97+i)}) {names[i]}',transform=ax.transAxes,ha='center',va='top',fontsize=7.5)
        record['panels'].append({'metric':metric[0],'cases':cases,'series':series})
    handles,labels=axes.flat[0].get_legend_handles_labels()
    leg=fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.52,.995),
        ncol=3 if number in (4,6) else 2,frameon=True,fancybox=False,edgecolor='black',
        framealpha=1,handlelength=1.9,columnspacing=1.0,borderpad=.4,labelspacing=.3)
    leg.get_frame().set_linewidth(.2/25.4*72)
    fig.subplots_adjust(left=.081,right=.992,top=.825 if number==4 else .80 if number==5 else .755,
                        bottom=.155 if number==4 else .28,wspace=.45,hspace=.9)
    stem=f'图{number}'
    fig.savefig(OUT/(stem+'.svg'));fig.savefig(OUT/(stem+'.pdf'))
    fig.savefig(PRE/(stem+'.png'),dpi=240)
    plt.close(fig);manifest['figures'].append(record)

# Preserve every diagram label and geometric object. Outline text with the
# required faces, and remove colour dependence without rasterizing geometry.
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
 'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
 'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
 'asvg':'http://schemas.microsoft.com/office/drawing/2016/SVG/main'}
S='{http://www.w3.org/2000/svg}'
def pathdata(path):
    chunks=[]
    for points,code in path.iter_segments(curves=True,simplify=False):
        letter={MPath.MOVETO:'M',MPath.LINETO:'L',MPath.CURVE3:'Q',MPath.CURVE4:'C',MPath.CLOSEPOLY:'Z'}[code]
        chunks.append(letter+(' '.join(f'{v:.5f}' for v in points) if code!=MPath.CLOSEPOLY else ''))
    return ' '.join(chunks)
with ZipFile(ROOT/'投稿/正文2_实验删减中文表格版.docx') as z:
    doc=E.fromstring(z.read('word/document.xml'));rels=E.fromstring(z.read('word/_rels/document.xml.rels'))
    rm={r.get('Id'):r.get('Target') for r in rels}
    images=doc.findall('.//asvg:svgBlip',NS)
    for i,image in enumerate(images[:3],1):
        svg=E.fromstring(z.read('word/'+rm[image.get('{'+NS['r']+'}embed')]))
        sw=float(svg.get('width').replace('px',''));sh=float(svg.get('height').replace('px',''))
        unit=sw/166;point=sw/(166/25.4*72);size=7.5*point
        for node in list(svg.iter()):
            for key in ('fill','stroke'):
                value=node.get(key)
                if value and value not in ('none','transparent'):
                    if key=='stroke':node.set(key,'#000000')
                    elif E.QName(node).localname=='text':node.set(key,'#000000')
                    elif value.startswith('#') and len(value)==7:
                        rgb=[int(value[j:j+2],16)for j in (1,3,5)]
                        gray=255 if min(rgb)>190 else 0
                        node.set(key,f'#{gray:02x}{gray:02x}{gray:02x}')
            if node.get('stroke-width'):
                mm=float(node.get('stroke-width'))/unit
                node.set('stroke-width',str(min((.2,.3,.5),key=lambda x:abs(x-mm))*unit))
        for text in list(svg.findall('.//'+S+'text')):
            content=''.join(text.itertext());family=text.get('font-family','')
            # Mathematical Unicode glyphs stay in their original math face.
            if 'Cambria Math' in family:continue
            fp=FontProperties(family='DejaVu Sans') if content=='✓' else FontProperties(fname=ZH if any('\u4e00'<=c<='\u9fff' for c in content) else EN)
            if not content.strip():text.getparent().remove(text);continue
            path=TextPath((0,0),content,size=size,prop=fp,usetex=False)
            group=E.Element(S+'g');group.set('transform',text.get('transform',''))
            title=E.SubElement(group,S+'title');title.text=content
            glyph=E.SubElement(group,S+'path');glyph.set('d',pathdata(path));glyph.set('transform','scale(1,-1)');glyph.set('fill','#000000')
            text.getparent().replace(text,group)
        svg.set('viewBox',f'0 0 {sw} {sh}');svg.set('width',f'{166/25.4*72}pt');svg.set('height',f'{166/25.4*72*sh/sw}pt')
        (OUT/f'图{i}.svg').write_bytes(E.tostring(svg,xml_declaration=True,encoding='UTF-8'))
        manifest['figures'].append({'figure':i,'geometry_preserved':True,'labels_outlined':True})
(OUT/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({'output':str(OUT),'font':zhname,'figures':6,'verified_values':sum(x.get('verified_values',0)for x in manifest['figures'])},ensure_ascii=False))
