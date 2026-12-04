"""Read-only contact sheets: all root/fraction probes + predeclared i=0 controls."""
import json,pathlib,textwrap
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).resolve().parent
def main():
    rows=[json.loads(l) for l in (ROOT/'formula-case-results.jsonl').open()]
    selected=[r for r in rows if r['formula_stratum']=='root_fraction_candidate' or r['reference']=='i=0 swapped=false']
    selected += [r for r in rows if r['reference'] in ['sum=sum+i','T=B','yes','update weights']]
    out=ROOT/'visual';out.mkdir(exist_ok=True);font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',17);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    manifest=[]
    for start in range(0,len(selected),4):
        subset=selected[start:start+4];canvas=Image.new('RGB',(1480,280*len(subset)), 'white');draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(subset):
            y=i*280;draw.line((0,y,1480,y),fill='#abbccc');draw.text((15,y+8),r['key'],font=small,fill='#1c2c39')
            with Image.open(r['image']) as source:
                im=source.convert('RGB');im.thumbnail((460,210));canvas.paste(im,(15+(460-im.width)//2,y+45+(210-im.height)//2))
            for j,(label,text) in enumerate([('GT (plain)',r['reference']),('base OCR:',r['texts']['ocr']),('base Formula:',r['texts']['formula'])]):
                value=label+' '+text;wrapped='\n'.join(textwrap.wrap(value,95,replace_whitespace=False,drop_whitespace=False))
                draw.multiline_text((495,y+42+j*76),wrapped,font=font,fill='#172b37',spacing=3)
        p=out/('formula-'+str(start//4+1)+'.png');canvas.save(p)
        manifest.append(dict(file=str(p.relative_to(ROOT)),ids=[r['key'] for r in subset]))
    (ROOT/'visual-sample-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps(dict(sheets=len(manifest),cases=len(selected))))
if __name__=='__main__':main()
