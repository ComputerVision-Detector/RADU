"""Deterministic training/held examples, for visual audit only, never relabeling."""
import hashlib,json,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
def main():
    rows=json.load(open(ROOT/'train-rows.json'));held=json.load(open(ROOT/'held-train.json'));selected=[]
    for d in ['mixed','fc_a','hdbpmn']:
        pool=[r for r in rows if r['domain']==d]
        for r in sorted(pool,key=lambda r:hashlib.sha256(('training-audit-v1|'+r['id']).encode()).hexdigest())[:8]:selected.append(dict(r,kind='included'))
    for d in ['mixed','hdbpmn']:
        pool=[r for r in held if r['domain']==d]
        for r in sorted(pool,key=lambda r:hashlib.sha256(('held-audit-v1|'+r['id']).encode()).hexdigest())[:4]:selected.append(dict(r,kind='held'))
    fontpath='/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf';font=ImageFont.truetype(fontpath,17);small=ImageFont.truetype(fontpath,13)
    out=Image.new('RGB',(1800,((len(selected)+2)//3)*190),'#edf2f6');draw=ImageDraw.Draw(out)
    for i,r in enumerate(selected):
        x=(i%3)*600;y=(i//3)*190;draw.rectangle([x+4,y+4,x+596,y+186],fill='white')
        draw.text((x+10,y+7),r['kind']+' '+r['domain']+' '+r['id'][:55],font=small,fill='#18364a')
        im=Image.open(r['image']).convert('RGB');im.thumbnail((575,95));out.paste(im,(x+12,y+30))
        text='GT: '+r['text'];lines=textwrap.wrap(text,width=49)
        draw.multiline_text((x+12,y+130),'\n'.join(lines[:2]),font=font,fill='black',spacing=2)
    out.save(ROOT/'training-audit-preview.jpg',quality=92)
    (ROOT/'training-audit-examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    print('Prepared',len(selected),'deterministic examples; no GT corrections or training exclusions based on model output')
if __name__=='__main__':main()
