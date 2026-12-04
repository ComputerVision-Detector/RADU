"""CPU render of saved geometry only; no detector or OCR calls."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def intersect(a,b):return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def main():
    queue={c['review_id']:c for c in json.loads((SOURCE/'review-queue.json').read_text())}
    all_cases=[json.loads(line) for line in (SOURCE/'all-diagnostics.jsonl').read_text().splitlines()]
    (ROOT/'assets').mkdir(exist_ok=True)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    evidence=[]
    for rid in ['R002','R031','R032']:
        c=queue[rid];gtbox=c['gt_items'][0]['bbox']
        dets=[d for d in all_cases if d['page_id']==c['page_id'] and d['scope']=='det' and area(intersect(gtbox,d['bbox']))]
        assert sha(c['source_image'])==c['source_sha256']
        with Image.open(c['source_image']) as original:
            rectangles=[gtbox]+[d['bbox'] for d in dets]
            roi=[max(0,min(b[0] for b in rectangles)-24),max(0,min(b[1] for b in rectangles)-25),
                 min(original.width,max(b[2] for b in rectangles)+24),min(original.height,max(b[3] for b in rectangles)+25)]
            context=original.crop(roi).convert('RGB');draw=ImageDraw.Draw(context)
            def rectangle(box,color,label):
                b=[box[0]-roi[0],box[1]-roi[1],box[2]-roi[0],box[3]-roi[1]]
                draw.rectangle(b,outline=color,width=2)
                draw.text((b[0],max(0,b[1]-16)),label,fill=color,font=font,stroke_width=1,stroke_fill='white')
            rectangle(gtbox,'#cb233b','GT')
            info=[]
            for d in dets:
                rectangle(d['bbox'],'#116ad8',d['region_id'].replace('det-','D'))
                path=ROOT/'assets'/f'{rid}-{d["region_id"]}.png'
                original.crop(d['bbox']).save(path)
                assert sha(path)==d['crop_sha256'],('Saved detection crop byte mismatch',rid,d['region_id'])
                info.append({k:d.get(k) for k in ['id','region_id','bbox','base','lora','crop_sha256']})
                info[-1].update(asset=str(path.relative_to(ROOT)),coverage_of_full_gt=area(intersect(gtbox,d['bbox']))/area(gtbox),byte_exact=True)
            context.resize((context.width*3,context.height*3)).save(ROOT/'assets'/f'{rid}-actual-detections.png')
        evidence.append(dict(review_id=rid,page_id=c['page_id'],gt_bbox=gtbox,detections=info,
                overlay=f'assets/{rid}-actual-detections.png',legend='red: GT region; blue: actual saved detections; display 3x'))
    pid='hf-0013';path=SOURCE/'reconstructed/hf-0013-input.png'
    with Image.open(path) as original:
        canvas=original.convert('RGB');draw=ImageDraw.Draw(canvas)
        font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',34)
        for c in all_cases:
            if c['page_id']!=pid:continue
            if c['scope']=='appdet':
                b=c['bbox'];draw.rectangle(b,outline='#116ad8',width=4)
                draw.text((b[2]+10,b[1]),'D'+c['region_id'][4:],font=font,fill='#116ad8',stroke_width=2,stroke_fill='white')
            elif c['scope']=='mixed':
                b=c['detector_association']['mapped_bbox'];draw.rectangle(b,outline='#cb233b',width=3)
                draw.text((max(0,b[0]-120),b[1]),'G'+str(c['order']),font=font,fill='#cb233b',stroke_width=2,stroke_fill='white')
        canvas.thumbnail((1500,2100));canvas.save(ROOT/'assets/hf-0013-order-map.png')
    (ROOT/'geometry-evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print('Rendered saved detections',sum(len(x['detections']) for x in evidence),'and one page order map; model calls=0')


if __name__=='__main__':main()
