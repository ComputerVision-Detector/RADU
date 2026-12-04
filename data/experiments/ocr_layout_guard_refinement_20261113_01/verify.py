"""No neural calls. Independently verify original state, locks, pixels and CER."""
import asyncio,base64,hashlib,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import websockets
from layout import propose
from prepare_variants import pack
ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
PREVIOUS=ROOT.parent/'ocr_textline_refinement_20261112_01'
FIELDS=['id','phase','dataset','page_id','region_id','scope','scope_kind','unit','bbox','coordinate_space','source_image','source_sha256','crop_path','crop_sha256','original_reference','evaluation_reference','scope_risks','scope_clean','word_targets']
def read(n):return json.load(open(ROOT/n))
def rows(n):return [json.loads(l) for l in open(ROOT/n)]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def norm(x):
    import re,unicodedata
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()
def dist(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(prev[j]+1,cur[-1]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]
async def browser(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as f:target=next(t for t in json.load(f) if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=30*1024*1024) as ws:
        counter=0
        async def cmd(method,params=None):
            nonlocal counter
            counter+=1;identifier=counter;await ws.send(json.dumps(dict(id=identifier,method=method,params=params or {})))
            while True:
                response=json.loads(await ws.recv())
                if response.get('id')==identifier:
                    assert 'error' not in response,response
                    return response.get('result',{})
        async def js(expression):
            v=await cmd('Runtime.evaluate',dict(expression=expression,awaitPromise=True,returnByValue=True));assert 'exceptionDetails' not in v,v
            return v['result'].get('value')
        await cmd('Page.enable');await cmd('Runtime.enable')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=(ROOT/'comparison.html').as_uri()))
        expected=len(read('examples.json'))
        for _ in range(100):
            if await js(f"document.readyState==='complete'&&document.querySelectorAll('article').length==={expected}"):break
            await asyncio.sleep(.1)
        checks=dict(all_cases_rendered=await js(f"document.querySelectorAll('article').length==={expected}"))
        checks['images_decoded']=await js("(async()=>{const a=[...document.images];await Promise.all(a.map(i=>i.complete?Promise.resolve():new Promise(r=>{i.onload=r;i.onerror=r})));return a.length>=30&&a.every(i=>i.complete&&i.naturalWidth>0)})()")
        checks['i0_failure_visible']=await js("document.getElementById('E01').innerText.includes('유지 실패')&&document.getElementById('E01').innerText.includes('i = 0 swapped = false')")
        checks['until_failure_na_visible']=await js("document.getElementById('E02').innerText.includes('복구 실패')&&document.getElementById('E02').innerText.includes('CER=N/A')")
        checks['all_domains_visible']=await js("['FC-A','hdBPMN','한글·혼합','Validation','Test'].every(t=>document.body.innerText.includes(t))")
        checks['desktop_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        shot=await cmd('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False));(ROOT/'comparison-preview.png').write_bytes(base64.b64decode(shot['data']))
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['mobile_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        assert all(checks.values()),checks
        return checks
def main():
    started=time.perf_counter();lock=read('source-lock.json')
    for key in ['sha256','application','detector_files']:
        for path,expected in lock[key].items():assert sha(REPO/path if key=='application' else path)==expected,(key,path)
    for name in ['selection-lock.json','test-lock.json']:
        for path,expected in read(name).items():assert sha(ROOT/path)==expected,(name,path)
    for path,expected in read('analysis-helper-lock.json').items():assert sha(path)==expected
    original={c['id']:c for c in read('corpus-source.json')};previous={c['id']:c for c in json.load(open(PREVIOUS/'corpus-source.json'))}
    for key,old in previous.items():
        for f in FIELDS:assert original[key][f]==old[f],(key,f)
    selected=read('public-validation-pages.json');testpages={c['page_id'] for c in original.values() if c['phase']=='test'};testhash={c['source_sha256'] for c in original.values() if c['phase']=='test'}
    assert not (testpages&{p['id'] for p in selected}) and not (testhash&{p['source_sha256'] for p in selected})
    # Recompare added native texts and coordinates to raw annotations.
    import xml.etree.ElementTree as ET
    import math
    nativechecked=0
    for page in selected:
        ann=Path(page['annotation_file']);raw={}
        if page['dataset']=='fc_a':
            doc=json.load(open(ann));iid=next(x['id'] for x in doc['images'] if x['file_name']==Path(page['image']).name)
            for r in doc['annotations']:
                if r['image_id']==iid and r.get('category')=='text':
                    x,y,w,h=r['bbox'];raw['gt-'+str(r['id'])]=(r.get('text'),[x,y,x+w,y+h])
        else:
            for i,r in enumerate(ET.parse(ann).getroot().findall('object')):
                b=r.find('bndbox');raw['gt-'+str(i)]=(r.findtext('name'),[float(b.findtext(k)) for k in ['xmin','ymin','xmax','ymax']])
        for r in page['gt']:
            text,b=raw[r['region_id']];b=[max(0,math.floor(b[0])),max(0,math.floor(b[1])),min(page['width'],math.ceil(b[2])),min(page['height'],math.ceil(b[3]))]
            assert r['text']==text and r['bbox']==b
            c=original['public_validation_gt|'+page['id']+'|'+r['region_id']];assert c['original_reference']==text==c['evaluation_reference'];nativechecked+=1
    cache=read('prediction-cache.json')
    for phase in ['validation','test']:
        for r in rows(phase+'.predictions.jsonl'):cache[r['job_id']]=r
    scores=pixels=proposals=protected=0
    for phase in ['validation','test']:
        detections={(d['job_id'],d['scale']):d for d in rows(phase+'-detections.jsonl')};results=rows(phase+'-case-results.jsonl')
        assert len(results)==(1856 if phase=='validation' else 9401)
        old={c['id']:c for c in [json.loads(l) for l in open(PREVIOUS/(phase+'-case-results.jsonl'))]}
        for c in results:
            for f in FIELDS:assert c[f]==original[c['id']][f],(c['id'],f)
            if c['id'] in old:assert c['texts']['A']==old[c['id']]['texts']['A']
            if phase=='test':assert c['texts']['PREV']==old[c['id']]['texts']['NEW']
            for method,s in c['scores'].items():
                if c['evaluation_reference'] is None:assert s is None;continue
                ref=norm(c['evaluation_reference']);hyp=norm(c['texts'][method]);assert s['errors']==dist(ref,hyp) and s['reference_chars']==len(ref) and s['exact']==(ref==hyp);scores+=1
            rgb=np.array(Image.open(c['crop_path']).convert('RGB'));assert sha(c['crop_path'])==c['crop_sha256']
            for scale,plan in c['plans'].items():assert propose(rgb,detections[c['crop_sha256'],int(scale)])==plan;proposals+=1
            for m,keys in c['variants'].items():
                assert c['texts'][m]=='\n'.join(cache[key]['text'] for key in keys)
                if c['plans']['2']['math_guard']['protected']:assert keys==c['variants']['A'] and c['texts'][m]==c['texts']['A'];protected+=1
                if keys==c['variants']['A']:continue
                cfg=read('validation-preparation.json')['candidates'][m] if phase=='validation' else read('validation-decision.json')['chosen_new']
                parts=[rgb[b[1]:b[3],b[0]:b[2]].copy() for b in c['plans'][str(cfg['scale'])]['boxes']]
                if cfg['mode']=='packed':
                    border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]);parts=[pack(parts,np.median(border,axis=0).astype('uint8'))]
                assert len(parts)==len(keys)
                for part,key in zip(parts,keys):
                    path=c['image_index'][key];assert sha(path)==key and np.array_equal(part,np.array(Image.open(path).convert('RGB')));pixels+=1
        for jobfile in [phase+'-detector-inputs.jsonl',phase+'-model-inputs.jsonl']:assert all(set(j)=={'job_id','image','crop_sha256','phase'} for j in rows(jobfile))
        r=read(phase+'-runtime.json');assert r['failures']==0 and r['trainable_parameters']==0 and r['optimizer_steps']==0 and len(rows(phase+'.predictions.jsonl'))==r['jobs']
        assert read(phase+'-detector-runtime.json')['failures']==0
    assert read('test-detector-runtime.json')['actual_calls']==0
    assert sum(r['matches'] for r in read('sentinel-results.json'))==8
    # Frozen eval checks content only. Audit actual intervention separately without altering it.
    anchors=read('anchor-results.json');audit={}
    for label,v in anchors.items():
        actual_split=v['intervention'] and v['plans']['2']['action']=='split' and len(v['plans']['2']['boxes'])>=2
        audit[label]=dict(content_present=v['expected_content_present'],actual_split=actual_split,passes_both=bool(actual_split and v['expected_content_present']),
            note='Separate-region geometry is necessary, but alone cannot prove correct phrase ownership/order. Both current cases fail even this necessary check.')
        assert not v['expected_content_present'] and not actual_split
    (ROOT/'anchor-separation-audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    assert not read('adoption-decision.json')['adopt']
    profile=Path(tempfile.mkdtemp(prefix='verify-browser-',dir=ROOT))
    with (ROOT/'browser.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log)
        try:
            for _ in range(100):
                active=profile/'DevToolsActivePort'
                if active.exists():break
                time.sleep(.1)
            checks=asyncio.run(browser(int(active.read_text().splitlines()[0])))
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            shutil.rmtree(profile)
    result=dict(source_files_checked=len(lock['sha256']),application_files_checked=len(lock['application']),detector_files_checked=len(lock['detector_files']),all_original_hashes_match=True,
        original_corpus_GT_scope_preserved=len(previous),added_native_GT_rechecked=nativechecked,selection_and_test_locks_match=True,
        independently_recomputed_scores=scores,reproduced_image_only_proposals=proposals,derived_pixel_checks=pixels,protected_variant_equal_A_checks=protected,
        validation_test_overlap=0,sentinel_matches=8,optimizer_steps=0,GT_edits=0,application_edits=0,browser=checks,seconds=time.perf_counter()-started)
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
