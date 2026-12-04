"""Final source/GT/lock/pixel/independent-score/browser verification; no model calls."""
import asyncio,base64,hashlib,json,shutil,subprocess,tempfile,time,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
import websockets
from line_extract import propose
from prepare_variants import pack

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
PREVIOUS=ROOT.parent/'ocr_multiline_comparison_20261112_01'


def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines() if x.strip()]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def normalize(x):
    import re,unicodedata
    return re.sub(r'\s+',' ',unicodedata.normalize('NFC',x)).strip()


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]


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
            v=await cmd('Runtime.evaluate',dict(expression=expression,awaitPromise=True,returnByValue=True))
            assert 'exceptionDetails' not in v,v
            return v['result'].get('value')
        await cmd('Page.enable');await cmd('Runtime.enable')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=(ROOT/'comparison.html').as_uri()))
        for _ in range(100):
            try:
                if await js("document.readyState==='complete'&&document.querySelectorAll('article').length===8"):break
            except AssertionError:pass
            await asyncio.sleep(.1)
        checks={}
        checks['eight_cases_rendered']=await js("document.querySelectorAll('article').length===8")
        shot=await cmd('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))
        (ROOT/'comparison-preview.png').write_bytes(base64.b64decode(shot['data']))
        checks['all_images_decode']=await js("""(async()=>{const imgs=[...document.images];imgs.forEach(i=>i.loading='eager');await Promise.all(imgs.map(i=>i.complete?Promise.resolve():new Promise(r=>{i.onload=r;i.onerror=r})));return imgs.length>=24&&imgs.every(i=>i.complete&&i.naturalWidth>0)})()""")
        checks['i0_recovery_visible']=await js("document.getElementById('E01').innerText.includes('i = 0 swapped = false')")
        checks['until_unresolved_visible']=await js("document.getElementById('E02').innerText.includes('one_text_level')&&document.getElementById('E02').innerText.includes('미해결')")
        checks['validation_whole_and_clean_visible']=await js("document.body.innerText.includes('993→1034')&&document.body.innerText.includes('Validation · 전체297개')")
        checks['no_gt_case_na_visible']=await js("document.getElementById('E02').innerText.includes('CER=N/A')")
        checks['desktop_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['mobile_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        assert all(checks.values()),checks
        return checks


def main():
    started=time.perf_counter();lock=read('source-lock.json')
    drift=[p for p,s in lock['sha256'].items() if sha(p)!=s]
    app=[p for p,s in lock['application'].items() if sha(REPO/p)!=s]
    detector=[p for p,s in lock['detector_files'].items() if sha(p)!=s]
    assert not drift and not app and not detector
    for name in ['selection-lock.json','test-lock.json']:
        for path,expected in read(name).items():assert sha(ROOT/path)==expected,(name,path)
    for path,expected in read('analysis-helper-lock.json').items():assert sha(path)==expected
    original={c['id']:c for c in read('corpus-source.json')}
    prediction_cache=read('prediction-cache.json')
    for phase in ['validation','test']:
        for r in rows(phase+'.predictions.jsonl'):prediction_cache[r['job_id']]=r
    score_checks=0;pixel_checks=0;proposal_checks=0
    for phase in ['validation','test']:
        detections={(d['job_id'],d['scale']):d for d in rows(phase+'-detections.jsonl')}
        old={c['id']:c for c in [json.loads(x) for x in (PREVIOUS/(phase+'-case-results.jsonl')).read_text().splitlines()]}
        prepared={c['id']:c for c in read(phase+'-cases.json')}
        result=rows(phase+'-case-results.jsonl')
        assert len(result)==(297 if phase=='validation' else 9401)
        for c in result:
            for field in ['id','phase','dataset','page_id','region_id','scope','scope_kind','unit','bbox','coordinate_space',
                          'source_image','source_sha256','crop_path','crop_sha256','original_reference','evaluation_reference','scope_risks','scope_clean','word_targets']:
                assert c[field]==original[c['id']][field],(c['id'],field)
            assert c['texts']['A']==old[c['id']]['texts']['A']
            if phase=='test':
                for method,source in [('OLD_B','B'),('OLD_C','C')]:assert c['texts'][method]==old[c['id']]['texts'][source]
            for method,value in c['scores'].items():
                if c['evaluation_reference'] is None:assert value is None;continue
                reference=normalize(c['evaluation_reference']);hypothesis=normalize(c['texts'][method])
                assert distance(reference,hypothesis)==value['errors'],(c['id'],method)
                assert value['reference_chars']==len(reference) and value['exact']==(reference==hypothesis)
                score_checks+=1
            with Image.open(c['crop_path']) as im:rgb=np.array(im.convert('RGB'))
            for scale,p in c['plans'].items():
                assert propose(rgb,detections[c['crop_sha256'],int(scale)])==p,(c['id'],scale)
                proposal_checks+=1
            for method,keys in c['variants'].items():
                parts=[prediction_cache[key] for key in keys]
                assert '\n'.join(p['text'] for p in parts)==c['texts'][method]
                if keys==c['variants']['A']:continue
                config=read('validation-preparation.json')['candidates'][method] if phase=='validation' else read('validation-decision.json')['chosen_new']
                p=c['plans'][str(config['scale'])]
                crops=[rgb[b[1]:b[3],b[0]:b[2]].copy() for b in p['boxes']]
                if config['mode']=='packed':
                    border=np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]])
                    crops=[pack(crops,np.median(border,axis=0).astype('uint8'))]
                assert len(crops)==len(keys)
                for crop,key in zip(crops,keys):
                    path=c['image_index'][key];assert sha(path)==key
                    with Image.open(path) as im:assert np.array_equal(crop,np.array(im.convert('RGB')))
                    pixel_checks+=1
        for job_file in [phase+'-detector-inputs.jsonl',phase+'-model-inputs.jsonl']:
            assert all(set(j)=={'job_id','image','crop_sha256','phase'} for j in rows(job_file))
        runtime=read(phase+'-runtime.json');assert runtime['failures']==0 and runtime['trainable_parameters']==0 and runtime['optimizer_steps']==0
        assert len(rows(phase+'.predictions.jsonl'))==runtime['jobs']
        assert read(phase+'-detector-runtime.json')['failures']==0
    raw=read('test-evaluation.raw.json');final=read('test-evaluation.json')
    raw['methods']['OLD_B']['interventions']=772;raw['methods']['OLD_C']['interventions']=772
    assert raw==final,'Unexpected post-test score change'
    assert sum(r['matches'] for r in read('sentinel-results.json'))==8
    anchors=read('anchor-results.json');assert anchors['i=0']['expected_content_present'] is True and anchors['until in time']['expected_content_present'] is False
    assert not read('adoption-decision.json')['adopt']
    profile=Path(tempfile.mkdtemp(prefix='review-browser-',dir=ROOT))
    with (ROOT/'browser.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking',
             '--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log)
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
    result=dict(source_files_checked=len(lock['sha256']),source_drift=drift,application_files_checked=len(lock['application']),application_drift=app,
        detector_file_drift=detector,all_GT_scope_original_fields_unchanged=True,independent_score_checks=score_checks,
        image_only_proposals_reproduced=proposal_checks,derived_input_pixel_checks=pixel_checks,sentinels_matched=8,
        all_selection_and_inference_locks_match=True,new_optimizer_steps=0,gt_edits=0,app_edits=0,
        browser_checks=checks,wall_seconds=round(time.perf_counter()-started,3))
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
