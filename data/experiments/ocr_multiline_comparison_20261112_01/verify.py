"""Final independent distance, input/pixel, lock, source and browser verification."""
import asyncio
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import websockets
from multiline import normalize

ROOT=Path(__file__).resolve().parent
REPO=Path('/home/user/Desktop/RADU')
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines() if x.strip()]


def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):current.append(min(prev[j]+1,current[-1]+1,prev[j-1]+(x!=y)))
        prev=current
    return prev[-1]


async def browser_check(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as handle:
        target=next(t for t in json.load(handle) if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=30*1024*1024) as ws:
        counter=0
        async def command(method,params=None):
            nonlocal counter
            counter+=1;identifier=counter
            await ws.send(json.dumps(dict(id=identifier,method=method,params=params or {})))
            while True:
                value=json.loads(await ws.recv())
                if value.get('id')==identifier:
                    if 'error' in value:raise RuntimeError(value['error'])
                    return value.get('result',{})
        async def evaluate(expression):
            value=await command('Runtime.evaluate',dict(expression=expression,returnByValue=True,awaitPromise=True))
            assert 'exceptionDetails' not in value,value
            return value['result'].get('value')
        await command('Page.enable');await command('Runtime.enable')
        await command('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await command('Page.navigate',dict(url=(ROOT/'comparison.html').as_uri()))
        for _ in range(100):
            try:
                if await evaluate("document.readyState==='complete'&&document.querySelectorAll('article').length===13"):break
            except AssertionError:pass
            await asyncio.sleep(.1)
        checks={}
        checks['thirteen_comparison_cases']=await evaluate("document.querySelectorAll('article').length===13")
        shot=await command('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))
        (ROOT/'comparison-preview.png').write_bytes(base64.b64decode(shot['data']))
        checks['all_images_decode']=await evaluate("""(async()=>{document.querySelectorAll('details').forEach(x=>x.open=true);const imgs=[...document.images];imgs.forEach(i=>i.loading='eager');await Promise.all(imgs.map(i=>i.complete?Promise.resolve():new Promise(r=>{i.onload=r;i.onerror=r})));return imgs.length>30&&imgs.every(i=>i.complete&&i.naturalWidth>0)})()""")
        checks['main_table_measured_numbers']=await evaluate("document.body.innerText.includes('15.34%')&&document.body.innerText.includes('32.45%')&&document.body.innerText.includes('15.63%')")
        checks['unscorable_case_explicit']=await evaluate("document.getElementById('E05').innerText.includes('CER=N/A')")
        checks['unresolved_case_fallback_explicit']=await evaluate("document.getElementById('E01').innerText.includes('component_crosses_cut')")
        checks['gains_and_losses_present']=await evaluate("document.body.innerText.includes('오류 감소 상위')&&document.body.innerText.includes('오류 증가 상위')")
        checks['desktop_width']=await evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        await command('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['mobile_width']=await evaluate('document.documentElement.scrollWidth<=innerWidth+1')
        assert all(checks.values()),checks
        return checks


def main():
    t=time.perf_counter();lock=read('source-lock.json')
    source_drift=[p for p,s in lock['sha256'].items() if sha(p)!=s]
    app_drift=[p for p,s in lock['application'].items() if sha(REPO/p)!=s]
    assert not source_drift and not app_drift
    for name,expected in read('test-lock.json').items():assert sha(ROOT/name)==expected,('test lock drift',name)
    for name,expected in read('frozen-manifest.json').items():
        path=ROOT/name if (ROOT/name).is_file() else REPO/name
        assert sha(path)==expected,('pre-inference lock drift',name)
    source_cases={c['id']:c for c in [json.loads(x) for x in (SOURCE/'all-diagnostics.jsonl').read_text().splitlines()]}
    results=rows('test-case-results.jsonl');assert len(results)==9401
    assert all(c['texts']['A']==source_cases[c['id']]['lora'] for c in results)
    assert all(c['original_reference']==source_cases[c['id']].get('reference') for c in results)
    sums=defaultdict(lambda:defaultdict(int));dp_checked=0
    for c in results+rows('validation-case-results.jsonl'):
        for m in ['A','B','C']:
            if c['scores'][m] is None:continue
            expected=distance(normalize(c['evaluation_reference']),normalize(c['texts'][m]))
            assert expected==c['scores'][m]['errors'],(c['id'],m)
            dp_checked+=1
            if c['scope'] in ['gt','mixed']:
                sums[c['dataset']][m]+=expected
        if c['segmentation']['rows']==1:assert c['texts']['A']==c['texts']['B']==c['texts']['C']
    assert {ds:v['A'] for ds,v in sums.items()}=={'fc_a':1198,'hdbpmn':4424,'mixed':675}
    test_eval=read('test-evaluation.json')
    for ds,values in sums.items():
        for m,value in values.items():assert test_eval['groups'][ds]['native_all'][m]['errors']==value
    pixel_checks=0
    for c in read('cases.json'):
        if c['segmentation']['rows']==1:continue
        with Image.open(c['crop_path']) as im:original=np.array(im.convert('RGB'))
        parts=[]
        for key in c['variants']['B']:
            p=c['image_index'][key];assert sha(p)==key
            with Image.open(p) as im:parts.append(np.array(im.convert('RGB')))
        assert np.array_equal(np.concatenate(parts,axis=0),original),c['id']
        for key in c['variants']['C']:assert sha(c['image_index'][key])==key
        pixel_checks+=1
    assert pixel_checks==799
    for phase in ['validation','test']:
        runtime=read(phase+'-runtime.json');assert runtime['failures']==0 and runtime['trainable_parameters']==0
        assert len(rows(phase+'.predictions.jsonl'))==runtime['jobs']
        assert all(set(j)=={'job_id','image','crop_sha256','phase'} for j in rows(phase+'-model-inputs.jsonl'))
    assert len(read('sentinel-results.json'))==8 and all(v['matches'] for v in read('sentinel-results.json'))
    assert read('validation-decision.json')['selected'] is None
    assert read('adoption-decision.json')['criteria_passed'] is False
    profile=Path(tempfile.mkdtemp(prefix='verify-chrome-',dir=ROOT))
    with (ROOT/'browser.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--no-sandbox','--disable-gpu',
          '--disable-background-networking','--no-first-run','--no-default-browser-check',
          '--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log)
        try:
            for _ in range(100):
                path=profile/'DevToolsActivePort'
                if path.exists():break
                time.sleep(.1)
            checks=asyncio.run(browser_check(int(path.read_text().splitlines()[0])))
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            shutil.rmtree(profile)
    result=dict(source_files_checked=len(lock['sha256']),source_drift=source_drift,
       application_files_checked=len(lock['application']),application_drift=app_drift,
       all_cached_test_A_outputs_unchanged=True,all_original_reference_fields_unchanged=True,
       independent_DP_case_method_checks=dp_checked,lossless_strip_pixel_checks=pixel_checks,
       sentinels_matched=8,neural_failures=0,new_optimizer_steps=0,gt_edits=0,app_edits=0,
       browser_checks=checks,wall_seconds=round(time.perf_counter()-t,2))
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
