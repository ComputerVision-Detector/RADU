"""Actual RADU UI -> HTTP -> GPU OCR -> saved document, no model mocks."""
import asyncio,base64,hashlib,json,os,pathlib,shutil,signal,subprocess,tempfile,time,urllib.request,urllib.parse
import websockets
ROOT=pathlib.Path('/home/data/radu_cv_final_20261114_01');REPO=pathlib.Path('/home/user/Desktop/RADU');URL='http://100.116.246.125:8860'
PARENT='ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5'
ENGLISH='9e786e53c6502c8a37f90b4614c1d568a90d8beda164968fc7f48cd4130b0f05'
def write(name,x):(ROOT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
async def check(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as f:target=next(t for t in json.load(f) if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=40*1024*1024) as ws:
        seq=0;errors=[];requests={};responses={};finished=set()
        def event(r):
            m=r.get('method');p=r.get('params',{})
            if m=='Runtime.exceptionThrown':errors.append(p['exceptionDetails'])
            elif m=='Network.requestWillBeSent':requests[p['requestId']]=p['request']
            elif m=='Network.responseReceived':responses[p['requestId']]=p['response']
            elif m=='Network.loadingFinished':finished.add(p['requestId'])
        async def cmd(m,p=None):
            nonlocal seq
            seq+=1;i=seq;await ws.send(json.dumps(dict(id=i,method=m,params=p or {})))
            while True:
                r=json.loads(await ws.recv());event(r)
                if r.get('id')==i:
                    assert 'error' not in r,r;return r.get('result',{})
        async def js(s):
            r=await cmd('Runtime.evaluate',dict(expression=s,awaitPromise=True,returnByValue=True));assert 'exceptionDetails' not in r,r
            return r['result'].get('value')
        async def wait_js(s,seconds=15):
            start=time.perf_counter()
            while time.perf_counter()-start<seconds:
                if await js(s):return
                await asyncio.sleep(.1)
            raise RuntimeError('UI wait timed out: '+s)
        async def shot(name):
            r=await cmd('Page.captureScreenshot',dict(format='png'));(ROOT/name).write_bytes(base64.b64decode(r['data']))
        async def wait_response(fragment,previous,seconds=180):
            start=time.perf_counter()
            while time.perf_counter()-start<seconds:
                result=await js("(()=>{const a=(window.__cvQaResponses||[]).find(x=>!x.used&&x.url.includes("+json.dumps(fragment)+"));if(a)a.used=true;return a||null})()")
                if result:
                    rid='qa-'+str(seq);requests[rid]=dict(url=result['url'],method='POST');responses[rid]=dict(status=result['status'])
                    if '/api/analyze?' in fragment and result['status']==200:
                        with urllib.request.urlopen(URL+'/api/sessions/'+result['session_id']) as f:doc=json.load(f)
                        assert doc['ocr']['engine']==result['engine'];return rid,doc
                    return rid,result['payload']
                await asyncio.sleep(.15)
            raise RuntimeError('HTTP result timeout: '+fragment)
        await cmd('Page.enable');await cmd('Runtime.enable');await cmd('Network.enable')
        await cmd('Page.addScriptToEvaluateOnNewDocument',dict(source="""
try{localStorage.clear()}catch(e){}
window.__cvQaResponses=[];const cvOriginalFetch=window.fetch;
window.fetch=async function(...args){const response=await cvOriginalFetch.apply(this,args);const url=new URL(String(args[0]),location.href).href;
if(url.includes('/api/analyze?')||url.endsWith('/api/save')){response.clone().json().then(data=>{window.__cvQaResponses.push({url,status:response.status,session_id:data.session_id,engine:data.ocr?.engine,payload:url.endsWith('/api/save')||!response.ok?data:null})})}
return response;};
"""))
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=URL));await wait_js("!!document.querySelector('#analyze')?.onclick")
        checks={}
        checks['auto_default']=await js("document.querySelector('#ocr-engine').value==='paddleocrvl16routed'")
        checks['GPU0_default']=await js("document.querySelector('#device').value==='gpu:0'&&[...document.querySelector('#device').options].filter(o=>!o.disabled).map(o=>o.value).join()==='gpu:0'")
        checks['two_final_modes_named']=await js("[...document.querySelector('#ocr-engine').options].some(o=>o.value==='paddleocrvl16lora'&&o.textContent.includes('한국어 전용'))")
        checks['legacy_ids_and_no_diagnostic_modes']=await js("JSON.stringify([...document.querySelector('#ocr-engine').options].map(o=>o.value).sort())===JSON.stringify(['paddleocrvl16routed','paddleocrvl16lora','none','paddleocrv6','paddleocrvl16','clova'].sort())")
        await shot('web-auto-default.png')
        await js("document.querySelector('#ocr-engine').value='paddleocrv6';document.querySelector('#ocr-engine').dispatchEvent(new Event('change'))")
        checks['legacy_CPU_restored']=await js("document.querySelector('#device').value==='cpu'&&[...document.querySelector('#device').options].every(o=>!o.disabled)")
        await js("document.querySelector('#device').value='gpu:1';document.querySelector('#ocr-engine').value='paddleocrvl16lora';document.querySelector('#ocr-engine').dispatchEvent(new Event('change'))")
        checks['Korean_pins_GPU0']=await js("document.querySelector('#device').value==='gpu:0'")
        await js("document.querySelector('#ocr-engine').value='none';document.querySelector('#ocr-engine').dispatchEvent(new Event('change'))")
        checks['legacy_GPU1_restored']=await js("document.querySelector('#device').value==='gpu:1'")
        assert all(checks.values()),checks;write('browser-selector-checks.json',checks)
        inputs=json.loads((REPO/'data/experiments/ocr_radu_dual_route_20261113_01/pipeline-smoke-inputs.json').read_text())[:2]
        (ROOT/'http-results').mkdir(exist_ok=True);records=[]
        for case in inputs:
            for mode in ['auto','korean']:
                gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
                assert all('gnome-remote-desktop' in l for l in gpu.splitlines() if l.strip()),gpu
                source=pathlib.Path(case['image']);assert hashlib.sha256(source.read_bytes()).hexdigest()==case['sha256']
                recovered=case['kind']=='korean' and mode=='auto'
                recovered_id='4fbca32741e649d1831677ad4298f0f1'
                await cmd('Page.navigate',dict(url=URL+('?session='+recovered_id if recovered else '')));await wait_js("!!document.querySelector('#analyze')?.onclick")
                engine='paddleocrvl16routed' if mode=='auto' else 'paddleocrvl16lora'
                await js("document.querySelector('#ocr-engine').value="+json.dumps(engine)+";document.querySelector('#ocr-engine').dispatchEvent(new Event('change'))")
                assert await js("document.querySelector('#device').value==='gpu:0'")
                if recovered:
                    await wait_js("Number(document.querySelector('#count-text').textContent)===83")
                    with urllib.request.urlopen(URL+'/api/sessions/'+recovered_id) as f:doc=json.load(f)
                    log=(ROOT/'first-request-server.log').read_text();assert 'ocr_success session='+recovered_id in log and 'POST /api/analyze?ocr_engine=paddleocrvl16routed&device=gpu%3A0 HTTP/1.1" 200 OK' in log
                    rid='recovered-first-request';requests[rid]=dict(url=URL+'/api/analyze?ocr_engine=paddleocrvl16routed&device=gpu%3A0',method='POST');responses[rid]=dict(status=200);elapsed=None
                else:
                    dom=await cmd('DOM.getDocument');node=await cmd('DOM.querySelector',dict(nodeId=dom['root']['nodeId'],selector='#image-file'))
                    await cmd('DOM.setFileInputFiles',dict(nodeId=node['nodeId'],files=[str(source)]));await wait_js("document.querySelector('#upload-name').textContent.includes("+json.dumps(source.name)+")")
                    previous=set(finished);start=time.perf_counter();await js("document.querySelector('#analyze').click()")
                    rid,doc=await wait_response('/api/analyze?',previous);elapsed=time.perf_counter()-start
                stem=case['kind']+'-'+mode;write('http-results/'+stem+'.json',doc)
                assert responses[rid]['status']==200,(responses[rid],doc)
                assert doc.get('ocr') and not any(w['code']=='ocr_unavailable' for w in doc['warnings']),doc.get('warnings')
                assert doc['ocr']['engine']==engine
                query=urllib.parse.parse_qs(urllib.parse.urlparse(requests[rid]['url']).query);assert query==dict(ocr_engine=[engine],device=['gpu:0']),query
                meta=doc['ocr']['metadata'];assert meta['adapter_sha256']==PARENT
                if mode=='auto':
                    assert meta['parent_adapter_sha256']==PARENT and meta['english_adapter_sha256']==ENGLISH
                    assert meta['deployment_release']=='radu-cv-final-2026-11-14'
                    assert meta['route_counts']['diagram']>0 and sum(meta['route_counts'].values())==len(doc['ocr']['lines'])
                else:
                    assert meta['binding_sha256']=='73c19d2ffe91db34a84427174a9bb0a3356f629e147cdab0ca4b4cdbaf213c55'
                    assert not any(r.get('ocr_route')=='diagram' for r in doc['ocr']['lines'])
                text_elements=[e for e in doc['elements'] if e.get('source')==engine];assert len(text_elements)==len(doc['ocr']['lines'])
                await wait_js("!document.querySelector('#busy-overlay')&&!document.querySelector('#analyze').disabled")
                assert await js("Number(document.querySelector('#count-text').textContent)")==sum(e['type']=='Text' for e in doc['elements'])
                await shot(stem+'.png')
                old_finished=set(finished);await js("document.querySelector('#save').click()")
                save_id,saved=await wait_response('/api/save',old_finished,20);assert responses[save_id]['status']==200,(responses[save_id],saved)
                with urllib.request.urlopen(URL+'/api/sessions/'+saved['session_id']) as f:reopened=json.load(f)
                assert reopened['ocr']==doc['ocr'];assert [e.get('text') for e in reopened['elements'] if e.get('source')==engine]==[e.get('text') for e in text_elements]
                records.append(dict(kind=case['kind'],page_id=case['page_id'],mode=mode,engine=engine,request_url=requests[rid]['url'],http_status=responses[rid]['status'],session_id=saved['session_id'],boxes=len(doc['ocr']['lines']),Text_elements=len(text_elements),relations=len(doc['relations']),ui_wall_seconds=elapsed,recovered_initial_UI_request=recovered,route_counts=meta.get('route_counts'),adapter_sha256=meta['adapter_sha256'],saved_and_reopened=True,document='http-results/'+stem+'.json'))
                write('web-e2e-progress.json',records);print(json.dumps(records[-1],ensure_ascii=False),flush=True)
        for kind in [r['kind'] for r in inputs]:
            pair=[r for r in records if r['kind']==kind];a=json.loads((ROOT/pair[0]['document']).read_text());b=json.loads((ROOT/pair[1]['document']).read_text());assert [r['bbox'] for r in a['ocr']['lines']]==[r['bbox'] for r in b['ocr']['lines']]
        checks['real_UI_HTTP_GPU_requests']=len(records)==4;checks['save_and_reopen']=all(r['saved_and_reopened'] for r in records);checks['same_detector_crop_order']=True;checks['no_JS_exceptions']=not errors
        assert all(checks.values()),(checks,errors);write('web-e2e.json',dict(checks=checks,records=records,JS_errors=errors));return checks
def main():
    profile=pathlib.Path(tempfile.mkdtemp(prefix='browser-',dir=ROOT))
    with (ROOT/'browser.log').open('w') as log:
        proc=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking','--no-first-run','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log,start_new_session=True)
        try:
            for _ in range(100):
                active=profile/'DevToolsActivePort'
                if active.exists():break
                time.sleep(.1)
            result=asyncio.run(check(int(active.read_text().splitlines()[0])));print(json.dumps(result))
        finally:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            for attempt in range(20):
                try:shutil.rmtree(profile);break
                except FileNotFoundError:break
                except OSError:
                    if attempt==19:raise
                    time.sleep(.1)
if __name__=='__main__':main()
