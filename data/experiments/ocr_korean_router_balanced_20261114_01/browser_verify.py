"""Headless full-case filtering, inputs/outputs, formula separation and layout QA."""
import asyncio,base64,json,os,pathlib,shutil,signal,subprocess,tempfile,time,urllib.request
import websockets
ROOT=pathlib.Path('/home/user/Desktop/RADU/data/experiments/ocr_korean_router_balanced_20261114_01')
async def check(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as f:target=next(t for t in json.load(f) if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=30*1024*1024) as ws:
        counter=0;errors=[]
        async def cmd(method,params=None):
            nonlocal counter
            counter+=1;i=counter;await ws.send(json.dumps(dict(id=i,method=method,params=params or {})))
            while True:
                r=json.loads(await ws.recv())
                if r.get('method')=='Runtime.exceptionThrown':errors.append(r['params']['exceptionDetails'].get('text'))
                if r.get('id')==i:
                    assert 'error' not in r,r
                    return r.get('result',{})
        async def js(x):
            r=await cmd('Runtime.evaluate',dict(expression=x,awaitPromise=True,returnByValue=True));assert 'exceptionDetails' not in r,r
            return r['result'].get('value')
        async def wait_loaded():
            for _ in range(150):
                if await js("el('crop').complete&&el('crop').naturalWidth>0&&el('source').dataset.ready==='1'"):return
                await asyncio.sleep(.1)
            raise RuntimeError('crop/source asset did not load')
        async def shot(name):
            await wait_loaded();r=await cmd('Page.captureScreenshot',dict(format='png'));(ROOT/name).write_bytes(base64.b64decode(r['data']))
        await cmd('Page.enable');await cmd('Runtime.enable');await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=(ROOT/'comparison.html').as_uri()))
        for _ in range(150):
            if await js('window.RADU_READY===true'):break
            await asyncio.sleep(.1)
        checks=dict(test_all_cases=await js("filtered.length===9401&&el('cases').children.length===50"))
        await shot('comparison-overview.png')
        await js("el('next').click()")
        checks['pagination']=await js('offset===50&&el("cases").children.length===50')
        await js("el('scope').value='native';el('domain').value='mixed';filter()")
        checks['mixed_native_denominator']=await js('filtered.length===235')
        await js("show(filtered.find(c=>/[가-힣]/.test(c.gt))||filtered[0]);el('detail').scrollIntoView()")
        await shot('comparison-case.png')
        checks['four_outputs']=await js("el('outputs').children.length===4&&el('gt').innerText===selected.gt")
        await js("el('query').value='__no_case_20261113__';filter()")
        checks['empty_search_clears_detail']=await js("filtered.length===0&&el('detail').querySelector('.detail-body').style.display==='none'")
        await js("el('query').value='';el('scope').value='detected';el('domain').value='all';el('kind').value='na';filter()")
        checks['CER_NA_denominator']=await js("filtered.length===3342&&filtered.length===D.cases.filter(c=>c.phase==='test'&&c.scope==='detected'&&c.gt===null).length")
        await js("el('scope').value='all';el('kind').value='harm';filter()")
        checks['harm_includes_actual_bad_choices']=await js('filtered.length>0&&filtered.every(c=>c.routing_harm)')
        await js("el('tab').value='formula';filter()")
        checks['formula_separate_full_set']=await js("filtered.length===D.formula.filter(c=>c.phase==='test').length&&el('outputs').children.length===4&&el('scope').disabled&&el('kind').disabled")
        await js("el('detail').scrollIntoView()")
        await shot('comparison-formula.png')
        await js("el('phase').value='all';filter()")
        checks['math_plain_text_full_set']=await js('filtered.length===D.formula.length&&filtered.length>0')
        await js("el('tab').value='main';el('scope').value='all';el('kind').value='all';filter()")
        checks['validation_plus_test_all']=await js('filtered.length===14907')
        await js("el('stratum').value='math_code';filter()")
        checks['GT_proxy_stratum_filter']=await js("filtered.length>0&&filtered.every(c=>c.GT_stratum==='math_code')")
        await js("el('stratum').value='all';filter()")
        checks['desktop_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['mobile_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=(ROOT/'pipeline-comparison.html').as_uri()))
        for _ in range(100):
            if await js('window.RADU_PIPELINE_READY===true'):break
            await asyncio.sleep(.1)
        checks['actual_pipeline_three_modes']=await js("$('mode').options.length===3")
        checks['actual_pipeline_four_pages']=await js("P.length===4&&$('case').options.length===4&&$('lines').children.length===P[0].new.ocr.lines.length")
        for i in range(4):
            await js("$('case').value="+str(i)+";render()")
            loaded=await js("new Promise(resolve=>{let im=new Image();im.onload=()=>resolve(im.naturalWidth>0);im.onerror=()=>resolve(false);im.src=document.querySelector('#page image').getAttribute('href')})")
            checks['actual_processed_page_'+str(i)]=loaded
        await js("$('case').value=0;$('mode').value='current';render()")
        checks['actual_parent_router_toggle']=await js("$('lines').children.length===P[0].current.ocr.lines.length")
        await js("$('mode').value='new';render()")
        shot=await cmd('Page.captureScreenshot',dict(format='png'));(ROOT/'pipeline-case.png').write_bytes(base64.b64decode(shot['data']))
        checks['actual_pipeline_desktop_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['actual_pipeline_mobile_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        checks['no_JS_exceptions']=not errors
        assert all(checks.values()),(checks,errors)
        return checks
def main():
    profile=pathlib.Path(tempfile.mkdtemp(prefix='viewer-check-',dir=ROOT));t=time.perf_counter()
    with (ROOT/'browser.log').open('w') as log:
        proc=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log,start_new_session=True)
        try:
            for _ in range(100):
                active=profile/'DevToolsActivePort'
                if active.exists():break
                time.sleep(.1)
            r=asyncio.run(check(int(active.read_text().splitlines()[0])))
        finally:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            for attempt in range(20):
                try:shutil.rmtree(profile);break
                except FileNotFoundError:break
                except OSError:
                    if attempt==19:raise
                    time.sleep(.1)
    out=dict(checks=r,seconds=time.perf_counter()-t);(ROOT/'browser-verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
