"""Headless, read-only all-case viewer checks; no model calls."""
import asyncio,base64,json,pathlib,shutil,subprocess,tempfile,time,urllib.request
import websockets
ROOT=pathlib.Path(__file__).resolve().parent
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
                if await js("document.getElementById('crop').complete&&document.getElementById('crop').naturalWidth>0&&document.getElementById('source').dataset.ready==='1'"):return
                await asyncio.sleep(.1)
            raise RuntimeError('crop/source did not load')
        await cmd('Page.enable');await cmd('Runtime.enable');await cmd('Emulation.setDeviceMetricsOverride',dict(width=1440,height=1100,deviceScaleFactor=1,mobile=False))
        await cmd('Page.navigate',dict(url=(ROOT/'comparison.html').as_uri()))
        for _ in range(150):
            if await js("window.RADU_READY===true"):break
            await asyncio.sleep(.1)
        checks=dict(validation_all_cases=await js("filtered.length===4739&&document.querySelectorAll('#cases tr').length===50"))
        await wait_loaded()
        shot=await cmd('Page.captureScreenshot',dict(format='png'));(ROOT/'comparison-overview.png').write_bytes(base64.b64decode(shot['data']))
        await js("el('domain').value='mixed';el('domain').dispatchEvent(new Event('change'))")
        checks['mixed_validation_denominator']=await js('filtered.length===244')
        await js("el('scope').value='risk';el('scope').dispatchEvent(new Event('change'))")
        checks['predeclared_risk_denominator']=await js('filtered.length===44')
        await js("el('scope').value='all';el('query').value='__no_such_case_20261113__';el('query').dispatchEvent(new Event('input'))")
        checks['empty_search_clears_images']=await js("filtered.length===0&&el('detail').querySelector('.grid').style.display==='none'")
        await js("el('query').value='';el('query').dispatchEvent(new Event('input'));el('method').value='epoch2';el('method').dispatchEvent(new Event('change'))")
        checks['model_switch']=await js("el('method').value==='epoch2'&&filtered.length===244")
        await js("show(filtered.find(c=>/[가-힣]/.test(c.gt))||filtered[0]);el('detail').scrollIntoView()")
        await wait_loaded();shot=await cmd('Page.captureScreenshot',dict(format='png'));(ROOT/'comparison-case.png').write_bytes(base64.b64decode(shot['data']))
        checks['native_gt_and_all_outputs']=await js("el('ground-truth').innerText.startsWith('GT 원문:')&&el('outputs').children.length===3")
        checks['desktop_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        if await js('D.has_test'):
            await js("el('domain').value='all';el('phase').value='test';el('phase').dispatchEvent(new Event('change'))")
            checks['conditional_test_denominator']=await js("filtered.length===4851&&el('method').value==='chosen'")
            await wait_loaded()
        else:checks['test_not_fabricated']=await js("el('phase').querySelector('[value=test]').disabled")
        await cmd('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=True))
        checks['mobile_width']=await js('document.documentElement.scrollWidth<=innerWidth+1')
        checks['no_JS_exceptions']=not errors
        assert all(checks.values()),(checks,errors)
        return checks
def main():
    p=pathlib.Path(tempfile.mkdtemp(prefix='viewer-check-',dir=ROOT));t=time.perf_counter()
    with (ROOT/'browser.log').open('w') as log:
        proc=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-sandbox','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-port=0','--user-data-dir='+str(p),'about:blank'],stdout=log,stderr=log)
        try:
            for _ in range(100):
                active=p/'DevToolsActivePort'
                if active.exists():break
                time.sleep(.1)
            r=asyncio.run(check(int(active.read_text().splitlines()[0])))
        finally:
            proc.terminate()
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
            shutil.rmtree(p)
    out=dict(checks=r,seconds=time.perf_counter()-t);(ROOT/'browser-verification.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
