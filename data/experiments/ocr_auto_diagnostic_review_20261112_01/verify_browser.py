"""Real offline Chrome checks; temporary profile and review notes are isolated QA data."""
import asyncio
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT=Path(__file__).resolve().parent


async def check(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as handle:
        target=next(t for t in json.load(handle) if t['type']=='page')
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=30*1024*1024) as ws:
        sequence=0
        async def command(method,params=None):
            nonlocal sequence
            sequence+=1; current=sequence
            await ws.send(json.dumps({'id':current,'method':method,'params':params or {}}))
            while True:
                response=json.loads(await ws.recv())
                if response.get('id')==current:
                    if 'error' in response:raise RuntimeError(response['error'])
                    return response.get('result',{})
        async def evaluate(js):
            result=await command('Runtime.evaluate',{'expression':js,'awaitPromise':True,'returnByValue':True})
            if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
            return result['result'].get('value')
        await command('Page.enable');await command('Runtime.enable')
        await command('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1100,'deviceScaleFactor':1,'mobile':False})
        await command('Page.navigate',{'url':(ROOT/'review.html').as_uri()})
        for _ in range(100):
            try:
                if await evaluate("document.readyState==='complete' && !!document.querySelector('article')"):break
            except RuntimeError:pass
            await asyncio.sleep(.1)
        results={}
        results['default_first_pass_18']=await evaluate("document.querySelectorAll('article').length===18")
        results['queue_unique_and_per_type_bounded']=await evaluate("new Set(data.queue.map(x=>x.id)).size===54 && Object.keys(data.categories).every(k=>data.queue.filter(x=>x.review_type===k).length<=6)")
        results['all_default_images_load']=await evaluate("""(async()=>{const imgs=[...document.images]; imgs.forEach(i=>i.loading='eager');await Promise.all(imgs.map(i=>i.complete?Promise.resolve():new Promise(r=>{i.onload=r;i.onerror=r;}))); return imgs.every(i=>i.complete&&i.naturalWidth>0);})()""")
        shot=await command('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
        import base64
        (ROOT/'review-preview.png').write_bytes(base64.b64decode(shot['data']))
        await evaluate("window.scrollTo(0,document.querySelector('article .texts').getBoundingClientRect().top+scrollY-470);true")
        shot=await command('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})
        (ROOT/'review-comparison-preview.png').write_bytes(base64.b64decode(shot['data']))
        results['all_54_and_category_6']=await evaluate("$('tier').value='all';render();const all=document.querySelectorAll('article').length===54;$('category').value='D';render();all&&document.querySelectorAll('article').length===6")
        results['all_selected_images_load']=await evaluate("""(async()=>{$('category').value='all';render();const imgs=[...document.images]; imgs.forEach(i=>i.loading='eager');await Promise.all(imgs.map(i=>i.complete?Promise.resolve():new Promise(r=>{i.onload=r;i.onerror=r;})));return imgs.every(i=>i.complete&&i.naturalWidth>0);})()""")
        results['known_script_drift_present_and_raw_gt_preserved']=await evaluate("""(()=>{const c=data.queue.find(x=>x.id==='mixed|hf-0008|hf-0008-line-0010');return !!c&&c.review_type==='D'&&c.tier===1&&c.reference==='- Position_ids'&&c.base==='- Position_ids'&&c.lora==='- Position 记录';})()""")
        results['known_overlap_example_present']=await evaluate("data.queue.some(x=>x.id==='mixed|hf-0013|hf-0013-line-0019'&&x.review_type==='A')")
        results['search_finds_anchor']=await evaluate("$('category').value='all';$('search').value='hf-0008-line-0010';render();document.querySelectorAll('article').length===1 && document.querySelector('article').innerText.includes('Position 记录')")
        results['missing_gt_is_na_not_empty']=await evaluate("$('search').value='';$('category').value='H';render();[...document.querySelectorAll('article .gt')].every(x=>x.innerText.includes('N/A'))&&data.queue.filter(x=>x.review_type==='H').every(x=>x.reference===null&&x.lora_metrics===null)")
        results['multi_gt_not_joined_for_cer']=await evaluate("data.queue.filter(c=>c.gt_items.length>1).every(c=>c.reference===null&&c.lora_metrics===null)")
        results['app_same_crop_base_missing_is_explicit']=await evaluate("data.queue.filter(c=>c.scope==='appdet').length>0&&data.queue.filter(c=>c.scope==='appdet').every(c=>c.base===null&&c.base_metrics===null)")
        results['notes_separate_from_payload_gt']=await evaluate("""(()=>{$('tier').value='1';$('category').value='all';render();const before=JSON.stringify(data.queue),item=document.querySelector('article'),select=item.querySelector('.verdict'),comment=item.querySelector('.comment');select.value='gt_uncertain';select.dispatchEvent(new Event('change'));comment.value='QA only; not a human adjudication';comment.dispatchEvent(new Event('input'));return before===JSON.stringify(data.queue)&&Object.values(notes).some(x=>x.comment==='QA only; not a human adjudication');})()""")
        results['no_horizontal_overflow_desktop']=await evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        await command('Emulation.setDeviceMetricsOverride',{'width':390,'height':844,'deviceScaleFactor':1,'mobile':True})
        results['no_horizontal_overflow_mobile']=await evaluate("document.documentElement.scrollWidth<=innerWidth+1")
        await command('Browser.setDownloadBehavior',{'behavior':'allow','downloadPath':str(ROOT/'qa-downloads')})
        await evaluate("$('export').click();true")
        for _ in range(100):
            p=ROOT/'qa-downloads/radu-human-review-notes.json'
            if p.exists():break
            await asyncio.sleep(.1)
        exported=json.loads(p.read_text())
        results['notes_export_safe_schema']=exported['original_gt_edited'] is False and len(exported['notes'])==1
        return results


def main():
    profile=Path(tempfile.mkdtemp(prefix='qa-chrome-',dir=ROOT))
    with (ROOT/'browser-chrome.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--no-sandbox','--disable-gpu',
          '--no-first-run','--no-default-browser-check','--remote-debugging-port=0',
          '--user-data-dir='+str(profile),'about:blank'],stdout=log,stderr=log)
        try:
            for _ in range(100):
                path=profile/'DevToolsActivePort'
                if path.exists():break
                if process.poll() is not None:raise RuntimeError('Chrome exited early')
                time.sleep(.1)
            port=int(path.read_text().splitlines()[0]);results=asyncio.run(check(port))
            (ROOT/'browser-verification.json').write_text(json.dumps(results,indent=2)+'\n')
            print(json.dumps(results));assert all(results.values()),results
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            shutil.rmtree(profile)
            shutil.rmtree(ROOT/'qa-downloads',ignore_errors=True)


if __name__=='__main__':main()
