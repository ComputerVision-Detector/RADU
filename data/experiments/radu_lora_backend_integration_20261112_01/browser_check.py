"""Actual private headless Chrome UI checks, plus one bounded-output fixture."""
import asyncio,base64,json,os,signal,socket,subprocess,time,urllib.parse,urllib.request
from pathlib import Path
import websockets

root=Path(__file__).resolve().parent
PORT=18085;URL='http://127.0.0.1:18084/'
class CDP:
    def __init__(self,ws):self.ws=ws;self.number=0
    async def call(self,method,params=None):
        self.number+=1;number=self.number
        await self.ws.send(json.dumps({'id':number,'method':method,'params':params or {}}))
        while True:
            item=json.loads(await self.ws.recv())
            if item.get('id')==number:
                if 'error' in item:raise RuntimeError(item['error'])
                return item.get('result',{})
    async def js(self,expression):
        r=await self.call('Runtime.evaluate',{'expression':expression,'awaitPromise':True,'returnByValue':True})
        if r.get('exceptionDetails'):raise RuntimeError(r['exceptionDetails'])
        return r.get('result',{}).get('value')
    async def wait(self,expression,timeout=120):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if await self.js(expression):return
            await asyncio.sleep(.15)
        raise TimeoutError(expression)
    async def screenshot(self,name):
        r=await self.call('Page.captureScreenshot',{'format':'png'})
        (root/name).write_bytes(base64.b64decode(r['data']))

async def main():
    results=[]
    def check(name,value):results.append({'test':name,'pass':bool(value)})
    request=urllib.request.Request('http://127.0.0.1:'+str(PORT)+'/json/new?'+urllib.parse.quote(URL,safe=''),method='PUT')
    target=json.load(urllib.request.urlopen(request))
    async with websockets.connect(target['webSocketDebuggerUrl'],max_size=None) as ws:
        c=CDP(ws);await c.call('Page.enable');await c.call('Emulation.setDeviceMetricsOverride',{'width':1440,'height':1000,'deviceScaleFactor':1,'mobile':False})
        await c.wait('document.readyState==="complete" && !!document.querySelector("#compare-ocr")',30)
        check('existing engine and CPU defaults unchanged',await c.js('document.querySelector("#ocr-engine").value==="none" && document.querySelector("#device").value==="cpu"'))
        await c.js('''window.__lastAnalyze=null;window.__lastCompare=null;window.__comparisonCalls=0;
          window.__originalFetch=window.fetch.bind(window);window.fetch=async function(url,options){
            if(String(url).includes('/compare-ocr')){window.__comparisonCalls++;if(window.__fixtureCompare){const value=window.__fixtureCompare;window.__lastCompare=value;return new Response(JSON.stringify(value),{status:200,headers:{'Content-Type':'application/json'}});}}
            const response=await window.__originalFetch(url,options);
            if(String(url).startsWith('/api/analyze?'))window.__lastAnalyze=await response.clone().json();
            if(String(url).includes('/compare-ocr'))window.__lastCompare=await response.clone().json();
            return response;
          };''')
        dom=await c.call('DOM.getDocument');node=await c.call('DOM.querySelector',{'nodeId':dom['root']['nodeId'],'selector':'#image-file'})
        await c.call('DOM.setFileInputFiles',{'nodeId':node['nodeId'],'files':['/home/user/Desktop/RADU/data/raw/radu/fc_a/source/test/writer10_10b.png']})
        await c.wait('document.querySelector("#upload-name").textContent.includes("writer10_10b")',30)
        await c.js('document.querySelector("#ocr-engine").value="paddleocrvl16lora";document.querySelector("#device").value="gpu:0";document.querySelector("#analyze").click()')
        await c.wait('window.__lastAnalyze!==null && !document.querySelector("#busy-overlay")')
        check('LoRA selection reaches actual API',await c.js('window.__lastAnalyze.ocr?.engine==="paddleocrvl16lora"'))
        check('comparison immediately enabled after successful analysis',await c.js('!document.querySelector("#compare-ocr").disabled'))
        doc=await c.js('window.__lastAnalyze');session=doc['session_id'];saved=root/'sessions'/(session+'.json');before=saved.read_bytes()
        await c.js('document.querySelector("#radu-view").click();const row=[...document.querySelectorAll(".element-row")].find(e=>(e.dataset.id||"").startsWith("ocr-text"));if(row)row.click()')
        check('uncalibrated LoRA confidence not presented as manual or percent',await c.js('document.querySelector(".confidence-value")?.textContent==="미제공"'))
        await c.screenshot('browser-lora-selected.png')
        await c.js('document.querySelector("#ocr-compare-baseline").value="paddleocrv6";document.querySelector("#compare-ocr").click()')
        await c.wait('window.__lastCompare!==null && !!document.querySelector(".ocr-comparison")')
        real=await c.js('window.__lastCompare');(root/'browser-real-comparison.json').write_text(json.dumps(real,ensure_ascii=False,indent=2))
        check('comparison has two successful real engines',real.get('successful_engines')==2)
        check('comparison uses identical input pixels',len({r['input_sha256'] for r in real['results']})==1)
        check('comparison leaves saved document unchanged',saved.read_bytes()==before)
        await asyncio.sleep(.3);await c.screenshot('browser-comparison.png')
        await c.js('document.querySelector(".modal-close").click();window.__fixtureCompare=structuredClone(window.__lastCompare);window.__fixtureCompare.results[1].metadata.generation_limit_regions=["det-0000"];window.__lastCompare=null;document.querySelector("#compare-ocr").click()')
        await c.wait('!!document.querySelector(".ocr-comparison")')
        check('known generation truncation warning is visible',await c.js('!!document.querySelector(".ocr-truncated-warning")'))
        await c.js('document.querySelector(".modal-close").click();delete window.__fixtureCompare;document.querySelector("#device").value="cpu";window.__beforeCpu=window.__comparisonCalls;document.querySelector("#compare-ocr").click()')
        check('CPU selection fails clearly without launching comparison',await c.js('window.__comparisonCalls===window.__beforeCpu && document.querySelector("#toast-root").textContent.includes("GPU")'))
        await c.js('window.__lastAnalyze=null;document.querySelector("#device").value="gpu:0";document.querySelector("#ocr-engine").value="paddleocrvl16";document.querySelector("#analyze").click()')
        await c.wait('window.__lastAnalyze!==null && !document.querySelector("#busy-overlay")')
        check('switch back preserves original VL spotting-only behavior',await c.js('window.__lastAnalyze.ocr?.engine==="paddleocrvl16" && window.__lastAnalyze.radu?.status==="not_run"'))
        (root/'browser-tests.json').write_text(json.dumps({'tests':results,'passes':sum(x['pass'] for x in results),'total':len(results)},indent=2))
        print(json.dumps(results),flush=True)
        assert all(x['pass'] for x in results),'Browser contract failures are preserved in browser-tests.json'

if __name__=='__main__':
    sock=socket.socket();sock.bind(('127.0.0.1',PORT));sock.close()
    with (root/'chrome.log').open('w') as log:
        process=subprocess.Popen(['/usr/bin/google-chrome','--headless=new','--disable-gpu','--no-first-run','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port='+str(PORT),'--user-data-dir='+str(root/'chrome-profile')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        deadline=time.monotonic()+15
        while True:
            try:urllib.request.urlopen('http://127.0.0.1:'+str(PORT)+'/json/version',timeout=1);break
            except OSError:
                if time.monotonic()>deadline:raise
                time.sleep(.1)
        asyncio.run(main())
    finally:
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
