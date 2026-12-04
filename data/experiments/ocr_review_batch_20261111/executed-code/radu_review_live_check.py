from playwright.sync_api import sync_playwright
from pathlib import Path
import json
out=Path('/home/user/Desktop/RADU/data/experiments/ocr_review_batch_20261111/browser-test')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1600,'height':1100});page.goto('http://127.0.0.1:8766');page.wait_for_function('document.getElementById("summary").textContent.includes("479")');state=page.evaluate('fetch("/api/state").then(r=>r.json())');assert state['revision']==0 and not state['history'] and not state['test_mode'];assert all(r['reviewer'] is None and r['reviewed_at'] is None and not r['human_verified'] and r['review_status']=='unreviewed' for p in state['pages'] for r in p['regions']);page.screenshot(path=str(out/'live-unreviewed.png'),full_page=True);(out/'live-unreviewed-check.json').write_text(json.dumps({'pages':len(state['pages']),'regions':sum(len(p['regions']) for p in state['pages']),'revision':state['revision'],'human_verified':0,'all_unreviewed':True}));b.close()
