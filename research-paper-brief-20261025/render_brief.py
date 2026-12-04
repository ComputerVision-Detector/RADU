from pathlib import Path
import json
from playwright.sync_api import sync_playwright
OUT=Path(__file__).resolve().parent
with sync_playwright() as p:
 browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox','--allow-file-access-from-files'])
 page=browser.new_page(viewport={'width':1800,'height':1400},device_scale_factor=2)
 page.goto((OUT/'research_content.html').as_uri());page.evaluate('document.fonts.ready');page.wait_for_function('Array.from(document.images).every(x=>x.complete && x.naturalWidth>0)')
 dimensions=page.evaluate('''Array.from(document.querySelectorAll('.poster')).map(p=>{const r=p.getBoundingClientRect(),f=p.querySelector('.footer').getBoundingClientRect();return {page:p.id,bottom:Math.max(...Array.from(p.children).filter(x=>!x.classList.contains('footer')).map(x=>x.getBoundingClientRect().bottom-r.top)),footer:f.top-r.top,height:r.height}})''')
 print(json.dumps(dimensions))
 assert all(x['bottom'] < x['footer']-10 for x in dimensions),'Content overlaps footer'
 for i,poster in enumerate(page.locator('.poster').all(),1):poster.screenshot(path=str(OUT/f'0{i}_research_brief.png'))
 page.pdf(path=str(OUT/'RADU_research_brief.pdf'),print_background=True,prefer_css_page_size=True)
 (OUT/'layout_check.json').write_text(json.dumps(dimensions,indent=2))
 browser.close()
print('Rendered 3 PNG images and 3-page PDF')
