"""Exercise the static evaluation UI against its embedded data, including file://."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[3]/'hybridocr-comparison-site'
DATA=json.loads((ROOT/'dist/evaluation.json').read_text())
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path='/usr/bin/google-chrome',headless=True,args=['--no-sandbox'],timeout=20000)
    page=browser.new_page(viewport={'width':1600,'height':1100},accept_downloads=True)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((ROOT/'dist/index.html').as_uri(),timeout=20000)
    page.locator('.sample').first.wait_for()
    assert page.locator('.sample').count()==len(DATA['samples'])
    page.locator('#source').evaluate('(im)=>im.decode()')
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    page.locator('#align').check()
    assert page.locator('.missing,.extra').count()>0
    page.locator('#align').uncheck()
    page.locator('#boxes').check()
    assert page.locator('.box').count()==sum(bool(x['bbox']) for x in DATA['samples'][0]['lines'])
    page.locator('.line-row[data-line]').first.click()
    assert page.locator('.box.selected').count()==1
    assert page.locator('#zoom-label').inner_text()=='2.5×'
    page.locator('#fit').click()
    assert page.locator('#zoom-label').inner_text()=='맞춤'
    page.locator('#changed').check()
    assert page.locator('.line-row[data-line]').count()==sum(x['changed'] for x in DATA['samples'][0]['lines'])
    page.locator('#changed').uncheck()
    with page.expect_download() as info:
        page.locator('#download-sample').click()
    path=ROOT/'qa-sample.json';info.value.save_as(path)
    assert json.loads(path.read_text())['reference']==DATA['samples'][0]['reference']
    page.locator('#outcome').select_option('worsened')
    assert page.locator('.sample').count()==sum(s['outcome']=='worsened' for s in DATA['samples'])
    page.locator('#outcome').select_option('all')
    target=DATA['samples'][-1]['id']
    page.locator('#search').fill(target)
    assert page.locator('.sample').count()==1
    assert target in page.locator('.detail-heading').inner_text()
    page.locator('#search').fill('no-such-evaluation-sample')
    assert page.locator('.sample').count()==0
    assert '표본을 선택하세요' in page.locator('#detail').inner_text()
    page.locator('#search').fill('')
    page.locator('[data-tab="table"]').click()
    assert page.locator('#result-rows tr').count()==len(DATA['samples'])
    page.locator('#result-rows tr').last.click()
    assert target in page.locator('.detail-heading').inner_text()
    page.locator('[data-tab="method"]').click()
    assert DATA['provenance']['reference_sha256'] in page.locator('#method-content').inner_text()
    page.locator('[data-tab="improve"]').click()
    assert page.locator('.method-box').count()==6
    page.locator('[data-tab="explore"]').click()
    page.locator('.sample').first.click()
    page.locator('#source').evaluate('(im)=>im.decode()')
    page.screenshot(path=str(ROOT/'preview-desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
    page.screenshot(path=str(ROOT/'preview-mobile.png'),full_page=True)
    assert not errors,errors
    if (ROOT/'dist/finetune.html').exists():
        training=json.loads((ROOT/'dist/finetune-evaluation.json').read_text())
        ft=browser.new_page(viewport={'width':1500,'height':1000},accept_downloads=True)
        ft.on('pageerror',lambda e:errors.append(str(e)))
        ft.goto((ROOT/'dist/finetune.html').as_uri())
        assert ft.locator('#summary .card').count()==2
        assert ft.locator('#rows tr').count()==training['split_counts']['test']
        for model in ['paddle','qwen']:
            ft.locator('#model').select_option(model)
            assert ft.locator('#rows tr').count()==len(training['samples'])
            assert f'{training["models"][model]["before"]["cer_micro"]*100:.2f}%' in ft.locator('#summary').inner_text()
            ft.locator('#outcome').select_option('worsened')
            assert ft.locator('#rows tr').count()==training['models'][model]['outcomes_all_requested']['worsened']
            ft.locator('#outcome').select_option('all')
        ft.locator('#sample').select_option(training['samples'][-1]['id'])
        assert training['samples'][-1]['id'] in ft.locator('#sample-summary').inner_text()
        ft.locator('#detail img').evaluate('(im)=>im.decode()')
        with ft.expect_download() as download:
            ft.locator('#download').click()
        path=ROOT/'qa-sample.json';download.value.save_as(path)
        assert json.loads(path.read_text())['id']==training['samples'][-1]['id']
        assert not ft.evaluate('document.documentElement.scrollWidth>innerWidth')
        ft.screenshot(path=str(ROOT/'preview-finetune-desktop.png'),full_page=True)
        ft.set_viewport_size({'width':390,'height':844})
        assert not ft.evaluate('document.documentElement.scrollWidth>innerWidth')
        ft.screenshot(path=str(ROOT/'preview-finetune-mobile.png'),full_page=True)
        assert not errors,errors
    if (ROOT/'dist/regions.html').exists():
        from region_review import run
        run(browser,ROOT,errors)
    browser.close()
print(f'Passed: {len(DATA["samples"])} samples; filtering, sorting inputs, alignment, OCR boxes, downloads, table navigation, mobile layout, no JS errors')
