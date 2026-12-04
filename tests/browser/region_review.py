"""Browser checks for region diagnostics and draft/verified annotation boundaries.

All edits occur in an ephemeral file:// browser context. QA annotations are saved
only under /tmp and are never packaged, trained, or represented as real labels.
"""
import copy
import json
from pathlib import Path
import sys


def run(browser,root,errors):
    sys.path.insert(0,str(root.parent/'HybridOCR'))
    diagnostics=json.loads((root/'dist/region-diagnostics.json').read_text())
    result=browser.new_page(viewport={'width':1500,'height':1100})
    result.on('pageerror',lambda e:errors.append(str(e)))
    result.goto((root/'dist/regions.html').as_uri())
    assert result.locator('#cards .card').count()==3
    assert result.locator('#mode option').count()==2
    assert result.locator('#sample option').count()==25
    mode=diagnostics['selection']['selected_candidate']
    result.locator('#split').select_option('test')
    assert result.locator('#mode option').count()==1
    assert result.locator('#sample option').count()==24
    result.locator('#outcome').select_option('improved')
    assert result.locator('#sample option').count()==diagnostics['test'][mode]['summary']['outcomes']['improved']
    result.locator('#outcome').select_option('all')
    selected=next(p for p in diagnostics['test'][mode]['samples'] if p['region']['crops'])
    result.locator('#sample').select_option(selected['id'])
    result.locator('#source').evaluate('(im)=>im.decode()')
    assert result.locator('.crop-box').count()==len(selected['region']['crops'])
    result.locator('[data-crop]').first.click()
    assert result.locator('.crop-box.active').count()==1
    assert result.locator('#crop-text').inner_text()==selected['region']['crops'][0]['prediction']
    for variant in ['raster','ordered','dedup','guarded']:
        result.locator('#variant').select_option(variant)
        expected=f"{selected['scores'][variant]['cer']*100:.2f}%"
        assert expected in result.locator('#sample-summary').inner_text()
    result.locator('#show-boxes').uncheck();assert result.locator('.crop-box').count()==0
    result.locator('#show-boxes').check()
    result.locator('#plus').click();assert result.locator('#zoom-label').inner_text()=='1.5×'
    result.locator('#fit').click()
    assert not result.evaluate('document.documentElement.scrollWidth>innerWidth')
    result.screenshot(path=str(root/'preview-regions-desktop.png'),full_page=True)
    result.set_viewport_size({'width':390,'height':844})
    assert not result.evaluate('document.documentElement.scrollWidth>innerWidth')
    result.screenshot(path=str(root/'preview-regions-mobile.png'),full_page=True)

    review=browser.new_page(viewport={'width':1600,'height':1100},accept_downloads=True)
    review.on('pageerror',lambda e:errors.append(str(e)))
    review.goto((root/'dist/region-review.html').as_uri())
    payload=json.loads(review.locator('#data').text_content());template=payload['annotations']
    assert review.locator('#sample option').count()==146
    page=next(s for s in template['samples'] if any(r.get('suggested_text') for r in s['regions']))
    region=next(r for r in page['regions'] if r.get('suggested_text'))
    review.locator('#sample').select_option(page['id'])
    review.locator(f'.region-row[data-region="{region["id"]}"]').click()
    review.locator('#editor details summary').click()
    review.locator('#use-suggestion').click()
    assert review.locator('#region-text').input_value()==region['suggested_text']
    assert review.locator('#page-status').inner_text()=='미검수 초안'
    review.reload();review.locator('#sample').select_option(page['id'])
    review.locator(f'.region-row[data-region="{region["id"]}"]').click()
    assert review.locator('#region-text').input_value()==region['suggested_text']
    review.locator('#verify').click()
    assert '검수자' in review.locator('#message').inner_text()
    original=review.locator('.region-row').count()
    review.locator('#fit').click();review.evaluate('window.scrollTo(0,0)')
    review.locator('#source').evaluate('(im)=>im.decode()')
    review.locator('#draw').click()
    box=review.locator('#viewport').bounding_box()
    review.mouse.move(box['x']+60,box['y']+60);review.mouse.down()
    review.mouse.move(box['x']+180,box['y']+150,steps=5);review.mouse.up()
    assert review.locator('.region-row').count()==original+1
    review.locator('#kind').select_option('table')
    review.locator('#coord-0').fill('10');review.locator('#coord-0').press('Tab')
    assert review.locator('#coord-0').input_value()=='10'
    review.locator('#region-text').fill('QA fixture; never use as actual ground truth')
    review.locator('#up').click()
    review.locator('#include').uncheck()
    assert review.locator('.region.selected.excluded').count()==1
    review.locator('#delete').click();assert review.locator('.region-row').count()==original
    with review.expect_download() as info:review.locator('#export').click()
    export=Path('/tmp/radu-region-review-qa-export.json');info.value.save_as(export)
    document=json.loads(export.read_text())
    assert len(document['samples'])==146
    assert all(s['status']=='draft' for s in document['samples'])
    from src.evaluation.region_geometry import validate_annotations
    inventory=json.loads((root.parent/'HybridOCR/data/benchmark/regions_v2/inventory.json').read_text())
    validate_annotations(document,inventory)
    fixture=copy.deepcopy(page);fixture['image_sha256']='wrong';bad=Path('/tmp/radu-region-qa-bad.json')
    bad.write_text(json.dumps({'version':1,'samples':[fixture]}));review.locator('#file').set_input_files(bad)
    review.wait_for_function("document.querySelector('#message').textContent.includes('해시')")
    fixture=copy.deepcopy(page);fixture['regions']=[copy.deepcopy(region)]
    fixture['regions'][0].update(order=0,text='QA fixture only, never train',status='draft')
    path=Path('/tmp/radu-region-qa-fixture.json');path.write_text(json.dumps({'version':1,'samples':[fixture]}))
    review.locator('#file').set_input_files(path)
    review.wait_for_function("document.querySelector('#message').textContent.includes('가져왔습니다')")
    review.locator('#reviewer').fill('QA fixture only')
    review.locator('#confirmed').check();review.locator('#verify').click()
    assert review.locator('#page-status').inner_text()=='검수 완료'
    review.locator('#region-text').fill('QA fixture edit invalidates verification')
    assert review.locator('#page-status').inner_text()=='미검수 초안'
    # Restore original draft material before screenshots; no fabricated verified page remains.
    restore=Path('/tmp/radu-region-qa-restore.json');restore.write_text(json.dumps(template,ensure_ascii=False))
    review.locator('#file').set_input_files(restore)
    review.wait_for_function("document.querySelector('#message').textContent.includes('가져왔습니다')")
    review.locator('#sample').select_option(template['samples'][0]['id'])
    review.locator('#source').evaluate('(im)=>im.decode()')
    assert '검수 완료 0 / 146장'==review.locator('#progress').inner_text()
    assert not review.evaluate('document.documentElement.scrollWidth>innerWidth')
    review.screenshot(path=str(root/'preview-region-review-desktop.png'),full_page=True)
    review.set_viewport_size({'width':390,'height':844})
    assert not review.evaluate('document.documentElement.scrollWidth>innerWidth')
    review.screenshot(path=str(root/'preview-region-review-mobile.png'),full_page=True)
    assert not errors,errors
    print('Passed region QA: fixed comparisons, crop overlays, drawing, coordinates, order/include, suggestion/draft boundary, persistence, import/hash validation, verified-to-draft invalidation, exports, mobile')
