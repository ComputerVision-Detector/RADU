"""Render measured A/B/C results and both gains/regressions, without changing inference."""
import hashlib
import html
import json
import shutil
from collections import Counter
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'
METHODS={'A':'기존: crop 전체','B':'행별 읽기','C':'한 줄 펼침'}
NAMES={'fc_a':'FC-A / 문자 영역','hdbpmn':'hdBPMN / 단어','mixed':'한글·혼합 / 행'}


def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines()]
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def copy_asset(path,expected=None):
    path=Path(path);key=sha(path)
    if expected:assert key==expected
    name='assets/'+key[:24]+path.suffix.lower()
    target=ROOT/name
    if not target.exists():shutil.copyfile(path,target)
    assert sha(target)==key
    return name


def main():
    (ROOT/'assets').mkdir(exist_ok=True)
    validation=read('validation-evaluation.json');test=read('test-evaluation.json')
    vr=read('validation-runtime.json');tr=read('test-runtime.json');prep=read('preparation-summary.json')
    decision=read('adoption-decision.json')
    valcases=rows('validation-case-results.jsonl');cases=rows('test-case-results.jsonl')
    lookup={c['id']:c for c in cases}
    selected=[];used=set()
    def add(c,label):
        if c['id'] not in used:selected.append(dict(c,selection_label=label));used.add(c['id'])
    for key in ['gt|fc_a:writer30_7|gt-95004','det|hdbpmn:ex07_writer0096|det-0017',
                'mixed|hf-0013|hf-0013-line-0019','mixed|hf-0008|hf-0008-line-0010',
                'det|fc_a:writer6_14|det-0017']:
        add(lookup[key],'기존 휴먼 리뷰 사례 / 적용 여부와 미해결 범위')
    for c in sorted([r for r in valcases if r['scope_clean']],key=lambda r:r['scores']['B']['errors']-r['scores']['A']['errors'],reverse=True)[:2]:
        add(c,'validation 행별 읽기 악화 상위')
    for ds in ['mixed','fc_a','hdbpmn']:
        eligible=[r for r in cases if r['dataset']==ds and r['scope'] in ['gt','mixed'] and r['scope_clean']]
        gains=[r for r in eligible if r['scores']['C']['errors']<r['scores']['A']['errors']]
        losses=[r for r in eligible if r['scores']['B']['errors']>r['scores']['A']['errors']]
        if gains:add(min(gains,key=lambda r:r['scores']['C']['errors']-r['scores']['A']['errors']),ds+' / C의 저장 GT 오류 감소 상위')
        if losses:add(max(losses,key=lambda r:r['scores']['B']['errors']-r['scores']['A']['errors']),ds+' / B의 저장 GT 오류 증가 상위')
    e=lambda x:html.escape(str(x))
    cards=[]
    for i,c in enumerate(selected,1):
        rid=f'E{i:02d}';c['example_id']=rid
        original=copy_asset(c['crop_path'],c['crop_sha256'])
        images={'A':[original]}
        for m in ['B','C']:
            images[m]=[copy_asset(c['image_index'][key],key) for key in c['variants'][m]]
        with Image.open(c['crop_path']) as im:
            overlay=im.convert('RGB');draw=ImageDraw.Draw(overlay)
            for cut in c['segmentation']['bounds'][1:-1]:draw.line((0,cut,overlay.width-1,cut),fill='#ef3452',width=2)
            overlay.save(ROOT/'assets'/f'{rid}-cuts.png')
        source_path=Path(c['source_image'])
        if c['coordinate_space']=='processed':source_path=SOURCE/'reconstructed'/f'{c["page_id"]}-input.png'
        with Image.open(source_path) as im:
            page=im.convert('RGB');draw=ImageDraw.Draw(page);draw.rectangle(c['bbox'],outline='#1b71ce',width=max(2,int(page.width/300)))
            page.thumbnail((850,1100));page.save(ROOT/'assets'/f'{rid}-page.png')
        c['assets']=dict(inputs=images,cuts=f'assets/{rid}-cuts.png',page=f'assets/{rid}-page.png')
        panels=[]
        for m in ['A','B','C']:
            score=c['scores'][m]
            info='CER=N/A · GT/입력 범위가 완전히 대응하지 않음' if score is None else f'오류 {score["errors"]}/{score["reference_chars"]}자 · CER {pct(score["cer"])}'
            if c['limits'][m]:info+=' · 생성 길이 한도 도달'
            panels.append(f'<div class="panel"><h3>{e(METHODS[m])}</h3><div class="variant">'+''.join(f'<a href="{e(path)}"><img loading="lazy" src="{e(path)}" alt="{rid} {m} 입력"></a>' for path in images[m])+f'</div><pre>{e(c["texts"][m])}</pre><p class="muted">{e(info)}</p></div>')
        reference=c['evaluation_reference']
        gttext=reference if reference is not None else '평가용 완전 대응 GT 없음 · N/A'
        if reference is None and c.get('original_reference'):gttext+='\n기존 연결 GT(범위 상이): '+c['original_reference']
        if c['word_targets']:gttext+='\n완전 포함 native 단어: '+repr(c['word_targets'])
        cards.append(f'<article id="{rid}"><h2>{rid} · {e(c["selection_label"])}</h2><p class="muted">{e(c["id"])} · {e(c["scope_kind"])} · {e(c["phase"])}</p><p><strong>분리 판단:</strong> {c["segmentation"]["rows"]}개 띠 / {e(c["segmentation"]["reason"])}. 자동 분리 수는 실제 텍스트 행 정답 수가 아닙니다.</p><pre class="gt">GT 원문: {e(gttext)}</pre><p class="limits">범위 위험: {e(", ".join(c["scope_risks"]) or "자동 범위 경고 없음; 전사 정답 독립 검수 완료를 뜻하지 않음")}</p><details><summary>페이지 위치와 분리선</summary><div class="images"><img loading="lazy" src="{e(c["assets"]["page"])}" alt="페이지 위치"><img loading="lazy" src="{e(c["assets"]["cuts"])}" alt="분리선"></div></details><div class="comparisons">'+''.join(panels)+'</div></article>')
    (ROOT/'examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    table_rows=[];mdrows=[]
    sets=[('Validation · 범위 경고 제외',validation['groups']['mixed']['native_clean']),
          ('Test 한글·혼합 · 전체 GT',test['groups']['mixed']['native_all']),
          ('Test 한글·혼합 · 범위 경고 제외',test['groups']['mixed']['native_clean']),
          ('Test FC-A · 전체 GT',test['groups']['fc_a']['native_all']),
          ('Test hdBPMN · 전체 GT',test['groups']['hdbpmn']['native_all'])]
    for label,g in sets:
        table_rows.append(f'<tr><td>{e(label)}</td><td>{g["cases"]} / {g["reference_chars"]:,}</td>'+''.join(f'<td>{pct(g[m]["cer"])}</td>' for m in ['A','B','C'])+'</tr>')
        mdrows.append(f'| {label} | {g["cases"]} / {g["reference_chars"]:,} | '+ ' | '.join(pct(g[m]['cer']) for m in ['A','B','C'])+' |')
    scope_counts=Counter(c['scope_kind'] for c in cases if c['scope'] in ['det','appdet'])
    scoring=sum(c['evaluation_reference'] is not None for c in cases if c['scope'] in ['det','appdet'])
    resource=dict(actual_calls=vr['actual_calls']+tr['actual_calls'],validation_seconds=vr['inference_seconds'],
        test_seconds=tr['inference_seconds'],peak_cuda_GiB=max(vr['peak_gpu_bytes'],tr['peak_gpu_bytes'])/2**30,
        preparation_seconds=prep['wall_seconds'],variants_MiB=prep['disk_generated_MiB'])
    (ROOT/'resource-summary.json').write_text(json.dumps(resource,indent=2)+'\n')
    title='이번 두 자동 다중 행 방식에서 기존 대비 실용적 개선을 확인하지 못했습니다.'
    body=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RADU · 고정 LoRA 다중 행 비교</title>
<style>body{{font:15px/1.65 system-ui,-apple-system,sans-serif;margin:0;background:#f3f6f9;color:#1b2b3e}}header{{background:#172e47;color:white;padding:26px 30px}}h1{{font-size:25px;margin:0}}main{{max-width:1450px;margin:auto;padding:20px}}section,article{{background:white;border:1px solid #d7e1ec;border-radius:10px;padding:20px;margin-bottom:20px}}h2{{font-size:20px}}h3{{font-size:15px}}table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #e0e6ed;padding:10px;text-align:left}}.comparisons{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}}.panel{{border:1px solid #d8e2ed;padding:12px;border-radius:8px;min-width:0}}.variant img{{max-width:100%;max-height:150px;object-fit:contain;display:block;margin:8px auto}}.variant{{max-height:420px;overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 ui-monospace,Menlo,monospace;max-height:260px;overflow:auto}}.gt{{background:#fff7e9;padding:10px}}.muted{{font-size:13px;color:#607188}}.limits{{color:#81572d;font-size:13px}}.images{{display:grid;grid-template-columns:1fr 2fr;gap:15px}}.images img{{max-width:100%;max-height:400px;object-fit:contain}}summary{{cursor:pointer}}a{{color:#245f9d}}.note{{background:#edf5ff;padding:15px}}.tablewrap{{overflow:auto}}@media(max-width:800px){{.comparisons,.images{{grid-template-columns:1fr}}main{{padding:10px}}}}</style>
<header><h1>RADU · 고정 LoRA 다중 행 비교</h1><p>LoRA·GT·기존 RADU 유지 · A/B/C 고정 비교 · 2026-11-12</p></header><main><section><h2>{title}</h2><p>A는 기존 고정 LoRA의 전체 crop 처리입니다. B는 픽셀 행 분리 후 각각 읽기, C는 같은 띠를 한 줄 이미지로 펼쳐 읽기입니다. 프롬프트·가중치·추론 설정은 같습니다.</p><div class="tablewrap"><table><thead><tr><th>동일 분모 내 비교</th><th>crop / 기준 문자</th><th>A 기존</th><th>B 행별</th><th>C 펼침</th></tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>
<p class="note">validation 기준을 넘는 후보가 없어 새 방식 채택은 보류합니다. 일부 입력은 좋아졌지만 악화와 기존 정답 상실이 더 컸습니다. 범위 경고 제외는 자동 기하 기준이며 GT 정제 완료를 뜻하지 않습니다. 서로 다른 표 행의 점수는 분모가 다릅니다.</p>
<p>자동 분리는 test 9,401개 중 772개에만 적용됐습니다. 나머지는 기존 입력을 유지했습니다. 실제 다중 행 문제인 i=0과 until in time 사례도 분리 불확실로 fallback돼 해결되지 않았습니다.</p><p>추가 신경망 호출 {resource['actual_calls']:,}회 · validation {resource['validation_seconds']:.1f}초 + test {resource['test_seconds']:.1f}초 · peak CUDA allocated {resource['peak_cuda_GiB']:.2f}GiB. 이는 재사용을 포함한 실험 비용이며 배포 속도 비교가 아닙니다.</p>
<p><a href="REPORT.md">전체 보고서</a> · <a href="test-evaluation.json">전체 수치/분모</a> · <a href="adoption-decision.json">판정</a> · <a href="PLAN.md">사전 계획</a> · <a href="test-case-results.jsonl">전체 사례 JSONL</a></p></section>
<section><h2>좋아진 사례·악화 사례·미해결 사례</h2><p>사전에 정한 휴먼 리뷰 사례와 데이터셋별 오류 감소/증가 상위를 함께 보여줍니다. 대표 사례로 전체 점수를 대신하지 않습니다. N/A 범위는 CER를 계산하지 않았습니다.</p><p>{' · '.join('<a href="#'+c['example_id']+'">'+c['example_id']+'</a>' for c in selected)}</p></section>{''.join(cards)}</main></html>'''
    (ROOT/'comparison.html').write_text(body)
    changed=[];scope_md=[];strict_md=[];ci_md=[]
    for ds,g in test['groups'].items():
        v=g['native_clean'];z=g['native_clean_changed'];d=g['detector_complete_single']
        changed.append(f'| {NAMES[ds]} | {z["cases"]} / {z["reference_chars"]} | '+ ' | '.join(pct(z[m]['cer']) for m in ['A','B','C'])+' |')
        strict_md.append(f'| {NAMES[ds]} | {d["cases"]} / {d["reference_chars"]} | '+ ' | '.join(pct(d[m]['cer']) for m in ['A','B','C'])+' |')
        for m in ['B','C']:
            a=v[m];ci=a['page_bootstrap_95']
            ci_md.append(f'| {NAMES[ds]} / {m} | {a["delta_cer"]*100:+.2f}%p | [{ci["low"]*100:+.2f}, {ci["high"]*100:+.2f}]%p | {a["improved"]} / {a["regressed"]} | {a["exact_gained"]} / {a["exact_lost"]} |')
    anchor_md=[]
    for key in ['gt|fc_a:writer30_7|gt-95004','det|hdbpmn:ex07_writer0096|det-0017','mixed|hf-0013|hf-0013-line-0019','mixed|hf-0008|hf-0008-line-0010']:
        c=lookup[key];anchor_md.append(f'| `{key}` | {c["segmentation"]["reason"]} | A/B/C 결과 동일 |')
    presence=test['word_presence']['all']
    report=f'''# 고정 LoRA 다중 행 처리 비교 결과

2026-11-12, Asia/Seoul.

**{title} 기존 방식을 유지하는 것이 타당합니다.** validation에서 채택 기준을 넘는 후보가 없었고, 고정된 test 비교에서도 주요 분모의 CER와 정확 일치가 악화됐습니다. 이는 이번 빈 공간 기반 분리/펼침 구현에 대한 결과이며 다중 행 처리 일반이나 LoRA 개선 가능성 전체를 부정하는 결론은 아닙니다.

[이미지·GT·A/B/C 비교 화면](comparison.html). 기존 LoRA, GT, 앱, page detector, 전처리, prompt, 추론 설정은 수정하지 않았습니다. 실험 코드와 입력만 별도 디렉터리에 만들었습니다.

## 무엇을 비교했는가

- A: 기존 고정 LoRA로 crop 전체를 읽는 방식. 원본 PaddleOCR-VL의 LoRA 비활성 조건과 다릅니다.
- B: 이미지의 수평 빈 공간으로 분리한 모든 띠를 위→아래로 각각 읽고 개행으로 연결합니다. 한 띠도 버리지 않으며 띠를 이어 붙이면 원본 RGB 픽셀과 정확히 같습니다.
- C: B와 동일한 띠를 원 크기로 좌→우에 배치한 단일 이미지를 읽습니다. 띠는 재크기 조정하지 않고 배경 여백만 추가합니다.

분리에는 GT 문자열·좌표·모델 출력·리뷰 코멘트를 쓰지 않았습니다. 불확실·분수선·종횡비·세로형 등의 조건에서는 A 입력을 그대로 재사용했습니다. 단일 행의 획·점·종이 잡음을 실제 행으로 오인하는 한계가 관측됐습니다. 자동 분리 799개(validation 27, test 772)는 진짜 다중 행 정답 수가 아닙니다.

모델 계약은 기존 singleton-v1 그대로입니다: seed42 매 입력 재설정, BF16/SDPA, OCR:, greedy/1 beam, max_new_tokens128, min/max pixels112896/200704, batch1, left padding. 고정 LoRA SHA-256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`. 기존 load/encode와 기존 격리 환경을 사용했습니다. 모든 모델 parameter는 requires_grad=False이며 학습/optimizer step은 없습니다.

## 고정 분모의 CER

| 범위 | crop 수 / 기준 문자 수 | A 기존 | B 행별 읽기 | C 한 줄 펼침 |
|---|---:|---:|---:|---:|
{chr(10).join(mdrows)}

같은 행 안에서 A/B/C를 비교합니다. 범위 경고를 제외한 행과 전체 GT 행은 서로 다른 분모입니다. 서로 다른 native 단위(영역/단어/행)를 하나의 CER로 합치지 않았습니다. NFC·공백 묶음/앞뒤 공백만 정규화하고 원문 GT는 그대로 남겼습니다. CER는 삽입이 많으면 100%를 넘을 수 있어 상한으로 자르지 않았습니다.

## crop·GT 범위 정리

GT crop 4,851개는 전체 평가에 유지하고, 알려진 윗줄 혼입 R001·연산자 전사 불확실 R025와 이웃 GT 면적 10% 이상 중첩을 범위 위험으로 별도 표시했습니다. 이를 GT 오류 확정이나 새 정제 GT로 취급하지 않았습니다. 전체 4,851개 중 범위 경고 제외 3,630개, 위험 1,221개이며 분모와 사유는 `cases.json`에 있습니다. validation은 297개 중 228개/69개입니다.

실제 검출 crop 4,550개의 범위 분류는 {dict(scope_counts)}입니다. 이 중 완전한 유효 GT 하나의 95% 이상을 포함하고 이웃/보류 GT를 10% 이상 포함하지 않는 CER 비교 가능 crop은 {scoring:,}개입니다. 나머지는 부분/다중/미연결/보류 등의 사유로 일반 CER에서 분리했습니다. 95%는 기하학적 기준이며 모든 잉크의 의미 범위 검수를 보장하지 않습니다.

R002처럼 Output 부분 crop에 전체 수식 GT를 붙이거나, R031처럼 분자·분모·Output이 나뉜 검출을 전체 영역의 인식 누락으로 세지 않았습니다. 미연결 검출을 빈 문자열 정답/확정 FP로 처리하지 않았습니다. 이 평가 단위 정리 자체로 모델이 개선됐다고 표현하지 않았습니다.

| 실제 검출의 완전 단일 GT 공통 분모 | crop / 문자 | A | B | C |
|---|---:|---:|---:|---:|
{chr(10).join(strict_md)}

한글 실제 app 경로는 2페이지의 저장 출력 57개뿐이며, 엄격한 비교는 6개/74자에 불과합니다. C의 이 작은 분모 개선을 전체 사용 성능 개선으로 확대하지 않습니다. 공개 도식은 원본 page 경로, 실제 app은 기존 전처리 경로로 구분했습니다.

## 변화한 입력만의 진단

| 범위 경고 제외 중 자동 분리된 native GT crop | crop / 문자 | A | B | C |
|---|---:|---:|---:|---:|
{chr(10).join(changed)}

전체 점수 외에 처리 방법이 실제로 달라진 입력도 고정 분모로 모두 보고했습니다. 이 부분집합은 영상의 실제 다중 행 annotation이 아닌 자동 분리 후보 집합입니다. 특히 단어 crop을 다중 행으로 오인해 B의 부가 문자가 늘었습니다. 일부 사례가 좋아졌어도 전체 회귀를 상쇄하지 못했습니다.

| native GT 범위 경고 제외 | CER 차이 vs A | 페이지 bootstrap 95% 구간 | 개선/악화 crop | 정답 획득/상실 |
|---|---:|---:|---:|---:|
{chr(10).join(ci_md)}

Bootstrap은 같은 페이지의 crop을 묶어 5,000회 재표집했고 seed20261112를 사용했습니다. 필자/문서 독립성의 증거나 새로운 독립 test 검정이 아닙니다.

## 기존 핵심 사례의 처리 범위

| 사례 | 자동 분리 판단 | 결과 |
|---|---|---|
{chr(10).join(anchor_md)}

실제 두 행이 있는 i=0/swapped=false는 획 연결 안전 조건 때문에 분리하지 못했습니다. until in time이 위쪽 작은 글자로 배치된 사례도 깨끗한 수평 공백 분리가 되지 않았습니다. 이 사례를 해결한 것으로 보고하지 않았습니다. R001의 윗줄 혼입과 R019의 문자권 오치환도 남아 있습니다. 이 미적용 범위는 이번 접근의 중요한 한계입니다.

다중 native 단어가 들어 있는 검출 crop은 읽기 순서 GT를 임의 합성하지 않고, 완전 포함 단어의 존재만 보조 진단했습니다. 590개 crop/1,293개 단어 관측에서 A {presence['methods']['A']['found']}/1293({pct(presence['methods']['A']['recall'])}), B {presence['methods']['B']['found']}/1293({pct(presence['methods']['B']['recall'])}), C {presence['methods']['C']['found']}/1293({pct(presence['methods']['C']['recall'])})입니다. 중복 단어 개수를 고려하고 부분 문자열(in/ until)은 구분했습니다. 정밀도·읽기 순서 정확도·전체 페이지 CER가 아닙니다.

## 왜 악화됐는가

validation에서 본문 위·아래의 점과 잔여 획이 추가 행으로 잡힌 사례가 있습니다. B가 이를 따로 읽으면서 점·숫자 등을 반복 생성했고, 길이 한도에 도달한 출력도 보존했습니다. C는 이 현상을 줄였지만 일부 원래 맞던 단어/표기를 잃었습니다. 잘못된 행 분리를 그대로 펼친다고 해결되지는 않았습니다.

한편 진짜 목표 다중 행의 기울기·연결 획·서로 다른 높이 배치에서는 안전 조건 때문에 fallback했습니다. 즉 현재 행 제안의 정밀도와 대상 커버리지가 모두 제한됩니다. 이 근거만으로 LoRA 추가 학습이나 GT 삭제를 정당화할 수 없습니다.

## 자원·재현·실패

추가 neural call 총 {resource['actual_calls']:,}회: validation 390회(기존 출력 재현 sentinel8 포함), test 2,357회입니다. validation inference {resource['validation_seconds']:.2f}초, test {resource['test_seconds']:.2f}초, peak CUDA allocated {resource['peak_cuda_GiB']:.3f}GiB, CPU 준비 {resource['preparation_seconds']:.2f}초, 새 variant PNG {resource['variants_MiB']:.2f}MiB입니다. 모델 적재 시간과 기타 분석/보고서 작성 시간은 별도 runtime/log에 있습니다.

기존 출력 sentinel 8/8 byte 문자열 재현, source crop 해시 검증, 분리띠 픽셀 재결합 검사에 통과했습니다. 모델 실행 실패는 0입니다. test의 생성 길이 한도 도달은 B5개/C1개, validation은 B2개이며 삭제/재시도/정상 출력 대체 없이 점수와 화면에 포함했습니다. 준비 스크립트의 JSON 키(page_id) 연결 오류 1회는 신경망 호출 전에 고쳤고 최초 로그를 보존했습니다. 전처리/분리 임계값은 validation/test 출력을 보고 수정하지 않았습니다.

같은 이미지 해시와 추론 계약은 결과를 재사용했습니다. A의 test 9,401개는 저장 출력을 사용했으므로 이 실험의 wall time만으로 배포 속도 우위를 주장하지 않습니다. 논리 모델 호출 수는 test A9,401/B10,214/C9,401입니다. B/C가 fallback한 test 8,629개는 추가 호출이 없습니다.

## 최종 판단과 다음 투자의 조건

이번 두 자동 방식은 **채택하지 않습니다**. 기존 고정 LoRA의 전체 crop 처리를 유지합니다. application에 새 방식을 적용하거나 LoRA/GT를 수정하지 않았습니다.

다음 투자가 필요하다면, 학습보다 먼저 텍스트 행과 점·선·잔여 획을 구분하면서 실제 겹친 다중 행까지 다루는 행 추출 근거를 validation에서 확보해야 합니다. 특히 i=0과 위쪽 작은 단어의 픽셀을 모두 보존하는지부터 확인해야 합니다. 그 근거 없이 분리 임계값을 test에 맞춰 반복 조정하거나 일부 좋아진 사례만 골라 확대하지 않습니다. 이번 test는 이미 열람된 탐색 집합이며 독립 성능/실사용 일반화 검증 완료로 표현하지 않습니다.

전체 수치 `test-evaluation.json`, 모든 사례 `test-case-results.jsonl`, validation 선택 기록 `validation-decision.json`, 설정/입력 잠금 `protocol.json`·`test-lock.json`, 원본 보존 확인 `verification.json`을 제공합니다. 원본 LoRA/GT/앱/기존 결과는 전후 해시로 확인합니다.
'''
    (ROOT/'REPORT.md').write_text(report)
    print('Rendered',len(selected),'examples; scope CER cases',scoring,'; no adoption')


if __name__=='__main__':
    main()
