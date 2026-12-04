"""Read-only measured report with mandatory successes, unresolved cases and regressions."""
import hashlib,html,json,shutil
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'ocr_multiline_comparison_20261112_01'
NAMES={'mixed':'한글·혼합 / 행','fc_a':'FC-A / 영역','hdbpmn':'hdBPMN / 단어'}


def read(name):return json.loads((ROOT/name).read_text())
def rows(name):return [json.loads(x) for x in (ROOT/name).read_text().splitlines() if x.strip()]
def pct(v):return 'N/A' if v is None else f'{100*v:.2f}%'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def asset(path):
    p=Path(path);key=sha(p);name='assets/'+key[:24]+p.suffix.lower()
    if not (ROOT/name).exists():shutil.copyfile(p,ROOT/name)
    assert sha(ROOT/name)==key
    return name


def main():
    (ROOT/'assets').mkdir(exist_ok=True)
    val=read('validation-evaluation.json');test=read('test-evaluation.json');decision=read('validation-decision.json')
    anchors=read('anchor-results.json');adoption=read('adoption-decision.json')
    vr,tr=read('validation-runtime.json'),read('test-runtime.json')
    vd,td=read('validation-detector-runtime.json'),read('test-detector-runtime.json')
    resource=dict(detector_calls=vd['actual_calls']+td['actual_calls'],recognizer_calls=vr['actual_calls']+tr['actual_calls'],
        detector_wall_seconds=vd['wall_seconds']+td['wall_seconds'],recognizer_inference_seconds=vr['inference_seconds']+tr['inference_seconds'],
        recognizer_peak_cuda_GiB=max(vr['peak_gpu_bytes'],tr['peak_gpu_bytes'])/2**30)
    (ROOT/'resource-summary.json').write_text(json.dumps(resource,indent=2)+'\n')
    vc=rows('validation-case-results.jsonl');tc=rows('test-case-results.jsonl');lookup={c['id']:c for c in tc}
    oldval={c['id']:c for c in [json.loads(x) for x in (PREVIOUS/'validation-case-results.jsonl').read_text().splitlines()]}
    oldtest={c['id']:c for c in [json.loads(x) for x in (PREVIOUS/'test-case-results.jsonl').read_text().splitlines()]}
    chosen=decision['chosen_name'];prior=[c for c in vc if c['scope_clean'] and oldval[c['id']]['segmentation']['rows']>1]
    noise=dict(prior_changed_clean_cases=len(prior),old_B_regressions=sum(oldval[c['id']]['scores']['B']['errors']>oldval[c['id']]['scores']['A']['errors'] for c in prior),
      old_C_regressions=sum(oldval[c['id']]['scores']['C']['errors']>oldval[c['id']]['scores']['A']['errors'] for c in prior),
      new_regressions=sum(c['scores'][chosen]['errors']>c['scores']['A']['errors'] for c in prior),
      new_interventions=sum(c['variants'][chosen]!=c['variants']['A'] for c in prior),
      meaning='paired OCR error comparison on previous automatic split candidates, not true text-line precision/recall')
    (ROOT/'noise-diagnostic.json').write_text(json.dumps(noise,indent=2)+'\n')
    selected=[];used=set()
    def add(c,label):
        if c['id'] not in used:selected.append(dict(c,example_label=label));used.add(c['id'])
    for key,label in [('gt|fc_a:writer30_7|gt-95004','필수 사례: i=0 내용 복구'),
                      ('det|hdbpmn:ex07_writer0096|det-0017','필수 사례: until in time 미해결')]:add(lookup[key],label)
    for c in sorted(prior,key=lambda c:oldval[c['id']]['scores']['B']['errors']-oldval[c['id']]['scores']['A']['errors'],reverse=True)[:2]:add(c,'validation: 이전 점/잔여 획 행 분리 악화 사례')
    for c in vc:
        if c['scope_clean'] and c['scores'][chosen]['errors']<c['scores']['A']['errors']:add(c,'validation: 선택 후보의 오류 감소')
    for ds in ['fc_a','mixed','hdbpmn']:
        eligible=[c for c in tc if c['dataset']==ds and c['scope'] in ['gt','mixed'] and c['scores']['NEW'] is not None]
        bad=[c for c in eligible if c['scores']['NEW']['errors']>c['scores']['A']['errors']]
        if bad:add(max(bad,key=lambda c:c['scores']['NEW']['errors']-c['scores']['A']['errors']),ds+': 오류 증가 상위 (범위 위험 여부 별도 표시)')
    detections={}
    for phase in ['validation','test']:
        detections[phase]={(d['job_id'],d['scale']):d for d in rows(phase+'-detections.jsonl')}
    e=lambda x:html.escape(str(x));cards=[]
    for i,c in enumerate(selected,1):
        rid=f'E{i:02d}';new=chosen if c['phase']=='validation' else 'NEW';p=c['plans']['2']
        original=asset(c['crop_path']);newimages=[asset(c['image_index'][key]) for key in c['variants'][new]]
        detector=detections[c['phase']][c['crop_sha256'],2]
        with Image.open(c['crop_path']) as im:
            overlay=im.convert('RGB');draw=ImageDraw.Draw(overlay)
            for poly,score in zip(detector['polygons'],detector['scores']):
                if score<.60:continue
                xs=[p[0] for p in poly];ys=[p[1] for p in poly];b=[min(xs),min(ys),max(xs),max(ys)]
                draw.rectangle(b,outline='#1475d2',width=2)
            for number,b in enumerate(p.get('boxes',[]),1):
                draw.rectangle(b,outline='#d42f57',width=2);draw.text((b[0]+2,b[1]+2),str(number),fill='#d42f57',stroke_width=1,stroke_fill='white')
            overlay.save(ROOT/'assets'/f'{rid}-proposals.png')
        source=oldval[c['id']] if c['phase']=='validation' else oldtest[c['id']]
        texts={'A':c['texts']['A'],'OLD_B':source['texts']['B'],'OLD_C':source['texts']['C'],'NEW':c['texts'][new]}
        c['example_id']=rid;c['example_assets']=dict(original=original,new_inputs=newimages,proposals=f'assets/{rid}-proposals.png')
        panels=[]
        for method,label in [('A','기존 crop 전체'),('OLD_B','이전 빈 행 분리'),('OLD_C','이전 빈 행 펼침'),('NEW','새 텍스트 후보 펼침')]:
            m=c['scores']['A'] if method=='A' else (c['scores'][new] if method=='NEW' else source['scores']['B' if method=='OLD_B' else 'C'])
            info='CER=N/A · 복수/불완전 GT 범위' if m is None else f'오류 {m["errors"]}/{m["reference_chars"]}자 · CER {pct(m["cer"])}'
            panels.append(f'<div class="panel"><h3>{label}</h3><pre>{e(texts[method])}</pre><p class="muted">{e(info)}</p></div>')
        gt=c['evaluation_reference'] if c['evaluation_reference'] is not None else '유효 단일 GT 없음 · N/A'
        if c['word_targets']:gt+='\n완전 포함 native 단어: '+repr(c['word_targets'])
        cards.append(f'<article id="{rid}"><h2>{rid} · {e(c["example_label"])}</h2><p class="muted">{e(c["id"])} · {e(c["phase"])} · {e(c["scope_kind"])}</p><p>행 제안: <strong>{e(p["action"])} / {e(p["reason"])}</strong> · 원본 GT/좌표 수정 없음</p><p class="limits">범위 위험: {e(", ".join(c["scope_risks"]) or "자동 범위 경고 없음; 전사 정답 보증을 뜻하지 않음")}</p><pre class="gt">{e(gt)}</pre><div class="images"><div><h3>원 crop (실제 A 입력)</h3><a href="{e(original)}"><img loading="lazy" src="{e(original)}" alt="{rid} 원본"></a></div><div><h3>행 후보 · 파랑=검출 / 빨강=채택 crop·순서</h3><a href="{rid and c["example_assets"]["proposals"]}"><img loading="lazy" src="{e(c["example_assets"]["proposals"])}" alt="{rid} 행 후보"></a></div><div><h3>실제 새 LoRA 입력</h3>'+''.join(f'<a href="{e(path)}"><img loading="lazy" src="{e(path)}" alt="{rid} 새 입력"></a>' for path in newimages)+'</div></div><div class="outputs">'+''.join(panels)+'</div><details><summary>분리 근거·검출 점수·획 지지</summary><pre>'+e(json.dumps(p,ensure_ascii=False,indent=2))+'</pre></details></article>')
    (ROOT/'examples.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2)+'\n')
    vclean=val['groups']['mixed']['native_clean'];table=[];md=[]
    sets=[('Validation · 전체297개',val['groups']['mixed']['native_all'],chosen),
          ('Validation · 범위 경고 제외',vclean,chosen),
          ('Validation · 범위 위험69개',val['groups']['mixed']['native_risk'],chosen)]
    for ds in ['mixed','fc_a','hdbpmn']:sets.append(('Test '+NAMES[ds]+' · 전체 GT',test['groups'][ds]['native_all'],'NEW'))
    for ds in ['mixed','fc_a','hdbpmn']:sets.append(('Test '+NAMES[ds]+' · 범위 경고 제외',test['groups'][ds]['native_clean'],'NEW'))
    for label,g,new in sets:
        table.append(f'<tr><td>{e(label)}</td><td>{g["cases"]} / {g["reference_chars"]:,}</td><td>{pct(g["A"]["cer"])}</td><td>{pct(g[new]["cer"])}</td><td>{g["A"]["exact"]} → {g[new]["exact"]}</td></tr>')
        md.append(f'| {label} | {g["cases"]} / {g["reference_chars"]:,} | {pct(g["A"]["cer"])} | {pct(g[new]["cer"])} | {g["A"]["exact"]} → {g[new]["exact"]} |')
    header='i=0 복구와 점·잔여 획 유해 분리 감소를 확인했지만, 전체 채택 기준은 통과하지 못했습니다.'
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RADU · 텍스트 행 제안 개선</title>
<style>body{{margin:0;background:#f2f5f8;color:#182b40;font:15px/1.65 system-ui,-apple-system,sans-serif}}header{{background:#172d46;color:white;padding:25px 30px}}main{{max-width:1450px;margin:auto;padding:20px}}section,article{{background:white;border:1px solid #d7e1ed;border-radius:10px;padding:20px;margin-bottom:20px}}h1{{font-size:25px;margin:0}}h2{{font-size:20px}}h3{{font-size:14px}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:9px;border-bottom:1px solid #e2e8ef}}.table{{overflow:auto}}.note{{background:#edf5ff;padding:14px}}.images{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}}.images img{{display:block;max-width:100%;max-height:230px;object-fit:contain;margin:auto}}.outputs{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:15px}}.panel{{background:#f8fafc;padding:12px;border:1px solid #dce5ef;border-radius:6px;min-width:0}}pre{{font:14px/1.6 ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:260px;overflow:auto}}.gt{{background:#fff6e6;padding:10px}}.muted{{font-size:13px;color:#627388;overflow-wrap:anywhere}}.limits{{font-size:13px;color:#81552b}}summary{{cursor:pointer}}a{{color:#245e9e}}@media(max-width:850px){{main{{padding:10px}}.images,.outputs{{grid-template-columns:1fr}}}}</style>
<header><h1>RADU · テキスト 행 제안 개선</h1><p>LoRA·GT·앱 고정 · validation 선택 → test 잠금 검증 · 2026-11-13 KST 완료</p></header><main><section><h2>{header}</h2><p>선택: 기존 PP-OCRv6 고정 검출기의 2배 ROI 입력 + 획 지지 검사 + 기하 순서로 원 픽셀 행 펼침. LoRA의 prompt·가중치·추론 설정은 기존과 같습니다.</p><div class="note"><strong>i=0:</strong> swapped = false → i = 0 swapped = false (공백 차이 남음).<br><strong>until in time:</strong> 미복구. 위 작은 문구와 아래 response가 한 검출 블록으로 묶여 one_text_level로 fallback됐습니다.<br><strong>validation의 기존 자동 분리 21개:</strong> 이전 행별 읽기 악화17/펼침 악화8 → 새 방식 악화0. 새 개입0이므로 처리 회피에 의한 유해 효과 감소이며 실제 행 분리 정밀도/재현율을 뜻하지 않습니다.</div><div class="table"><table><thead><tr><th>같은 분모 내 비교</th><th>crop / 기준 문자</th><th>기존 A CER</th><th>새 방식 CER</th><th>정확 일치</th></tr></thead><tbody>{''.join(table)}</tbody></table></div><p>전체 성능은 개선되지 않아 운영 앱에 새 방식을 적용하지 않았습니다. validation은 기존 한글·혼합297개이며 공개 도식의 수식 배치를 대표하는 validation이라고 볼 수 없습니다. test는 이미 본 탐색 집합입니다.</p><p>추가 ROI 검출 {resource['detector_calls']:,}회, LoRA 인식 {resource['recognizer_calls']}회(재현 확인8 포함). 두 종류의 모델 호출을 구분합니다. 새 학습·패키지·가중치 설치는 없습니다.</p><p><a href="REPORT.md">전체 보고서</a> · <a href="test-evaluation.json">전체 수치</a> · <a href="anchor-results.json">필수 두 사례</a> · <a href="validation-decision.json">validation 선택 기록</a> · <a href="test-case-results.jsonl">모든 test 결과</a></p></section><section><h2>개선·미해결·회귀를 함께 보기</h2><p>{' · '.join('<a href="#'+c['example_id']+'">'+c['example_id']+'</a>' for c in selected)}</p></section>{''.join(cards)}</main></html>'''
    page=page.replace('テキスト 행','텍스트 행')
    page=page.replace('전체 성능은 개선되지 않아 운영 앱에 새 방식을 적용하지 않았습니다.',
        'clean validation에서 실제 새 개입은 1개/24자뿐이고, 전체 validation297개는 993→1034오류로 악화됐습니다. 범위 경고69개는 사전에 정한 별도 층이며 이번 출력을 보고 새로 제외한 것이 아닙니다. 전체 성능은 개선되지 않아 운영 앱에 새 방식을 적용하지 않았습니다.')
    (ROOT/'comparison.html').write_text(page)
    report=f'''# 텍스트 행 제안 개선 검증

2026-11-12 시작, 2026-11-13 Asia/Seoul 완료. 기존 LoRA·GT·RADU 앱·상위 page 검출/전처리는 유지했다. 모든 변경은 이 실험 디렉터리의 행 제안·검증 코드에 한정했다.

**{header}** 새 방식을 기본 처리로 적용하지 않았다. [원본 crop·후보·실제 새 입력·출력 비교](comparison.html)에서 성공과 실패를 함께 확인할 수 있다.

## 변경한 부분

기존의 빈 행 분리 대신, 이미 설치된 PP-OCRv6_medium_det의 고정 가중치를 ROI 내부 텍스트 후보 제안에 사용했다. 새 모델이나 가중치를 추가하지 않았다. score0.60 이상과 획 높이/분포·반복 작은 점 여부를 함께 검사했다. 높은 검출 score를 정답 확률로 표현하지 않는다.

같은 높이의 단어 조각은 한 행으로 취급해 원 crop을 유지했다. 둘 이상의 높이가 있고 분석용 잉크 마스크의85% 이상이 후보 bbox 합집합에 들어오는 경우에만 새 처리를 했다. 이85%는 GT coverage가 아니다. 후보 밖의 상당한 잉크가 남으면 fallback했다. bbox 내부 RGB는 원본 픽셀을 그대로 쓰고, 펼침의 여백만 추가했다. 2배 보간은 검출 입력에만 사용하고 실제 LoRA 패치는 원 크기였다.

validation에서 원/2배 검출 × 독립 인식/펼침의4후보를 비교했다. 선택은 N4(2배 검출+펼침)였다. 선택 후 selection-lock을 기록했고 test에는 한 후보만 적용했다. GT 문자열·GT bbox·리뷰·LoRA 출력을 행 제안이나 입력 구성에 사용하지 않았다. GT는 평가용 원문으로만 유지했다.

LoRA 계약은 기존 singleton-v1: BF16/SDPA, seed42 매 입력, OCR:, greedy/1beam, max_new_tokens128, pixels112896/200704, batch1, left padding이다. adapter SHA-256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`. 학습 가능한 parameter/optimizer step은0이다.

## validation의 선택 근거와 한계

주요 분모228개/4809자에서 기존668오류 → N4 667오류, CER13.89% →13.87%, 정확 일치51개 동일이었다. clean 집합에서 실제 개입은1개/24자이고 나머지는 A를 재사용했다. 개선은1문자라 사전 채택 기준(CER0.5%p 이상 감소)을 충족하지 못했다. 다른 후보의 clean 오류 수는 N1/N2 668, N3 670이다.

전체 validation297개는 기존993오류 →1034오류로 악화됐고, 범위 위험69개는325→367오류였다. 범위 경고 제외228개는 이전 실험에서 미리 고정된 분모이며 이번 결과를 보고 새로 제외한 것이 아니다. 위험 집합의 score는 주변 텍스트/GT 범위 차이에 민감하지만, 악화 수치 자체는 숨기지 않았다. 따라서 clean의1문자 개선을 validation 전반의 개선으로 표현하지 않는다.

이전 자동 분리 후보 중 범위 경고가 없는21개에서 이전 행별 읽기는17개, 이전 펼침은8개가 A보다 악화됐다. 새 N4는 이21개에 개입하지 않아 악화0이었다. 이는 불필요한 별도 인식을 피한 개선이며, 텍스트 행 정답 bbox가 없어 행 검출 precision/recall로 해석하지 않는다.

이 validation은 한글·혼합297개다. 공개 도식의 분수/수식/작은 주석을 대표하는 별도 validation까지 확보했다는 뜻은 아니다. 이런 범위 차이는 이후 test 공개 도식 회귀를 해석할 때 중요하다.

## 고정 test 성능

| 범위 | crop / 문자 | 기존 A CER | 새 방식 CER | 정확 일치 A→새 |
|---|---:|---:|---:|---:|
{chr(10).join(md)}

서로 다른 표 행은 분모가 다르므로 교차 비교하지 않는다. 전체 GT와 자동 범위 경고 제외 집합을 모두 공개했다. 부분/다중/미연결 GT의 일반 CER는 N/A로 유지했다. 평가 기준은 이전 실험과 같고 원문 GT를 고치거나 새 전사 GT를 만들지 않았다.

test9401개 중175개에만 새 입력이 만들어졌고 나머지는 A를 유지했다. 이전 빈 행 분리/펼침의772개보다 개입이 줄었다. 해당 단어/영역의 실제 텍스트 행 개수를 새 정답으로 확정한 수치는 아니다. scope와 모든 분모는 test-cases.json과 test-evaluation.json에 있다.

## 필수 두 사례

### i=0: 내용 복구, 완전 일치는 아님

GT는 `i=0 swapped=false` 그대로다. 기존/이전 B/C는 `swapped = false`, 새 방식은 `i = 0 swapped = false`다. 검출기가 두 높이의 제안을 주었고 새 방식이 적용됐다. i=0은 복구됐지만 공백 표기 차이가 있어 GT와 정확 일치라고 보고하지 않는다. 전체 FC-A 성능 개선을 이 한 사례로 대신하지 않는다.

### until in time: 미해결

검출기는 왼쪽 asks external과 오른쪽 작은 주석+response를 두 bbox로 제안했다. 오른쪽의 위·아래 글자가 한 블록에 묶여 두 제안의 y범위가 비슷했고 one_text_level로 판단해 A로 fallback했다. 결과는 여전히 `asks external response`, 완전 포함 native 단어 존재는3/6이다.

이는 이번 경로가 위의 작은 행을 독립 입력으로 제공하지 못했다는 근거다. 분리된 until in time을 LoRA가 읽지 못했다고 증명한 것은 아니다. 이 test 결과를 보고 후보나 threshold를 바꿔 재추론하지 않았다.

## 남은 회귀

FC-A 수식에서는 분자·분모·Output을 일반 텍스트 줄처럼 펼치며 구조/순서가 손상된 사례가 있었다. 잉크 포함률이 높아도 의미 관계 보존을 보장하지 않는다. bbox가 겹치면 XY-cut fallback 순서도 바뀔 수 있다. 단순 잔여 획 제거 성공으로 수식 처리까지 개선됐다고 볼 수 없다.

한글 전체235개는 기존675오류 →686오류, 범위 경고 제외192개는545→547오류였다. FC-A 전체는1198→1268, hdBPMN 전체는4424→4550이다. hdBPMN 범위 경고 제외2746단어에는 새 개입0으로 기존과 같았다. 수식/배치와 범위 위험 집합에 남은 문제를 숨기지 않았다.

복수 native 단어가 완전 포함된 검출590개/1293단어 관측의 존재 진단은 기존916/1293, 새916/1293으로 같았다. 읽기 순서 GT를 임의 합성하지 않았고 full-page CER/FP precision으로 해석하지 않았다. 이전 B/C 결과도 같은 입력·분모로 test JSON/사례 화면에 함께 남겼다.

## 비용·재현·보존

ROI 검출 {resource['detector_calls']:,}회(validation592/test6969), 고정 LoRA 인식 {resource['recognizer_calls']}회(validation34/test175, 원 출력 재현8 포함). 검출 wall {resource['detector_wall_seconds']:.2f}초, 인식 loop {resource['recognizer_inference_seconds']:.2f}초, Torch peak allocated {resource['recognizer_peak_cuda_GiB']:.3f}GiB다. 이 메모리는 Paddle를 포함한 합산 peak가 아니다. 준비/I/O/분석/보고서 작성은 별도다. 기존 A·이전 B/C는 캐시를 재사용했으므로 이 값으로 배포 속도 비교를 주장하지 않는다.

검출/인식 실행 실패0, optimizer step0. 모델/패키지 설치·유료 자원 사용·다른 작업 종료·기존 파일 삭제는 없다. 원본 source·GT·모델·앱은 전후 해시로 검증한다. 재현 sentinel8개는 기존 문자열과 일치했다.

원래 이전 B/C의 개입 수는 새 variant schema에 없는 필드라0으로 기본 집계되는 메타데이터 연결 문제가 있었다. 최종 메타데이터에서 원래 case 입력해시를 다시 대조해 각각772로 교정했다. 원 집계는 test-evaluation.raw.json, 교정 근거는 metadata-amendment.json에 보존했다. 점수·분모·후보·입력·원 GT·모델·선택은 바꾸지 않았다. 잠근 제안/추론/평가 코드는 그대로 두고 별도 finalize_metadata.py만 실행했다.

## 판단

점/잔여 획을 별도 텍스트처럼 읽는 유해 효과는 줄었고 i=0은 내용 수준에서 복구됐다. 그러나 until in time은 행 제안 단계에서 아직 합쳐지며, 전체 test CER는 개선되지 않고 수식 회귀가 늘었다. **개선 코드는 이 실험 폴더에 보존하고 운영 기본 방식은 유지한다.**

다음 검증이 필요하다면 작은 주석+본문을 블록 내부에서 다시 분리하는지, 수식은 텍스트 행으로 평탄화하지 않는지를 공개 도식 형태도 포함한 validation에서 먼저 입증해야 한다. 현재 test에 맞춰 예외/좌표를 추가하지 않았다. 이미 본 소규모 탐색 test이며 독립 test·필자 일반화·실사용 검증 완료로 표현하지 않는다.
'''
    (ROOT/'REPORT.md').write_text(report)
    print('Rendered',len(selected),'cases; validation-selected N4; partial anchor recovery; no adoption')


if __name__=='__main__':main()
