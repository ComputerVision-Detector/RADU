"""Measured report only: no input selection or model calls."""
import html,json,hashlib,shutil
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'ocr_textline_refinement_20261112_01'
NAMES={'fc_a':'FC-A 영역','hdbpmn':'hdBPMN 단어','mixed':'한글·혼합 행'}
def read(n):return json.load(open(ROOT/n))
def rows(n):return [json.loads(l) for l in open(ROOT/n)]
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def asset(path):
    p=Path(path);name='assets/'+hashlib.sha256(p.read_bytes()).hexdigest()[:24]+p.suffix.lower()
    if not (ROOT/name).exists():shutil.copyfile(p,ROOT/name)
    return name
def main():
    (ROOT/'assets').mkdir(exist_ok=True)
    v,t=read('validation-evaluation.json'),read('test-evaluation.json');decision=read('validation-decision.json');chosen=decision['chosen_name']
    vc,tc=rows('validation-case-results.jsonl'),rows('test-case-results.jsonl');lookup={c['id']:c for c in tc}
    prev={c['id']:c for c in [json.loads(l) for l in open(PREVIOUS/'test-case-results.jsonl')]}
    summary={}
    for phase,cs in [('validation',vc),('test',tc)]:
        protected=[c for c in cs if c['plans']['2']['math_guard']['protected']]
        m=chosen if phase=='validation' else 'NEW'
        summary[phase]=dict(protected=len(protected),inputs_equal_A=sum(c['variants'][m]==c['variants']['A'] for c in protected),outputs_equal_A=sum(c['texts'][m]==c['texts']['A'] for c in protected),
            native_protected=sum(c['scope_kind']=='native_gt' for c in protected),meaning='image-only bar heuristic, not complete math detection or formula correctness')
    save('math-protection-summary.json',summary)
    runtimes=[read('validation-round1/validation-runtime.json'),read('validation-runtime.json'),read('test-runtime.json')]
    detectors=[read('validation-page-runtime.json'),read('validation-detector-runtime.json'),read('test-detector-runtime.json')]
    resources=dict(recognizer_calls=sum(r['actual_calls'] for r in runtimes),sentinel_calls=sum(r['sentinel_calls'] for r in runtimes),
        recognizer_jobs=sum(r['jobs'] for r in runtimes),recognizer_failures=sum(r['failures'] for r in runtimes),
        recognizer_load_seconds=sum(r['load_seconds'] for r in runtimes),recognizer_loop_seconds=sum(r['inference_seconds'] for r in runtimes),
        peak_torch_allocated_GiB=max(r['peak_gpu_bytes'] for r in runtimes)/2**30,
        page_detector_calls=detectors[0]['actual_calls'],ROI_detector_calls=sum(r['actual_calls'] for r in detectors[1:]),
        detector_failures=sum(r['failures'] for r in detectors),detector_seconds=sum(r['seconds'] for r in detectors),
        preparation_seconds=sum(read(n)['seconds'] for n in ['validation-round1/validation-preparation.json','validation-preparation.json','test-preparation.json']),
        includes_rejected_validation_round=True,optimizer_steps=0,shared_environment_changes=0)
    save('resource-summary.json',resources)
    selected=[];seen=set()
    def add(c,label):
        if c['id'] not in seen:selected.append(dict(c,example_label=label));seen.add(c['id'])
    add(lookup['gt|fc_a:writer30_7|gt-95004'],'필수: i=0 이전 복구 유지 실패')
    add(lookup['det|hdbpmn:ex07_writer0096|det-0017'],'필수: until in time 분리·복구 실패')
    protected=[c for c in tc if c['scope_kind']=='native_gt' and c['scores']['A'] and c['plans']['2']['math_guard']['protected']]
    for c in sorted(protected,key=lambda c:c['scores']['PREV']['errors']-c['scores']['A']['errors'],reverse=True)[:2]:
        add(c,'수식 참조: 원 입력 유지·직전 오류 회피' if c['math_reference'] else '비수식 보호 오탐: 원 입력 유지·직전 오류 회피')
    for ds in ['fc_a','hdbpmn','mixed']:
        native=[c for c in tc if c['dataset']==ds and c['scope_kind']=='native_gt' and c['scope_clean'] and c['scores']['NEW']]
        bad=[c for c in native if c['scores']['NEW']['errors']>c['scores']['A']['errors']]
        if bad:add(max(bad,key=lambda c:c['scores']['NEW']['errors']-c['scores']['A']['errors']),ds+': clean 오류 증가 상위')
    gains=[c for c in tc if c['scope_kind']=='native_gt' and c['scope_clean'] and c['scores']['NEW'] and c['scores']['NEW']['errors']<c['scores']['A']['errors']]
    if gains:add(max(gains,key=lambda c:c['scores']['A']['errors']-c['scores']['NEW']['errors']),'개별 오류 감소: 전체 개선으로 해석하지 않음')
    r1={c['id']:c for c in rows('validation-round1/validation-case-results.jsonl')}
    recovered=[c for c in vc if c['scope_kind']=='native_gt' and c['scope_clean'] and r1[c['id']]['scores']['P']['errors']>c['scores']['P']['errors']]
    if recovered:add(max(recovered,key=lambda c:r1[c['id']]['scores']['P']['errors']-c['scores']['P']['errors']),'validation: 과도한 분리 억제 효과')
    bad=[c for c in vc if c['scope_kind']=='native_gt' and c['scope_clean'] and c['scores'][chosen]['errors']>c['scores']['A']['errors']]
    if bad:add(max(bad,key=lambda c:c['scores'][chosen]['errors']-c['scores']['A']['errors']),'validation: 최종 후보에도 남은 회귀')
    cards=[];e=lambda x:html.escape(str(x))
    for i,c in enumerate(selected,1):
        eid=f'E{i:02d}';m=chosen if c['phase']=='validation' else 'NEW';p=c['plans']['2'];original=asset(c['crop_path'])
        with Image.open(c['crop_path']) as im:
            overlay=im.convert('RGB');draw=ImageDraw.Draw(overlay)
            for parent in p.get('parents',[]):
                draw.rectangle(parent['bbox'],outline='#0879c9',width=2)
                for child in parent['children']:draw.rectangle(child,outline='#9b61d1',width=1)
            for bar in p['math_guard']['bars']:draw.line(bar['line'],fill='#13834b',width=3)
            for j,b in enumerate(p.get('boxes',[]),1):draw.rectangle(b,outline='#cf2856',width=2);draw.text((b[0],b[1]),str(j),fill='red')
            overlay.save(ROOT/'assets'/f'{eid}-overlay.png')
        newinputs=[asset(c['image_index'][k]) for k in c['variants'][m]]
        if c['phase']=='test':
            old=prev[c['id']];oldinputs=[asset(old['image_index'][k]) for k in old['variants']['NEW']]
        else:oldinputs=[]
        refs=c['evaluation_reference'] if c['evaluation_reference'] is not None else 'CER=N/A: 부분/다중/미연결 GT; 새 결합 GT를 만들지 않음'
        if c['word_targets']:refs+='\n완전 포함 native 단어 관측: '+repr(c['word_targets'])
        panels=[]
        for method,label in [('A','기존 전체 crop'),('PREV','직전 V1'),(m,'이번 고정 후보')]:
            if method not in c['texts']:continue
            s=c['scores'][method];score='CER=N/A' if s is None else f'오류 {s["errors"]}/{s["reference_chars"]} · CER {pct(s["cer"])}'
            panels.append(f'<div><b>{label}</b><pre>{e(c["texts"][method])}</pre><p>{score}</p></div>')
        c['example_id']=eid;c['example_assets']=dict(original=original,overlay=f'assets/{eid}-overlay.png',new_inputs=newinputs,previous_inputs=oldinputs)
        imgs=lambda paths:''.join(f'<a href="{e(path)}"><img src="{e(path)}" alt="{eid} 입력"></a>' for path in paths)
        cards.append(f'<article id="{eid}"><h2>{eid} · {e(c["example_label"])}</h2><p class="muted">{e(c["id"])} · {c["phase"]} · {e(c["scope_kind"])}</p><p>{e(p["action"])} / {e(p["reason"])}</p><p>범위 경고: {e(c["scope_risks"] or "자동 경고 없음; 전사 정확성 보증 아님")}</p><pre class="gt">{e(refs)}</pre><div class="images"><div><h3>원 crop / A 입력</h3>{imgs([original])}</div><div><h3>파랑 부모 · 보라 자식 · 빨강 최종 · 초록 보호선</h3>{imgs([c["example_assets"]["overlay"]])}</div><div><h3>이번 실제 LoRA 입력</h3>{imgs(newinputs)}</div></div><details><summary>직전 V1 실제 입력</summary>{imgs(oldinputs)}</details><div class="outputs">'+''.join(panels)+'</div><details><summary>기하 판정 원자료</summary><pre>'+e(json.dumps(p,ensure_ascii=False,indent=2))+'</pre></details></article>')
    save('examples.json',selected)
    mdrows=[];htmlrows=[]
    for phase,result in [('Validation',v),('Test',t)]:
        method=chosen if phase=='Validation' else 'NEW'
        for ds in ['fc_a','hdbpmn','mixed']:
            for scope,label in [('native_all','전체 native GT'),('native_clean','범위 경고 제외')]:
                g=result['groups'][ds][scope];prior=pct(g['PREV']['cer']) if phase=='Test' else '—'
                values=[phase+' '+NAMES[ds]+' · '+label,f'{g["cases"]}/{g["reference_chars"]}',pct(g['A']['cer']),prior,pct(g[method]['cer']),f'{g["A"]["exact"]}→{g[method]["exact"]}']
                mdrows.append('| '+' | '.join(values)+' |');htmlrows.append('<tr>'+''.join('<td>'+e(x)+'</td>' for x in values)+'</tr>')
    tableheader='| 범위 | crop/문자 | 기존 A CER | 직전 V1 CER | 이번 CER | 정확 일치 A→이번 |\n|---|---:|---:|---:|---:|---:|'
    anchors=read('anchor-results.json');traces=read('anchor-traces.json');testmath=t['groups']['fc_a']['math_reference_clean']
    report=f'''# 수식 보호·작은 문구 행 분리 비교

2026-11-13 Asia/Seoul. **이번 후보는 채택하지 않는다. until in time은 복구되지 않았고, i=0의 직전 복구도 유지하지 못했다.** 좁은 수식 참조 부분집합의 오류는 직전 V1 846→이번804로 줄었지만, 기존 전체 crop의786오류보다 나빴다. 구조 보존 성공률을 측정한 수치는 아니다. 실험 코드·결과만 새 폴더에 보존했고 운영 RADU·LoRA·GT는 바꾸지 않았다.

[원 crop·분리 근거·실제 입력·출력 비교](comparison.html), [모든 test 결과](test-case-results.jsonl), [사전 잠금](selection-lock.json), [최종 검증](verification.json).

## 변경 범위와 순서

이미 고정된 PP-OCRv6 2배 ROI 제안/획 지지를 재사용하고, 블록 내부 빈 공간의 재귀 분리, 중복 잉크 제거, 분수선 주변 위·아래 잉크를 보호하는 휴리스틱만 추가했다. 보호시 전체 원 crop을 그대로 사용한다. GT·OCR 문자열·리뷰·사례별 좌표를 분리 입력으로 쓰지 않는다. 실제 인식 패치는 원본 RGB 픽셀 그대로이며 펼침 여백만 추가한다. 페이지 전처리·검출·추론 계약·LoRA·GT·앱은 고정이다.

새 validation은 기존 한글·혼합297개 + 공개 validation에서 결과를 보지 않고 hash 순으로 고른 FC-A16/hdBPMN16페이지다. 공개 native GT792개와 페이지 검출 crop767개, 총1856개를 평가했다. 158페이지 중32페이지를 사용하고126페이지는 미사용으로 기록했다. test 페이지/원본 이미지 해시 중복0. 전체 validation이나 독립 일반화 검증으로 확대하지 않는다.

validation 1차는 한 행의 단어·글자를 잘라 과도한 재배치가 발생했다. clean 오류 A→P는 FC-A305→331, hdBPMN423→447, 혼합668→772였다. 이 결과를 보존한 뒤 실제 x범위가 겹치며 y잉크가 분리된 두 레벨 증거와 자식 획 지지를 요구하도록 좁혔다. rejected validation의 추론·자원도 총비용에 포함했다. 단위 테스트10개 통과 후 validation 2차 I(독립 인식)/P(한 줄 펼침)를 비교했다.

최종 P는 validation clean 오류 FC-A305→305, hdBPMN423→428, 혼합668→675였다. I는 각각305/435/935오류였다. P가 회귀가 작아 **진단용 후보로만** 선택됐으며 qualified_for_adoption=false다. 코드·설정·선택·입력 해시를 잠근 후 test9401개에 한 후보만 적용했다. test 결과를 보고 재설정하거나 재추론하지 않았다.

## 동일 분모 성능

{tableheader}
{chr(10).join(mdrows)}

서로 다른 영역/단어/행을 섞은 단일 CER는 만들지 않았다. 전체 GT와 사전에 정한 scope 위험 제외 분모를 함께 공개했다. native test4851개 + 검출4550개 중 전체 CER 가능6059개다. 다중/부분/미연결 검출 crop은 CER N/A이며 [평가 JSON](test-evaluation.json)에 조건부 단일 GT와 모든 분모·위험층·개선/악화 수를 남겼다. 정확 일치·CER는 NFC와 연속 공백 정규화 후 계산하되 equals 주변 공백 차이는 유지한다.

test에서는125개에만 새 입력을 사용했다(직전 V1 175개). 9276개는 A를 그대로 썼다. 검출된 다중 native 단어590crop/1293단어 관측의 존재 수는 A916, V1916, 이번905로 악화됐다. 이 수치는 읽기 순서/행 GT나 검출 precision/recall이 아니다. 페이지 bootstrap5000회 구간도 JSON에 보존했다. 기존 test를 반복 검토한 탐색 비교이므로 독립 test·실사용 일반화 검증 완료로 표현하지 않는다.

## 필수 누락 두 사례와 원인

**i=0:** GT `i=0 swapped=false`, A `swapped = false`, 직전 V1 `i = 0 swapped = false`, 이번 `swapped = false`. 직전의 내용 복구를 유지하지 못했다. 분수 보호 오인 때문은 아니다. 아래 부모가 위 행 잉크까지 포함해 최종 잉크 bbox [0,20,237,88]과 [74,1,150,36]이 y로 겹친다. 이번 엄격한 레벨 조건이 이를 같은 레벨로 되돌렸다. 위 부모 재분리에서 i의 점은 단독1성분으로 거절돼 원 부모 유지가 발생했다. 점을 잡음으로 독립 제거하는 대신 글자 본체와의 연결을 보존해야 한다. 직전 V1도 공백 차이로 GT 완전 일치는 아니었다.

**until in time:** A/V1/이번 모두 `asks external response`, 완전 포함 native 단어3/6, CER N/A. 오른쪽 제안에서 작은 위 문구와 아래 response가 좁게 맞닿고, 주변 도형 선도 잉크로 남아 빈 공간 투영만으로 두 텍스트 행을 분리하지 못했다. 실제 재귀가 선택한 y=9 절단의 위 조각은 텍스트 지지가 없었고, 수용한 아래 조각의 부모 잉크 포함은83.36%로90% 조건 미달이었다. 전체 부모로 돌아가 one_text_level이 됐다. [원 RGB·마스크](anchor-mask-diagnostic.png)와 [실제 분기 추적](anchor-traces.json)을 남겼다. **정상적으로 분리한 이 문구를 LoRA가 읽지 못했다고 입증한 실험은 아니다.**

코드 리뷰에서 잠근 평가기의 anchor 판정은 문자열 존재만 검사하며 실제 분리·문구 순서를 증명하지 못함을 확인했다. 잠근 코드/점수는 고치지 않고 [별도 분리 감사](anchor-separation-audit.json)에 실제 개입·분리 여부를 추가했다. 두 사례 모두 실제 분리0/내용복구0으로 미충족이며 미채택 결론에 영향은 없다. 향후 문자열 존재만으로 분리 성공을 인증해서는 안 된다.

## 수식 구조 보존의 실제 범위

보호 휴리스틱 적용은 validation {summary['validation']['protected']}개, test {summary['test']['protected']}개이며 모두 입력 해시·출력이 A와 같다. 해당 입력의 추가 평탄화를 회피했다는 의미다. GT 수식 정답이나 수식 검출 재현율을 보장하지 않는다. 도형 선을 분수선으로 오인할 수 있고, 분수선 없이 첨자/등호만 있는 식은 보호를 놓칠 수 있다.

좁은 GT 정규식 `[=<>\\[\\]^]|sqrt`에 해당하는 FC-A clean 부분집합 {testmath['cases']}개/{testmath['reference_chars']}자는 A {testmath['A']['errors']}, V1 {testmath['PREV']['errors']}, 이번 {testmath['NEW']['errors']}오류다. 직전보다 회귀는 줄었지만 A보다 나쁘다. 이 정규식 집합은 전체 수학 표기나 실제 수식 구조 보존의 정답 집합이 아니다. 이번에도 잔여 식/획이 일반 텍스트로 재배치된 회귀를 비교 화면에 포함했다.

## 자원·보존

새 페이지 검출 {resources['page_detector_calls']}회, ROI 검출 {resources['ROI_detector_calls']}회(추가 validation만, test는9401개 재사용), LoRA 인식 {resources['recognizer_calls']}회(1차 validation 포함, 재현 sentinel {resources['sentinel_calls']}회 포함)다. 검출 {resources['detector_seconds']:.2f}초, 영상 준비 {resources['preparation_seconds']:.2f}초, 인식 loop {resources['recognizer_loop_seconds']:.2f}초, 적재 {resources['recognizer_load_seconds']:.2f}초. Torch peak allocated {resources['peak_torch_allocated_GiB']:.3f}GiB는 Paddle/host RAM을 합한 peak가 아니다. 모든 단계/검증·보고서·전송 시간을 포함한 전체 턴 시간 또는 배포 throughput으로 해석하지 않는다. 실패0, 학습 가능한 parameter/optimizer step0, 추가 설치·유료 자원0. 전체 자원 통계는 [resource-summary.json](resource-summary.json).

LoRA SHA-256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5`. BF16/SDPA, seed42/입력, OCR:, greedy/beam1, token128, pixels112896/200704, batch1/left padding 고정. 기존 A/V1 및 같은 이미지 해시의 출력은 재사용했고 sentinel8개씩을 재검증했다. 원본 source10112파일·앱605파일·검출 가중치18파일 및 잠금/GT scope/파생 픽셀/독립 CER를 최종 검증한다. 재사용은 같은 모델·계약·픽셀에 한정한다.

## 판단

**기존 방식을 유지한다.** 이번 후보는 작은 문구 분리와 i=0 보존이라는 필수 조건도 실패했고 전체 수치도 회귀했다. 후보를 운영 기본값으로 연결하지 않았다. 다음 투자가 정당하려면 점·첨자와 본체의 귀속, 맞닿는 작은 주석과 본문의 행 소속, 수식의2차원 묶음을 같은 공개 validation에서 동시에 구분해야 한다. 지금의 빈 공간/집계 bbox만으로는 이 세 조건을 함께 충족하지 못했다. 이번 test에 맞춘 예외·좌표·정답 문자열·threshold 추가나 LoRA/GT 수정은 하지 않았다.
'''
    (ROOT/'REPORT.md').write_text(report)
    table='<div class="table"><table><tr><th>같은 분모</th><th>crop/문자</th><th>A CER</th><th>직전 V1</th><th>이번</th><th>정확 일치</th></tr>'+''.join(htmlrows)+'</table></div>'
    intro=f'''<section><h2>필수 두 사례와 전체 성능 모두 채택 조건 미충족</h2><p>until in time은 미복구, i=0의 직전 복구도 유지하지 못했습니다. 좁은 수식 참조 집합의 오류는 직전보다 줄었으나 기존 crop 기준선보다 회귀했습니다. 구조 보존 성공률을 측정한 수치는 아닙니다. LoRA·GT·운영 앱은 그대로 유지했습니다.</p><p>validation1856개에서 두 방식 비교 후 P를 진단용으로 고정 → test9401개 한 번 평가. test125개 개입, 보호 휴리스틱631개(비수식 오탐 포함). 입력 실패를 숨기거나 test에 맞춰 설정을 바꾸지 않았습니다.</p>{table}<p>전체/clean은 사전 scope 분모입니다. 서로 다른 영역·단어·행을 합쳐 비교하지 않습니다. 기존 test 반복 검토인 탐색 비교입니다.</p><p><a href="REPORT.md">전체 보고서</a> · <a href="test-evaluation.json">전체 수치·분모</a> · <a href="validation-decision.json">validation 선택</a> · <a href="anchor-traces.json">누락 원인 추적</a> · <a href="verification.json">보존·재현 검증</a></p><p>사례 선정: 필수2개, 보호 효과/오탐2개, 각 영역 clean 악화 상위, 개별 개선, validation 개선/잔여 회귀. 대표 화면이 평균을 대신하지 않습니다.</p></section>'''
    css='body{margin:0;background:#f2f5f8;color:#1c2e41;font:15px/1.65 system-ui}header{padding:25px;background:#18334c;color:white}main{max-width:1450px;margin:auto;padding:20px}section,article{padding:20px;margin-bottom:20px;background:white;border:1px solid #d4e0ec;border-radius:10px}h1{font-size:25px}h2{font-size:20px}h3{font-size:14px}.images,.outputs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px}.outputs>div{background:#f4f7fa;padding:12px}.images img,details img{max-width:100%;max-height:230px;object-fit:contain}.gt{background:#fff6df;padding:12px}pre{font:14px/1.6 monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:280px;overflow:auto}.muted{font-size:13px;color:#627388;overflow-wrap:anywhere}.table{overflow:auto}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #dbe4ef;text-align:left}a{color:#2465a0}summary{cursor:pointer}@media(max-width:850px){main{padding:10px}.images,.outputs{grid-template-columns:1fr}}'
    (ROOT/'comparison.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RADU 수식 보호·작은 문구 분리</title><style>'+css+'</style><header><h1>RADU · 수식 보호와 작은 문구 행 분리</h1><p>LoRA·GT 고정 · 2026-11-13 KST · 진단 후보 미채택</p></header><main>'+intro+''.join(cards)+'</main></html>')
    print(json.dumps(dict(examples=len(selected),resources=resources,math_protection=summary),ensure_ascii=False))
if __name__=='__main__':main()
