import json,pathlib,re,shutil,hashlib
from common import ROOT,REPO,read,save,lines
METHODS=['current','previous','new'];NAMES=dict(mixed='한글·혼합 출처',fc_a='FC-A',hdbpmn='hdBPMN')
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def asset(path):
    p=pathlib.Path(path);name=hashlib.sha256(p.read_bytes()).hexdigest()+p.suffix.lower()
    for old in ['ocr_bbox_router_20261113_01','ocr_radu_mixed_lora_20261113_01','ocr_layout_guard_refinement_20261113_01','ocr_multiline_comparison_20261112_01']:
        if (REPO/'data/experiments'/old/'assets'/name).exists():return '../'+old+'/assets/'+name
    (ROOT/'assets').mkdir(exist_ok=True);shutil.copyfile(p,ROOT/'assets'/name);return 'assets/'+name
def main():
    q=read(ROOT/'quality.json');math=read(ROOT/'math.json');t=read(ROOT/'timing.json')['all'];selection=read(ROOT/'selection.json');chosen=selection['chosen'];policy=read(ROOT/'diagnostic-policy.json');fit=read(ROOT/'fit-receipt.json');audit=read(ROOT/'audit.json');pages=read(ROOT/'pipeline-smoke.json');stats=[];tables={};cases=[]
    for phase in ['validation','test']:
        table=['| 평가 범위 | 유효/입력 | 현재 CER | 이전 후보 CER | 새 후보 CER | 정확 일치 현재→이전→새 |','|---|---:|---:|---:|---:|---:|']
        for key,v in q[phase].items():
            if key=='language_all_scopes':continue
            scope,domain,tier=key.split('|');stats.append(dict(phase=phase,scope=scope,domain=domain,tier=tier,**dict(v,methods=dict(parent=v['methods']['parent'],diagram=v['methods']['current'],previous=v['methods']['previous'],router=v['methods']['new']))))
            if tier=='all':table.append('| '+scope+' / '+NAMES[domain]+' | '+str(v['valid'])+'/'+str(v['inputs'])+' | '+' | '.join(pct(v['methods'][m]['cer']) for m in METHODS)+' | '+'→'.join(str(v['methods'][m]['exact']) for m in METHODS)+' |')
        tables[phase]='\n'.join(table)
        for r in lines(ROOT/(phase+'-case-results.jsonl')):
            cases.append(dict(id=r['key'],phase=phase,scope=r['scope'],domain=r['domain'],gt=r['reference'],texts=r['texts'],scores=r['scores'],experts=r['experts'],korean_scores=r['korean_scores'],Korean_GT=r['Korean_GT'],scope_kind=r['scope_kind'],scope_risks=r['scope_risks'],scope_clean=r['scope_clean'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image']),worse=r['new_worse_previous'],better=r['new_better_previous']))
    for c in cases:
        for field in ['texts','scores']:
            v=c[field];c[field]=dict(parent=v['parent'],diagram=v['current'],previous=v['previous'],router=v['new'])
        c.update(expert_current=c['experts']['current'],expert_previous=c['experts']['previous'],expert=c['experts']['new'],korean_score=c['korean_scores']['new'],previous_korean_score=c['korean_scores']['previous'],routing_harm=c['worse'],missed_gain=False)
    formula=[c for c in cases if c['scope']=='native' and c['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',c['gt'])]
    summary='한국어 보호와 비한국어 오보호, OCR 성능의 변화를 구분해 평가했습니다. 엄격한 validation 채택 기준은 통과하지 못해 기존 운영은 유지합니다.' if not chosen['eligible'] else 'Validation 채택 기준을 통과한 새 분류기를 test에서 비교했습니다. 공유 운영 앱은 변경하지 않았습니다.'
    (ROOT/'comparison-data.js').write_text('window.RADU_REPORT='+json.dumps(dict(summary=summary,stats=stats,cases=cases,formula=formula,timing=t,names=NAMES,policy=policy),ensure_ascii=False).replace('<','\\u003c')+';\n')
    rows=['| 범위 | 비한국어 GT | 현재 영문 경로 중 비한국어 GT | 오보호 이전→새 |','|---|---:|---:|---:|']
    for phase in ['validation','test']:
        for scope in ['native','detected']:
            v=q[phase]['language_all_scopes'][scope]['no_Hangul_GT'];rows.append('| '+phase+' / '+scope+' | '+str(v['cases'])+' | '+str(v['eligible_current_diagram'])+' | '+str(v['false_protection']['previous'])+'→'+str(v['false_protection']['new'])+' |')
    fp_table='\n'.join(rows);lang=q['test']['language_all_scopes']['native'];han=lang['Hangul_including_mixed'];only=lang['Hangul_no_Latin']
    mt=['| 범위 | 수/GT 문자 | 현재 CER | 이전 후보 CER | 새 후보 CER | 정확 일치 현재→이전→새 | 오보호 이전→새 |','|---|---:|---:|---:|---:|---:|---:|']
    for key,v in math.items():mt.append('| '+key.replace('|',' / ')+' | '+str(v['cases'])+'/'+str(v['chars'])+' | '+' | '.join(pct(v['methods'][m]['cer']) for m in METHODS)+' | '+'→'.join(str(v['methods'][m]['exact']) for m in METHODS)+' | '+str(v['false_protection']['previous'])+'→'+str(v['false_protection']['new'])+' |')
    mt='\n'.join(mt);pg=['| 실제 RADU 페이지 | bbox | 현재/이전/새 시간(초) |','|---|---:|---:|']
    for p in pages:pg.append('| '+p['kind']+' / '+p['page_id']+' | '+str(p['boxes'])+' | '+' / '.join(f'{p["seconds"][m]:.2f}' for m in METHODS)+' |')
    pg='\n'.join(pg);sums={m:sum(p['seconds'][m] for p in pages) for m in METHODS}
    linesmd=f'''# 한국어 보호 분류기의 영문·수식 오보호 감소 비교

2026-11-13 시작, 2026-11-14 완료(Asia/Seoul). **{summary}**

[전체 14,907개 원본·crop·GT·출력 비교](comparison.html) · [실제 RADU 4페이지](pipeline-comparison.html) · [호출 방법](USAGE.md)

## 범위와 구현

현재 HOG 라우터(current), 이전 한국어 보호 후보(previous), 새 분류기(new)를 비교했다. 기존 한국어 중심 LoRA와 영문 LoRA, GT·split·검출·crop·읽기 순서·OCR 프롬프트/seed/토큰 제한을 고정했다. **LoRA 학습 0 step, GT 수정 0**이며 공유 앱·기존 배포·이전 실험을 보존했다.

기존 라벨링 자료의 감사된 train 1,955개(한글 포함 1,400, 비한국어 555)에 공개 train negative 9,920개를 더한 동일 **11,875개**만 학습했다. 보류 386개와 validation/test는 학습에서 제외했다. 전사 원문을 바꾸지 않고 한글/Jamo 포함 이진 label만 사용했다. 혼합 bbox도 positive다.

이전 CNN의 convolution과 global max/mean head를 초기값으로 쓰고 2×4 spatial average pooling 문맥 head를 더했다. 새 문맥 head의 초기 weight는 0이므로 초기 logit은 이전 모델과 동일했다. 이전 CNN으로 train만 점수화해 어려운 비한국어에는 weight 4, 짧거나 낮은 점수의 한국어에는 weight 3을 줬다. Class 내부 평균 weight를 1로 정규화했다. 분류용 대비·gamma·약한 blur만 적용했으며 OCR 입력에는 적용하지 않았다.

Seed 42, AdamW lr .0003/wd .0001/batch 32, 24 epoch 한 번으로 {fit['classifier_optimizer_steps']:,} classifier step을 실행했다. Epoch 8/16/24 세 checkpoint만 비교했다. 총 학습·train 점수·validation 점수 시간은 {fit['seconds']:.2f}초다. 새 설치·다운로드·유료 자원은 없었다. 런타임 특징은 RGB뿐이며 GT·경로·id·source·OCR 출력 문자열을 쓰지 않는다. 기존 parent 선택은 유지하고 current diagram 선택만 보호할 수 있다.

## Validation 선택

선택 epoch **{chosen['epoch']}**, 임계값 **{chosen['threshold']:.16g}**. 이전 임계값은 정확히 `.000693119396727576`이다. 모델·입력·코드·정책을 test 전에 해시로 잠갔다. Test를 본 후 재학습·threshold 수정·모델 재선택을 하지 않았다.

선별 초기에 '한국어 보호'와 '한글·혼합 출처 전체 OCR 무회귀'를 한 flag로 묶었다. 한국어 보호를 유지했어도 그 출처의 비한국어 결과 1문자 차이 때문에 진단 선별에서 제외되는 문제를 test 전에 정정했다. **엄격한 채택 기준은 그대로 유지**하고 두 flag를 분리했다. 근거와 초기 선택은 [SELECTION_SCOPE_REVISION.md](SELECTION_SCOPE_REVISION.md), `initial-selection/`에 있다. 학습·가중치 3개는 다시 만들지 않았다.

엄격한 채택 여부는 **{chosen['eligible']}**다. 실패 사유: `{'; '.join(chosen['reasons'])}`. 한국어 GT 영문 경로 0, 한국어 오류 무회귀, 비한국어 오보호 20% 이상 감소뿐 아니라 출처 전체 오류·정확 일치, 공개 영문 개선 90% 이상 유지·각 층 CER 손실 .5%p 이내와 수식/코드 손실 .5%p 이내도 요구했다. 진단 후보가 일부 지표를 개선해도 채택 통과로 표현하지 않는다.

{tables['validation']}

## 언어 분류와 Test OCR

오보호는 **유효 GT에 한글이 없고 현재 diagram인 bbox를 guard가 parent로 되돌린 경우**다. 현재 라우터의 추가 guard 오보호는 정의상 0이며 완전한 언어 분류 정답률을 뜻하지 않는다. 이미지 전체 전사를 보장하지 않는 GT/crop 범위는 clean/risk로 분리했다. GT가 없는 N/A를 비한국어로 간주하지 않았다.

{fp_table}

한국어 GT가 있는 native test **{han['cases']}개 / {han['chars']}문자**의 영문 경로 수는 현재/이전/새 **{' / '.join(str(han['diagram'][m]) for m in METHODS)}개**다. 이 집합의 문자 오류는 **{' / '.join(str(han['methods'][m]['errors']) for m in METHODS)}개**다. 한글 포함·Latin 없음 집합 {only['cases']}개 / {only['chars']}문자의 오류는 **{' / '.join(str(only['methods'][m]['errors']) for m in METHODS)}개**이며 고정 기존 LoRA의 오류는 {only['methods']['parent']['errors']}개다. 검출 한국어 GT는 validation 0개, test 2개/24문자뿐이므로 검출 crop 전체의 한국어 보호 일반화 근거는 제한적이다.

{tables['test']}

분류 오류와 그에 따른 expert 선택 오류를 전부 OCR 점수에 포함했다. 올바른 언어 경로가 항상 더 좋은 OCR 출력을 보장하지 않는다. Expert 선택이 바뀌어 오히려 나빠진 사례도 전체 비교 화면에서 검색할 수 있다.

Native 4,851개는 입력·모델·설정 해시가 같은 고정 expert 출력을 재사용하고 새 분류만 적용했다. 검출 4,550개/183페이지는 세 방식 모두 새 추론했다(**13,650 OCR 호출**). 실제 선택·출력은 고정 expert cache에서 예상한 결과와 방식별로 모두 일치했다. 검출 CER 유효 분모는 **1,208/4,550**, **3,342개는 N/A**다. N/A는 시간·호출·선택 분모에 포함했고 서로 다른 단위의 CER를 합치지 않았다.

## 수식·코드 전사

{mt}

정규식은 validation 수식·코드 전사 유지 기준과 test 유형 진단에만 사용했다. 모든 OCR은 동일한 `OCR:`이며 수식 전용 프롬프트나 LaTeX 구조 평가는 추가하지 않았다. `until in time` 정확 문구가 있는 현재 native FC-A GT는 0이므로 N/A다. 예전 출력으로 GT를 만들지 않았다.

## 실제 처리 시간

동일 4,550 bbox의 적재 후 요청 합: **현재 {t['current']['seconds']:.2f}초 / 이전 {t['previous']['seconds']:.2f}초 / 새 {t['new']['seconds']:.2f}초**. 새 후보는 현재 대비 **{100*(t['new_vs_current_ratio']-1):+.2f}%**, 이전 후보 대비 **{100*(t['new_vs_previous_ratio']-1):+.2f}%**다.

해시 확인·decode·HOG·CNN 전처리/타일/전송/추론·adapter 전환·OCR·JSON 쓰기/flush를 포함하고 CUDA를 동기화했다. 페이지별 세 방식 순서를 순환했으며 adapter 상태는 방식별로 독립 유지했다. 모델/CNN 적재와 측정 밖 상태 복원은 따로 기록했다. Detector·웹 큐·네트워크는 이 수치에서 제외했다. 분류 점수를 OCR 신뢰도로 사용하지 않는다.

{pg}

실제 4페이지 전처리→검출→OCR→Text→관계→저장 합은 현재/이전/새 **{' / '.join(f'{sums[m]:.2f}' for m in METHODS)}초**다. 이 작은 표본의 적재·I/O 변동을 속도 개선으로 일반화하지 않는다. 진단 page worker는 두 CNN을 함께 적재한다. 동일 bbox·원래 순서·Text 요소 수를 검증했고 page GT 매핑이 없어 page CER는 계산하지 않았다.

## 보존과 사용 판단

공유 운영 라우터와 기본 엔진은 바꾸지 않았다. `radu_guard.recognize_comparison`의 기본은 current이며 previous/new는 명시적으로 선택하는 진단 경로다. 엄격한 validation 실패와 test 결과를 구분해 판단해야 한다. 한국어 분기 보호는 기존 한국어 LoRA의 원래 인식 오류를 해결하는 작업과 별개다.

**새 후보는 한국어 보호를 유지하면서 비한국어 오보호 총수를 줄였지만 영문·수식을 모두 개선하지는 못했다.** Test FC-A의 오보호는 native 3→8개, 검출 6→9개로 늘었다. Native hdBPMN CER는 이전 후보보다 개선됐으나 검출 FC-A/hdBPMN과 수식·코드 전사는 소폭 악화됐다. 따라서 기존 운영을 유지하고 새 후보는 비교 가능한 진단용으로 남긴다.

다음 투자에는 train에서 영문 단어와 수식·코드 negative를 구분해 균형 있게 학습하거나 기호의 공간 관계를 표현하는 접근이 필요하다. 이는 이번 결과에 대한 개선 가설이며 실제 효과는 검증하지 않았다. 이 test에 맞춘 재학습이나 임계값 조정을 자동으로 이어가지 않는다.

이미 살펴본 test의 탐색 재비교다. 새 독립 test·필자 독립 일반화·실사용 전체 페이지 정확도로 주장하지 않는다. writer/page paired bootstrap은 `bootstrap.json`, 전체 clean/risk·공백 제외 CER는 `quality.json`, 실제 자원은 fit/benchmark/test-scoring receipt, 보존·순서·출력 검증은 [verification.json](verification.json)에 있다.
'''
    (ROOT/'REPORT.md').write_text(linesmd);save('report-receipt.json',dict(cases=len(cases),math_cases=len(formula),chosen_epoch=chosen['epoch'],threshold=chosen['threshold'],adoption=chosen['eligible']))
if __name__=='__main__':main()
