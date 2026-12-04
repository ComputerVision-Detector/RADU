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
            cases.append(dict(id=r['key'],phase=phase,scope=r['scope'],domain=r['domain'],gt=r['reference'],texts=r['texts'],scores=r['scores'],experts=r['experts'],korean_scores=r['korean_scores'],GT_stratum=r['GT_stratum'],Korean_GT=r['Korean_GT'],scope_kind=r['scope_kind'],scope_risks=r['scope_risks'],scope_clean=r['scope_clean'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image']),worse=r['new_worse_previous'],better=r['new_better_previous']))
    for c in cases:
        for field in ['texts','scores']:
            v=c[field];c[field]=dict(parent=v['parent'],diagram=v['current'],previous=v['previous'],router=v['new'])
        c.update(expert_current=c['experts']['current'],expert_previous=c['experts']['previous'],expert=c['experts']['new'],korean_score=c['korean_scores']['new'],previous_korean_score=c['korean_scores']['previous'],routing_harm=c['worse'],missed_gain=False)
    formula=[c for c in cases if c['scope']=='native' and c['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',c['gt'])]
    summary='한국어 보호와 test 수식 일부 개선은 확인했지만 validation 기준 미통과와 영문 검출 손실이 남아 기존 운영을 유지합니다.' if not chosen['eligible'] else 'Validation 채택 기준을 통과한 새 분류기를 test에서 비교했습니다. 공유 운영 앱은 변경하지 않았습니다.'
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
    strata_rows=['| 범위 | GT proxy 층 | 유효 GT | 현재 diagram 중 유효 GT | 오보호 이전→새 |','|---|---|---:|---:|---:|']
    for phase in ['validation','test']:
        for scope in ['native','detected']:
            for group,v in q[phase]['language_all_scopes'][scope]['negative_strata'].items():
                strata_rows.append('| '+phase+' / '+scope+' | '+group+' | '+str(v['cases'])+' | '+str(v['eligible_current_diagram'])+' | '+str(v['false_protection']['previous'])+'→'+str(v['false_protection']['new'])+' |')
    strata_table='\n'.join(strata_rows);balance=read(ROOT/'training-balance.json');native=q['test']['language_all_scopes']['native']['negative_strata'];detected=q['test']['language_all_scopes']['detected']['negative_strata']
    linesmd=f'''# 영문·수식 균형 학습 분류기 비교

2026-11-14 Asia/Seoul. **{summary}**

[전체 14,907개 원본·crop·GT·출력 비교](comparison.html) · [실제 RADU 4페이지](pipeline-comparison.html) · [호출 방법](USAGE.md)

## 고정 범위와 비교 기준

Current는 기존 HOG 라우터, previous는 **직전 ocr_korean_router_precision_20261113_01의 spatial CNN epoch8**, new는 이번 균형 학습 후보다. 이전 단계의 더 오래된 guard 모델과 혼동하지 않는다. Previous의 임계값은 `1.7188157048604304e-06`이다.

한국어 중심 LoRA `{audit['experts_frozen']['parent_sha256']}`, 영문 LoRA `{audit['experts_frozen']['selected_adapter_sha256']}`, GT·split·검출·crop·읽기 순서·OCR 설정을 고정했다. **LoRA 학습 0 step, GT 수정 0**이다. 공유 앱·기본 엔진·이전 결과·가중치·설정은 변경하지 않았다.

## Train 층 균형

감사된 기존 라벨링 train 1,955개와 공개 train 9,920개, 합계 **11,875개**만 classifier 학습에 사용했다. 기존 보류 386개와 validation/test는 넣지 않았다. Train/heldout의 source/crop 해시 교집합을 확인했다.

| 파생 train 층 | 수 | 학습 손실 가중치 합 비율 |
|---|---:|---:|
| 한국어 포함 | 1,400 | {100*balance['mass_fractions']['korean']:.2f}% |
| 영문 text | 9,193 | {100*balance['mass_fractions']['english_text']:.2f}% |
| 수식·코드 proxy | 1,282 | {100*balance['mass_fractions']['math_code']:.2f}% |

전사에 한글/Jamo가 하나라도 있으면 한국어가 우선이며 혼합도 보호한다. 나머지에서 연산·비교·괄호류·기호, sqrt 및 if/return 등 코드 키워드가 있거나 Latin 문자가 없으면 math_code, 나머지는 english_text로 파생했다. 정확한 regex는 protocol.py/strata-rule.json, 행별 label은 train-strata.json에 있다. **GT를 수정하거나 실제 수식 구조 정답을 새로 만든 것이 아니다.** Hyphenated word나 일반 문장의 코드 키워드도 math_code로 들어갈 수 있는 proxy다.

이전 classifier로 train만 점수화해 어려운 negative에는 hardness4, 짧거나 낮은 점수의 한국어에는 hardness3을 주고 각 층 내부 평균을1로 정규화했다. Negative의 두 층에는 각각 총 mass10475/2, 한국어에는 BCE pos_weight10475/1400을 적용했다. 실제 계수 합이50/25/25인지 검사했다. 이 값은 학습 계수의 합이며 실제 loss나 gradient 기여율을 뜻하지 않는다. 모든 epoch에 모든 train을 한 번씩 사용해 표본 수를 부풀리지 않았다.

## 학습과 Validation 선택

직전 spatial CNN의 **전체 state**를 초기값으로 쓰고 초기 logit 일치를 확인했다. 구조·H64/W256/stride192/max32 tiling·MIL max와 분류용 contrast/gamma/약한 blur는 유지했다. RGB만 런타임 특징이며 GT·층·경로/id·source·OCR 출력 문자열을 쓰지 않는다. OCR crop을 바꾸지 않고 bbox당 OCR은 한 번이다.

Seed42/AdamW lr.0003/wd.0001/batch32/24epoch를 한 번 실행했다. Classifier {fit['classifier_optimizer_steps']:,} step, bbox 노출285,000회, 학습과 점수 계산 {fit['seconds']:.2f}초다. Epoch8/16/24만 validation으로 비교했다. 이는 균형 학습을 포함한 추가 classifier 학습 접근 비교이며 균형화만의 인과 효과를 분리한 실험은 아니다. 새 설치·다운로드·유료 자원은 사용하지 않았다.

선택 checkpoint는 **epoch{chosen['epoch']}**, 임계값 **{chosen['threshold']:.16g}**다. 모든 코드·입력·가중치·정책은 새 test 점수 계산 전에 잠갔다. Test 후 모델·threshold·학습 가중치를 바꾸지 않았다.

엄격한 validation 채택은 **{chosen['eligible']}**다. 사유: `{'; '.join(chosen['reasons'])}`. 한국어 보호·오류 무회귀 외에 math_code 오보호20% 이상 감소, 영문 오보호 무회귀, 출처 전체 OCR 무회귀, 공개 영문 이득90% 유지와 각층 CER 손실 .5%p 이내, 고정 수식 전사 CER≤min(previous,current+.005)를 요구했다. 적합 후보가 없으면 한국어 보호와 영문 무회귀를 우선한 진단 후보를 선택하고, 이 조건도 없으면 한국어 보호 후보 중 수식 오보호가 적은 것을 선택한다.

계획의 threshold0 표현은 최소 positive 점수가0인 경우 동적 후보에0도 포함한다는 의미로 사용했다. 이번 최소점수는 양수여서 독립적인0은 비교하지 않았다. 선택은 그대로 보존했다. 0은 전부 보호하는 정책으로, 수식/영문 오보호 제약을 만족하는 후보가 아니다.

{tables['validation']}

## Test 분류·OCR 성능

오보호는 유효 GT에 한글이 없고 current diagram인 bbox를 guard가 parent로 되돌린 경우다. Current의 추가 guard 오보호0은 정의상0이며 완전한 언어 분류 정답률이 아니다. GT 범위가 불확실한 N/A를 negative로 간주하지 않았다.

{strata_table}

{fp_table}

한국어 GT native **{han['cases']}개 / {han['chars']}문자**의 영문 경로 수는 현재/이전/새 **{' / '.join(str(han['diagram'][m]) for m in METHODS)}개**, 문자 오류는 **{' / '.join(str(han['methods'][m]['errors']) for m in METHODS)}개**다. 한글 포함·Latin 없음 집합 {only['cases']}개 / {only['chars']}문자의 오류는 **{' / '.join(str(only['methods'][m]['errors']) for m in METHODS)}개**다. 검출 한국어 GT는 validation0/test2개24문자뿐이므로 일반화 근거가 작다.

{tables['test']}

Native4,851개는 동일 입력/설정/고정 expert 출력을 재사용하고 새 분류를 적용했다. 검출4,550개/183페이지는 세 방식 모두 새 추론했다(**13,650 OCR**). 실제 route/text가 방식별4,550개 모두 고정 cache 예상과 일치했다. 검출 CER 유효 분모는1,208/4,550이고3,342개는N/A다. N/A는 호출·시간 분모에 포함했다. 단어/행/영역 CER를 합쳐 하나의 점수로 만들지 않았다. 분류상 올바른 경로가 항상 더 좋은 OCR expert를 뜻하지는 않는다.

## 고정 수식·코드 전사 진단

{mt}

이 표의 regex(sqrt|[/^=<>])는 이전 실험부터 고정한 지표로 바꾸지 않았다. 새 학습 math_code proxy와 같은 집합이라고 표현하지 않는다. 동일 `OCR:` 프롬프트이며 LaTeX 구조 정확도는 평가하지 않았다. until in time 정확 문구의 현재 native FC-A GT는0이므로N/A다. 예전 출력으로 GT를 만들지 않았다.

## 실제 시간과 RADU 연결

동일4,550bbox의 적재 후 요청 합은 **현재 {t['current']['seconds']:.2f}초 / 이전 {t['previous']['seconds']:.2f}초 / 새 {t['new']['seconds']:.2f}초**다. 새 후보는 현재 대비 **{100*(t['new_vs_current_ratio']-1):+.2f}%**, 직전 대비 **{100*(t['new_vs_previous_ratio']-1):+.2f}%**다. 과거 run의 시간을 가져와 직접 비교하지 않고 세 방식 모두 이번에 재측정했다.

해시·decode·HOG·CNN 전처리/전송/추론·adapter전환·OCR·JSON쓰기/flush를 포함하고 CUDA를 동기화했다. 페이지별 순서를 순환하고 방식별 adapter상태를 독립 유지했다. 적재와 측정 밖 상태복원은 별도 기록했다. Detector·웹큐·네트워크는 이 hot 시간에서 제외했다.

{pg}

실제4페이지 전처리→검출→OCR→Text→관계→저장 합은 현재/이전/새 **{' / '.join(f'{sums[m]:.2f}' for m in METHODS)}초**다. 진단 page worker는 두CNN을 함께 적재하며 작은 표본의 적재·I/O 변동을 속도 개선으로 일반화하지 않는다. 같은bbox·원래 순서·Text 요소 수를 확인했다. Page GT 매핑이 없어 page CER를 만들지 않았다.

## 판단과 보존

Validation에서 수식·코드 오보호는4→4, 영문은120→129로 채택 기준을 통과하지 못했다. **운영 라우터는 유지하고 새 후보는 진단용으로 보존한다.** Test에서 일부 개선이 보이더라도 validation 실패를 test로 뒤집어 채택하지 않는다. 새 classifier의 한국어 보호는 기존 LoRA의 원래 한국어 인식 오류를 해결한 것과 별개다.

Test 수식·코드 proxy 오보호는 native9→8개, detected4→2개로 줄었다. 고정 수식·코드218개 전사 CER도 직전22.76→22.61%로 낮아졌지만 current22.45%보다 높다. 검출 FC-A는14.90→14.69%로 current 수준을 회복했고, 검출 hdBPMN은10.30→10.40%로 악화됐다. 영문 proxy 오보호는 native77→80개, detected40→34개다. 이처럼 언어 오보호 감소와 최종 OCR 개선은 항상 함께 움직이지 않았다.

균형 학습만으로 한국어 보호·수식 오보호·영문 OCR을 동시에 만족하는 기준을 얻지는 못했다. 동일 test에 맞춘 추가 반복 대신, 다음 투자에는 언어 label과 실제 expert 오류 차이를 구분하는 라우팅 목표 및 새 독립 검증 자료가 필요한지 검토해야 한다. 이는 후속 가설이며 효과를 검증한 것은 아니다.

이미 본 test를 다시 평가한 탐색 비교다. 독립 test·새 필자·새 template 일반화나 전체 page 정확도라고 표현하지 않는다. 전체 clean/risk·공백 제외·층별 분모는 quality.json, writer/page bootstrap은 bootstrap.json, 자원은 fit/benchmark/test-scoring receipt에 있다. 원본·모델·기존 배포·순서·fresh parity 검증은 [verification.json](verification.json), 실행 방법은 [USAGE.md](USAGE.md)에 있다.

처음 준비 단계에서 새 파생 metadata를 이전 실험에 기대한 copy 경로 오류가 있었다. NN 학습 전에 중단됐고 test_audit RED→GREEN으로 준비 코드만 고쳤다. 실패 로그는 audit-initial-failure.log와 audit-test-red.log에 보존했다. 이후 fit은 한 번만 실행했다. 추가 tuning을 자동으로 이어가지 않는다.
'''
    (ROOT/'REPORT.md').write_text(linesmd);save('report-receipt.json',dict(cases=len(cases),math_cases=len(formula),chosen_epoch=chosen['epoch'],threshold=chosen['threshold'],adoption=chosen['eligible']))
if __name__=='__main__':main()
