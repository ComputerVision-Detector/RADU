"""Measured dual-lane training, routing and actual RADU integration report."""
import collections,hashlib,json,pathlib,re,shutil
from prepare import ROOT,REPO,OLD,MIX,read,save,lines
NAMES=dict(mixed='한글·혼합',fc_a='FC-A',hdbpmn='hdBPMN')
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
def asset(path):
    p=pathlib.Path(path);h=hashlib.sha256(p.read_bytes()).hexdigest();name=h+p.suffix.lower()
    for old in ['ocr_bbox_router_20261113_01','ocr_radu_mixed_lora_20261113_01','ocr_layout_guard_refinement_20261113_01','ocr_multiline_comparison_20261112_01']:
        if (REPO/'data/experiments'/old/'assets'/name).exists():return '../'+old+'/assets/'+name
    target=ROOT/'assets'/name;target.parent.mkdir(exist_ok=True)
    if not target.exists():shutil.copyfile(p,target)
    return 'assets/'+name
def main():
    prep=read(ROOT/'preparation.json');sel=read(ROOT/'selection.json');chosen=sel['chosen'];q=read(ROOT/'paired-analysis.json');comparison=read(ROOT/'comparison-analysis.json');timing=read(ROOT/'timing-analysis.json');binding=read(ROOT/'binding.json');training=read(ROOT/'training-verification.json');math=read(ROOT/'math-plain-text-analysis.json')
    k=read(ROOT/'test-evaluation.json')['metrics'];mixed=k['router']['native|mixed|all'];base=k['parent']['native|mixed|all'];previous=read(OLD/'test-evaluation.json')['metrics']['router']['native|mixed|all']
    verdict='validation 기준을 통과한 새 후보로 두 경로 백엔드를 연결했습니다. 기본 엔진은 유지하며 탐색 비교 결과를 영역별로 판단합니다.' if chosen['adopt'] else '새 후보가 validation 채택 기준을 통과하지 못해 두 경로 백엔드는 기존 LoRA만 선택하도록 연결했습니다.'
    if mixed['errors']>base['errors']:verdict+=' 한글·혼합 test에 회귀가 남아 범용 전환은 보류합니다.'
    md={};stats=[]
    for phase in ['validation','test']:
        table=['| 입력·영역 | 유효/전체 bbox | 기존 CER | 이전 라우터 | 새 LoRA 고정 | 새 라우터 | 정확 일치 기존→새 라우터 |','|---|---:|---:|---:|---:|---:|---:|']
        for g,v in comparison[phase].items():
            scope,domain=g.split('|');m=v['methods'];table.append('| '+scope+' '+NAMES[domain]+' | '+f'{v["valid"]}/{v["inputs"]}'+' | '+' | '.join(pct(m[n]['cer']) for n in ['parent','previous_router','diagram','router'])+' | '+str(m['parent']['exact'])+'→'+str(m['router']['exact'])+' |')
        md[phase]='\n'.join(table)
        for g,v in q[phase]['groups'].items():
            scope,domain,tier=g.split('|');stats.append(dict(phase=phase,scope=scope,domain=domain,tier=tier,**v))
    cases=[];mathcases=[]
    for phase in ['validation','test']:
        for r in lines(ROOT/(phase+'-comparison-cases.jsonl')):
            case=dict(id=r['key'],phase=phase,scope=r['scope'],domain=r['domain'],gt=r['reference'],texts=r['texts'],scores=r['scores'],expert=r['expert'],probability=r['probability'],hangul_score=r['hangul_score'],
                routing_harm=r['routing_harm'],missed_gain=r['missed_gain'],scope_kind=r['scope_kind'],scope_risks=r['scope_risks'],scope_clean=r['scope_clean'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image']))
            cases.append(case)
            if r['scope']=='native' and r['domain']=='fc_a' and re.search(r'sqrt|[/^=<>]',r['reference']):mathcases.append(case)
    hot=timing['hot']['all'];a,b=[hot['modes'][m] for m in ['parent','router']];smoke=read(ROOT/'pipeline-smoke.json');policy=read(ROOT/'policy.json')
    data=dict(summary=verdict,policy=policy,stats=stats,cases=cases,formula=mathcases,comparison=comparison,timing=timing,names=NAMES,resources={})
    (ROOT/'comparison-data.js').write_text('window.RADU_REPORT='+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+';\n')
    mathmd=['| split·진단 유형 | 수 | 기존 CER | 이전 라우터 CER | 새 고정 LoRA CER | 새 라우터 CER |','|---|---:|---:|---:|---:|---:|']
    for g,v in math.items():mathmd.append('| '+g.replace('|',' / ')+' | '+str(v['cases'])+' | '+' | '.join(pct(v['methods'][m]['cer']) for m in ['parent','previous_router','diagram','router'])+' |')
    routemd=['| test 층 | 새 LoRA 선택 / 전체 | expert 오류수 상이 | 더 나쁜 선택 | 이득 누락 / 피해 전환 |','|---|---:|---:|---:|---:|']
    for g,v in q['test']['groups'].items():
        if not g.endswith('|all'):continue
        c=v['choice'];routemd.append('| '+g.removesuffix('|all').replace('|',' / ')+' | '+f'{c["diagram"]}/{v["inputs"]}'+' | '+str(c['unequal_experts'])+' | '+str(c['harm'])+' | '+str(c['missed_gain'])+' / '+str(c['harmful_diagram'])+' |')
    sm=['| 실제 RADU 페이지 | OCR 행 | 기존/새 LoRA 선택 | Text 요소 | 관계 | 전체 wall 기존→새 |','|---|---:|---:|---:|---:|---:|']
    for r in smoke:sm.append('| '+r['kind']+' / '+r['page_id']+' | '+str(r['lines'])+' | '+str(r['route_counts']['parent'])+'/'+str(r['route_counts']['diagram'])+' | '+str(r['text_elements'])+' | '+str(r['relations'])+' | '+f'{r["baseline_seconds"]:.2f}→{r["seconds"]:.2f}초'+' |')
    payload={r['image']:r for s in ['train','validation','test'] for r in lines(REPO/'data/processed/radu'/(s+'.jsonl'))}
    payload_bytes=sum(pathlib.Path(n).stat().st_size for n in payload)
    runtime=[read(ROOT/n) for n in ['native-runtime.json','benchmark-runtime.json']];val=[read(ROOT/f'epoch-{e}-validation-runtime.json') for e in [1,2]]
    resources=dict(training_optimizer_steps=2480,training_forwards=19840,training_plus_validation_reload_seconds=training['seconds'],
        validation_calls=sum(r['calls'] for r in val),native_test_calls=runtime[0]['calls'],benchmark_calls=runtime[1]['calls'],cold_calls=sum(r['boxes'] for r in read(ROOT/'cold-runtime.json')),
        full_pipeline_calls=sum(r['lines']+r['baseline_lines'] for r in smoke),GT_edits=0,parent_updates=0,extra_raw_sources=0,package_installs=0,paid_resources=0,
        peak_training_allocated=training['resource']['peak_allocated'],project_disk_free_GiB=shutil.disk_usage(REPO).free/2**30,artifact_disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,
        notes='Stage wall times overlap training+validation; do not sum twice. RAM/PSI snapshots, not continuous profiling.')
    full_parent=sum(r['baseline_seconds'] for r in smoke);full_router=sum(r['seconds'] for r in smoke)
    resources['full_pipeline_four_page_wall']=dict(parent=full_parent,router=full_router,ratio=full_router/full_parent)
    save('resource-summary.json',resources)
    mathtext='\n'.join(mathmd);routetext='\n'.join(routemd);smoketext='\n'.join(sm)
    text=f'''# RADU 한국어 중심·영문 도식 두 경로 OCR

2026-11-13 Asia/Seoul. **{verdict}** [전체 bbox·원본·GT·5조건 비교](comparison.html) · [실행 방법](USAGE.md).

## 실제로 사용한 데이터

사용자가 재확인한 `data/processed/radu/train.jsonl`, `validation.jsonl`, `test.jsonl`을 범위로 삼았다. 각각502/158/184페이지이며 FC-A와 hdBPMN만 들어 있다. 원본이미지 참조 총844개/파일크기 합{payload_bytes/2**30:.3f}GiB이다. 이는 40GB 전체 수식 데이터의 학습을 의미하지 않는다. 별도로 저장된 UniMER·MathWriting·HME100K·CROHME와 나머지 raw130GB는 추가하지 않았다.

manifest의 completion은 도형·화살표·연결 JSON이고 prompt에는 문자를 전사하지 말라는 지시가 있다. 이를 OCR 정답으로 쓰지 않았다. 이전 감사에서 native 원본 전사/단어 XML에 연결한 crop의 해시·전사·분할을 확인해 사용했다. public train9920개(FC-A1593/hdBPMN8327),466페이지다. 기존의 이웃 GT 혼입 보류와 문자 GT 없는36페이지 처리를 유지했다. GT·검출·crop·읽기 순서·원래 train/validation/test 분할은 변경하지 않았다. 40GB라는 저장 용량만으로 OCR용 유효 전사 수를 정하지 않았다.

## 새 학습과 기존 모델 보존

한국어 중심 경로는 기존 parent SHA `{binding['parent_sha256']}`를 그대로 쓴다. 약160페이지 자료는 원래 한글·영문·수식이 섞여 있어 순수 한국어 모델이라고 부르지 않는다. 새 영문 도식 경로는 이 혼합 parent에서 시작해 **추가 학습에는 public train9920개만 사용**했다. 기존 한국어 replay는 새 optimizer에 넣지 않았다. 모델 전체가 영어 데이터만으로 처음 학습됐다는 뜻은 아니다.

실제2epoch/{training['optimizer_steps']} optimizer step/{training['training_input_forwards']} 입력 forward를 완료했다. 언어 attention LoRA1253376개만 업데이트했고 base/vision/projector/head는 고정했다. batch2×accum4, lr1e-5, wd.01, warmup10, clip1, seed42. 두 공개 도메인의 기대 loss mass를 각각.5로 했다. 이는 이전 혼합 학습과 학습 분포·loss 가중이 함께 달라지는 레시피 비교이며 데이터 양만의 독립 효과가 아니다.

base frozen digest 동일, parent hash 동일, 실제 adapter 최대 변화{training['adapter_max_change']:.8f}, epoch2 fresh reload8개 출력 일치를 확인했다. 새 checkpoint는 epoch{chosen['epoch']}, SHA `{binding['selected_adapter_sha256']}`. 과거 mixed adapter와 과거 결과도 보존했다.

## 분류·라우팅과 validation 선택

기존 RGB 특징 source-proxy 분류기와 한글 의심 보조 head를 고정 재사용했다. 런타임에는 crop 픽셀만 들어가고 GT·출처·파일 이름·OCR 출력으로 모델을 고르지 않는다. base1개/adapter2개를 적재하고 bbox마다 하나만 인식한다. 모델별 묶음 처리 후 원래 bbox 순서를 복원한다. 분류 점수는 OCR 정답 신뢰도가 아니므로 RADU confidence는 None으로 유지한다.

각 epoch의 validation5506개에서 기존30정책을 비교했다. 한글·혼합/한글-only CER 비회귀, 정확 일치 비감소, 공개native/검출 CER 비회귀, word-presence 비감소,0.5%p 이상 공개 개선 및 실패/cap0 조건을 유지했다. 통과 조합에서5영역 CER평균을 최소화하고 동률에는 적은 새모델 선택을 우선했다. 선택 기준과 checkpoint를 test 전에 잠갔다. 최종 policy `{policy}`, validation 통과 `{chosen['adopt']}`. 미통과면 enabled=False로 parent-only가 되며 실패한 진단 정책의 점수와 실제 fallback 점수를 구분한다.

## OCR 성능: 오분류를 포함한 비교

**Validation**

{md['validation']}

**Test**

{md['test']}

이전 라우터는 앞선 mixed LoRA+고정 분류기의 같은 입력 출력을 재사용했다. 새 LoRA native test4851개는 새 추론했고, 기존 parent native는 같은 해시·설정의 기존 출력이다. 검출 test4550개/183개 비어 있지 않은 페이지는 parent와 새 router를 각각 새 추론했다. 부족한 미선택 새expert 출력은 정책 잠금 후 진단용으로만 보충했다.

검출의 CER 가능 분모는1208/4550, 나머지3342는 기존 부분·다중·미연결 범위에 따라 N/A다. 시간·입력·실패 분모에서 숨기지 않았다. native 행/영역/단어와 검출 crop의 평균을 합쳐 전체 CER를 만들지 않았다. 새 라우터의 한글-only test 오류는{mixed['korean_errors']}/{mixed['korean_chars']}, parent는{base['korean_errors']}/{base['korean_chars']}이다. 입력 범위별 공백 제외 CER·clean/risk·writer/page bootstrap은 paired-analysis.json에 있다.

{routetext}

선택 오류 분모는 GT가능하고 두 expert 오류수가 다른 공통 집합이다. 동률/N/A를 선택 정확도 분모에 넣지 않는다. 이득 누락과 해로운 전환을 모두 포함한 최종 OCR 수치다. 제공된 공개 writer/원본해시에서 train/eval 중복0을 재확인했지만 이전에 이미 살펴본 탐색 test이며 독립 test·새 template/필자 일반화나 사전학습 오염 부재를 보장하지 않는다.

## 수식이 들어간 영역의 검증 범위

{mathtext}

위 유형은 사후 진단용 regex라 코드와 실제 수식이 섞인다. 학습·선택의 언어 정답이나 runtime 분류 입력으로 쓰지 않았다. 모든 경로는 고정 `OCR:`/token128/BF16·SDPA/greedy/seed42/pixels112896~200704다. 공식 Formula Recognition:으로 자동 전환하지 않는다. 이전에 i=0 누락·일반문구 수식화가 발견됐고, 이 manifest에는 LaTeX/구조 GT가 없기 때문이다. **plain 전사 개선과 수식 구조 정확도는 다르며, 수식 특화 정확도는 여전히 미검증이다.**

## 실제 처리 시간과 RADU 연결

4550개 동일 고정 검출 bbox의 paired AB/BA 측정: parent **{a['total_seconds']:.2f}초** → 새 router **{b['total_seconds']:.2f}초**, **{100*(hot['total_ratio']-1):+.2f}%**. bbox당{1000*a['seconds_per_bbox']:.2f}→{1000*b['seconds_per_bbox']:.2f}ms. crop 읽기·해시·분류·adapter 전환·OCR·JSON쓰기/flush를 포함하고 detector/웹 큐·전송·페이지 렌더링은 제외했다. 방식별 독립 adapter 상태를 복원했다. 출력 길이의 차이도 반영된 실제 비용이며 classifier만의 순수 비용이 아니다. cold6페이지/12process는 timing-analysis.json에 있다.

새 engine `paddleocrvl16routed`를 기존 recognize dispatch/API/UI 선택지에 추가했다. 기존 엔진과 기본값 none은 유지했다. 기존 PP-OCRv6 검출/crop/정렬을 그대로 호출하며 결과를 원래 RADU lines/text elements/관계 분석에 전달한다. 새 모듈2개+최소hook4개이며 수정 전 dirty 파일 원문·해시와 integration.patch를 보존했다. 기존 shared 패키지/드라이버/기존학습·GT는 바꾸지 않았다.

{smoketext}

[실제 RADU 4페이지의 OCR 경로·Text 요소 비교 화면](pipeline-comparison.html)에서 기존/새 결과를 전환할 수 있다.

위4페이지는 실제 RADU 전처리→구조검출→분류 OCR→Text요소→관계분석을 기존/새 backend로 AB/BA 실행한 기능 확인이다. 두 방식의 실제 검출 bbox·순서도 일치했다. 여기의 wall에는 subprocess 시작·detector·모델 적재·구조/관계·저장까지 포함되며 위 hot bbox 시간과 범위가 다르다. 전처리 후 페이지 전체 GT 매핑이 없어 page CER나 detector 품질 개선이라고 해석하지 않는다. 결과 문서는 pipeline-smoke/에 보존했고 기존 사용자 세션은 수정하지 않았다. 기존 서버 프로세스를 종료하거나 재시작하지 않았으며, 이미 실행 중인 서버에 새 코드가 보이려면 해당 서버의 reload 설정을 확인해야 한다.

**실제4페이지 전체 wall 합은 {full_parent:.2f}→{full_router:.2f}초, {100*(full_router/full_parent-1):+.2f}%**였다. 페이지마다 프로세스/적재/보존 검증을 실행하는 현재 backend의 실사용 비용이다.4개 표본의 결과를 모든 페이지의 증가율로 일반화하지 않는다. 적재 후 hot bbox의 -0.70%만으로 웹 요청이 빨라졌다고 표현하지 않는다.

## 판단과 산출물

**{verdict}** 이전 라우터 대비 변화도 표에 함께 제시했으므로 parent 대비 이득만으로 새 후보를 더 좋다고 단정하지 않는다. 짧은 영문·기호의 잘못된 분기, 실제 수식/코드 구분, 한국어와 영문이 한 bbox에 함께 있는 경우가 남은 핵심 경계다. 수식 구조를 채택하려면 별도로 승인된 수식 이미지와 LaTeX/구조 GT를 연결해야 한다. 이번 범위를 넘어 새 수식 소스를 자동 학습하지 않았다.

모델·데이터·코드 해시, 실제2480step, 학습mask와base고정, fresh reload, 오류 포함 점수, 전체14907case, 실제page4개, 자원/RAM/PSI와실패는 각 JSON/log로 제공한다. 검토에서 fallback지표·fatal bbox기록·옛select CLI를 수정했고 test 전에 버전을 다시 잠갔다. train.py/학습방식·하이퍼파라미터·품질 기준은 바꾸지 않았고 추가optimizer/retry0이다. pre-selection-review/에 수정 전 버전과 회귀시험을 보존했다. 검증 증거는 verification.json, tests-final.log, backend-regression.log, browser-verification.json, local-verification.json을 확인한다.
'''
    (ROOT/'REPORT.md').write_text(text)
    save('report-receipt.json',dict(cases=len(cases),math_diagnostic_cases=len(mathcases),verdict=verdict,manifest_payload_bytes=payload_bytes,selected_epoch=chosen['epoch']))
    print(json.dumps(read(ROOT/'report-receipt.json'),ensure_ascii=False))
if __name__=='__main__':main()
