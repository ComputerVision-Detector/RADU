"""Read-only measured report and all-case browser data. Never changes selection."""
import collections,hashlib,json,pathlib,shutil,subprocess,time
ROOT=pathlib.Path(__file__).resolve().parent
NAMES={'mixed':'한글·혼합 / 행','fc_a':'FC-A / 영역','hdbpmn':'hdBPMN / 단어'}
def read(n):return json.load(open(ROOT/n))
def lines(n):return [json.loads(l) for l in open(ROOT/n) if l.strip()]
def save(n,x):(ROOT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def pct(x):return 'N/A' if x is None else f'{100*x:.2f}%'
cache={}
def asset(path):
    path=str(path)
    if path in cache:return cache[path]
    p=pathlib.Path(path);name='assets/'+hashlib.sha256(p.read_bytes()).hexdigest()+p.suffix.lower();target=ROOT/name
    if not target.exists():shutil.copyfile(p,target)
    cache[path]=name;return name
def main():
    (ROOT/'assets').mkdir(exist_ok=True);sel=read('selection.json');chosen=sel['chosen']['name'];audit=read('audit.json');prep=read('preparation.json')
    v=read('validation-paired-analysis.json');t=read('test-paired-analysis.json') if (ROOT/'test-paired-analysis.json').exists() else None
    methods=['parent','epoch1','epoch2'];stats=[];md=[]
    def add_stats(phase,result,modelnames):
        for d in ['mixed','fc_a','hdbpmn']:
            for scope,label in [('all','전체 native GT'),('clean','범위 경고 제외'),('risk','범위 위험')]:
                g=result[d][scope]
                if not g['cases']:continue
                vals={m:dict(cer=g['methods'][m]['cer'],errors=g['methods'][m]['errors'],exact=g['methods'][m]['exact']) for m in modelnames}
                stats.append(dict(phase=phase,domain=d,label=NAMES[d]+' · '+label,cases=g['cases'],chars=g['chars'],methods=vals))
                md.append('| '+' | '.join([phase+' '+NAMES[d]+' '+label,str(g['cases']),str(g['chars'])]+[pct(vals[m]['cer']) for m in modelnames]+[' / '.join(f'{m}:{vals[m]["exact"]}' for m in modelnames)])+' |')
    add_stats('validation',v,methods);valmd='\n'.join(md);md=[]
    if t:add_stats('test',t,['parent','chosen'])
    testmd='\n'.join(md)
    cases=[]
    for phase in ['validation','test']:
        f=ROOT/(phase+'-case-comparison.jsonl')
        if not f.exists():continue
        for r in lines(f.name):
            cases.append(dict(id=r['id'],domain=r['domain'],phase=phase,gt=r['text'],texts=r['texts'],scores=r['scores'],
                scope_clean=r['scope_clean'],scope_risks=r['scope_risks'],bbox=r['bbox'],crop=asset(r['image']),page=asset(r['source_image'])))
    runtime=[]
    for p in ROOT.rglob('runtime.json'):
        r=json.load(open(p))
        if 'calls' in r:runtime.append(dict(folder=str(p.parent.relative_to(ROOT)),**r))
    full=read('mixed-training/verification.json');smoke=read('smoke/verification.json');history=read('mixed-training/history.json')
    resources=dict(inference_calls=sum(r['calls'] for r in runtime),inference_failures=sum(r['failures'] for r in runtime),inference_seconds=sum(r['seconds'] for r in runtime),
        training_optimizer_steps=full['optimizer_steps'],smoke_optimizer_steps=smoke['optimizer_steps'],training_input_forwards=full['training_input_forwards'],smoke_input_forwards=smoke['training_input_forwards'],
        training_forward_batches=2*((len(read('train-rows.json'))+1)//2),training_loop_checkpoint_seconds=sum(r['training_seconds'] for r in history),
        training_with_validation_reload_seconds=full['seconds'],smoke_seconds=smoke['seconds'],processor_audit_seconds=prep['processor_seconds'],audit_success_seconds=audit['seconds'],
        peak_torch_allocated_bytes=max([full['after']['gpu_peak_allocated_bytes'],smoke['after']['gpu_peak_allocated_bytes']]+[r['after']['gpu_peak_allocated_bytes'] for r in runtime]),
        peak_torch_reserved_bytes=max([full['after']['gpu_peak_reserved_bytes'],smoke['after']['gpu_peak_reserved_bytes']]+[r['after']['gpu_peak_reserved_bytes'] for r in runtime]),
        disk_free_GiB=shutil.disk_usage(ROOT).free/2**30,additional_paid_resources=0,package_installs=0,original_adapter_overwrites=0,
        scope='measured loops/checkpoint I/O; with-validation time overlaps inference total and must not be added; excludes development/report/transfer and failed first audit setup')
    save('resource-summary.json',resources)
    parent=sel['parent']['primary'];candidate_status={}
    for r in sel['candidates']:
        reasons=[]
        for d in ['mixed','fc_a','hdbpmn']:
            a,b=parent[d],r['primary'][d]
            if b['errors']>a['errors']:reasons.append(d+': primary CER regressed')
            if b['exact']<a['exact']:reasons.append(d+': exact count regressed')
            if b['full_cer']>a['full_cer']+.005:reasons.append(d+': full CER regression >0.5pp')
            if b['failures'] or b['limits']:reasons.append(d+': inference error or cap')
        if r['primary']['mixed']['korean_cer'] is not None and r['primary']['mixed']['korean_cer']>parent['mixed']['korean_cer']+.005:reasons.append('Korean-only CER regression >0.5pp')
        if not any(parent[d]['cer']-r['primary'][d]['cer']>=.005 for d in ['fc_a','hdbpmn']):reasons.append('No >=0.5pp public domain gain')
        candidate_status[r['name']]=dict(eligible=r['eligible'],reasons=reasons)
    save('selection-explanation.json',candidate_status)
    recommendation='기존 LoRA 유지' if chosen=='parent' else '새 후보의 native OCR 개선/회귀를 영역별로 판단하고 운영 모델은 기존 LoRA 유지'
    summary='추가 학습을 완료했으나 validation 채택 조건을 통과한 후보가 없어 기존 LoRA를 유지합니다.' if chosen=='parent' else f'추가 학습의 {chosen}를 validation에서 선택하고 고정 test로 비교했습니다. 운영 LoRA는 교체하지 않았습니다.'
    test_detail=''
    if t:
        tm=read('test-comparison.json');changes={d:dict(parent_CER=tm['parent'][d]['all']['cer'],candidate_CER=tm['chosen'][d]['all']['cer'],parent_exact=tm['parent'][d]['all']['exact'],candidate_exact=tm['chosen'][d]['all']['exact']) for d in NAMES}
        test_detail='\n'.join('- '+NAMES[d]+': CER '+pct(changes[d]['parent_CER'])+' → '+pct(changes[d]['candidate_CER'])+', 정확 일치 '+str(changes[d]['parent_exact'])+' → '+str(changes[d]['candidate_exact']) for d in NAMES)
        if all(changes[d]['candidate_CER']<changes[d]['parent_CER'] for d in ['fc_a','hdbpmn']):
            if changes['mixed']['candidate_CER']>changes['mixed']['parent_CER']:
                summary='공개 영문 도식에서 추가 CER 개선을 확인했으나 한글·혼합 test는 회귀했습니다. 범용 교체는 보류하고 기존 운영 LoRA를 유지합니다.'
                recommendation='새 후보는 공개 영문 도식용으로 보존하고 범용 교체는 보류; 기존 운영 LoRA 유지'
            else:summary='공개 영문 도식에서 추가 CER 개선을 확인했습니다. 한글·혼합의 작은 변화와 언어별 회귀를 함께 보고하며 운영 LoRA는 교체하지 않았습니다.'
    data=dict(summary=summary,selected=chosen,has_test=bool(t),stats=stats,cases=cases,resources=resources,train_counts=prep['train_by_domain'],candidate_status=candidate_status,
        validation_cases=4739,test_cases=4851,metrics_scope='native GT crop recognition; not page end-to-end or detector evaluation',names=NAMES)
    (ROOT/'comparison-data.js').write_text('window.RADU_REPORT='+json.dumps(data,ensure_ascii=False).replace('<','\\u003c')+';\n')
    korean='\n'.join('| '+r['name']+' | '+pct(r['metrics']['mixed']['all']['korean_cer'])+' |' for r in [sel['parent']]+sel['candidates'])
    trainchar=dict(collections.Counter({d:sum(len(r['text']) for r in read('train-rows.json') if r['domain']==d) for d in NAMES}))
    text=f'''# RADU train 혼합 LoRA 추가 학습·평가

2026-11-13 Asia/Seoul. **{summary}** [전체 validation crop·원본 페이지·GT·출력 비교](comparison.html)에서 모든 평가 사례를 검색할 수 있다. 기존 LoRA·GT·RADU 운영 코드/설정은 보존했다.

## 데이터 감사

RADU manifest는 train502(FC-A194/hdBPMN308), validation158(57/101), test184(92/92)페이지다. manifest의 prompt/completion은 도형 구조용이고 명시적으로 문자 전사를 하지 않는 내용이다. 이를 OCR 학습 정답으로 사용하지 않았다. 실제 원본 FC-A category=text의 text와 hdBPMN words XML name을 이미지 파일/상위 split에 맞춰 복구했다. upstream FC-A train/test의 숫자 ID는 split별로 구분했다.

원본 RADU844+기존 OCR163=1007페이지의 파일 SHA/decoded RGB SHA를 대조했다. 페이지 ID·writer group·SHA 교집합은0이며, aspect 차이3% 이내와64bit pHash 거리<=4 기준의 유사 후보도0이었다. 이 자동 기준으로 발견된 누수가 없다는 뜻이며 모든 변형/사전학습 오염/원본 노트 독립성을 입증하지 않는다. 공개 writer group은 실제 filename의 writer ID와 다시 대조한다. 기존 한글 자료의 필자 독립성은 미확인이다.

새 train에서 native 문자 GT는 FC-A1593영역/hdBPMN12674단어였다. FC-A35페이지는 native 문자 주석0개, hdBPMN ex07_writer0017 1페이지는 단어 XML이 없어 학습 정답을 만들지 않았다. 처음 준비는 이 누락 XML을 assert로 중단했고, 같은 실패를 반복하지 않고 원인을 확인해 해당 페이지를 명시적 N/A로 처리했다. 첫 코드/오류는 audit-attempt1에 보존했다. validation의 FC-A12페이지도 문자 GT0개라 일반 CER N/A이며 manifest에서는 유지했다.

이웃 GT의10% 이상을 함께 포함한 crop은 보수적으로 보류했다. 기존386+신규4347=4733개다. 전사 오류가4733개 확정됐다는 의미는 아니다. 정확 RGB crop 중복/전사 충돌은0개, processor sequence768 초과0개, 최대325였다. 평가 분모는 이 학습용 보류와 별개로 유지했다. [보류 목록](held-train.json), [페이지 감사](page-audit.json), [시각 표본32개와 한계](VISUAL_AUDIT.md)를 제공한다. 전수 인간 검수나 GT 완전성을 주장하지 않는다.

최종 학습은 기존 한글·혼합1955 + FC-A1593 + hdBPMN8327 = **11875 crop/573페이지**다. 각 영역의 raw 정답 문자 수는 {trainchar}다. 원본2341개를 그대로 반복한 실험이 아니라, 감사 후 일부 기존 입력을 보류하고 새9920개와 영역 loss 가중을 함께 적용한 레시피다. 추가 데이터만의 독립 효과를 분리한 ablation은 아니다.

## 실제 학습

기존 parent `data/experiments/ocr_v2_vl_lora/train/best-adapter`의 언어 attention LoRA1253376파라미터만 추가 학습했다. parent SHA256 `ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5` 보존. 새 optimizer로 시작했으며 기존 optimizer trajectory 재개가 아니다.

단일 조건2epoch,23750학습 입력,2970optimizer step이다. 별도 smoke8입력/1step은 본 학습 출발점으로 사용하지 않았다. AdamW lr1e-5/weight_decay.01, batch2/누적4, warmup10→cosine10%, clip1, seed42다. 매epoch 모든 통과 입력을1회 사용하며, per-example assistant completion CE에 영역별 역빈도 가중을 적용했다. 기대 loss 비중은 기존50%/FC-A25%/hdBPMN25%이며 정확한 입력 개수 비율과 다르다. prompt/padding은 마스킹하고 causal shift를1회 적용했다. 짧은 마지막 누적 창도 실제 샘플 수로 나눴다. 영문 token 가중/KL/시각부 LoRA/해상도/검출/행 분리 튜닝은 추가하지 않았다.

각epoch 결과와 adapter/optimizer/RNG를 새 폴더에 저장했다. trainable LoRA 최대 실제 변화 {full['adapter_max_change']:.8f}, 비학습 parameter digest 동일, fresh base+adapter 재로딩8개 출력 동일을 확인했다. 기존 parent validation244개는 과거 singleton 출력과 전부 일치했고, 새 반복8개도 일치했다.

## validation 선택과 성능

validation은 기존244행 + FC-A457영역 + hdBPMN4038단어 =4739crop이다. 주 선택 분모는 기존244행/5613자, FC-A clean457영역, hdBPMN clean2443단어다. 한글 clean200/위험44, hdBPMN 위험1595개를 포함한 전체 수치를 함께 남겼다.

추론은 BF16/SDPA, OCR:, pixels112896–200704, batch1/left padding, 매입력seed42, greedy1beam, token128이다. 모델 외 입력·전처리·prompt·시간/순서 조건은 같다. 새epoch 후보와parent를 비교해 주 domain별 CER 비회귀/완전 일치 비감소, 한글-only CER+0.5%p 이내, 공개 full CER+0.5%p 이내, 전체 실패/cap0, 공개 domain 하나 이상0.5%p 개선을 모두 요구했다. 통과 후보의3domain CER 산술평균으로 순위만 정하며 이를 전체 CER로 표현하지 않는다. 설정은 신경망 실행 전에 고정했다. [선택 잠금](selection-lock.json), [후보 탈락 사유](selection-explanation.json).

| 범위 | crop | 문자 | parent CER | epoch1 CER | epoch2 CER | 정확 일치 수 |
|---|---:|---:|---:|---:|---:|---|
{valmd}

한글-only는 syllabic Hangul을 포함하고 ASCII 영문을 포함하지 않는 기존 validation의 보조 층이다. 주 선택의 기존244 전체와 별개이며 각 후보의 한글-only 분모는 동일하다.

기존244 전체의 epoch2 변화는739→737오류로 단2개 감소다. 한글-only82개/1695자는239→245오류로6개 증가했다. 사전 허용치0.5%p 안에 들어 선택 가능했지만, 한글 자체가 개선됐다는 뜻은 아니다.

| 모델 | 한글-only CER |
|---|---:|
{korean}

서로 다른 단어/영역/행을 합쳐 대량 단어가 전체 평균을 지배하게 만들지 않았다. clean/risk는 생성 결과를 보고 골라낸 것이 아니라 입력 범위로 미리 정했다. NFC/공백 정규화 CER/공백 제외 CER/정확 일치/S·D·I와 모든 출력은 각 validation 폴더에 남긴다. 제공자 전사·대소문자·경계 잡음은 남아 있다.

페이지/필자 그룹 bootstrap5000회 구간은 [validation-paired-analysis.json](validation-paired-analysis.json)에 있다. 공개는 제공자 writer group, 기존 한글은 원본 페이지를 resample했다. 반복 사용 validation이며 독립 확증이나 필자 독립 보장으로 해석하지 않는다.

## 고정 test

{test_detail}

{('validation 선택이 parent라 새 test 추론은 수행하지 않았다. 학습 후보가 통과하지 못한 뒤 test에서 더 좋아 보이는 모델을 다시 고르지 않는다. 기존 test의 과거 점수를 새 실행 결과로 표현하지 않는다. 기존 LoRA와 두 후보의 이번 성능 비교는 위의 동일 validation 분모로 완료했다.' if not t else '| 범위 | crop | 문자 | parent CER | 선택 후보 CER | 정확 일치 수 |'+chr(10)+'|---|---:|---:|---:|---:|---|'+chr(10)+testmd)}

test가 실행되는 경우도 기존 공개184페이지 native4616crop + 한글235crop, 총4851crop의 인식 비교다. 문자 GT가 없는 공개14페이지를 정상 no_text로 단정하거나 일반 CER에 넣지 않는다. 원본 페이지 검출을 새로 수행하지 않았으므로 full-page end-to-end 개선을 주장하지 않는다. test로 모델을 재선택하거나 추가 튜닝하지 않는다.

이 test는 이전 라운드에서 이미 반복 검토한 탐색 집합이다. train과 평가의 hash/writer group 분리를 확인했지만 독립 확증 test로 표현하지 않는다. [test-paired-analysis.json](test-paired-analysis.json)의 제공자 필자/원본 페이지별 bootstrap5000회에서 이번 CER−parent CER는 FC-A −11.55%p(95%구간 −14.23~−9.26), hdBPMN −5.16%p(−6.71~−3.80), 한글·혼합 +0.75%p(−0.43~+2.01)다. 한글·혼합은 관측 오류가 늘었지만 구간이0을 포함하므로 모집단 수준의 유의한 악화를 입증했다고 말하지 않는다. 범위 경고 제외192행도545→554오류로 증가했으며 전체235행675→708오류와 분모를 섞지 않는다.

## 검증·자원

관련15개 단위/회귀 테스트와 별도 동적계획법 CER 검산, 원본/GT/shared src/base/processor/parent hash, actual RGB crop 재현, 실제 LoRA 갱신/기본 parameter 동결/fresh reload를 검증한다. source-lock는 내용만 저장하지 않고 매neural 단계에서 참조 파일까지 확인했다. 코드 리뷰에서 위험층 실패 누락·잠금 미검사·미완료 학습 선택 경로를 학습 전에 고쳤고 RED→GREEN 기록을 보존했다. 전체 프로젝트 테스트가 통과했다고 주장하지 않는다.

학습 loop/checkpoint {resources['training_loop_checkpoint_seconds']:.2f}초, 모든 생성 인식 {resources['inference_seconds']:.2f}초/{resources['inference_calls']}호출, 실패{resources['inference_failures']}다. 학습 receipt 전체 {resources['training_with_validation_reload_seconds']:.2f}초에는epoch validation/fresh reload가 포함되므로 인식 시간과 중복 합산하지 않는다. processor 길이 검사{resources['processor_audit_seconds']:.2f}초, 성공 감사{resources['audit_success_seconds']:.2f}초는 별도이며 초기 중단·개발·보고서·전송을 포함한 전체 작업 시간과 다르다.

Torch peak allocated {resources['peak_torch_allocated_bytes']/2**30:.3f}GiB / reserved {resources['peak_torch_reserved_bytes']/2**30:.3f}GiB다. host RAM까지 합한 peak가 아니다. 단계별 MemAvailable/PSI/free disk는 runtime과train.log에 남겼다. 기존 설치 환경과 NVIDIA RTX4090을 사용했고 추가 설치·유료 자원·공유 모델 교체0이다. 로딩 경고(rope/tied-weight 설정)는 원 로그에 보존했고 임의로 설정을 바꾸지 않았다. [자원 합계](resource-summary.json), [최종 검증](verification.json).

## 판단

**{recommendation}.** 선택 후보가 없는 경우 이는 이번 데이터 감사·혼합·가중·2epoch 조건의 실패이며 추가 OCR 학습 전체가 불가능하다는 증명은 아니다. 공개 도식과 한글의 개선/회귀를 모두 보여 주고, 좋은 부분만 골라 채택 기준을 바꾸지 않는다. 운영 교체·후속 튜닝·추가 seed 탐색은 자동으로 이어가지 않았다.
'''
    (ROOT/'REPORT.md').write_text(text)
    save('report-summary.json',dict(selected=chosen,has_new_test=bool(t),recommendation=recommendation,summary=summary,candidate_status=candidate_status,all_case_count=len(cases),assets=len(cache)))
    print(json.dumps(dict(selected=chosen,case_viewer=len(cases),asset_paths=len(cache),resources=resources),ensure_ascii=False))
if __name__=='__main__':main()
