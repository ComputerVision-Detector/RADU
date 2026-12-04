"""Generate a distinct before/after page-transcription report; never overwrite pilot scores."""
from __future__ import annotations
import argparse
import html
import json
from pathlib import Path
import shutil
from collections import Counter
from src.training.finetune_vlm import DEFAULT,ROOT,read,save,sha
from src.evaluation.ocr_metrics import score,aggregate
from src.evaluation.shared_benchmark_report import bootstrap,pdf_report

NAMES={'paddle':'PaddleOCR-VL 1.6 · BF16 LoRA','qwen':'Qwen2.5-VL-7B · NF4 QLoRA'}


def generate(out,destination):
    out,destination=Path(out),Path(destination);plan=read(out/'split.json')
    test=[s for s in plan['samples'] if s['split']=='test'];test_ids={s['id'] for s in test}
    evaluation={'split_sha256':sha(out/'split.json'),'split_counts':plan['counts'],
        'limitations':plan['limitations'],'protocol':plan['protocol'],
        'metric_policy':'Primary: all fixed test pages; score available raw generated text, including flagged truncation. Runtime failure = empty hypothesis. Secondary: both outputs complete and successful.',
        'models':{},'samples':test}
    if (out/'pretrained_fingerprints.json').exists():evaluation['pretrained_fingerprints']=read(out/'pretrained_fingerprints.json')
    rows=[];lines=['# 두 VLM의 학습 전후 비교','',
        f'학습 {plan["counts"]["train"]}장 / 검증 {plan["counts"]["validation"]}장 / 최종 평가 {len(test)}장. 총 146장 중 평가 이미지는 학습과 체크포인트 선택에서 제외했다.','',
        '**이번 실험은 페이지 전사 학습이다. 기존 Paddle Spotting 좌표 출력 또는 OCR ID 기반 Qwen 검수 파이프라인을 학습한 결과가 아니다.**','',
        '## 비교 결과','', '|모델|학습 전 CER|학습 후 CER|CER 감소(%p)|학습 전 WER|학습 후 WER|', '|---|---:|---:|---:|---:|---:|']
    for kind in ['paddle','qwen']:
        history=read(out/kind/'training/history.json')
        assert sha(out/'split.json')==history['split_sha256']
        variants={key:read(out/kind/f'{key}_test.json') for key in ['base','tuned']}
        indexed={key:{s['id']:s for s in v['samples']} for key,v in variants.items()}
        for key in indexed:
            assert set(indexed[key])==test_ids
            assert variants[key]['split_sha256']==sha(out/'split.json')
        detail=[];pairs=[]
        for sample in test:
            identity=sample['id'];a,b=indexed['base'][identity],indexed['tuned'][identity]
            before=score(sample['text'],a.get('prediction',''));after=score(sample['text'],b.get('prediction',''))
            detail.append({'id':identity,'base':a,'tuned':b,'base_score':before,'tuned_score':after,
                'cer_reduction_pp':100*(before['cer']-after['cer'])})
            if a['status']==b['status']=='ok':pairs.append({'paddle':before,'hybrid':after})
            rows.append({'model':kind,'id':identity,'base_cer':before['cer'],'tuned_cer':after['cer'],
                'base_wer':before['wer'],'tuned_wer':after['wer'],'cer_reduction_pp':100*(before['cer']-after['cer']),
                'base_status':a['status'],'tuned_status':b['status']})
        before=aggregate([s['base_score'] for s in detail]);after=aggregate([s['tuned_score'] for s in detail])
        item={'before':before,'after':after,'training':history,'samples':detail,
            'primary_status_counts':{key:dict(Counter(s['status'] for s in variants[key]['samples'])) for key in variants},
            'successful_pair_count':len(pairs),'successful_pairs_before':aggregate([s['paddle'] for s in pairs]),
            'successful_pairs_after':aggregate([s['hybrid'] for s in pairs]),'successful_pair_bootstrap':bootstrap(pairs),
            'outcomes_all_requested':{'improved':sum(s['cer_reduction_pp']>0 for s in detail),'worsened':sum(s['cer_reduction_pp']<0 for s in detail),'unchanged':sum(s['cer_reduction_pp']==0 for s in detail)}}
        evaluation['models'][kind]=item
        lines.append(f'|{NAMES[kind]}|{before["cer_micro"]*100:.2f}%|{after["cer_micro"]*100:.2f}%|{100*(before["cer_micro"]-after["cer_micro"]):+.2f}|{before["wer_micro"]*100:.2f}%|{after["wer_micro"]*100:.2f}%|')
    legacy=read(ROOT/'data/benchmark/shared_labels_20261023/results/results.json')
    legacy_index={s['id']:s for s in legacy['samples']}
    legacy_base=[];legacy_hybrid=[]
    for s in test:
        old=legacy_index[s['id']]
        legacy_base.append(score(s['text'],old.get('baseline_text','')))
        legacy_hybrid.append(score(s['text'],old.get('hybrid_text',old.get('baseline_text','')) if old['qwen']['status']=='ok' else old.get('baseline_text','')))
    evaluation['legacy_same_test_context']={'paddle_spotting':aggregate(legacy_base),'hybrid_with_baseline_fallback':aggregate(legacy_hybrid),
        'note':'Same 24 test pages, previous frozen predictions; different task/prompt/runtime/precision. Context only, not the measured effect of fine-tuning.'}
    q,p=evaluation['models']['qwen'],evaluation['models']['paddle']
    q_direction='감소' if q['after']['cer_micro']<q['before']['cer_micro'] else '증가'
    p_pair=p['successful_pair_bootstrap']['cer_reduction_pp_95ci']
    lines+=['','주 집계는 고정 평가 24장 전체의 생성 원문을 채점한다. 출력 잘림은 상태를 표시하면서 생성된 원문을 채점하고, 실행 실패는 빈 출력으로 채점한다. 오류율은 낮을수록 좋고 CER 감소량은 양수일 때 개선이다. 삽입·반복으로 오류율은 100%를 넘을 수 있으며 1−CER를 정확도로 환산하지 않는다.','',
        '## 현재 결과에 대한 판단','',
        f'Qwen의 CER는 {100*q["before"]["cer_micro"]:.2f}% → {100*q["after"]["cer_micro"]:.2f}%로 {q_direction}했고, 정상 종료 성공 쌍은 {q["successful_pair_count"]}장이다. 이번 결과는 후속 실험의 근거로 사용하되, 작은 평가 집합이므로 별도 필기자·노트 검증이 필요하다.','',
        f'Paddle은 출력 잘림이 {p["primary_status_counts"]["base"].get("truncated",0)}건 → {p["primary_status_counts"]["tuned"].get("truncated",0)}건으로 변했다. 정상 종료 성공 쌍 {p["successful_pair_count"]}장의 CER는 {100*p["successful_pairs_before"]["cer_micro"]:.2f}% → {100*p["successful_pairs_after"]["cer_micro"]:.2f}%이며, 문서 단위 bootstrap 구간에 0이 {"포함된다" if p_pair[0]<=0<=p_pair[1] else "포함되지 않는다"}. 전체 원문 CER 변화에는 긴 출력·반복의 영향이 있으므로 이를 그대로 일반적인 문자 판독 능력 변화로 해석하지 않는다. 좌표 출력도 학습하지 않았으므로 현재 어댑터로 기존 Spotting 운영 모델을 교체하지 않는다.','',
        '## 기존 파이프라인의 동일 24장 참고 점수','',
        f'이전 실행의 동일 test ID 24장만 추출하면 Paddle Spotting CER {aggregate(legacy_base)["cer_micro"]*100:.2f}%, 기존 Hybrid(실패 시 원문 fallback) CER {aggregate(legacy_hybrid)["cer_micro"]*100:.2f}%다. 이 수치는 작업/프롬프트/런타임/정밀도가 다른 참고값이다. 학습 효과는 위 표에서 동일 모델·동일 전사 조건의 before/after 차이로만 판단한다.','',
        '## 데이터와 학습 조건','',
        '기존 정답은 수정하지 않았다. catalog ID 기준 연속 5페이지 블록을 같은 그룹으로 묶고, exact PNG/63-bit pHash 거리 4 이하 유사 이미지를 같은 그룹으로 합친 뒤 seed 20261024로 그룹을 분할했다. 전사 작업자 이름을 필기자로 간주하지 않았다. 실제 필기자/노트 메타데이터가 없어 필기자 독립 분할은 보장하지 못하며, 블록 경계의 인접 페이지 누출 가능성도 남는다.','',
        '학습 시간은 모델 로딩·데이터 인코딩을 제외하고 역전파·에폭별 검증·어댑터 저장에 걸린 시간이다. 세 에폭, learning rate 1e-4, batch 1, gradient accumulation 4, LoRA rank 16/alpha 32/dropout 0.05. 언어 디코더의 attention/MLP 선형층만 학습하고 vision encoder는 동결했다. 정답 assistant 토큰에만 loss를 적용하며 prompt/image 토큰은 -100으로 마스킹했다. 입력·정답을 토큰 길이로 잘라내지 않았다.','',
        'Paddle은 BF16 LoRA, Qwen은 NF4 이중 양자화 + BF16 연산 QLoRA다. 모델별 학습 전과 후의 프롬프트·해상도·양자화·greedy decoding 조건은 같다. Paddle은 OCR: 프롬프트와 602,112 max pixels, Qwen은 한국어 전사 지시와 1,605,632 max pixels를 썼다. 최대 출력은 3,072토큰이다. 서로 다른 모델의 절대 점수보다 같은 모델 내 학습 전후를 우선 해석한다.','',
        '체크포인트는 25장 검증 세트의 teacher-forced token NLL 최솟값으로 선택했다. 최종 평가 CER는 체크포인트 선택에 사용하지 않았다. 1장 학습 smoke test는 별도 어댑터에 저장하고 본 학습은 원본 모델에서 새로 시작했다.','']
    for kind,item in evaluation['models'].items():
        h=item['training'];lines+=['## '+NAMES[kind],'',f'선택 epoch {h["best_epoch"]}, 검증 token NLL {h["best_validation_token_nll"]:.4f}, 학습 시간 {h["wall_seconds"]/60:.1f}분, Torch peak allocated {h["peak_allocated_mib"]/1024:.2f} GiB.','',
            '에폭별 학습/검증 손실: '+json.dumps(h['epochs'],ensure_ascii=False),'',
            '출력 상태: '+json.dumps(item['primary_status_counts'],ensure_ascii=False),'',
            '전체 요청 문서 CER 결과: '+json.dumps(item['outcomes_all_requested'],ensure_ascii=False),'',
            f'두 출력 모두 정상 종료한 성공 쌍 {item["successful_pair_count"]}장.','']
        delta=100*(item['before']['cer_micro']-item['after']['cer_micro'])
        lines +=[f'고정 평가 24장의 CER는 {abs(delta):.2f}%p {"감소" if delta>0 else "증가" if delta<0 else "변화 없음"}했다. 검증 손실과 실제 생성 오류율은 서로 다른 지표이며, 작은 현재 집합의 결과만으로 외부 일반화를 확정하지 않는다.','']
        for key,label in [('substitutions','치환'),('deletions','삭제'),('insertions','삽입')]:
            counts=[sum(s[arm+'_score']['characters'][key] for s in item['samples']) for arm in ['base','tuned']]
            lines.append(f'- {label} 오류 수: {counts[0]} → {counts[1]}')
        ranked=sorted(item['samples'],key=lambda s:s['cer_reduction_pp'])
        lines+=['', '악화 폭 상위 및 개선 폭 상위 표본: '+', '.join(f'{s["id"]} ({s["cer_reduction_pp"]:+.2f}%p)' for s in ranked[:3]+ranked[-3:][::-1]),'']
        if item['successful_pairs_before']:
            ci=item['successful_pair_bootstrap']['cer_reduction_pp_95ci']
            lines +=[f'성공 쌍 CER: {100*item["successful_pairs_before"]["cer_micro"]:.2f}% → {100*item["successful_pairs_after"]["cer_micro"]:.2f}%. 문서 쌍 부트스트랩 10,000회(seed 42) CER 감소량 95% 구간 [{ci[0]:.2f}, {ci[1]:.2f}]%p. 이 구간은 작은 현재 평가 집합의 변동을 설명하며 외부 일반화 보장은 아니다. 동일 페이지 블록 내부의 문서 상관은 이 문서 단위 구간에 반영하지 않았다.','']
    lines+=['## 해석 한계와 다음 단계','',
        '146장 전체를 먼저 본 탐색적 분석 이후 만든 학습 holdout이다. 학습에는 쓰지 않았지만 완전히 미노출 외부 검증 세트로 주장하지 않는다. 테스트 24장은 작고 노트 주제·필체가 편중될 수 있다. 학습률·전사 표현·범위 마스크 등을 변경해 재실험할 때에는 새 외부 holdout 또는 교차 검증이 필요하다.','',
        '정답의 LaTeX/유니코드·메모 제외 규칙은 일관되지 않다. 본 실험은 이를 임의 정규화하지 않았다. 같은 페이지의 일부 제외 영역을 좌표 마스크 없이 모델이 모두 구분하기는 어렵다. strict CER/WER에는 제외 영역·표현·읽기 순서 영향이 남는다.','',
        '기존 146장 전체의 Paddle 단독/Hybrid 점수와 이번 24장 전사 점수를 직접 빼서 학습 효과로 해석하면 안 된다. 기존 파이프라인과 비교하려면 이번 test ID만 추출해 추가 비교해야 하며, Spotting과 OCR:, BF16과 NF4 등 추론 조건 차이를 별도로 밝혀야 한다.','',
        '운영 배포는 하지 않았다. 저장한 학습 어댑터는 페이지 전사용이며 기존 좌표 기반 Hybrid에 그대로 연결할 수 없다. 후속으로 실제 필기자/노트 그룹과 영역 정답을 보완하고, 교정 길이/중복 제한과 줄 crop 기반 학습을 별도 실험한다.','',
        '## 재현','', '```bash','cd /home/user/Desktop/RADU/HybridOCR','.venv/bin/python -m src.training.finetune_vlm prepare','.venv/bin/python -m src.training.finetune_vlm pipeline','```','',
        '분할: data/training/shared146_v1/split.json. 학습 어댑터: 같은 폴더의 paddle/training/best_adapter 및 qwen/training/best_adapter. 단계별 로그: logs/. 검증 손실/소스 해시/설정/패키지 버전: 각 training/history.json.','',
        f'분할 SHA-256: {sha(out/"split.json")}',f'정답 SHA-256: {plan["label_sha256"]}', '',
        '구현 참고: https://huggingface.co/docs/peft/developer_guides/quantization 및 https://huggingface.co/docs/transformers/model_doc/paddleocr_vl .']
    destination.mkdir(parents=True,exist_ok=True)
    save(destination/'finetune-evaluation.json',evaluation);save(destination/'finetune-split.json',plan)
    import csv
    with (destination/'finetune-comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (destination/'FINETUNE_REPORT.md').write_text('\n'.join(lines))
    plots(evaluation,destination)
    pdf_report(lines,destination/'FINETUNE_REPORT.pdf')
    template=Path(__file__).with_name('templates')/'finetune.html'
    safe=json.dumps(evaluation,ensure_ascii=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    (destination/'finetune.html').write_text(template.read_text().replace('__DATA__',safe))
    for name in ['FINETUNE_REPORT.md','FINETUNE_REPORT.pdf','finetune-evaluation.json','finetune-comparison.csv']:
        shutil.copy2(destination/name,out/name)
    shutil.copy2(destination/'FINETUNE_REPORT.md',ROOT/'docs/HYBRIDOCR_FINETUNE_2026-10-24.md')
    print(json.dumps({k:{x:v[x] for x in ['before','after','primary_status_counts','outcomes_all_requested']} for k,v in evaluation['models'].items()},ensure_ascii=False,indent=2))


def plots(data,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained')
    x=[0,1]
    axes[0].bar([v-.18 for v in x],[100*data['models'][k]['before']['cer_micro'] for k in NAMES],.36,label='Before',color='#4c72b0')
    axes[0].bar([v+.18 for v in x],[100*data['models'][k]['after']['cer_micro'] for k in NAMES],.36,label='After LoRA',color='#157564')
    axes[0].set_xticks(x,['PaddleOCR-VL 1.6','Qwen2.5-VL-7B']);axes[0].set_ylabel('Strict micro CER (%)');axes[0].set_title('Same frozen test pages (n=24)');axes[0].legend()
    for bar in axes[0].containers:axes[0].bar_label(bar,fmt='%.2f',padding=3,fontsize=9)
    axes[0].margins(y=.2)
    for k,color in [('paddle','#4c72b0'),('qwen','#157564')]:
        history=data['models'][k]['training']['epochs']
        axes[1].plot([h['epoch'] for h in history],[h['validation_token_nll'] for h in history],marker='o',label=NAMES[k].split(' · ')[0],color=color)
    axes[1].set_xticks([1,2,3]);axes[1].set_xlabel('Epoch');axes[1].set_ylabel('Validation token NLL');axes[1].set_title('Checkpoint selection uses validation only');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Page transcription adaptation | within-model before/after comparison')
    fig.savefig(destination/'finetune-comparison.png',dpi=180);fig.savefig(destination/'finetune-comparison.svg');plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--destination',type=Path,default=ROOT.parent/'hybridocr-comparison-site/dist');args=parser.parse_args();generate(args.output,args.destination)
