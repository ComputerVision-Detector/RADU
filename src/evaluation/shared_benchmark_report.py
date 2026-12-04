"""Package the frozen shared-label evaluation as a portable website and Korean report.

Run after (or during, for an explicitly marked progress snapshot) ablation.run.
This module never runs models or modifies their predictions.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import shutil
from pathlib import Path
from collections import Counter

from src.evaluation.ocr_metrics import score, aggregate, normalize

COMMIT = '1fac7f09ed89429b8f209c76e9d6bcadcb84be61'
SOURCE = f'https://github.com/ComputerVision-Detector/RADU/blob/{COMMIT}/hybridocr-references.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(rows, iterations=10000):
    """Paired document bootstrap: resample pages, then recompute micro CER."""
    import numpy as np
    if not rows:
        return None
    rng = np.random.default_rng(42)
    a = np.array([r['paddle']['characters']['errors'] for r in rows])
    b = np.array([r['hybrid']['characters']['errors'] for r in rows])
    n = np.array([r['paddle']['characters']['reference_units'] for r in rows])
    indices = rng.integers(0, len(rows), size=(iterations, len(rows)))
    reductions = (a[indices].sum(1)-b[indices].sum(1))/n[indices].sum(1)*100
    low, high = np.quantile(reductions, [.025, .975])
    return {'cer_reduction_pp_95ci': [float(low), float(high)], 'iterations': iterations,
            'seed': 42, 'unit': 'paired page; recomputed micro ratio; descriptive, not a held-out test'}


def segments(reference, hypothesis):
    """Render a minimum Levenshtein path on the same normalized strings as scoring."""
    from rapidfuzz.distance import Levenshtein
    a, b = normalize(reference), normalize(hypothesis)
    result = []
    for tag, i, j, k, l in Levenshtein.opcodes(a, b):
        if tag in ('replace', 'delete'):
            result.append({'kind': 'missing', 'text': a[i:j]})
        if k != l:
            result.append({'kind': 'equal' if tag == 'equal' else 'extra', 'text': b[k:l]})
    return result


def package(root, destination):
    from PIL import Image, ImageOps
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'images').mkdir(exist_ok=True)
    manifest, refs, results = map(read, (root/'manifest.json',root/'references.json',root/'results/results.json'))
    assert results['manifest_sha256'] == sha(root/'manifest.json')
    assert refs['manifest_sha256'] == results['manifest_sha256']
    original = read(root/'hybridocr-references.json')
    assert original['samples'] == refs['samples'], 'Never silently change supplied labels'
    references = {s['id']:s for s in refs['samples']}
    inputs = {s['id']:s for s in manifest['samples']}
    samples, paired = [], []
    substitution_counts = Counter()
    for result in results['samples']:
        identity = result['id']; reference = references[identity]; source = inputs[identity]
        folder = root/'results'/identity
        baseline_ok = result['paddle']['status']=='ok'
        hybrid_ok = baseline_ok and result['qwen']['status']=='ok'
        a = score(reference['text'],result['baseline_text']) if baseline_ok else None
        b = score(reference['text'],result['hybrid_text']) if hybrid_ok else None
        if a is not None and b is not None:
            paired.append({'id':identity,'paddle':a,'hybrid':b})
        image_path = root/source['image']
        assert sha(image_path)==source['sha256']
        thumbnail = destination/'images'/f'{identity}.webp'
        if not thumbnail.exists():
            with Image.open(image_path) as im:
                im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((1800,1800));im.save(thumbnail,'WEBP',quality=80)
        ocr = read(folder/'ocr.json') if (folder/'ocr.json').exists() else {}
        review = read(folder/'review.json') if hybrid_ok else {}
        edits = {e['id']:e for e in review.get('vector_edits',[]) if isinstance(e,dict) and isinstance(e.get('id'),str) and isinstance(e.get('text'),str)}
        lines=[]
        for line in ocr.get('lines',[]):
            before = line.get('text','');after=edits.get(line['id'],{}).get('text',before) if hybrid_ok else None
            box=line.get('bbox')
            if box and isinstance(box[0],(list,tuple)):
                box=[min(p[0] for p in box),min(p[1] for p in box),max(p[0] for p in box),max(p[1] for p in box)]
            lines.append({'id':line['id'],'before':before,'after':after,'bbox':box,'changed':after is not None and before!=after,'uncertain':edits.get(line['id'],{}).get('uncertain',False)})
        if a:
            from rapidfuzz.distance import Levenshtein
            ref, hyp=normalize(reference['text']),normalize(result['baseline_text'])
            for op in Levenshtein.editops(ref,hyp):
                if op.tag=='replace': substitution_counts[(ref[op.src_pos],hyp[op.dest_pos])]+=1
        outcome = 'failed' if not hybrid_ok else 'improved' if b['cer']<a['cer'] else 'worsened' if b['cer']>a['cer'] else 'unchanged'
        samples.append({'id':identity,'image':f'images/{identity}.webp','width':source['width'],'height':source['height'],
            'sha256':source['sha256'],'reference':reference,'baseline_text':result.get('baseline_text'),
            'hybrid_text':result.get('hybrid_text') if hybrid_ok else None,'paddle':a,'hybrid':b,
            'outcome':outcome,'reduction_pp':(a['cer']-b['cer'])*100 if hybrid_ok else None,
            'baseline_seconds':result['paddle'].get('wall_seconds'), 'total_seconds':result.get('hybrid_total_seconds'),
            'layout_seconds':result.get('layout_seconds'), 'qwen_seconds':result['qwen'].get('wall_seconds'),
            'baseline_status':result['paddle']['status'],'qwen_status':result['qwen']['status'],
            'error':result['qwen'].get('error') or result['paddle'].get('error'),
            'uncertainties':review.get('uncertainties',[]),'lines':lines,
            'baseline_alignment':segments(reference['text'],result['baseline_text']) if baseline_ok else [],
            'hybrid_alignment':segments(reference['text'],result['hybrid_text']) if hybrid_ok else []})
    summary=read(root/'results/summary.json')
    completed=len(samples)==len(inputs)
    derived={'complete':completed,'expected':len(inputs),'finished':len(samples),'paired':len(paired),
        'outcomes':dict(Counter(s['outcome'] for s in samples)),
        'bootstrap':bootstrap(paired),'confusions':[{'reference':a,'prediction':b,'count':n} for (a,b),n in substitution_counts.most_common(30)]}
    derived['failure_details']=[]
    for x in samples:
        if x['qwen_status']!='ok':
            log=root/'results'/x['id']/'qwen.log'
            last=log.read_text(errors='replace').strip().splitlines()[-1] if log.exists() else x['error']
            derived['failure_details'].append({'id':x['id'],'reason':last})
    for arm in ['paddle','hybrid']:
        derived[arm+'_error_types']={k:sum(r[arm]['characters'][k] for r in paired) for k in ['substitutions','deletions','insertions']}
    provenance={'url':SOURCE,'commit':COMMIT,'reference_sha256':sha(root/'hybridocr-references.json'),
        'manifest_sha256':sha(root/'manifest.json'),'dataset_revision':manifest['revision'],
        'source_sha256':results['environment'].get('source_sha256'),'normalization':summary['normalization']}
    payload={'summary':summary,'derived':derived,'samples':samples,'provenance':provenance,'environment':results['environment']}
    (destination/'evaluation.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    for source in [root/'hybridocr-references.json',root/'manifest.json',root/'results/comparison.csv',root/'results/sample_scores.json']:
        shutil.copy2(source,destination/source.name)
    render_plots(payload,destination)
    report=write_report(payload,destination)
    template=Path(__file__).with_name('templates')/'shared_benchmark.html'
    safe=json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('&','\\u0026').replace('<','\\u003c').replace('>','\\u003e')
    (destination/'index.html').write_text(template.read_text().replace('__DATA__',safe),encoding='utf-8')
    shutil.copy2(destination/'REPORT.md',root/'REPORT.md')
    shutil.copy2(destination/'REPORT.pdf',root/'REPORT.pdf')
    print(json.dumps(derived,ensure_ascii=False,indent=2))
    return payload


def write_report(data,out):
    s,d=data['summary'],data['derived'];a,b=s['reference_paired_baseline'],s['reference_paired_hybrid']
    pct=lambda x:f'{x*100:.2f}%'
    lines=['# HybridOCR 공동 라벨 기반 성능 비교 보고서','',
        f'상태: {"전체 평가 완료" if d["complete"] else "진행 중인 부분 결과 — 최종 결론에 사용하지 마세요"} · {d["finished"]}/{d["expected"]}장 처리 · 성공 쌍 {d["paired"]}장','',
        '## 평가 설계','',
        f'GitHub feat/hybridocr의 커밋 `{COMMIT}`에 있는 hybridocr-references.json의 verified 146개 전체를 선택했다. 데이터셋 총 163장 중 라벨이 없는 17장은 평가에서 제외한다. ID 중복, 비어 있는 정답, 이미지 원본 PNG SHA-256을 검증했다. 정답은 수정하거나 모델 입력에 제공하지 않았다.',
        '', '두 조건은 PaddleOCR-VL 1.6으로 한 번 추출한 동일 OCR 줄·좌표·순서를 공유한다. Hybrid 조건은 원본 이미지, OCR 및 구조 후보를 Qwen2.5-VL-7B에 보내 ID별 교정문을 적용한다. 새로운 OCR 줄이나 읽기 순서 변경은 허용하지 않는다. 기존 5장 예비실험 수치를 섞지 않고 이번 실행 결과만 집계했다.','',
        '## 정량 결과','', '|지표|PaddleOCR-VL 단독|Paddle + Qwen|','|---|---:|---:|']
    if a and b:
        for title,key in [('문자 오류율 CER (micro)','cer_micro'),('공백 제외 CER (micro)','cer_no_space_micro'),('어절 오류율 WER (micro)','wer_micro'),('CER (macro)','cer_macro'),('WER (macro)','wer_macro'),('문서 완전 일치율','exact_match_rate')]:
            lines.append(f'|{title}|{pct(a[key])}|{pct(b[key])}|')
        for title,key in [('평균 응답 시간','mean'),('p95 응답 시간','p95')]:
            lines.append(f'|{title}|{s["paddle_seconds_paired"][key]:.2f}초|{s["hybrid_total_seconds_paired"][key]:.2f}초|')
        reduction=(a['cer_micro']-b['cer_micro'])*100
        relative=(a['cer_micro']-b['cer_micro'])/a['cer_micro']*100 if a['cer_micro'] else 0
        ci=d['bootstrap']['cer_reduction_pp_95ci']
        lines[4:4]=['## 현재 결과에 대한 판단','',
            ('현재 설정의 Qwen 검수 전면 적용은 권장하지 않는다. 성공 쌍의 micro CER가 증가하고 응답 비용도 늘었다. Paddle 단독을 운영 기준으로 유지하며, Qwen은 선택적 제안 또는 사람 검수 보조로 제한한 뒤 고정 holdout에서 재검증하는 것이 합리적이다.' if reduction<0 else '현재 라벨 집합에서는 Qwen 추가 후 micro CER가 감소했다. 응답 비용과 악화 문서율을 함께 고려하고 미사용 holdout에서 재검증한 뒤 운영 적용 범위를 결정한다.'),'']
        lines+=['',f'CER 감소량은 {reduction:.2f}%p, 상대 오류 감소율은 {relative:.2f}%다. 쌍별 문서 부트스트랩(10,000회, seed 42)의 micro CER 감소량 95% 구간은 [{ci[0]:.2f}, {ci[1]:.2f}]%p다. 감소량은 양수일 때 개선이다. 이 구간은 현재 라벨 집합의 변동을 설명하며 외부 문서 일반화나 독립 검증을 보장하지 않는다.', '',
          f'문서별 결과: 개선 {d["outcomes"].get("improved",0)}장, 악화 {d["outcomes"].get("worsened",0)}장, 동일 {d["outcomes"].get("unchanged",0)}장, 두 조건 비교 실패 {d["outcomes"].get("failed",0)}장.', '',
          f'OCR 실패 {s["baseline_failures"]}건, Qwen 실패 {s["qwen_failures"]}건. 정량 쌍 비교는 두 조건 성공 표본으로 제한하며, 전체 OCR 성공 표본과 Qwen 실패 시 원문 반환 정책은 evaluation.json의 reference_baseline_all_success / reference_hybrid_with_baseline_fallback에서 별도 확인할 수 있다.', '',
          '### 오류 유형','', '|유형|Paddle|Hybrid|','|---|---:|---:|']
        for k,label in [('substitutions','치환'),('deletions','삭제'),('insertions','삽입')]:
            lines.append(f'|{label}|{d["paddle_error_types"][k]}|{d["hybrid_error_types"][k]}|')
        extra=d['hybrid_error_types']['insertions']-d['paddle_error_types']['insertions']
        lines+=['',f'삽입 오류 변화는 {extra:+,}자다. 이미지별 출력 길이와 줄 교정을 확인하여 누락 복원, 전사 제외 영역 인식, 기존 줄 중복 추가를 구분해야 한다. hf-0002에서는 교정문 한 줄에 긴 페이지 내용이 들어간 뒤 기존 줄들이 이어져 중복되는 사례가 관찰되었다. 범위 차이만으로 전체 악화를 설명하거나 모든 추가 문자를 환각으로 단정하지 않는다.', '',
          'Qwen 실패 상세: '+ '; '.join(f'{x["id"]}: {x["reason"]}' for x in d['failure_details']), '',
          f'전체 146장에 원문 fallback을 적용한 운영 정책 CER: {pct(s["reference_baseline_all_success"]["cer_micro"])} → {pct(s["reference_hybrid_with_baseline_fallback"]["cer_micro"])}. 이 집계도 동일한 146장끼리 비교했다.','']
        ranked=sorted([x for x in data['samples'] if x['reduction_pp'] is not None],key=lambda x:x['reduction_pp'])
        lines+=['','### 악화·개선 사례','', '|표본|Paddle CER|Hybrid CER|CER 감소(%p)|정답 주석|','|---|---:|---:|---:|---|']
        chosen=list(dict.fromkeys([x['id'] for x in ranked[:5]+ranked[-5:][::-1]]))
        for identity in chosen:
            x=next(x for x in ranked if x['id']==identity)
            notes=x['reference'].get('notes','').replace('|','/').replace('\n',' ')
            lines.append(f'|{identity}|{pct(x["paddle"]["cer"])}|{pct(x["hybrid"]["cer"])}|{x["reduction_pp"]:.2f}|{notes}|')
    lines+=['','## 해석과 측정 한계','',
        'CER/WER는 NFC 정규화, 연속 공백 축약과 앞뒤 공백 제거 후 계산한다. 대소문자·문장부호는 유지한다. 한국어 WER 단위는 공백으로 구분한 어절이다. micro는 오류 수 합/정답 길이 합, macro는 문서별 오류율 평균이다. 오류율은 삽입 때문에 100%를 넘을 수 있으므로 1−CER를 정확도로 표시하지 않는다.', '',
        '라벨의 notes에는 화살표·포스트잇·괄호 등의 제외와 수식 표기 규칙이 있다. 현재 예측은 전체 페이지이므로 전사 범위 밖의 인식은 삽입 오류로 계산될 수 있다. 읽기 순서 차이도 직렬 문자열의 오류율을 크게 높일 수 있다. 따라서 이 점수는 문자 판독 능력만을 분리한 지표가 아니다. 정답 자체에 검수자 간 합의나 이중 검수 여부가 기록되어 있지 않으며 verified 상태를 신뢰해 사용했다.', '',
        '응답 시간은 매 요청의 새 프로세스·모델 로딩·종료까지 포함한다. Hybrid 총 시간은 OCR + CPU 구조 후보 생성 + Qwen이다. 상주 모델의 처리량과 혼동하지 않는다. GPU 메모리는 전체 장치 사용량을 0.5초 간격으로 표본 추출하며 바탕화면 등 다른 프로세스를 포함한다. 이번 장비는 RTX 4090 24GB이며 상세 환경과 프롬프트/실행 코드 해시는 evaluation.json에 보존한다.', '',
        '표 셀·화살표 연결·방향 정확도는 텍스트 전사만으로 측정할 수 없다. 웹의 문자 정렬 강조는 지표와 같은 정규화 문자열의 Levenshtein 최소 편집 경로다. 동률 경로가 여러 개일 수 있으며 강조 위치가 유일한 오류 위치를 뜻하지 않는다. 축소 WebP는 열람용이고 추론은 해시 검증한 원본 PNG로 진행했다.', '',
        '## 개선 방향 및 검증 계획','',
        '1. 평가 기준을 먼저 고정한다. 다수의 정답 notes가 LaTeX 수식을 요구하지만 현재 Qwen 프롬프트는 LaTeX를 금지하고 유니코드 수식을 요구한다. 이 계약 불일치를 우선 해소한다. 제외 영역을 bbox 또는 polygon으로 라벨링하고, 수식·화살표·반복 기호의 전사 규칙과 읽기 순서를 합의한다. 기존 strict 점수를 유지하면서 동일 영역 OCR 평가와 줄 매칭 기반 오류율을 별도 추가한다. 점수를 본 후 정답을 유리하게 정규화하지 않는다.', '',
        '2. 누락 영역을 복구한다. 현재 Qwen은 기존 OCR ID에만 교정문을 쓸 수 있어 OCR이 찾지 못한 텍스트를 추가할 수 없다. 고해상도 타일 OCR, 방향·원근·조명 보정, 텍스트 영역 검출 재시도를 비교한다. 새 영역은 좌표와 원본 근거를 검증한 뒤 추가한다. 성공 기준은 삭제 오류 감소와 삽입 오류 비증가다.', '',
        '3. 읽기 순서를 명시적으로 복원한다. 단일 OCR 순서 대신 제목·본문·포스트잇·다단·표를 영역으로 나누고 영역 내 줄 순서와 영역 간 순서를 추정한다. 전역 CER와 줄 단위 CER를 함께 측정해 문자 판독 문제와 순서 문제를 분리한다.', '',
        '4. Qwen 교정을 선택적으로 적용한다. 페이지 전체가 한 OCR ID의 교정문으로 들어가는 사례를 막기 위해 줄 crop과 해당 줄 ID만 입력하는 실험을 우선한다. 교정문 길이 급증·다른 줄과의 중복을 수락 보류 신호로 사용하고, 수락 임계값은 개발 세트에서 정한다. 저신뢰 줄, 수식·영문 혼합, 의심 문자열을 우선 대상으로 삼는다. 검수 모델의 불확실 표시는 정확도 보장으로 간주하지 않는다. 고정 holdout에서 CER·악화 문서율·지연시간을 함께 검증한다.', '',
        '5. 출력 안정성과 응답 비용을 낮춘다. JSON 스키마 검증·길이 제한·실패 시 원문 반환을 유지하며, 상주 worker와 요청 큐를 별도 실험한다. RTX 4090에서 두 모델 동시 적재 가능 여부는 메모리 측정 후 결정한다. 모델 로딩 제외 지연시간도 함께 보고한다.', '',
        '6. 구조는 별도 평가한다. 표 셀 bbox/행·열/병합과 화살표 source/target/direction 정답을 추가하고 셀 텍스트·관계 F1을 측정한다. 규칙 기반 구조 후보는 손글씨·격자·제본선과 혼동할 수 있으므로, 원본 근거와 연결 정확도를 OCR 전사 점수와 별도로 검증한다.', '',
        '7. 일반화 검증을 분리한다. 페이지 단위 무작위 분할 대신 작성자·노트·인접 페이지 그룹을 기준으로 개발/검증을 분리하고 seed와 ID를 고정한다. 현재 146장 전체 결과는 개발 진단용 기준으로 유지하고, 개선을 확정할 때에는 미사용 holdout에서 사전 정의한 채택 기준을 적용한다.', '',
        '## 재현','',
        '```bash','cd /home/user/Desktop/RADU/HybridOCR',
        '.venv/bin/python -m src.evaluation.ablation score --manifest data/benchmark/shared_labels_20261023/manifest.json --results data/benchmark/shared_labels_20261023/results/results.json --references data/benchmark/shared_labels_20261023/references.json',
        '.venv/bin/python -m src.evaluation.shared_benchmark_report --root data/benchmark/shared_labels_20261023 --destination ../hybridocr-comparison-site/dist',
        '```','',
        f'정답 출처: {SOURCE}',f'정답 파일 SHA-256: `{data["provenance"]["reference_sha256"]}`',
        f'입력 manifest SHA-256: `{data["provenance"]["manifest_sha256"]}`','',
        'evaluation.json: 정량 집계·문서별 오류 수·원문·환경·해시. comparison.csv: 문서별 지표. sample_scores.json: 최소 편집 오류 수. hybridocr-references.json: 수정하지 않은 제공 정답. 원본 모델 단계별 로그는 로컬 평가 폴더 results/<id>/에 보존한다.']
    report='\n'.join(lines)+'\n';(out/'REPORT.md').write_text(report,encoding='utf-8')
    pdf_report(lines,out/'REPORT.pdf')
    return report


def render_plots(data,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=data['summary'];a,b=s['reference_paired_baseline'],s['reference_paired_hybrid']
    if not a or not b:return
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    keys=['cer_micro','cer_no_space_micro','wer_micro'];x=list(range(3))
    axes[0].bar([v-.18 for v in x],[100*a[k] for k in keys],.36,label='PaddleOCR-VL',color='#4c72b0')
    axes[0].bar([v+.18 for v in x],[100*b[k] for k in keys],.36,label='+ Qwen review',color='#157564')
    axes[0].set_xticks(x,['CER','CER, no spaces','WER']);axes[0].set_ylabel('Error rate (%)');axes[0].set_title(f'Paired pages (n={data["derived"]["paired"]})');axes[0].legend(fontsize=8)
    axes[1].bar(['Paddle','Hybrid'],[s['paddle_seconds_paired']['mean'],s['hybrid_total_seconds_paired']['mean']],color=['#4c72b0','#157564'])
    axes[1].set_ylabel('Seconds, including model loading');axes[1].set_title('Mean response time')
    vals=sorted(s['reduction_pp'] for s in data['samples'] if s['reduction_pp'] is not None)
    axes[2].bar(range(len(vals)),vals,color=['#bb4d43' if v<0 else '#157564' for v in vals]);axes[2].axhline(0,color='#333',linewidth=.5)
    axes[2].set_xlabel('Pages ordered by CER reduction');axes[2].set_ylabel('Paddle CER minus Hybrid CER (pp)');axes[2].set_title('Positive = improvement')
    for ax in axes:
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    for ax in axes[:2]:
        for bars in ax.containers:ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
        ax.margins(y=.2)
    fig.suptitle('RADU shared-label benchmark | strict full-page transcription')
    fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.svg');plt.close(fig)


def pdf_report(lines,path):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    pdfmetrics.registerFont(TTFont('Nanum','/usr/share/fonts/truetype/nanum/NanumGothic.ttf'))
    styles=getSampleStyleSheet();body=ParagraphStyle('Korean',fontName='Nanum',fontSize=9,leading=15,spaceAfter=7,wordWrap='CJK')
    heading=ParagraphStyle('KoreanHeading',parent=body,fontSize=14,leading=22,textColor=colors.HexColor('#153d43'),spaceBefore=12)
    flow=[];table_rows=[]
    def flush_table():
        if not table_rows:return
        count=len(table_rows[0]);widths=([145,185,185] if count==3 else [185,110,110,110] if count==4 else [155,72,72,72,72,72] if count==6 else [70,70,70,70,235])
        cell=ParagraphStyle('TableCell',parent=body,fontSize=7,leading=11,spaceAfter=0)
        rows=[[Paragraph(html.escape(v),cell) for v in row] for row in table_rows]
        table=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
        table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e4eee7')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#d5dfd8'))]))
        flow.append(table);flow.append(Spacer(1,9));table_rows.clear()
    for line in lines:
        if line.startswith('|---'):continue
        if line.startswith('|'):
            table_rows.append([v.strip() for v in line.strip('|').split('|')]);continue
        flush_table()
        if line.startswith('```'):continue
        if not line:flow.append(Spacer(1,4));continue
        text=html.escape(line.lstrip('# ').replace('`','').replace('**',''))
        flow.append(Paragraph(text,heading if line.startswith('#') else body))
    flush_table()
    figure=Path(path).parent/('comparison.png' if Path(path).name=='REPORT.pdf' else 'regions-comparison.png' if Path(path).name=='REGION_REPORT.pdf' else 'finetune-comparison.png')
    if figure.exists():
        flow.append(Spacer(1,15));flow.append(Image(str(figure),width=515,height=165))
    SimpleDocTemplate(str(path),title='HybridOCR 성능 비교 보고서',author='RADU',leftMargin=40,rightMargin=40,topMargin=40,bottomMargin=40).build(flow)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    args=parser.parse_args();package(args.root,args.destination)
