"""Write a static review synthesis. Original notes and all GT/model values are read-only."""
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'
LABELS={'model_error':'인식 오류','crop_scope':'crop·GT 범위','detector':'검출·분할','no_issue':'문제 없음'}


def main():
    cases=json.loads((ROOT/'reviewed-cases.json').read_text())
    summary=json.loads((ROOT/'summary.json').read_text())
    geometry=json.loads((ROOT/'geometry-evidence.json').read_text())
    e=lambda x:html.escape(str(x))
    cards=[];table=[]
    for row in cases:
        c,n,t=row['case'],row['human_note'],row['technical_interpretation'];rid=c['review_id']
        prefix='../ocr_auto_diagnostic_review_20261112_01/'
        original=prefix+c['assets']['original'];context=prefix+c['assets']['context'];crop=prefix+c['assets']['crop']
        gt='\n'.join('['+x['region_id']+'] '+x['text'] for x in c['gt_items']) if c['gt_items'] else '유효 GT 미연결 · N/A'
        cards.append(f'''<article id="{rid}"><h2>{rid} · {e(t['stage'])}</h2><p class="muted">{e(c['page_id'])} / {e(c['region_id'])} · {e(c['stage'])}</p>
<div class="review"><strong>사람의 원문 판정: {e(LABELS[n['verdict']])} ({e(n['verdict'])})</strong><pre>{e(n['comment'] or '(코멘트 없음)')}</pre></div>
<p><strong>경로·출력 대조:</strong> {e(t['finding'])}</p><p class="limits"><strong>판정 범위:</strong> {e(t['limitation'])}</p>
<div class="images"><div><p>원본 주변 문맥</p><a href="{e(context)}"><img loading="lazy" src="{e(context)}" alt="{rid} 문맥"></a></div><div><p>모델이 읽은 실제 crop</p><a href="{e(crop)}"><img loading="lazy" src="{e(crop)}" alt="{rid} crop"></a></div></div>
<div class="texts"><div><strong>원문 GT</strong><pre>{e(gt)}</pre></div><div><strong>Base</strong><pre>{e(c['base'] if c['base'] is not None else 'N/A · 동일 crop Base 출력 없음')}</pre></div><div><strong>고정 LoRA</strong><pre>{e(c['lora'])}</pre></div></div>
<p class="next">이후 확인 방향: {e(t['next_check'])}</p><p><a href="{e(original)}">원본 이미지 원해상도</a> · <a href="{e(row['original_review_url'])}">기존 검토 화면</a></p></article>''')
        table.append(f"| [{rid}](review-results.html#{rid}) | {LABELS[n['verdict']]} | {t['stage']} | {t['finding']} |")
    geometry_html=[]
    for item in geometry:
        lines=[]
        for d in item['detections']:
            lines.append(f'<div><a href="{e(d["asset"])}"><img loading="lazy" src="{e(d["asset"])}" alt="{e(d["region_id"])}"></a><p>{e(d["region_id"])} · Base: {e(d["base"])} / LoRA: {e(d["lora"])}</p></div>')
        geometry_html.append(f'<details><summary>{item["review_id"]} · 실제 저장 검출과 GT 영역 보기</summary><p>빨강: GT 영역 · 파랑: 실제 검출. 표시만 3배 확대했으며 검출 재실행은 없습니다.</p><img class="geometry" src="{e(item["overlay"])}" alt="{item["review_id"]} 실제 검출"><div class="images">'+''.join(lines)+'</div></details>')
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RADU · 휴먼 리뷰 반영 결과</title>
<style>body{{margin:0;background:#f2f5f8;color:#1b2b3e;font:15px system-ui,-apple-system,sans-serif;line-height:1.65}}header{{background:#182d45;color:white;padding:26px 32px}}main{{max-width:1350px;margin:auto;padding:22px}}h1{{font-size:25px;margin:0}}h2{{font-size:19px}}p{{margin:8px 0}}section,article{{padding:22px;background:white;border:1px solid #d6e0eb;border-radius:10px;margin-bottom:20px}}article{{scroll-margin-top:15px}}.muted{{font-size:13px;color:#617186}}.review{{background:#edf6ff;border-left:3px solid #4c83bf;padding:12px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.65 ui-monospace,Menlo,monospace}}.images{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}.images img{{display:block;max-width:100%;max-height:260px;object-fit:contain;margin:auto}}.texts{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px;margin-top:18px}}.texts>div{{background:#f7f9fc;padding:12px;border:1px solid #e2e8ef;min-width:0}}.limits{{color:#80552e}}.next{{border-top:1px solid #e1e7ef;padding-top:10px}}a{{color:#225e9e}}.stats{{display:flex;gap:25px;flex-wrap:wrap}}.stats b{{font-size:22px}}summary{{cursor:pointer;font-weight:600}}details{{margin:16px 0}}.geometry{{max-width:100%;max-height:700px;display:block}}.nav a{{display:inline-block;margin-right:15px}}@media(max-width:700px){{main{{padding:10px}}header,article,section{{padding:16px}}.images,.texts{{grid-template-columns:1fr}}}}</style>
<header><h1>RADU · 휴먼 리뷰 반영 결과</h1><p>2026-11-12 · 우선 검토 18건 반영 · 원문 판정과 기술적 해석 분리 · LoRA·GT·앱 변경 없음</p></header><main>
<section><div class="stats"><span><b>18 / 18</b> 우선 검토 완료</span><span><b>13</b> 문제 제기</span><span><b>5</b> 문제 없음 의견</span></div>
<p>원문 선택은 인식 오류 7건, crop 범위 2건, 검출 문제 4건, 문제 없음 5건입니다. 선별한 사례의 검토 건수이며 test 오류율을 의미하지 않습니다.</p>
<p><strong>확인된 핵심:</strong> 같은 crop에서도 evaluate → introduce, Position_ids → Position 记录, 윗줄 i=0과 until in time 누락이 발생합니다. 이 근거만으로 검출기 교체나 GT 일괄 정제를 결정할 수는 없습니다.</p>
<p><strong>판정 범위 보존:</strong> 검출 정상 의견과 수식 의미, GT crop 정상 인식과 실제 검출, 한 행의 인식과 페이지 읽기 순서를 각각 구분했습니다. 원문 판정은 변경하지 않았습니다.</p>
<p><a href="REPORT.md">분석 보고서</a> · <a href="reviewed-cases.json">원문 의견과 대조 결과 JSON</a> · <a href="human-review-notes.original.json">수신한 원본 리뷰 JSON</a></p>
<div class="nav">{''.join('<a href="#'+row['case']['review_id']+'">'+row['case']['review_id']+'</a>' for row in cases)}</div></section>
<section><h2>검출·읽기 순서의 추가 대조 자료</h2>{''.join(geometry_html)}<details><summary>R037 · hf-0013 페이지 전체 순서 지도</summary><p>빨강 G: 기록된 GT order · 파랑 D: 실제 검출 index. 기존 GT order 자체를 정답으로 새로 확정한 그림은 아닙니다.</p><a href="assets/hf-0013-order-map.png"><img class="geometry" src="assets/hf-0013-order-map.png" alt="페이지 순서 지도"></a></details></section>
{''.join(cards)}<p class="muted">나머지 후속 36개는 미검토로 유지했습니다. 기존 평가 점수를 갱신하거나 리뷰 코멘트로 새 전사 GT를 만들지 않았습니다.</p></main></html>'''
    (ROOT/'review-results.html').write_text(page)
    report=f'''# RADU OCR 휴먼 리뷰 반영 결과

작성일: 2026-11-12, Asia/Seoul. 기존 LoRA·GT·RADU 코드를 수정하지 않고 수신한 리뷰 18건을 기존 입력·출력·코드 경로에 대조했다. 추가 모델 호출·학습·optimizer step은 없다.

**우선 검토 18개 모두 완료됐다.** 검토 원문은 인식 오류 7건, crop·GT 범위 2건, 검출·분할 4건, 문제 없음 5건이다. 13개에서 문제를 제기했고 5개에 문제 없음 의견을 남겼다. 선택된 의심 사례이므로 이 비율을 test 오류율로 해석하지 않는다. 후속 36개는 미검토로 유지했다.

바로 보기: [원문 의견·이미지·기술 해석 비교 화면](review-results.html). 원문 판정과 코멘트는 `human-review-notes.original.json`, 개별 대조 근거는 `reviewed-cases.json`에 있다. 기존 원본 검토 폴더와 나란히 두면 원본 이미지 링크도 작동한다.

## 이번 검토로 구체화된 문제

**같은 crop에서도 LoRA 인식 퇴행이 존재한다.** R013은 Base `evaluate` → LoRA `introduce`, R019는 Base `- Position_ids` → LoRA `- Position 记录`다. R014는 GT가 가리키는 전체 텍스트 `i=0 swapped=false`를 Base가 두 행 모두 읽고 LoRA는 `i=0`을 빠뜨렸다. R038은 bbox 안에 보이는 `until in time`이 같은 입력의 Base에는 남아 있고 LoRA에서 사라졌다. 앞의 세 개는 GT crop 직접 비교, 마지막은 동일 검출 crop의 단어 보존에 대한 질적 비교다. 여러 단어의 GT를 임의로 합쳐 새 CER는 계산하지 않았다.

`detector`로 선택한 R008·R019·R020은 GT crop을 직접 인식한 경로다. 원문 판정은 그대로 보존하고, 기술적으로 관측된 오류 단계는 인식으로 따로 표시했다. R038도 이미 crop 안에 있는 단어를 빠뜨린 인식 오류가 보고됐다. 이 네 건을 근거로 검출기 성능이 나쁘다고 합산하지 않는다.

**입력 범위 문제와 다중 행 누락은 다르다.** R001은 비스듬한 윗줄 일부가 목표 행 crop에 섞이며 목표 글자의 `능력`도 `누격`으로 바뀐다. 입력 범위와 인식 오류를 함께 관리해야 한다. R014는 사용자가 전체 GT `i=0 swapped=false`가 맞다고 확인했으므로, 윗줄을 불필요한 혼입으로 지워서는 안 된다. 이 경우는 유효한 두 행을 읽는 처리의 누락이다.

**검출 crop과 GT 연결 단위가 점수에 영향을 준다.** R002의 crop에는 `Output` 쪽이 들어 있고, 연결된 전체 GT에는 옆 수식도 포함된다. 리뷰가 확인한 `Output → Outport`는 실제 인식 오류지만, 해당 crop 밖의 수식까지 인식 누락으로 더하면 범위 차이가 섞인다. R031 역시 전체 수식 GT가 Output·분자·분모로 나뉘어 검출된다. 부분 검출들의 합집합은 GT 면적의 91.3%다. 단일 박스의 50% 기준 미달을 전체 글자가 사라졌다는 의미로 쓰지 않는다.

앞서 계산한 FC-A 공통 부분집합의 GT crop CER 25.10% → 검출 crop 30.42%는 이러한 영역/평가 단위 차이를 포함한 민감도 값이다. 이를 순수한 잘림이나 모델 인식 능력 저하만의 효과로 해석하지 않는다.

**평균 CER 개선과 의미 정확성이 다르다.** R026의 `out → α`, R049의 `- → >`, R050의 `Pinboard → Pmball`은 짧아진 출력이나 TeX 감소로 해결되지 않는다. R043은 GT 미연결 crop에서도 수식 텍스트가 존재하며, 리뷰는 불필요한 `k =`와 기호 오치환을 지적했다. CER=N/A를 유지하고 코멘트를 전사 GT로 승격하지 않았다.

흐릿함/흔들림이 원인이라는 R008·R013·R050의 의견은 가설로 보존했다. R008은 92×19, R050은 102×34 crop으로 작은 입력이라는 사실을 기록할 수 있지만, 흐림의 인과 효과는 별도 대조가 없다. 특히 R013은 같은 입력에서 Base가 맞았으므로 흐림만으로 LoRA의 퇴행을 설명했다고 단정할 수 없다.

## 문제 없음 의견의 범위

- **R007:** 경계에 전경이 닿는 자동 신호가 있어도 실제 잘림이 확인된 것은 아니다. 저장 출력과 GT의 잔여 차이는 공백이며 리뷰는 정상으로 받았다. 기존 엄격한 CER는 바꾸지 않았다.
- **R025:** 검출 범위 정상 의견을 보존했다. GT의 `=`와 LoRA 출력의 `-` 차이는 남아 있어, 수식 의미까지 확정된 정답으로 처리하지 않았다. 원본 연산자 필체는 보류다.
- **R032:** GT crop의 `recommendation`은 두 모델 모두 정확히 읽었다. 그러나 저장된 실제 검출은 단어 꼬리와 다음 행을 잡고 있으며, 해당 GT 면적 coverage는 33.0%다. GT crop 인식 성공으로 페이지 검출 경고를 지울 수 없다. 아래 그림은 재검출 없이 저장 좌표와 출력을 재현했다.
- **R037:** 한 행의 LoRA 출력은 GT와 일치한다. 원래 경고는 페이지의 읽기 순서 역전이므로, 한 행 인식 정상과 전체 순서 정상은 별도로 둔다. 기존 GT order 자체도 사람이 페이지 단위로 확정한 새 정답은 아니다.
- **R044:** GT 미연결 검출에 문제 없음 의견이 남았다. 실제 오탐으로 자동 분류하지 않는다. 새 GT나 CER를 만들지 않았다.

![R032 실제 검출과 GT 영역](assets/R032-actual-detections.png)

빨강은 기존 GT 영역, 파랑은 실제 저장 검출이다. 화면만 3배 확대했다. 실제 두 부분 crop은 저장 당시 SHA-256과 일치하며 새 모델 호출은 없다. R002·R031의 검출 지도와 hf-0013의 전체 순서 지도도 비교 화면에서 볼 수 있다.

## 개별 판정 연결표

| 사례 | 수신한 원문 선택 | 기술적 관측 단계 | 대조 결과 |
|---|---|---|---|
{chr(10).join(table)}

각 코멘트 전문과 원문 선택 enum은 JSON과 비교 화면에 그대로 보존했다. 기술 해석은 별도 필드이며 사람 판정을 덮어쓴 재라벨링이 아니다. 확인 범위를 구분한 세 항목(R025·R032·R037)도 원문 `no_issue`는 그대로 두고 해당 의견이 다루는 범위를 명시했다.

## 이후 우선순위

1. **평가 단위를 먼저 맞춘다.** 단어·행·전체 수식 영역에 대한 GT와 분할 검출의 범위를 명시한다. R002·R031처럼 정상적인 영역 분할이 전체 GT 대 부분 crop 비교에서 누락으로 섞이지 않게 평가 정의를 정리한다.
2. **LoRA를 고정한 채 인식 경로를 비교한다.** R001의 이웃 행 혼입과 R014·R038의 유효 다중 행 누락을 서로 다른 유형으로 관리하고, 원본 모델과 같은 입력에서 비교한다. R013·R019는 식별자/단어 퇴행의 회귀 사례로 보존한다.
3. **실제 검출과 읽기 순서를 별도로 확인한다.** R032는 실제 detector 출력, R037은 페이지 단위 순서를 봐야 한다. 현재 자료만으로 검출기 교체나 순서 정렬 변경을 적용하지 않았다.
4. **수식·식별자의 의미 정확성을 별도 관측으로 둔다.** 평균 CER 감소만으로 `-`/`>`·문자권 전환·단어 누락을 통과시키지 않는다. 기존 선택형 백엔드와 원본 엔진 비교를 유지한다.

이 목록은 이후 실험의 우선순위이며 이번에 구현하거나 추가 추론한 결과가 아니다. 지금 원문 GT를 일괄 고칠 근거는 확보되지 않았다. 후속 후보나 설정은 train/validation에서 정하고, 이번 18개는 이미 확인한 회귀 사례로 사용해야 한다. 이 사례들만 보고 설정을 맞춘 뒤 독립 test 개선이라고 보고하지 않는다.

## 보존 및 검증

수신 JSON의 schema, adapter SHA-256, case ID, review ID, enum을 검사했고 18개가 우선 검토 18개와 정확히 일치한다. 원문 판정·코멘트를 그대로 복사했으며 미검토 36개에는 판정을 채우지 않았다. 기존 GT·OCR 출력·LoRA·RADU 앱 수정과 신규 신경망 호출은 0이다.

추가 검출 그림은 저장된 원본 이미지와 bbox만으로 만들었다. 실제 검출 crop 8개를 PNG byte SHA까지 재현했다. 원본 이미지와 기존 검토 폴더는 변경하지 않았다. 파일별 보존 검증은 `verification.json`에 기록한다.
'''
    (ROOT/'REPORT.md').write_text(report)
    print('Wrote static comparison report for',len(cases),'reviewed cases')


if __name__=='__main__':main()
