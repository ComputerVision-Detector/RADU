"""Join human notes to the frozen diagnostic queue. Original verdicts are immutable data."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'
ADAPTER='ab1bfcfba5c0711ebfc82e83432eca13b47fbb48ca0800d9e7b4d590e15421e5'

# Technical interpretations are separate from, and never replace, the reviewer's selected labels.
ANALYSIS={
'R001':dict(stage='입력 crop 범위 + 인식',status='reported_content_issue',
 finding='비스듬한 윗줄이 crop에 포함되고, 목표 행의 능력도 누격으로 바뀜. 입력 범위 문제와 목표 글자 인식 오류가 함께 보고됨.',
 limitation='현재 GT crop CER에는 GT 밖 윗줄에 대한 삽입 패널티도 포함됨. 이 값만으로 목표 행의 인식 개선량을 비교하지 않음.',
 next_check='고정 원본에서 행 범위와 기울기의 영향을 분리. GT·기존 crop·출력은 유지.'),
'R002':dict(stage='검출 crop 안의 인식 + GT 연결 범위',status='reported_content_issue',
 finding='보이는 Output을 두 모델 모두 Outport로 읽은 공통 인식 오류. 검출 crop은 Output 쪽 부분이고, 연결된 GT에는 옆 수식도 들어 있음.',
 limitation='crop 밖 수식의 누락을 이 crop의 인식 실패로 더하지 않음. 기존 전체 GT 대 부분 crop CER는 범위 차이에 민감한 보조 진단.',
 next_check='단어 오인식과 전체 GT 영역의 분할/연결 평가를 별도 관리.'),
'R007':dict(stage='crop 경계 경고 + 표기 차이',status='no_content_issue_reported',
 finding='사용자는 문제 없음으로 검토. 자동 경계 경고만으로 잘림을 확정할 수 없으며, 저장된 GT·LoRA 차이는 공백 표기임.',
 limitation='원문 공백을 포함하는 기존 CER는 그대로 유지. 문법 정답이나 GT 수정으로 승격하지 않음.',
 next_check='경계 경고의 불필요한 우선순위를 낮출 근거로 사용.'),
'R008':dict(stage='GT crop 직접 인식',status='reported_content_issue',
 finding='download → cloucad. 검출 문제로 선택했지만, 이 화면의 입력은 GT crop이므로 해당 오치환은 인식 단계에서 발생함.',
 limitation='흐릿함은 리뷰어의 원인 가설. 저해상도 crop(92×19)이라는 관측과 원인 입증을 구분.',
 next_check='원본 해상도·글자 높이·기존 리사이즈 경로를 읽기 진단. 검출기 변경의 근거로 직접 사용하지 않음.'),
'R013':dict(stage='GT crop 직접 인식 · LoRA 퇴행',status='reported_content_issue',
 finding='같은 crop에서 Base evaluate, LoRA introduce. 리뷰가 단어 오치환을 확인해 LoRA 퇴행을 뒷받침함.',
 limitation='흐릿함이 퇴행의 원인이라는 주장은 추가 대조 전 가설임. 같은 입력의 Base는 정답을 냈음.',
 next_check='LoRA 고정 회귀 사례로 보존; 단순 선명도 향상만으로 해결된다고 가정하지 않음.'),
'R014':dict(stage='정상 GT 영역 안의 다중 행 인식 · LoRA 퇴행',status='reported_content_issue',
 finding='사용자가 올바른 전체 문자열을 i=0 swapped=false로 확인. 두 행이 보이는 crop에서 Base는 둘 다 읽고 LoRA는 i=0을 누락함.',
 limitation='원문 GT가 crop에 보이는 전체 텍스트를 가리키므로, 윗줄을 GT 오류나 불필요한 혼입으로 자동 제거하지 않음. crop_scope 선택과 기술적 누락 판정을 함께 보존.',
 next_check='한 영역 안의 다중 행 처리 후보를 LoRA 고정 상태에서 검증할 대상으로 지정.'),
'R019':dict(stage='GT crop 직접 인식 · 식별자/문자권 퇴행',status='reported_content_issue',
 finding='같은 crop에서 Base - Position_ids, LoRA - Position 记录. 리뷰어도 ids가 보인다고 확인. 선택 라벨은 detector지만 인식 단계의 문자권 오치환임.',
 limitation='검출기가 ids를 놓쳤다는 근거는 이 사례에 없음. GT를 이용한 자동 출력 교정은 하지 않음.',
 next_check='식별자·문자권 전환을 회귀 항목으로 유지.'),
'R020':dict(stage='GT crop 직접 수식 인식',status='reported_content_issue',
 finding='Output (-b+sqrt(delta))/2a를 재현하지 못함. 선택 라벨 detector와 별도로, 직접 GT crop 경로의 수식 인식 실패로 해석.',
 limitation='원본 수식이 입력에 있다고 해서 수식 전사 능력이 검증된 것은 아님. 출력 직렬화와 의미 오류를 구분.',
 next_check='단어 OCR와 수식/연산자 인식을 별도 항목으로 비교.'),
'R025':dict(stage='검출 정상 의견 · 연산자 정확성 미확정',status='scope_limited_no_issue',
 finding='리뷰는 검출 완벽으로 기록. GT는 T[i]=T[i-1]+T[i-2], LoRA는 T[i] - T[i-1] + T[i-2]여서 저장 문자열의 =/− 차이는 남아 있음.',
 limitation='no_issue 원문 판정을 유지. 검출 범위가 정상이라는 의견을 연산자 의미까지 검증된 정답으로 확대하지 않음. 필체의 연산자 해석은 보류.',
 next_check='추가 판단이 필요할 때는 연산자 하나만 원본으로 확인; 전체 검토를 반복할 필요 없음.'),
'R026':dict(stage='GT crop 직접 인식 · 단어→기호',status='reported_content_issue',
 finding='세 글자 out을 α로 바꾼 오류를 리뷰가 확인. CER가 줄어도 단어 의미를 복구하지 못한 사례.',
 limitation='장황한 TeX 출력 감소와 단어 정답 획득을 구분.',
 next_check='의미 오류를 짧은 출력/선명도 개선으로 통과시키지 않음.'),
'R031':dict(stage='영역 분할/평가 단위 + GT crop 인식',status='reported_content_issue',
 finding='리뷰는 b/6 혼동을 지적. 자동 미검출 경고는 전체 GT 영역에 대해 단일 검출의 50% coverage가 없는 경우이며, 부분 검출 합집합은 91.3%임.',
 limitation='표시된 Base·LoRA 출력은 GT crop 결과. 실제 검출은 Output·분자·분모로 나뉘어 있어 전체 텍스트가 모두 미검출됐다고 해석하지 않음.',
 next_check='전체 영역↔분할 검출 연결과 b/6·분모 인식을 분리해 평가.'),
'R032':dict(stage='GT crop 인식 정상 · 실제 검출 경로 미해결',status='scope_limited_no_issue',
 finding='Base·LoRA가 GT crop의 recommendation을 정확히 읽고 리뷰도 정상으로 기록. 저장된 실제 검출은 단어 꼬리 부분과 다음 행을 잡으며, GT 면적 합집합 coverage는 33.0%임. 실제 검출 결과와 GT crop의 정상 인식을 구분해야 함.',
 limitation='GT crop 인식 정상은 실제 페이지 검출 성공을 보증하지 않음. 미검출 경고를 자동 해제하거나 새 FP/FN 정답을 만들지 않음.',
 next_check='별도 detector overlay와 실제 부분 crop을 함께 보존. 이후 확인은 GT crop이 아닌 실제 검출 범위만 대상으로 함.'),
'R037':dict(stage='개별 행 인식 정상 · 페이지 순서 미검토',status='scope_limited_no_issue',
 finding='LoRA 행 출력은 원문 GT와 일치하고 리뷰도 정상. 기존 경고는 이 행의 글자 정확성이 아니라 페이지의 GT order와 검출 y,x order 차이임.',
 limitation='한 행의 정상 판정을 전체 페이지의 의도한 읽기 순서 확정으로 확대하지 않음. 기존 순서 민감도 점수는 그대로 보조 진단으로 유지.',
 next_check='읽기 순서 개선을 결정할 때만 페이지 단위 순서 지도와 의도한 순서를 확인.'),
'R038':dict(stage='동일 검출 crop 안의 인식 누락 · LoRA 퇴행',status='reported_content_issue',
 finding='리뷰가 bbox 안의 until in time 누락을 확인. 같은 crop에서 Base에는 세 단어가 있고 LoRA에는 없어, 검출 밖 누락과 구분되는 인식 퇴행을 뒷받침함.',
 limitation='여러 native 단어가 연결된 crop이므로 임의 결합 CER를 새로 만들지 않음. 행 배치/기울기가 원인인지는 아직 미확정.',
 next_check='crop 안의 보이는 단어 보존과 다중 행/배치 민감도를 회귀 항목으로 유지.'),
'R043':dict(stage='GT 미연결 수식 crop의 인식 오류',status='reported_content_issue',
 finding='리뷰가 보이지 않는 k = 출력과 Δ/a, a/n 오치환을 지적. GT 미연결이어도 실제 수식 텍스트와 인식 오류가 존재할 수 있음.',
 limitation='원문 GT가 없으므로 CER=N/A 유지. 리뷰 코멘트를 정식 전사 GT로 변환하지 않고, 전체 bbox를 확정 FP로 세지 않음.',
 next_check='추가 문자열·수식 기호 오치환을 질적 오류 근거로 보존.'),
'R044':dict(stage='GT 미연결 검출 · 문제 없음 의견',status='no_content_issue_reported',
 finding='리뷰는 문제 없음. 두 모델은 receive expertise로 같은 출력을 냄. GT 미연결만으로 확정 FP로 분류할 근거가 없음.',
 limitation='새 GT 전사를 추가하거나 전체 미연결 검출의 정확도를 추정하지 않음. CER=N/A 유지.',
 next_check='GT 범위 밖 검출과 실제 오탐을 분리하는 근거로 사용.'),
'R049':dict(stage='의미 있는 연산자 오치환',status='reported_content_issue',
 finding='리뷰가 - → > 오치환을 확인. LoRA CER 오류 수는 크게 줄었지만 i<=length(A)-2의 연산 의미를 유지하지 못함.',
 limitation='단 한 글자 오류라도 조건/계산 의미가 바뀔 수 있어 평균 CER 개선만으로 통과시키지 않음.',
 next_check='연산자 정확성을 별도 관측 항목으로 유지.'),
'R050':dict(stage='GT crop 직접 단어 인식',status='reported_content_issue',
 finding='Pinboard → Pmball 오류를 리뷰가 확인. 흔들림은 리뷰어가 제시한 원인 가설.',
 limitation='현재 crop은 102×34. 흐림/흔들림의 인과적 효과를 단일 관측으로 확정하지 않음.',
 next_check='원본/리사이즈 입력의 정보량 진단과 단어 인식 오류를 분리.'),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def main():
    notes=json.loads((ROOT/'human-review-notes.original.json').read_text())
    queue=json.loads((SOURCE/'review-queue.json').read_text())
    lookup={c['id']:c for c in queue}
    assert notes['schema']=='radu-readonly-human-review-v1'
    assert notes['adapter_sha256']==ADAPTER and notes['original_gt_edited'] is False
    valid={'pending','model_error','crop_scope','detector','format_only','gt_uncertain','no_issue','unresolved'}
    joined=[]
    for key,note in notes['notes'].items():
        assert key in lookup,('unknown case',key)
        c=lookup[key];assert note['review_id']==c['review_id']
        assert note['verdict'] in valid and isinstance(note['comment'],str)
        assert note['verdict']!='pending'
        joined.append(dict(case=c,human_note=note,technical_interpretation=ANALYSIS[c['review_id']],
             original_review_url='../ocr_auto_diagnostic_review_20261112_01/review.html#'+c['review_id']))
    joined.sort(key=lambda row:row['case']['review_id'])
    reviewed={row['case']['id'] for row in joined}
    assert reviewed=={c['id'] for c in queue if c['tier']==1}
    summary={'received_notes':len(joined),'queue_total':len(queue),'first_pass_completed':len(joined),
      'first_pass_remaining':0,'followup_unreviewed':len(queue)-len(joined),
      'original_verdict_counts':dict(Counter(row['human_note']['verdict'] for row in joined)),
      'technical_status_counts':dict(Counter(row['technical_interpretation']['status'] for row in joined)),
      'detector_labeled_gt_crop_cases':[row['case']['review_id'] for row in joined if row['human_note']['verdict']=='detector' and row['case']['scope'] in ['gt','mixed']],
      'scope_limited_no_issue':['R025','R032','R037'],
      'same_crop_lora_regression_supported':['R013','R014','R019','R038'],
      'low_quality_hypotheses_not_causal_proof':['R008','R013','R050'],
      'original_labels_and_comments_preserved':True,'new_reference_transcriptions':0,
      'new_model_calls':0,'optimizer_steps':0,'gt_edits':0,'app_edits':0,
      'caveats':['18 deliberately selected diagnostic cases; not a random test sample',
         'no accuracy/error-rate estimate from the review counts',
         'technical interpretation does not overwrite reviewer verdicts',
         'no_issue can be limited to a line/crop, not a detector/order/semantic pass']}
    (ROOT/'reviewed-cases.json').write_text(json.dumps(joined,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
