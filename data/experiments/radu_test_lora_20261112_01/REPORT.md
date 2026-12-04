# RADU test LoRA 추론·평가 결과

기존 선택 LoRA를 고정해 test 184장 전체를 처리했다. 새 학습과 운영 모델 교체는 하지 않았다.

문자 GT가 있는 170페이지의 4,616개 crop으로 인식 정확도를 계산했다. 나머지 fc_a 14페이지는 문자 전사 GT가 0개여서 CER은 N/A이며, 페이지 추론 출력과 별도 진단은 유지했다. 이 GT에는 한글 전사가 0개다.

**판단:** 이번 공개 도식 test에서 CER 개선은 확인했다. 그러나 hdBPMN 단어 완전 일치율은 하락했고, 검출·crop·순서와 한글 문서 검증은 남아 있다. 운영 전면 교체를 확정하지 않는다. 자세한 사례 분석은 [INTERPRETATION.md](INTERPRETATION.md)에 있다.

## 정답 crop 인식 비교

| 데이터 | 평가 단위 | crop 수 | 정답 문자 수 | 원본 CER | LoRA CER | 원본 공백 제외 CER | LoRA 공백 제외 CER | 원본 완전 일치 | LoRA 완전 일치 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fc_a | 원본 문자 영역 | 693 | 4727 | 34.1654% | 25.3438% | 31.5075% | 18.7709% | 43.7229% | 47.1861% |
| hdbpmn | 원본 단어 | 3923 | 23640 | 22.2970% | 18.7140% | 21.3959% | 18.3587% | 59.5463% | 58.7051% |

## 대소문자 민감도 진단

생성 전에 원본 라벨과 실제 글씨의 대소문자 차이가 확인돼 보조 지표를 사전 고정했다. 주 평가는 원래 전사를 그대로 유지한 대소문자 구분 CER이다.

| 데이터 | 원본 casefold CER | LoRA casefold CER |
|---|---:|---:|
| fc_a | 29.5748% | 20.9224% |
| hdbpmn | 20.8409% | 17.1016% |

## 검출을 포함한 실제 페이지 출력

PP-OCRv6 검출을 184장에 한 번 실행하고 동일 검출 crop을 양쪽 모델에 공급했다. 원본 RGB의 축 정렬 crop, 기본 검출 설정, 기존 y,x 순서를 유지했다.

| 데이터 | GT 영역 수 | 50% 이상 검출 박스에 포함된 GT | 미포함 GT | 검출 영역 수 | GT 미연결 검출 수 |
|---|---:|---:|---:|---:|---:|
| fc_a | 693 | 664 | 29 | 915 | 263 |
| hdbpmn | 3923 | 3763 | 160 | 3578 | 800 |

| 데이터 | GT가 연결된 검출 영역 수 | 원본 조건부 CER | LoRA 조건부 CER |
|---|---:|---:|---:|
| fc_a | 652 | 48.3504% | 31.3865% |
| hdbpmn | 2778 | 33.6712% | 32.2818% |

이 조건부 CER은 미검출 GT와 GT 미연결 검출을 포함하지 않는다. 따라서 전체 페이지 end-to-end CER이나 완전한 실사용 정확도로 해석하지 않는다. 미연결 검출은 모두 FP로 단정하지 않는다. 단어 GT와 줄 검출의 단위 차이 때문에 단순 1:1 IoU F1도 보고하지 않는다.

## 실행·검증

- 양쪽 모델 각각 9,109 crop, 총 18,218 추론 호출.
- 원본 인식 wall time: 268.57초; LoRA: 352.92초. 모델 적재·준비·검출·보고서 생성은 별도다.
- 추론 실패 및 생성 길이 제한: {"base": {"rows": 9109, "failures": 0, "generation_limits": 0}, "lora": {"rows": 9109, "failures": 0, "generation_limits": 0}}.
- 모든 CER 오류 수를 기존 RapidFuzz editops와 별도 동적계획법 거리로 교차 검산했다.
- test manifest, 원본 이미지, 원본 라벨, 모델·adapter·추론 코드의 SHA256을 전후 대조했다.
- GT crop과 검출 crop 모두 OCR:, batch1, 입력마다 seed42, BF16/SDPA, greedy/beams1, max_new_tokens128, pixels112896–200704를 사용했다.
- 최초 LoRA 선택은 유지했다. 추가 optimizer step 0, 새 다운로드 0, 유료 서비스 0.

## 문자 GT가 없는 14페이지

```json
{
  "base": {
    "nonempty_regions": 17,
    "pages_with_nonempty_output": 11,
    "generated_characters": 29,
    "scope": "14 pages with zero native text GT; outputs are candidates for review, not automatically confirmed false positives"
  },
  "lora": {
    "nonempty_regions": 17,
    "pages_with_nonempty_output": 11,
    "generated_characters": 25,
    "scope": "14 pages with zero native text GT; outputs are candidates for review, not automatically confirmed false positives"
  }
}
```

## 해석 범위

- fc_a와 hdBPMN의 공개 영문 도식 자료에 대한 적용성 평가다. 한글 필기나 모든 RADU 사용자 문서로 일반화하지 않는다.
- 원본 제공자의 전사·범위·좌표에 의존한다. 새 독립 인간 검수를 완료한 GT로 표현하지 않는다.
- 회전 단어와 기호를 제외하거나 출력에 맞게 crop/정답을 수정하지 않았다.
- 기존 OCR 학습/validation/test와 기록된 원본 SHA256 교집합은 0이다. 유사 이미지·필자 독립·사전학습 오염은 확인하지 않았다.
- 실제 페이지 경로는 PP-OCRv6 검출 + 고정 crop + LoRA OCR이다. 기존 PaddleX Spotting 전체 경로의 동등한 교체 평가가 아니다.
- 전체 184페이지 출력은 report/index.html, 전 영역 수치는 regions.csv와 region-evaluation.json, 페이지 분모는 pages.csv와 page-evaluation.json에 보존했다.

## 페이지 단위 paired bootstrap

```json
{
  "fc_a": {
    "bootstrap_pages": 92,
    "replicates": 2000,
    "seed": 42,
    "delta_definition": "base CER minus LoRA CER; positive favors LoRA",
    "percentile_95_interval": [
      0.05950095969289827,
      0.12190394141718716
    ],
    "scope": "paired page resampling, descriptive for these public test pages, not writer independence"
  },
  "hdbpmn": {
    "bootstrap_pages": 92,
    "replicates": 2000,
    "seed": 42,
    "delta_definition": "base CER minus LoRA CER; positive favors LoRA",
    "percentile_95_interval": [
      0.02373874639035162,
      0.050015752993068686
    ],
    "scope": "paired page resampling, descriptive for these public test pages, not writer independence"
  }
}
```

## 영역별 변화

```json
{
  "fc_a": {
    "improved": 149,
    "worsened": 87,
    "same_error_count": 457,
    "different_output": 264
  },
  "hdbpmn": {
    "improved": 502,
    "worsened": 435,
    "same_error_count": 2986,
    "different_output": 1216
  }
}
```

## 출력 형식 진단

```json
{
  "raw_TeX_marker_diagnostic": {
    "base": {
      "gt": {
        "rows": 4616,
        "with_tex_marker": 203
      },
      "det": {
        "rows": 4493,
        "with_tex_marker": 226
      }
    },
    "lora": {
      "gt": {
        "rows": 4616,
        "with_tex_marker": 5
      },
      "det": {
        "rows": 4493,
        "with_tex_marker": 6
      }
    }
  },
  "inference_seconds_by_scope": {
    "base": {
      "gt": 136.36920264083892,
      "det": 131.86495567392558
    },
    "lora": {
      "gt": 175.3469536434859,
      "det": 177.2159962905571
    }
  },
  "scope": "format indicator only, not character accuracy; no output normalization or label changes",
  "method": "literal backslash followed by ASCII letter, ( or [; verified against explicit TeX/plain strings"
}
```
