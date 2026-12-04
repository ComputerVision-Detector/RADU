"""Correct inherited-method intervention metadata; no scores, inputs or selections change."""
import json,shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'ocr_multiline_comparison_20261112_01'


def main():
    file=ROOT/'test-evaluation.json';raw=ROOT/'test-evaluation.raw.json'
    if raw.exists():raise FileExistsError('Metadata already finalized')
    shutil.copyfile(file,raw);before=json.loads(raw.read_text());after=json.loads(raw.read_text())
    old=[json.loads(x) for x in (PREVIOUS/'test-case-results.jsonl').read_text().splitlines()]
    assert len(old)==9401
    amendments={}
    for name,source in [('OLD_B','B'),('OLD_C','C')]:
        count=sum(c['variants'][source]!=c['variants']['A'] for c in old)
        amendments[name]=dict(before=after['methods'][name]['interventions'],after=count,
                             basis='previous frozen case variants, input-hash change relative to A')
        after['methods'][name]['interventions']=count
    assert before['groups']==after['groups'] and before['word_presence']==after['word_presence']
    file.write_text(json.dumps(after,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'metadata-amendment.json').write_text(json.dumps(dict(amendments=amendments,
      scores_unchanged=True,source_GT_inputs_weights_selection_unchanged=True,
      reason='Old methods have no variants in new case schema; default falsely counted zero intervention'),indent=2)+'\n')
    print(json.dumps(amendments))


if __name__=='__main__':main()
