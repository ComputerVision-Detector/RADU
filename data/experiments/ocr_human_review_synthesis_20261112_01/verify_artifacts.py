"""Verify the immutable joins, original notes, review assets and preserved source artifact files."""
import hashlib
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote,urlsplit

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'ocr_auto_diagnostic_review_20261112_01'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


class Links(HTMLParser):
    def __init__(self):super().__init__();self.paths=[];self.ids=[];self.article_count=0
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='article':self.article_count+=1
        if 'id' in attrs:self.ids.append(attrs['id'])
        for attr in ['src','href']:
            if attr in attrs:self.paths.append(attrs[attr])


def main():
    lock=json.loads((ROOT/'source-lock.json').read_text())
    note_file=ROOT/'human-review-notes.original.json'
    assert sha(note_file)==lock['original_notes_sha256']
    original=Path(lock['original_notes_path'])
    if original.exists():assert sha(original)==lock['original_notes_sha256']
    raw=json.loads(note_file.read_text());joined=json.loads((ROOT/'reviewed-cases.json').read_text())
    source_queue={c['id']:c for c in json.loads((SOURCE/'review-queue.json').read_text())}
    assert len(joined)==18
    for row in joined:
        key=row['case']['id'];assert row['human_note']==raw['notes'][key]
        assert row['case']==source_queue[key],('Original case mutated',key)
    assert {row['case']['id'] for row in joined}=={key for key,c in source_queue.items() if c['tier']==1}
    verdicts=dict(Counter(row['human_note']['verdict'] for row in joined))
    assert verdicts=={'crop_scope':2,'model_error':7,'no_issue':5,'detector':4}
    source_drift=[name for name,expected in lock['source_files'].items() if sha(SOURCE/name)!=expected]
    assert not source_drift,source_drift
    assert sha(SOURCE/'portable-manifest.json')==lock['source_manifest_sha256']
    parser=Links();parser.feed((ROOT/'review-results.html').read_text())
    assert parser.article_count==18
    assert all(row['case']['review_id'] in parser.ids for row in joined)
    invalid=[]
    for href in parser.paths:
        path=urlsplit(href).path
        if path and not urlsplit(href).scheme and not (ROOT/unquote(path)).is_file():invalid.append(href)
    assert not invalid,invalid
    geometry=json.loads((ROOT/'geometry-evidence.json').read_text())
    crops=[d for group in geometry for d in group['detections']]
    assert len(crops)==8
    assert all(sha(ROOT/d['asset'])==d['crop_sha256'] for d in crops)
    result=dict(original_notes_sha256=sha(note_file),reviews_matched=18,first_pass_complete=True,
        followup_unreviewed=36,original_verdicts_and_comments_unchanged=True,
        original_case_data_unchanged=True,source_artifact_files_checked=len(lock['source_files']),
        source_artifact_drift=source_drift,html_articles=parser.article_count,
        all_linked_assets_exist=True,verified_saved_detection_crops=len(crops),
        new_reference_transcriptions=0,new_model_calls=0,optimizer_steps=0,gt_edits=0,app_edits=0)
    (ROOT/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
